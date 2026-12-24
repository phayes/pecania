//! Make neighboring triangles agree on which side is the front.
use super::{
    DevicePass, EdgeRingPass, Input, Kernel, ReportReadback, SetupError, device::grid, input,
    storage,
};
use crate::workgroup::OrientReport;

impl EdgeRingPass {
    /// Prepares a pass that flips triangles in a copy of the input. The original stays unchanged.
    ///
    /// Viewed from the front, a triangle's vertices run counterclockwise. If two neighbors
    /// list their shared edge in the same direction, one faces the wrong way. This can leave
    /// visible holes when the renderer hides back faces. Skip this pass if opposite directions
    /// are intentional, as on some two-sided leaves or cloth.
    ///
    /// The pass makes the fewest flips in each connected piece. In a tie, the first triangle
    /// in the piece keeps its order. Each piece can end up facing inward or outward, so a
    /// mostly inside-out piece will end up entirely inside out.
    ///
    /// Only edges shared by exactly two triangles connect a piece. The [OrientReport] counts
    /// edges shared by three or more triangles and pieces that cannot be made consistent.
    /// Such pieces, including Möbius strips, stay unchanged.
    ///
    /// Edges match by vertex index. To connect a seam, [weld](super::Runtime::weld) its
    /// vertices before building the ring. Encode the ring first and leave the input unchanged
    /// until this pass finishes. To use the output's edges, build a new ring with
    /// [Runtime::edge_ring](super::Runtime::edge_ring).
    pub fn orient_triangles(&self) -> Result<OrientPass, SetupError> {
        let defaults = &self.runtime.0;
        let device = &defaults.device;
        let limits = device.limits();
        let faces = self.faces;
        let rows = u64::from(faces.max(1));
        let triangles = storage(device, "oriented triangles", 12 * rows);
        let flips = storage(device, "flipped triangles", 4 * rows);
        let reports = storage(device, "orient report", OrientReport::BYTES as u64);

        // Actions 0–5 match ORIENT_BEGIN through ORIENT_FINISH. Three dispatches of action 2
        // shorten even the longest chain enough for the shader to find its root.
        let lanes = defaults.lanes_up_to(256, &[Kernel::OrientTriangles]);
        let step = |action: u32, items| ([action, faces, 0, 0], grid(&limits, lanes, items));
        let steps = [
            step(0, 2 * faces),
            step(1, 3 * faces),
            step(2, 2 * faces),
            step(2, 2 * faces),
            step(2, 2 * faces),
            step(3, faces),
            step(4, faces),
            step(5, 1),
        ];

        let scratch = |name, bytes| Input {
            name,
            buffer: None,
            bytes,
        };
        let pass = DevicePass::from_records(
            defaults,
            Kernel::OrientTriangles,
            lanes,
            &steps,
            [
                input("triangles", &self.triangles),
                input("edge ring", &self.ring),
                input("edge report", &self.reports),
                scratch("orient parents", 8 * rows),
                scratch("orient votes", 4 * rows),
                input("oriented triangles", &triangles),
                input("flipped triangles", &flips),
                input("orient report", &reports),
            ],
        )?;
        Ok(OrientPass {
            device: device.clone(),
            pass,
            triangles,
            flips,
            reports,
        })
    }
}

/// A GPU pass that corrects vertex order across shared edges. Each run replaces the output
/// triangles, flip flags and report.
#[derive(Debug)]
#[must_use = "encode the pass before using the new list"]
pub struct OrientPass {
    device: wgpu::Device,
    pass: DevicePass,
    triangles: wgpu::Buffer,
    flips: wgpu::Buffer,
    reports: wgpu::Buffer,
}

impl OrientPass {
    /// Records the eight dispatches. Encode the edge ring for the same input first.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }
    /// Returns the output buffer in input row order, with three `u32` indices per row.
    /// A flip changes `(a, b, c)` to `(a, c, b)`. Unused rows contain three `u32::MAX` values.
    pub fn triangles(&self) -> &wgpu::Buffer {
        &self.triangles
    }
    /// Returns one `u32` flag per input row. A 1 marks a flipped triangle. All other flags are 0.
    /// For each 1, swap the second and third entries of any per-corner data, such as texture
    /// coordinates, to keep them paired with the right vertices.
    pub fn flips(&self) -> &wgpu::Buffer {
        &self.flips
    }
    /// Returns the buffer holding one [OrientReport]. Check for `Ready` before using either output.
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }
    /// Prepares an asynchronous copy of the report to the CPU. Encode the copy after the pass.
    pub fn prepare_readback(&self) -> Result<ReportReadback<OrientReport>, SetupError> {
        ReportReadback::for_rows(&self.device, &self.reports, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{
        Face, Gpu, UNUSED, bound, collapsed, device, device_with, encode_after_others, read,
        scramble, strips, tangle, torus, upload,
    };
    use super::super::{IndexList, Runtime};
    use super::*;
    use crate::workgroup::{EdgeReport, IndexListStatus};
    use std::collections::HashMap;

    #[derive(Debug, PartialEq)]
    struct Oriented {
        triangles: Vec<Face>,
        flips: Vec<u32>,
        report: OrientReport,
    }

    fn flipped([a, b, c]: Face) -> Face {
        [a, c, b]
    }

    /// Computes the expected result on the CPU by walking outward from each piece's first
    /// triangle. Conflicting flip requirements identify a twisted piece.
    fn expected(list: &[Face]) -> Oriented {
        let mut edges: HashMap<[u32; 2], Vec<(usize, bool)>> = HashMap::new();
        for (face, &v) in list.iter().enumerate() {
            if v == UNUSED || collapsed(v) {
                continue;
            }
            for k in 0..3 {
                let (a, b) = (v[k], v[(k + 1) % 3]);
                let shared = edges.entry([a.min(b), a.max(b)]).or_default();
                shared.push((face, a < b));
            }
        }
        let mut near = vec![Vec::new(); list.len()];
        let mut crowded = 0;
        for shared in edges.values() {
            match shared[..] {
                [(f, up), (g, other)] => {
                    near[f].push((g, up == other));
                    near[g].push((f, up == other));
                }
                [_, _, _, ..] => crowded += 1,
                _ => {}
            }
        }

        let mut triangles = list.to_vec();
        let mut flips = vec![0; list.len()];
        let mut differs = vec![None; list.len()];
        let (mut pieces, mut twisted) = (0, 0);
        for first in 0..list.len() {
            if list[first] == UNUSED || differs[first].is_some() {
                continue;
            }
            pieces += 1;
            differs[first] = Some(false);
            let mut members = vec![first];
            let mut sound = true;
            let mut next = 0;
            while let Some(&at) = members.get(next) {
                next += 1;
                for &(other, disagree) in &near[at] {
                    let want = differs[at].unwrap() != disagree;
                    match differs[other] {
                        None => {
                            differs[other] = Some(want);
                            members.push(other);
                        }
                        Some(found) => sound &= found == want,
                    }
                }
            }
            if !sound {
                twisted += 1;
                continue;
            }
            let against = members.iter().filter(|&&f| differs[f].unwrap()).count();
            let minority = 2 * against <= members.len();
            for f in members {
                if differs[f].unwrap() == minority {
                    triangles[f] = flipped(list[f]);
                    flips[f] = 1;
                }
            }
        }
        let report = OrientReport {
            status: IndexListStatus::Ready,
            faces: list.iter().filter(|&&v| v != UNUSED).count() as u32,
            pieces,
            flipped: flips.iter().sum(),
            twisted,
            crowded,
        };
        Oriented {
            triangles,
            flips,
            report,
        }
    }

    /// Reuses GPU buffers across input lists and rebuilds the edge ring for the result.
    /// Returns both the orientation outputs and the new edge report.
    fn orient(gpu: &Gpu, list: &[Face], vertices: u32) -> (Oriented, EdgeReport) {
        let runtime = Runtime::new(&gpu.0);
        let target = bound(gpu, list);
        let source = IndexList {
            triangles: &target,
            faces: list.len() as u32,
            vertices,
        };
        let ring = runtime.edge_ring(source).unwrap();
        let pass = ring.orient_triangles().unwrap();
        let triangles = pass.triangles();
        let after = runtime
            .edge_ring(IndexList {
                triangles,
                ..source
            })
            .unwrap();
        let encoder = encode_after_others(gpu, list, &target, |encoder| {
            ring.encode(encoder);
            pass.encode(encoder);
            after.encode(encoder);
        });
        let outputs = [
            pass.triangles(),
            pass.flips(),
            pass.reports(),
            after.reports(),
        ];
        let [triangles, flips, report, after] = read(gpu, encoder, outputs);
        let triangles: Vec<Face> = bytemuck::pod_collect_to_vec(&triangles);
        let flips: Vec<u32> = bytemuck::pod_collect_to_vec(&flips);
        let oriented = Oriented {
            triangles: triangles[..list.len()].to_vec(),
            flips: flips[..list.len()].to_vec(),
            report: OrientReport::from_bytes(&report).unwrap(),
        };
        (oriented, EdgeReport::from_bytes(&after).unwrap())
    }

    fn check(gpu: &Gpu, list: &[Face], vertices: u32, context: &str) -> (Oriented, EdgeReport) {
        let (found, after) = orient(gpu, list, vertices);
        let answer = expected(list);
        // Identify the failing output without printing entire triangle lists.
        assert_eq!(found.report, answer.report, "{context}");
        assert!(found.flips == answer.flips, "flips: {context}");
        assert!(found.triangles == answer.triangles, "triangles: {context}");
        // A shared edge with exactly two triangles can still disagree only in a twisted piece.
        assert_eq!(after.status, IndexListStatus::Ready, "{context}");
        assert_eq!(after.flipped > 0, found.report.twisted > 0, "{context}");
        (found, after)
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn tangled_lists_match_a_cpu_search() {
        let gpu = device();
        for (faces, vertices) in [
            (0, 0),
            (1, 3),
            (6, 1),
            (257, 7),
            (5_000, 40),
            (30_000, 30_000),
            (200_000, 250_000),
        ] {
            let list = tangle(faces, vertices.max(1));
            check(
                &gpu,
                &list,
                vertices,
                &format!("{faces} faces, {vertices} vertices"),
            );
        }
    }

    // Vary strip length and row order to test long searches with randomly flipped triangles.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn long_strips_agree_in_any_face_order() {
        let gpu = device();
        const FACES: u32 = 1 << 18;
        type Order = (&'static str, fn(u32) -> u32);
        let orders: [Order; 4] = [
            ("rising", |i| i),
            ("falling", |i| FACES - 1 - i),
            ("shuffled", |i| i.wrapping_mul(0x9e37_79b1) % FACES),
            ("halves", |i| i / 2 + i % 2 * (FACES / 2)),
        ];
        for length in [FACES, 1_000, 3] {
            for (name, order) in orders {
                let (mut list, vertices) = strips(FACES, length, order);
                for (i, v) in (0..).zip(&mut list) {
                    if scramble(i).is_multiple_of(2) {
                        *v = flipped(*v);
                    }
                }
                let context = format!("{name} strips of {length}");
                let (found, _) = check(&gpu, &list, vertices, &context);
                assert_eq!(found.report.pieces, FACES.div_ceil(length), "{context}");
                assert!(found.report.is_consistent(), "{context}");
            }
        }
    }

    // Each pair of neighbors needs exactly one flip. Alternating flips around the loop works
    // only when the band has an even number of triangles.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn long_bands_agree_unless_twisted() {
        let gpu = device();
        for (faces, flipped, twisted) in [(150_000, 75_000, 0), (150_001, 0, 1)] {
            let band: Vec<Face> = (0..faces)
                .map(|i| [i, (i + 1) % faces, (i + 2) % faces])
                .collect();
            let (found, _) = check(&gpu, &band, faces, &format!("{faces} triangles"));
            let report = found.report;
            assert_eq!(
                [report.pieces, report.flipped, report.twisted],
                [1, flipped, twisted]
            );
        }
    }

    // Repair the same damage on inward and outward tori. Both should recover their original order.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn a_damaged_torus_closes_again() {
        let gpu = device();
        let (points, good) = torus();
        let vertices = points.len() as u32;
        let inside_out: Vec<_> = good.iter().map(|&v| flipped(v)).collect();
        for (result, name) in [(&good, "outward"), (&inside_out, "inward")] {
            let hit: Vec<u32> = (0..good.len() as u32)
                .map(|i| u32::from(scramble(i) % 10 < 4))
                .collect();
            let turn = |(&v, &hit): (&Face, &u32)| if hit == 1 { flipped(v) } else { v };
            let damaged: Vec<_> = result.iter().zip(&hit).map(turn).collect();
            let (found, after) = check(&gpu, &damaged, vertices, name);
            assert!(found.triangles == *result, "{name}");
            assert!(found.flips == hit, "{name}");
            assert!(after.is_closed(), "{name}");
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn known_shapes_have_known_flips() {
        let gpu = device();
        let run = |list: &[Face], vertices| {
            let (found, _) = check(&gpu, list, vertices, &format!("{list:?}"));
            let OrientReport {
                pieces,
                twisted,
                crowded,
                ..
            } = found.report;
            (found.flips, [pieces, twisted, crowded])
        };

        // A tie preserves the first row. An isolated triangle and one with a repeated index
        // also keep their vertex order.
        let pair = [[0, 1, 2], [1, 2, 3]];
        assert_eq!(run(&pair, 4), (vec![0, 1], [1, 0, 0]));
        let tied = [pair[1], pair[0], UNUSED, [7, 6, 5], [4, 4, 5]];
        assert_eq!(run(&tied, 8), (vec![0, 1, 0, 0, 0], [3, 0, 0]));

        // The two matching triangles keep their order even if the odd one comes first.
        let last = [[0, 1, 2], [2, 1, 3], [3, 2, 4]];
        assert_eq!(run(&last, 5), (vec![0, 0, 1], [1, 0, 0]));
        let first = [[1, 0, 2], [2, 1, 3], [2, 3, 4]];
        assert_eq!(run(&first, 5), (vec![1, 0, 0], [1, 0, 0]));

        // The Möbius strip stays unchanged, but the separate pair still needs one flip.
        let mut strip: Vec<Face> = (0..5).map(|i| [i, (i + 1) % 5, (i + 2) % 5]).collect();
        strip.extend([[5, 6, 7], [6, 7, 8]]);
        assert_eq!(run(&strip, 9), (vec![0, 0, 0, 0, 0, 0, 1], [2, 1, 0]));

        // All three triangles share edge 0–1, so the pass treats them as three separate pieces.
        let book = [[0, 1, 2], [0, 1, 3], [1, 0, 4]];
        assert_eq!(run(&book, 5), (vec![0, 0, 0], [3, 0, 1]));
    }

    // Limit the grid width so workgroups span multiple rows at 256, 128 and 64 lanes per group.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn narrow_dispatches_match_a_cpu_search() {
        for (lanes, groups) in [(256, 8), (128, 16), (64, 32)] {
            let gpu = device_with(wgpu::Limits {
                max_compute_workgroups_per_dimension: groups,
                max_compute_invocations_per_workgroup: lanes,
                max_compute_workgroup_size_x: lanes,
                ..Default::default()
            });
            check(
                &gpu,
                &tangle(2_500, 2_500),
                2_500,
                &format!("{lanes} lanes"),
            );
        }
    }

    // An out-of-range index on the second run must clear the first run’s triangles and flip flags.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn a_failed_ring_leaves_every_row_unused() {
        let gpu = device();
        let good = [[0, 1, 2], [1, 2, 3], [4, 5, 6]];
        let bad = [[0, 1, 2], [1, 2, 9], [4, 5, 6]];
        let target = bound(&gpu, &good);
        let source = IndexList {
            triangles: &target,
            faces: 3,
            vertices: 7,
        };
        let ring = Runtime::new(&gpu.0).edge_ring(source).unwrap();
        let pass = ring.orient_triangles().unwrap();
        let mut encoder = gpu.0.create_command_encoder(&Default::default());
        for list in [good, bad] {
            encoder.copy_buffer_to_buffer(&upload(&gpu, &list), 0, &target, 0, 36);
            ring.encode(&mut encoder);
            pass.encode(&mut encoder);
        }
        let outputs = [pass.triangles(), pass.flips(), pass.reports()];
        let [triangles, flips, report] = read(&gpu, encoder, outputs);
        let report = OrientReport::from_bytes(&report).unwrap();
        assert_eq!(report.status, IndexListStatus::InvalidInput);
        assert_eq!(
            bytemuck::pod_collect_to_vec::<_, Face>(&triangles),
            [UNUSED; 3]
        );
        assert_eq!(bytemuck::pod_collect_to_vec::<_, u32>(&flips), [0; 3]);
    }
}
