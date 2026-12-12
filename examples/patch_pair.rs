//! Phase 4.0 experiment. Two overlapping local meshes per surface.
//! cargo run --release --no-default-features --features flat-gpu --example patch_pair
#[path = "support/workgroup.rs"]
mod support;
use mopmesh::{
    flat::{
        Batch, Counts, INVALID, MeshInput, ValidationRules,
        gpu::{GpuBatch, Validator},
    },
    wgpu,
};
use std::collections::{BTreeMap, BTreeSet};
use support::{Pass, storage, take};
use workgroup::config::WorkgroupConfig;

type Tags = [u32; 4];
type Face = [u32; 3];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Case {
    Clean,
    Stale,
    Duplicate,
    Disagree,
    ChangedLabel,
    Reversed,
    MissingHalo,
    FalseBoundary,
    SwappedEdges,
    Orphan,
    MovedVertex,
    Outside,
    MissingId,
    OldSnapshot,
}

fn edge(a: u32, b: u32) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

struct Grid {
    faces: Vec<Face>,
    edges: BTreeMap<[u32; 2], u32>,
}

impl Grid {
    fn new() -> Self {
        let mut faces = vec![];
        let mut pairs = BTreeSet::new();
        for y in 0..3 {
            for x in 0..4 {
                let a = y * 5 + x;
                for [u, v, w] in [[a, a + 1, a + 6], [a, a + 6, a + 5]] {
                    pairs.extend([edge(u, v), edge(v, w), edge(w, u)]);
                    faces.push([u, v, w]);
                }
            }
        }
        let edges = pairs
            .into_iter()
            .enumerate()
            .map(|(i, p)| (p, i as u32))
            .collect();
        Self { faces, edges }
    }

    fn spec(&self) -> Tags {
        [20, self.edges.len() as u32, self.faces.len() as u32, 0]
    }

    fn patch(&self, right: bool, case: Case) -> Patch {
        // Owner faces span two columns. Include one extra column on
        // either side of x=2, except when deliberately testing a gap.
        let (lo, hi) = if right {
            (1, 4)
        } else if case == Case::MissingHalo {
            (0, 2)
        } else {
            (0, 3)
        };
        let mut vertices: Vec<_> = (0..20).filter(|v| (lo..=hi).contains(&(v % 5))).collect();
        let mut faces: Vec<_> = (0..self.faces.len())
            .filter(|i| (lo..hi).contains(&((*i as u32 / 2) % 4)))
            .collect();
        if right {
            vertices.reverse();
            faces.reverse();
        }
        let triangles = faces
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let mut tri =
                    self.faces[id].map(|v| vertices.iter().position(|&x| x == v).unwrap() as u32);
                if right {
                    tri.rotate_left(i % 3);
                    if case == Case::Reversed {
                        tri.swap(0, 1);
                    }
                }
                tri
            })
            .collect();
        Patch {
            vertices,
            faces,
            triangles,
        }
    }
}

struct Patch {
    vertices: Vec<u32>,
    faces: Vec<usize>,
    triangles: Vec<Face>,
}

struct PairBatch {
    topology: Batch,
    rows: Vec<Tags>,
    expected: Vec<Tags>,
}

impl PairBatch {
    fn build(cases: &[Case]) -> Self {
        let grid = Grid::new();
        let patches: Vec<_> = cases
            .iter()
            .flat_map(|&c| [grid.patch(false, c), grid.patch(true, c)])
            .collect();
        let inputs: Vec<_> = patches
            .iter()
            .map(|p| {
                MeshInput::new(p.vertices.len() as u32, &p.triangles).with_spare(Counts {
                    vertices: 1,
                    edges: 3,
                    faces: 2,
                })
            })
            .collect();
        let topology = Batch::build(&inputs).unwrap();
        let sizes = topology.layout().sizes();
        ValidationRules::simplicial()
            .validate_packed(topology.words(), sizes.claim_words, sizes.edit_words, &[])
            .unwrap();
        let n = sizes.rows;
        let mut rows = vec![[INVALID; 4]; (n.vertices + n.edges + n.faces) as usize];
        for (m, (d, patch)) in topology.layout().meshes().iter().zip(&patches).enumerate() {
            let vb = (d.vertex_base + d.edge_base + d.face_base) as usize;
            let eb = vb + d.vertex_capacity as usize;
            let fb = eb + d.edge_capacity as usize;
            for (i, &v) in patch.vertices.iter().enumerate() {
                let (x, y) = (v % 5, v / 5);
                // Even grid units leave room for the first midpoint.
                rows[vb + i] = [v, u32::from(x > 2), 0, 2 * x + ((2 * y) << 16)];
            }
            for e in 0..d.edge_count {
                let at = (d.ev + 2 * e) as usize;
                let [a, b] = [0, 1].map(|i| patch.vertices[topology.words()[at + i] as usize]);
                let x = a % 5;
                let y = a / 5;
                let border =
                    (b % 5 == x && (x == 0 || x == 4)) || (b / 5 == y && (y == 0 || y == 3));
                let feature = if x == 2 && b % 5 == 2 { 42 << 1 } else { 0 };
                rows[eb + e as usize] = [
                    grid.edges[&edge(a, b)],
                    u32::from(x > 2 || b % 5 > 2),
                    0,
                    feature | u32::from(border),
                ];
            }
            for (i, &f) in patch.faces.iter().enumerate() {
                let side = u32::from(f / 2 % 4 >= 2);
                rows[fb + i] = [f as u32, side, 0, 7 + side];
            }
            if m % 2 == 1 {
                let find = |a, b| {
                    eb + rows[eb..eb + d.edge_count as usize]
                        .iter()
                        .position(|r| r[0] == grid.edges[&edge(a, b)])
                        .unwrap()
                };
                let seam = find(7, 12);
                let other = find(2, 7);
                let boundary = find(4, 9);
                let vertex = vb + patch.vertices.iter().position(|&v| v == 7).unwrap();
                assert_eq!(patch.faces[0], 23); // only present on the right
                match cases[m / 2] {
                    Case::Stale => rows[seam][2] = 9,
                    Case::Duplicate => rows[seam][0] = rows[other][0],
                    Case::Disagree => rows[seam][1] = 1,
                    Case::ChangedLabel => rows[seam][3] = 2,
                    Case::FalseBoundary => rows[boundary][3] = 0,
                    Case::Orphan => rows[fb][1] = 0,
                    Case::MovedVertex => rows[vertex][3] += 1,
                    Case::Outside => rows[fb][0] = INVALID,
                    // Both labels and owner agree, only the association
                    // between stable edge IDs and their endpoints changes.
                    Case::SwappedEdges => rows.swap(seam, other),
                    _ => {}
                }
            }
        }
        Self {
            topology,
            rows,
            expected: cases
                .iter()
                .map(|&c| {
                    let mut spec = grid.spec();
                    spec[0] += u32::from(c == Case::MissingId);
                    spec[3] += u32::from(c == Case::OldSnapshot);
                    spec
                })
                .collect(),
        }
    }
}

fn inspect(device: &wgpu::Device, queue: &wgpu::Queue, batch: &PairBatch, lanes: u32) -> Vec<u32> {
    let gpu = GpuBatch::upload(device, &batch.topology).unwrap();
    let rows = storage(device, "global IDs and labels", &batch.rows);
    let specs = storage(device, "expected surface ranges", &batch.expected);
    let status = storage(device, "pair checks", &vec![INVALID; batch.expected.len()]);
    let strict = Validator::with_rules(device, lanes, ValidationRules::simplicial()).unwrap();
    let check = strict.for_batch(&gpu).unwrap();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("two local patches"),
        source: wgpu::ShaderSource::Wgsl(support::shader("patch_pair").into()),
    });
    let pass = Pass::new(
        device,
        &module,
        "inspect",
        Some(WorkgroupConfig::linear(lanes).with_scratch_words(lanes)),
        &[
            (0, gpu.mesh()),
            (1, &rows),
            (2, check.reports()),
            (3, &specs),
            (4, &status),
        ],
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    check.encode(&mut encoder);
    pass.encode(&mut encoder, batch.expected.len() as u32);
    let values = support::finish(device, queue, encoder, &[&status]);
    take(&mut values.as_slice(), batch.expected.len())
}

const CASES: [Case; 15] = [
    Case::Clean,
    Case::Stale,
    Case::Duplicate,
    Case::Disagree,
    Case::ChangedLabel,
    Case::Reversed,
    Case::MissingHalo,
    Case::FalseBoundary,
    Case::SwappedEdges,
    Case::Orphan,
    Case::MovedVertex,
    Case::Outside,
    Case::MissingId,
    Case::OldSnapshot,
    Case::Clean,
];

fn main() {
    let (device, queue) = support::device();
    let checks = inspect(&device, &queue, &PairBatch::build(&CASES), 64);
    for (case, code) in CASES.into_iter().zip(checks) {
        println!("{case:?} returned {code:#04x}");
        assert_eq!(case == Case::Clean, code == 0);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn locally_valid_overlaps_require_complete_matching_owners() {
    let (device, queue) = support::device();
    let mut batch = PairBatch::build(&CASES);
    // Valid-looking spare rows must be ignored, even when they duplicate
    // owners or appear to supply a missing vertex.
    for d in batch.topology.layout().meshes() {
        let base = d.vertex_base + d.edge_base + d.face_base;
        batch.rows[(base + d.vertex_count) as usize] = [20, 0, 0, 0];
        batch.rows[(base + d.vertex_capacity + d.edge_count) as usize] = [0, 1, 0, 0];
    }
    for lanes in [1, 3, 64, 128, 256] {
        let checks = inspect(&device, &queue, &batch, lanes);
        assert_eq!(
            checks,
            [0, 10, 12, 12, 8, 8, 48, 32, 8, 4, 8, 4, 4, 2, 0],
            "{lanes} lanes"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn validate_consistency_without_assuming_the_original_owner_map() {
    let (device, queue) = support::device();
    let mut batch = PairBatch::build(&[Case::Clean; 2]);
    let seam = Grid::new().edges[&edge(7, 12)];
    for (m, d) in batch.topology.layout().meshes().iter().enumerate() {
        let base = (d.vertex_base + d.edge_base + d.face_base + d.vertex_capacity) as usize;
        let row = batch.rows[base..base + d.edge_count as usize]
            .iter_mut()
            .find(|r| r[0] == seam)
            .unwrap();
        if m < 2 {
            // Both sides agree to reassign an edge with two complete fans.
            row[1] = 1;
        } else if m == 3 {
            // Represent that same edge by two different IDs, each with
            // exactly one owner. Counts alone would pass.
            row[0] = batch.expected[1][1];
            row[1] = 1;
            batch.expected[1][1] += 1;
        }
    }
    assert_eq!(inspect(&device, &queue, &batch, 3), [0, 8 | 16]);
}
