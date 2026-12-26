use super::super::testing::{Gpu, device, device_with, read, upload};
use super::*;
use crate::workgroup::{SimplificationStop, gpu::VertexAttributes};
use std::collections::{HashMap, HashSet};

type Point = [f64; 3];

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn length(a: Point) -> f64 {
    dot(a, a).sqrt()
}

#[derive(Clone, Default)]
struct Mesh {
    points: Vec<[f32; 4]>,
    tags: Vec<[u32; 2]>,
    indices: Vec<u32>,
}

impl Mesh {
    /// Builds a bumpy ring with `4 * across * across` triangles. To create a seam, duplicate the
    /// first row of vertices while keeping the same position IDs.
    fn ring(across: u32, seam: bool) -> Self {
        use std::f32::consts::TAU;
        let around = 2 * across;
        let rows = around + u32::from(seam);
        let mut mesh = Self::default();
        for i in 0..rows {
            for j in 0..across {
                let [a, b] =
                    [(i % around, around), (j, across)].map(|(k, n)| TAU * k as f32 / n as f32);
                let tube = 0.4 + 0.02 * (7. * a).sin() * (4. * b).cos();
                let out = 1. + tube * b.cos();
                mesh.points
                    .push([out * a.cos(), out * a.sin(), tube * b.sin(), 0.]);
                mesh.tags.push([i % around * across + j, 0]);
            }
        }
        let at = |i: u32, j: u32| i % rows * across + j % across;
        mesh.indices = (0..around * across)
            .flat_map(|q| {
                let (i, j) = (q / across, q % across);
                let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                [a, b, c, a, c, d]
            })
            .collect();
        mesh
    }

    /// Copies a mesh into this one and returns its starting offsets in indices and vertices.
    fn append(&mut self, other: &Self) -> [u32; 2] {
        let first = [self.indices.len() as u32, self.points.len() as u32];
        self.points.extend(&other.points);
        self.tags
            .extend(other.tags.iter().map(|t| [t[0] + first[1], t[1]]));
        self.indices
            .extend(other.indices.iter().map(|v| v + first[1]));
        first
    }

    fn corner(&self, v: u32) -> Point {
        let [x, y, z, _] = self.points[v as usize].map(f64::from);
        [x, y, z]
    }

    fn area(&self, t: &[u32]) -> f64 {
        let [a, b, c] = [0, 1, 2].map(|k| self.corner(t[k]));
        0.5 * length(cross(sub(b, a), sub(c, a)))
    }

    fn volume(&self, indices: &[u32]) -> f64 {
        indices
            .chunks(3)
            .map(|t| {
                let [a, b, c] = [0, 1, 2].map(|k| self.corner(t[k]));
                dot(a, cross(b, c)) / 6.
            })
            .sum()
    }

    fn place(&self, v: u32) -> u32 {
        self.tags[v as usize][0]
    }

    /// Counts uses of each edge and the difference between the two directions. Opposite uses
    /// cancel on a consistently oriented closed surface.
    fn edge_balance(&self, indices: &[u32]) -> HashMap<[u32; 2], (i32, u32)> {
        let mut edges = HashMap::new();
        for t in indices.chunks(3) {
            for k in 0..3 {
                let [from, to] = [t[k], t[(k + 1) % 3]].map(|v| self.place(v));
                let edge: &mut (i32, u32) = edges.entry([from.min(to), from.max(to)]).or_default();
                edge.0 += if from < to { 1 } else { -1 };
                edge.1 += 1;
            }
        }
        edges
    }

    fn assert_closed(&self, indices: &[u32], context: &str) {
        for t in indices.chunks(3) {
            let [a, b, c] = [0, 1, 2].map(|k| self.place(t[k]));
            assert!(a != b && b != c && c != a, "collapsed triangle, {context}");
        }
        let open = self
            .edge_balance(indices)
            .values()
            .filter(|e| e.0 != 0)
            .count();
        assert_eq!(open, 0, "open edges, {context}");
    }

    /// Checks that two different triangles meet at each edge and that the triangles around each
    /// position form a single ring.
    fn assert_manifold(&self, indices: &[u32], context: &str) {
        self.assert_closed(indices, context);
        let crowded = self
            .edge_balance(indices)
            .values()
            .filter(|e| e.1 != 2)
            .count();
        assert_eq!(crowded, 0, "crowded edges, {context}");
        let mut seen = HashSet::new();
        for t in indices.chunks(3) {
            let mut places = [0, 1, 2].map(|k| self.place(t[k]));
            places.sort_unstable();
            assert!(seen.insert(places), "repeated triangle, {context}");
        }

        // Step from triangle to triangle around each position until returning to the first.
        let mut rings: HashMap<u32, HashMap<u32, u32>> = HashMap::new();
        for t in indices.chunks(3) {
            let places = [0, 1, 2].map(|k| self.place(t[k]));
            for k in 0..3 {
                let ring = rings.entry(places[k]).or_default();
                ring.insert(places[(k + 1) % 3], places[(k + 2) % 3]);
            }
        }
        for ring in rings.values() {
            let first = *ring.keys().next().unwrap();
            let steps = std::iter::successors(Some(ring[&first]), |at| Some(ring[at]));
            let length = 1 + steps.take_while(|&at| at != first).count();
            assert_eq!(length, ring.len(), "parts touch at a point, {context}");
        }
    }

    /// Builds a mesh from separate points. Those listed in `free` can move.
    fn small(points: &[[f32; 3]], free: &[u32], indices: &[u32]) -> Self {
        Self {
            points: points.iter().map(|&[x, y, z]| [x, y, z, 0.]).collect(),
            tags: (0..points.len() as u32)
                .map(|v| [v, u32::from(!free.contains(&v))])
                .collect(),
            indices: indices.to_vec(),
        }
    }

    fn faces(&self) -> u32 {
        self.indices.len() as u32 / 3
    }

    fn job(&self, goal: u32) -> SimplificationJob {
        SimplificationJob {
            first_index: 0,
            index_count: self.indices.len() as u32,
            vertices: self.points.len() as u32,
            goal,
            max_error: f32::INFINITY,
            permissive: false,
            avoid_contacts: false,
        }
    }
}

/// Round limit, workgroup size and optional vertex data for one test run.
#[derive(Clone, Copy)]
struct Run<'a> {
    rounds: u32,
    lanes: u32,
    attributes: Option<(&'a [f32], &'a [f32])>,
}

const USUAL: Run<'static> = Run {
    rounds: 24,
    lanes: 64,
    attributes: None,
};

impl Run<'_> {
    fn of(
        self,
        gpu: &Gpu,
        mesh: &Mesh,
        jobs: &[SimplificationJob],
    ) -> (Vec<SimplificationReport>, Vec<u32>) {
        let indices = upload(gpu, &mesh.indices);
        let values = self.attributes.map(|(values, _)| upload(gpu, values));
        let source = SimplificationInput {
            positions: &upload(gpu, &mesh.points),
            tags: &upload(gpu, &mesh.tags),
            indices: &indices,
            attributes: values.as_ref().map(|values| VertexAttributes {
                values,
                weights: self.attributes.unwrap().1,
            }),
            fitted_positions: None,
        };
        let pass = Runtime::new(&gpu.0)
            .simplify_with_lanes(source, jobs, self.rounds, self.lanes)
            .unwrap();
        let mut encoder = gpu.0.create_command_encoder(&Default::default());
        pass.encode(&mut encoder);
        let [reports, indices] = read(gpu, encoder, [pass.reports(), &indices]);
        let reports = reports
            .chunks(SimplificationReport::BYTES)
            .take(jobs.len())
            .map(|row| SimplificationReport::from_bytes(row).unwrap())
            .collect();
        (reports, bytemuck::pod_collect_to_vec(&indices))
    }
}

/// Returns the job reports, index buffer and all vertex positions after fitting.
fn fit(
    gpu: &Gpu,
    mesh: &Mesh,
    jobs: &[SimplificationJob],
    rounds: u32,
) -> (Vec<SimplificationReport>, Vec<u32>, Vec<[f32; 4]>) {
    let (indices, fitted) = (upload(gpu, &mesh.indices), upload(gpu, &mesh.points));
    let source = SimplificationInput {
        positions: &upload(gpu, &mesh.points),
        tags: &upload(gpu, &mesh.tags),
        indices: &indices,
        attributes: None,
        fitted_positions: Some(&fitted),
    };
    let pass = Runtime::new(&gpu.0).simplify(source, jobs, rounds).unwrap();
    let mut encoder = gpu.0.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    let [reports, indices, points] = read(gpu, encoder, [pass.reports(), &indices, &fitted]);
    let reports = reports
        .chunks(SimplificationReport::BYTES)
        .map(|row| SimplificationReport::from_bytes(row).unwrap())
        .collect();
    (
        reports,
        bytemuck::pod_collect_to_vec(&indices),
        bytemuck::pod_collect_to_vec(&points),
    )
}

fn point_to_segment(p: Point, a: Point, b: Point) -> f64 {
    let d = sub(b, a);
    let at = (dot(sub(p, a), d) / dot(d, d).max(1e-20)).clamp(0., 1.);
    length(sub(
        p,
        [a[0] + d[0] * at, a[1] + d[1] * at, a[2] + d[2] * at],
    ))
}

fn point_to_triangle(p: Point, a: Point, b: Point, c: Point) -> f64 {
    let n = cross(sub(b, a), sub(c, a));
    let inside = |from, to| dot(cross(sub(to, from), sub(p, from)), n) >= 0.;
    if dot(n, n) > 0. && inside(a, b) && inside(b, c) && inside(c, a) {
        return dot(sub(p, a), n).abs() / length(n);
    }
    point_to_segment(p, a, b)
        .min(point_to_segment(p, b, c))
        .min(point_to_segment(p, c, a))
}

/// One reference mesh and its expected measurements from `tests/fixtures/simplify.json`. See
/// `tests/fixtures/README.md` for the format.
struct Case {
    mesh: Mesh,
    values: Vec<f32>,
    locks: Vec<bool>,
    goal: u32,
    most: u32,
    error: [f64; 2],
    deviation: f64,
    area: [f64; 2],
    border: [f64; 2],
    attributes: usize,
    permissive: bool,
}

fn fixture() -> Vec<Case> {
    let text = include_str!("../../../../tests/fixtures/simplify.json");
    let array = |name: &str| -> Vec<u32> {
        let start = text.find(&format!("\"{name}\"")).unwrap();
        let body = &text[start + text[start..].find('[').unwrap() + 1..];
        body[..body.find(']').unwrap()]
            .split(',')
            .map(|word| word.trim().parse().unwrap())
            .collect()
    };
    let (points, corners, locks) = (array("points"), array("corners"), array("locks"));
    let values = array("attributes");
    array("cases")
        .chunks(16)
        .map(|row| {
            let [first, vertices, corner, count] = [0, 1, 2, 3].map(|k| row[k] as usize);
            let pair = |k: usize| [row[k], row[k + 1]].map(|bits| f64::from(f32::from_bits(bits)));
            let mut mesh = Mesh::default();
            let mut places = HashMap::new();
            for v in 0..vertices {
                let p = [0, 1, 2].map(|k| points[3 * (first + v) + k]);
                // Give +0 and -0 the same position ID.
                let place = *places
                    .entry(p.map(|bits| f32::from_bits(bits) + 0.).map(f32::to_bits))
                    .or_insert(v as u32);
                let [x, y, z] = p.map(f32::from_bits);
                mesh.points.push([x, y, z, 7.]);
                mesh.tags.push([place, locks[first + v]]);
            }
            mesh.indices = corners[corner..][..count].to_vec();
            let attributes = row[14] as usize;
            Case {
                mesh,
                values: (0..vertices)
                    .flat_map(|v| values[5 * (first + v)..][..attributes].to_vec())
                    .map(f32::from_bits)
                    .collect(),
                locks: locks[first..][..vertices]
                    .iter()
                    .map(|&lock| lock != 0)
                    .collect(),
                goal: row[4] / 3,
                most: row[5] / 3,
                error: pair(6),
                deviation: pair(8)[1],
                area: pair(10),
                border: pair(12),
                attributes,
                permissive: row[15] != 0,
            }
        })
        .collect()
}

const FIXTURE_WEIGHTS: [f32; 5] = [0.5, 0.5, 0.5, 0.25, 0.25];

impl Case {
    fn job(&self) -> SimplificationJob {
        SimplificationJob {
            max_error: 1e9,
            permissive: self.permissive,
            ..self.mesh.job(self.goal)
        }
    }

    /// Collects all differences outside the allowed reference ranges.
    fn faults(&self, report: SimplificationReport, indices: &[u32]) -> Vec<String> {
        let mut faults = Vec::new();
        let mut check = |good: bool, fault: String| {
            if !good {
                faults.push(fault);
            }
        };
        // Allow 0.1% for rounding in the measurements and an absolute 0.0001 near zero.
        let within = |value: f64, [low, high]: [f64; 2]| {
            value >= 0.999 * low - 1e-4 && value <= 1.001 * high + 1e-4
        };
        let mesh = &self.mesh;
        let kept = &indices[..3 * report.triangles as usize];
        let done = matches!(
            report.stop,
            SimplificationStop::Reached | SimplificationStop::Constrained
        );
        check(done, format!("{:?}", report.stop));
        check(
            report.triangles <= self.most,
            format!("{} triangles, not {}", report.triangles, self.most),
        );

        // A triangle crosses a seam if its vertices belong to different cube faces (49 vertices
        // each) or panel columns (50 each).
        let island = match mesh.points.len() {
            200 => 50,
            294 => 49,
            _ => u32::MAX,
        };
        let crossed = kept
            .chunks(3)
            .any(|t| t[0] / island != t[1] / island || t[1] / island != t[2] / island);
        check(!crossed || self.permissive, "a crossed seam".into());
        let flat = kept.chunks(3).any(|t| {
            let [a, b, c] = [0, 1, 2].map(|k| mesh.place(t[k]));
            a == b || b == c || c == a
        });
        check(!flat, "a collapsed triangle".into());

        // Match the reference by excluding duplicate and zero-area triangles from border length.
        let mut seen = HashSet::new();
        let single: Vec<u32> = kept
            .chunks(3)
            .filter(|t| {
                let mut places = [0, 1, 2].map(|k| mesh.place(t[k]));
                let lowest = (0..3).min_by_key(|&k| places[k]).unwrap();
                places.rotate_left(lowest);
                mesh.area(t) != 0. && seen.insert(places)
            })
            .flatten()
            .copied()
            .collect();
        let border: f64 = mesh
            .edge_balance(&single)
            .iter()
            .filter(|(_, uses)| uses.1 == 1)
            .map(|(ends, _)| length(sub(mesh.corner(ends[0]), mesh.corner(ends[1]))))
            .sum();
        check(
            within(border, self.border),
            format!("border {border}, not {:?}", self.border),
        );
        if self.border[0] == 0. {
            let open = mesh.edge_balance(kept).values().any(|uses| uses.0 != 0);
            check(!open, "an open edge".into());
        }
        let area = kept.chunks(3).map(|t| mesh.area(t)).sum();
        check(
            within(area, self.area),
            format!("area {area}, not {:?}", self.area),
        );

        // Parallel merges can select different edges than meshoptimizer's sequential pass. Allow
        // the reported error to exceed the reference maximum by up to 25%.
        let error = f64::from(report.error);
        let [low, high] = self.error;
        check(
            within(error, [low, 1.25 * high]),
            format!("error {error}, not {:?}", self.error),
        );
        let used: HashSet<_> = kept.iter().map(|&v| mesh.place(v)).collect();
        let lost = (0..self.locks.len() as u32)
            .any(|v| !kept.is_empty() && self.locks[v as usize] && !used.contains(&mesh.place(v)));
        check(!lost, "a lost lock".into());
        let deviation = (0..mesh.points.len() as u32)
            .map(|v| {
                kept.chunks(3)
                    .map(|t| {
                        point_to_triangle(
                            mesh.corner(v),
                            mesh.corner(t[0]),
                            mesh.corner(t[1]),
                            mesh.corner(t[2]),
                        )
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0., f64::max);
        check(
            kept.is_empty() || deviation <= self.deviation + 1e-4,
            format!("deviation {deviation}, not {}", self.deviation),
        );
        faults
    }
}

/// Runs a batch of cases that all have the same number of attributes per vertex.
fn run_fixture(gpu: &Gpu, cases: &[&Case], rounds: u32) -> Vec<(SimplificationReport, Vec<u32>)> {
    let mut mesh = Mesh::default();
    let (mut values, mut jobs, mut firsts) = (Vec::new(), Vec::new(), Vec::new());
    for case in cases {
        let first = mesh.append(&case.mesh);
        values.extend(&case.values);
        jobs.push(SimplificationJob {
            first_index: first[0],
            ..case.job()
        });
        firsts.push(first[1]);
    }
    let weights = &FIXTURE_WEIGHTS[..cases[0].attributes];
    let run = Run {
        rounds,
        attributes: (!weights.is_empty()).then_some((&values, weights)),
        ..USUAL
    };
    let (reports, indices) = run.of(gpu, &mesh, &jobs);
    reports
        .into_iter()
        .zip(&jobs)
        .zip(firsts)
        .map(|((report, job), first)| {
            let range = &indices[job.first_index as usize..][..job.index_count as usize];
            (report, range.iter().map(|v| v - first).collect())
        })
        .collect()
}

#[test]
#[ignore = "requires a GPU adapter"]
fn results_are_as_good_as_meshoptimizer() {
    let gpu = device();
    let cases = fixture();
    let mut failures = Vec::new();
    for attributes in [0, 3, 5] {
        let (rows, batch): (Vec<_>, Vec<_>) = cases
            .iter()
            .enumerate()
            .filter(|(_, case)| case.attributes == attributes)
            .unzip();
        assert!(!batch.is_empty());
        for ((case, i), (report, indices)) in
            batch.iter().zip(rows).zip(run_fixture(&gpu, &batch, 32))
        {
            for fault in case.faults(report, &indices) {
                failures.push(format!("case {i}: {fault}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn large_meshes_stay_closed_and_keep_their_shape() {
    let gpu = device();
    for (across, seam, share) in [(60, false, 4), (60, true, 4), (71, false, 40)] {
        for avoid_contacts in [false, true] {
            let mesh = Mesh::ring(across, seam);
            let goal = mesh.faces() / share;
            let job = SimplificationJob {
                avoid_contacts,
                ..mesh.job(goal)
            };
            let (reports, out) = USUAL.of(&gpu, &mesh, &[job]);
            let report = reports[0];
            let context = format!("{across} across, seam {seam}: {report:?}");
            assert_eq!(report.stop, SimplificationStop::Reached, "{context}");
            assert!((goal - 2..=goal).contains(&report.triangles), "{context}");

            let kept = &out[..3 * report.triangles as usize];
            if avoid_contacts {
                mesh.assert_manifold(kept, &context);
            } else {
                mesh.assert_closed(kept, &context);
            }
            let change = (mesh.volume(kept) / mesh.volume(&mesh.indices) - 1.).abs();
            assert!(
                change < 0.01 * f64::from(share) / 4.,
                "volume {change}, {context}"
            );
        }
    }
}

/// Generates two components per vertex. The second jumps between 0 and 0.4 in the second half.
fn uneven_values(count: usize) -> Vec<f32> {
    (0..count)
        .flat_map(|v| {
            let jump = if 2 * v > count && v % 7 > 3 { 0.4 } else { 0. };
            [(v * 29 % 13) as f32 * 0.02, jump]
        })
        .collect()
}

#[test]
#[ignore = "requires a GPU adapter"]
fn lanes_and_neighbors_in_the_batch_do_not_change_the_result() {
    let gpu = device();
    let narrow = device_with(wgpu::Limits {
        max_compute_workgroups_per_dimension: 8,
        ..Default::default()
    });

    // Mix six jobs, including an empty one, to exercise offsets between jobs.
    let mut mesh = Mesh::default();
    let mut jobs = Vec::new();
    for (across, seam, share) in [
        (9, true, 3),
        (24, false, 4),
        (12, true, 2),
        (0, false, 1),
        (17, true, 9),
        (5, false, 2),
    ] {
        let ring = Mesh::ring(across, seam);
        let first = mesh.append(&ring);
        jobs.push(SimplificationJob {
            first_index: first[0],
            permissive: share == 9,
            avoid_contacts: share == 2,
            ..ring.job(ring.faces() / share)
        });
    }
    let values = uneven_values(mesh.points.len());
    let mut results = Vec::new();
    for attributes in [None, Some((&values[..], &[0.5, 0.25][..]))] {
        let run = |lanes| Run {
            lanes,
            attributes,
            ..USUAL
        };
        let whole = run(64).of(&gpu, &mesh, &jobs);
        for report in &whole.0 {
            assert!(
                report.usable() && report.triangles <= mesh.faces() / 4,
                "{report:?}"
            );
        }
        for lanes in [1, 3, 128, 256] {
            assert!(run(lanes).of(&gpu, &mesh, &jobs) == whole, "{lanes} lanes");
        }
        assert!(run(256).of(&narrow, &mesh, &jobs) == whole, "narrow grid");

        // Compare each job with the same mesh simplified alone.
        for (job, report) in jobs.iter().zip(&whole.0) {
            let (alone, indices) = run(64).of(&gpu, &mesh, &[*job]);
            assert_eq!(alone[0], *report);
            let range = job.first_index as usize..(job.first_index + job.index_count) as usize;
            assert!(indices[range.clone()] == whole.1[range]);
        }
        results.push(whole);
    }
    assert!(results[0] != results[1], "attributes must matter");
}

#[test]
#[ignore = "requires a GPU adapter"]
fn many_empty_jobs_do_not_change_the_others() {
    let gpu = device();

    // Place more empty jobs than vertices between two copies of one mesh.
    let ring = Mesh::ring(12, false);
    let mut mesh = Mesh::default();
    let firsts = [(); 2].map(|_| mesh.append(&ring)[0]);

    // Vary the goal to change which merges the final round accepts.
    for goal in (ring.faces() / 4..ring.faces()).step_by(10) {
        let [first, last] = firsts.map(|first_index| SimplificationJob {
            first_index,
            ..ring.job(goal)
        });
        let empty = SimplificationJob {
            index_count: 0,
            vertices: 0,
            ..first
        };
        let mut jobs = vec![empty; mesh.points.len() + 50];
        jobs[0] = first;
        jobs.push(last);

        let (reports, indices) = USUAL.of(&gpu, &mesh, &jobs);
        let (alone, expected) = USUAL.of(&gpu, &mesh, &[last]);
        assert_eq!(alone[0].stop, SimplificationStop::Reached);
        assert_eq!(*reports.last().unwrap(), alone[0], "goal {goal}");
        let range = last.first_index as usize..;
        assert!(indices[range.clone()] == expected[range], "goal {goal}");
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn a_pass_can_run_again() {
    let gpu = device();
    let mesh = Mesh::ring(16, true);
    let (source, indices) = (
        upload(&gpu, &mesh.indices),
        storage(&gpu.0, "indices", 4 * mesh.indices.len() as u64),
    );
    let input = SimplificationInput {
        positions: &upload(&gpu, &mesh.points),
        tags: &upload(&gpu, &mesh.tags),
        indices: &indices,
        attributes: None,
        fitted_positions: None,
    };
    let pass = Runtime::new(&gpu.0)
        .simplify(input, &[mesh.job(mesh.faces() / 4)], 24)
        .unwrap();
    let run = || {
        let mut encoder = gpu.0.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&source, 0, &indices, 0, source.size());
        pass.encode(&mut encoder);
        read(&gpu, encoder, [pass.reports(), &indices])
    };
    let first = run();
    assert!(
        SimplificationReport::from_bytes(&first[0])
            .unwrap()
            .triangles
            <= mesh.faces() / 4
    );
    assert!(run() == first);
}

// The first job collapses one triangle. The second starts with a ring already at its goal.
// Try removing each corner of the triangle in turn to check that stale removal flags from
// one run cannot change the ring on the next.
#[test]
#[ignore = "requires a GPU adapter"]
fn a_fitted_pass_can_run_again() {
    let gpu = device();
    for corner in 0..3 {
        repeat_a_fitted_pass(&gpu, corner);
    }
}

fn repeat_a_fitted_pass(gpu: &Gpu, corner: u32) {
    let points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let mut mesh = Mesh::small(&points, &[corner], &[0, 1, 2]);
    let collapse = mesh.job(0);
    let ring = Mesh::ring(40, false);
    let done = SimplificationJob {
        first_index: mesh.append(&ring)[0],
        ..ring.job(ring.faces())
    };
    let [source, points] = [upload(gpu, &mesh.indices), upload(gpu, &mesh.points)];
    let indices = storage(&gpu.0, "indices", source.size());
    let fitted = storage(&gpu.0, "fitted", points.size());
    let input = SimplificationInput {
        positions: &points,
        tags: &upload(gpu, &mesh.tags),
        indices: &indices,
        attributes: None,
        fitted_positions: Some(&fitted),
    };
    let pass = Runtime::new(&gpu.0)
        .simplify(input, &[collapse, done], 8)
        .unwrap();
    // Give the second job an invalid index on the third run, then retry with valid input.
    let mut broken = mesh.indices.clone();
    broken[100] = u32::MAX;
    let broken = upload(gpu, &broken);
    let mut first = None;
    for run in 0..5 {
        let mut encoder = gpu.0.create_command_encoder(&Default::default());
        let list = if run == 2 { &broken } else { &source };
        encoder.copy_buffer_to_buffer(list, 0, &indices, 0, source.size());
        encoder.copy_buffer_to_buffer(&points, 0, &fitted, 0, points.size());
        pass.encode(&mut encoder);
        let [reports, out, moved] = read(gpu, encoder, [pass.reports(), &indices, &fitted]);
        let ends: Vec<_> = reports
            .chunks(SimplificationReport::BYTES)
            .map(|row| SimplificationReport::from_bytes(row).unwrap())
            .map(|report| (report.stop, report.triangles, report.rounds))
            .collect();
        assert_eq!(ends[0], (SimplificationStop::Reached, 0, 1), "run {run}");
        if run == 2 {
            assert_eq!(ends[1], (SimplificationStop::BadInput, 0, 0));
            continue;
        }
        let whole = (SimplificationStop::Reached, ring.faces(), 0);
        assert_eq!(ends[1], whole, "run {run}");
        let out: Vec<u32> = bytemuck::pod_collect_to_vec(&out);
        assert!(out[3..] == mesh.indices[3..], "run {run}");
        assert!(*first.get_or_insert(moved.clone()) == moved, "run {run}");
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn jobs_respect_locks_ranges_and_limits() {
    let gpu = device();
    let mut mesh = Mesh::ring(40, false);
    let faces = mesh.faces();

    // Lock every 16th vertex and place guard values around the range to detect stray writes.
    let locked: Vec<u32> = (0..mesh.points.len() as u32).step_by(16).collect();
    for &v in &locked {
        mesh.tags[v as usize][1] = 1;
    }
    let guard = [u32::MAX; 5];
    mesh.indices = [&guard[..], &mesh.indices, &guard].concat();
    let job = SimplificationJob {
        first_index: 5,
        index_count: 3 * faces,
        ..mesh.job(faces / 4)
    };
    let (reports, out) = USUAL.of(&gpu, &mesh, &[job]);
    assert_eq!(reports[0].stop, SimplificationStop::Reached);
    let (kept, rest) = out[5..].split_at(3 * reports[0].triangles as usize);
    assert!(out[..5] == guard && rest[rest.len() - 5..] == guard);
    mesh.assert_closed(kept, "locked vertices");
    let used: HashSet<_> = kept.iter().collect();
    assert!(locked.iter().all(|v| used.contains(v)));

    // This error limit should allow some merges but keep the triangle count above the goal.
    let limited = SimplificationJob {
        max_error: 0.002,
        ..job
    };
    let report = USUAL.of(&gpu, &mesh, &[limited]).0[0];
    assert_eq!(report.stop, SimplificationStop::Constrained);
    assert!(report.error > 0. && report.error <= 0.002, "{report:?}");
    assert!(report.triangles > faces / 4 && report.triangles < faces);

    // One round should make progress without reaching the target.
    let (reports, out) = Run { rounds: 1, ..USUAL }.of(&gpu, &mesh, &[job]);
    assert_eq!(
        (reports[0].stop, reports[0].rounds),
        (SimplificationStop::Budget, 1)
    );
    assert!(reports[0].triangles > faces / 4 && reports[0].triangles < faces);
    mesh.assert_closed(&out[5..][..3 * reports[0].triangles as usize], "one round");
}

// Only triangle `[5, 5, 5]` references the locked copy of the center. Its lock must still apply
// to the other copy after setup drops the triangle.
#[test]
#[ignore = "requires a GPU adapter"]
fn a_lock_on_an_unused_copy_holds_its_position() {
    let gpu = device();
    let mut mesh = Mesh {
        points: vec![
            [0., 0., 0., 0.],
            [1., 0., 0., 0.],
            [0., 1., 0., 0.],
            [-1., 0., 0., 0.],
            [0., -1., 0., 0.],
            [0., 0., 0., 0.],
        ],
        tags: vec![[0, 0], [1, 1], [2, 1], [3, 1], [4, 1], [0, 1]],
        indices: vec![0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1, 5, 5, 5],
    };
    let locked = USUAL.of(&gpu, &mesh, &[mesh.job(2)]).0[0];
    assert_eq!(
        (locked.stop, locked.triangles),
        (SimplificationStop::Constrained, 4)
    );

    // Omitting the triangle frees the center to merge with a corner, leaving two triangles.
    mesh.indices.truncate(12);
    let free = USUAL.of(&gpu, &mesh, &[mesh.job(2)]).0[0];
    assert_eq!(
        (free.stop, free.triangles),
        (SimplificationStop::Reached, 2)
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn refused_jobs_change_nothing_and_leave_the_others_alone() {
    use SimplificationStop::{BadInput, Reached, Resource};
    let gpu = device();
    let ring = Mesh::ring(12, false);
    let faces = ring.faces();
    let bad = |edit: &dyn Fn(&mut Mesh, &mut SimplificationJob)| {
        let (mut mesh, mut job) = (ring.clone(), ring.job(faces / 2));
        edit(&mut mesh, &mut job);
        (mesh, job)
    };
    let cases = [
        ("good", Reached, bad(&|_, _| ())),
        (
            "index out of range",
            BadInput,
            bad(&|m, _| m.indices[100] = 1 << 30),
        ),
        (
            "position not finite",
            BadInput,
            bad(&|m, _| m.points[9][1] = f32::NAN),
        ),
        (
            "position too large",
            BadInput,
            bad(&|m, _| m.points[9][2] = 2e9),
        ),
        (
            "reserved position number",
            BadInput,
            bad(&|m, _| m.tags[9][0] = u32::MAX),
        ),
        ("negative limit", BadInput, bad(&|_, j| j.max_error = -1.)),
        (
            "limit not a number",
            BadInput,
            bad(&|_, j| j.max_error = f32::NAN),
        ),
        (
            "partial triangle",
            BadInput,
            bad(&|_, j| j.index_count -= 1),
        ),
        ("too few vertices", Resource, bad(&|_, j| j.vertices -= 1)),
        ("no vertices", Resource, bad(&|_, j| j.vertices = 0)),
        ("empty", Reached, bad(&|_, j| j.index_count = 0)),
        ("goal already met", Reached, bad(&|_, j| j.goal = faces)),
    ];

    // Offset position IDs with saturating addition so the reserved ID survives unchanged.
    let mut mesh = Mesh::default();
    let mut jobs = Vec::new();
    for (_, _, (part, job)) in &cases {
        let first = mesh.points.len() as u32;
        jobs.push(SimplificationJob {
            first_index: mesh.indices.len() as u32,
            ..*job
        });
        mesh.points.extend(&part.points);
        mesh.tags
            .extend(part.tags.iter().map(|t| [t[0].saturating_add(first), t[1]]));
        mesh.indices.extend(part.indices.iter().map(|v| v + first));
    }
    let (reports, out) = USUAL.of(&gpu, &mesh, &jobs);
    for (((name, stop, _), report), job) in cases.iter().zip(&reports).zip(&jobs) {
        assert_eq!(report.stop, *stop, "{name}");
        let range = job.first_index as usize..job.first_index as usize + 3 * faces as usize;
        let same = out[range.clone()] == mesh.indices[range];
        assert_eq!(same, *name != "good", "{name}");
        let triangles = match *name {
            "good" => faces / 2,
            "goal already met" => faces,
            _ => 0,
        };
        assert_eq!(report.triangles, triangles, "{name}");
    }

    // Leave out the last vertex's attribute to check that the job fails without writing indices.
    let short = vec![0.; ring.points.len() - 1];
    let run = Run {
        attributes: Some((&short, &[1.])),
        ..USUAL
    };
    let (reports, out) = run.of(&gpu, &ring, &[ring.job(1)]);
    assert!(reports[0].stop == BadInput && out == ring.indices);
    assert!(USUAL.of(&gpu, &ring, &[]).1 == ring.indices);
}

/// Builds two pyramids sharing a triangular base, with one tip above and one below.
fn bipyramid() -> Mesh {
    let mut mesh = Mesh {
        points: vec![
            [1., 0., 0., 0.],
            [-0.5, 0.8, 0., 0.],
            [-0.5, -0.8, 0., 0.],
            [0., 0., 1., 0.],
            [0., 0., -1., 0.],
        ],
        ..Default::default()
    };
    mesh.tags = (0..5).map(|v| [v, 0]).collect();
    mesh.indices = (0..3)
        .flat_map(|k| {
            let next = (k + 1) % 3;
            [k, next, 3, next, k, 4]
        })
        .collect();
    mesh
}

// The six faces can shrink to four. Another merge would flatten the closed shell.
#[test]
#[ignore = "requires a GPU adapter"]
fn avoiding_contacts_keeps_small_pieces() {
    let gpu = device();
    let mesh = bipyramid();
    let run = |avoid_contacts| {
        let job = SimplificationJob {
            avoid_contacts,
            ..mesh.job(0)
        };
        let (reports, out) = USUAL.of(&gpu, &mesh, &[job]);
        (
            reports[0],
            out[..3 * reports[0].triangles as usize].to_vec(),
        )
    };
    let (report, kept) = run(true);
    assert_eq!(
        (report.stop, report.triangles),
        (SimplificationStop::Constrained, 4)
    );
    mesh.assert_manifold(&kept, "bipyramid");
    let (report, _) = run(false);
    assert!(report.triangles < 4, "{report:?}");
}

#[test]
#[should_panic(expected = "parts touch at a point")]
fn two_shells_sharing_a_point_are_not_a_manifold() {
    let shell = |a, b, c, d| [a, b, c, a, c, d, a, d, b, b, d, c];
    let indices = [shell(0, 1, 2, 3), shell(0, 4, 5, 6)].concat();
    Mesh::small(&[[0.; 3]; 7], &[], &indices).assert_manifold(&indices, "two shells");
}

// The tips of this flat bipyramid prefer different corners of the fixed base. Either merge alone
// leaves a closed shell, but both together leave the same triangle twice.
#[test]
#[ignore = "requires a GPU adapter"]
fn merges_in_one_round_do_not_flatten_a_shell() {
    let gpu = device();
    let mut mesh = Mesh::small(
        &[
            [-1., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [-0.5, 0.2, 0.05],
            [0.5, 0.2, -0.05],
        ],
        &[3, 4],
        &bipyramid().indices,
    );
    mesh.points.iter_mut().for_each(|p| p[3] = 1.);
    let job = SimplificationJob {
        avoid_contacts: true,
        ..mesh.job(0)
    };
    let (reports, out) = USUAL.of(&gpu, &mesh, &[job]);
    assert_eq!(reports[0].triangles, 4, "{:?}", reports[0]);
    mesh.assert_manifold(&out[..12], "flat bipyramid");
}

// Once setup drops [1, 0, 0], only the edge from 0 to 1 remains. The search must still
// find vertex 0 from vertex 1. Moving both in one round would flip the first triangle.
#[test]
#[ignore = "requires a GPU adapter"]
fn neighbors_along_a_one_way_edge_do_not_both_merge() {
    let gpu = device();
    let mesh = Mesh::small(
        &[
            [0., 1., 0.],
            [1., 0., 0.],
            [0., 0., 0.],
            [0.2, 0.3, 0.],
            [0.3, 0.2, 0.],
        ],
        &[0, 1],
        &[0, 1, 2, 1, 0, 0, 1, 2, 3, 1, 3, 2, 0, 4, 2, 0, 2, 4],
    );
    let job = SimplificationJob {
        permissive: true,
        ..mesh.job(0)
    };
    let (reports, out) = Run { rounds: 1, ..USUAL }.of(&gpu, &mesh, &[job]);
    assert_eq!(
        (reports[0].stop, reports[0].triangles),
        (SimplificationStop::Budget, 3)
    );
    // Exactly one of the two is gone.
    let used = [0, 1].map(|v| out[..9].contains(&v));
    assert!(used[0] != used[1], "{:?}", &out[..9]);
    let first = [0, 1, 2].map(|k| mesh.corner(out[k]));
    let normal = cross(sub(first[1], first[0]), sub(first[2], first[0]));
    assert!(normal[2] < 0., "{:?}", &out[..9]);
}

// After setup drops [0, 1, 1], only the edge from 1 to 0 remains. The contact check must
// still find vertex 1 from vertex 0, or merging 0 into 3 would duplicate the last triangle.
#[test]
#[ignore = "requires a GPU adapter"]
fn contacts_along_a_one_way_edge_are_avoided() {
    let gpu = device();
    let mesh = Mesh::small(
        &[
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 0.],
            [0.8, 0.1, 0.],
            [1., -1., 0.],
        ],
        &[0],
        &[1, 0, 2, 0, 1, 1, 0, 2, 3, 0, 3, 4, 0, 4, 2, 1, 2, 3],
    );
    for avoid_contacts in [false, true] {
        let job = SimplificationJob {
            avoid_contacts,
            ..mesh.job(0)
        };
        let (reports, out) = USUAL.of(&gpu, &mesh, &[job]);
        assert_eq!(reports[0].stop, SimplificationStop::Constrained);
        let kept = &out[..3 * reports[0].triangles as usize];
        let mut sorted: Vec<_> = kept
            .chunks(3)
            .map(|t| {
                let mut t = [t[0], t[1], t[2]];
                t.sort_unstable();
                t
            })
            .collect();
        sorted.sort_unstable();
        let repeated = sorted.windows(2).any(|pair| pair[0] == pair[1]);
        assert_eq!(repeated, !avoid_contacts, "{kept:?}");
    }
}

// At this distance from the origin, rounding the fitted x coordinate of vertex 0 can
// put it on the line through vertices 2 and 3, leaving a triangle with zero area.
#[test]
#[ignore = "requires a GPU adapter"]
fn rounding_a_fitted_position_does_not_flatten_a_triangle() {
    let gpu = device();
    let far = 8_388_608.;
    let mesh = Mesh::small(
        &[
            [far + 1., 1., 0.],
            [far + 3., 0., 0.],
            [far + 2., 3., 0.],
            [far + 2., 4., 0.],
        ],
        &[0, 1],
        &[0, 1, 2, 0, 2, 3],
    );
    let (reports, indices, points) = fit(&gpu, &mesh, &[mesh.job(1)], 24);
    assert_eq!(reports[0].triangles, 1);
    let result = Mesh { points, ..mesh };
    let area = result.area(&indices[..3]);
    assert!(area > 0., "{:?}", result.points);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn no_rounds_change_nothing() {
    let gpu = device();
    let ring = Mesh::ring(8, false);
    let faces = ring.faces();
    for (goal, stop) in [
        (faces, SimplificationStop::Reached),
        (1, SimplificationStop::Budget),
    ] {
        let expected = SimplificationReport {
            stop,
            triangles: faces,
            error: 0.,
            rounds: 0,
        };
        let (reports, out) = Run { rounds: 0, ..USUAL }.of(&gpu, &ring, &[ring.job(goal)]);
        assert!(reports == [expected] && out == ring.indices, "{reports:?}");
        let (reports, out, points) = fit(&gpu, &ring, &[ring.job(goal)], 0);
        assert!(reports == [expected] && out == ring.indices, "{reports:?}");
        // With no merges, fitting should change each coordinate by at most 0.001.
        let far = points
            .iter()
            .zip(&ring.points)
            .any(|(a, b)| (0..3).any(|k| (a[k] - b[k]).abs() > 1e-3));
        assert!(!far);
    }
}

// Removing vertex 0 costs about 13.11. Try consecutive f32 limits near that threshold
// to catch cases where rounding pushes the reported error above the limit.
#[test]
#[ignore = "requires a GPU adapter"]
fn the_reported_error_stays_within_the_limit() {
    let gpu = device();
    let points = [[0., 0., 0.], [19., 0., 0.], [0., 19., 0.]];
    let small = Mesh::small(&points, &[0], &[0, 1, 2]);
    let mut mesh = Mesh::default();
    let jobs: Vec<_> = (0..32)
        .map(|step| SimplificationJob {
            first_index: mesh.append(&small)[0],
            max_error: f32::from_bits(13.111_23f32.to_bits() + step),
            ..small.job(0)
        })
        .collect();
    let (reports, _) = USUAL.of(&gpu, &mesh, &jobs);
    assert_eq!((reports[0].triangles, reports[31].triangles), (1, 0));
    for (report, job) in reports.iter().zip(&jobs) {
        assert!(
            report.error <= job.max_error,
            "{report:?} above {}",
            job.max_error
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn bad_buffers_and_round_counts_are_refused() {
    let gpu = device();
    let mesh = Mesh::ring(8, false);
    let positions = upload(&gpu, &mesh.points);
    let tags = upload(&gpu, &mesh.tags);
    let values = upload(&gpu, &mesh.points);
    let indices = upload(&gpu, &mesh.indices);
    let small = storage(&gpu.0, "small", positions.size() - 16);
    let runtime = Runtime::new(&gpu.0);
    let prepare = |fitted, rounds| {
        let source = SimplificationInput {
            positions: &positions,
            tags: &tags,
            indices: &indices,
            attributes: Some(VertexAttributes {
                values: &values,
                weights: &[0.5; 4],
            }),
            fitted_positions: Some(fitted),
        };
        runtime
            .simplify(source, &[mesh.job(10)], rounds)
            .map(|_| ())
    };
    assert_eq!(prepare(&positions, 1024), Ok(()));
    for shared in [&indices, &values] {
        assert_eq!(prepare(shared, 4), Err(SetupError::AliasedBuffers));
    }
    // Make the tag buffer large enough for fitted positions so only the alias check fails.
    let long_tags = upload(&gpu, &mesh.points);
    let source = SimplificationInput {
        positions: &positions,
        tags: &long_tags,
        indices: &indices,
        attributes: None,
        fitted_positions: Some(&long_tags),
    };
    let refused = runtime.simplify(source, &[mesh.job(10)], 4).map(|_| ());
    assert_eq!(refused, Err(SetupError::AliasedBuffers));

    assert_eq!(
        prepare(&small, 4),
        Err(SetupError::TooShort {
            resource: "fitted positions",
            needed: positions.size(),
            available: small.size(),
        })
    );
    assert_eq!(
        prepare(&positions, u32::MAX),
        Err(SetupError::Limit {
            resource: "rounds",
            needed: u32::MAX.into(),
            limit: 1024,
        })
    );
}

// All triangles in this disk share the center. Above 4,096 corners the center stays fixed. Below
// that limit it can merge once the rim has shrunk enough.
#[test]
#[ignore = "requires a GPU adapter"]
fn crowded_positions_do_not_stop_the_rest() {
    let gpu = device();
    for (sides, moves) in [(3000u32, true), (5000, false)] {
        let mut mesh = Mesh::default();
        mesh.points.push([0., 0., 0., 0.]);
        for k in 0..sides {
            let angle = std::f32::consts::TAU * k as f32 / sides as f32;
            mesh.points.push([angle.cos(), angle.sin(), 0., 0.]);
        }
        mesh.tags = (0..=sides).map(|v| [v, 0]).collect();
        mesh.indices = (0..sides)
            .flat_map(|k| [0, k + 1, (k + 1) % sides + 1])
            .collect();
        let job = SimplificationJob {
            max_error: 0.05,
            ..mesh.job(4)
        };
        let (reports, out) = Run {
            rounds: 40,
            ..USUAL
        }
        .of(&gpu, &mesh, &[job]);
        let kept = &out[..3 * reports[0].triangles as usize];
        assert!(reports[0].triangles < 40, "{sides} sides: {:?}", reports[0]);
        assert_eq!(!kept.contains(&0), moves, "{sides} sides: {:?}", reports[0]);
        let area: f64 = kept.chunks(3).map(|t| mesh.area(t)).sum();
        assert!(area > 2.8, "{sides} sides: area {area}");
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn distance_and_size_do_not_change_the_result() {
    let gpu = device();
    // Choose coordinates that remain exactly representable after scaling and translation.
    let mut mesh = Mesh::ring(12, false);
    for p in &mut mesh.points {
        *p = p.map(|x| (x * 1024.).round() / 1024.);
    }
    let job = mesh.job(mesh.faces() / 4);
    let (first, out) = USUAL.of(&gpu, &mesh, &[job]);
    for (scale, shift) in [(1f32, 4096f32), (2f32.powi(-40), 0.), (2f32.powi(25), 0.)] {
        let mut other = mesh.clone();
        for p in &mut other.points {
            *p = p.map(|x| x * scale + shift);
        }
        let (reports, indices) = USUAL.of(&gpu, &other, &[job]);
        assert!(indices == out, "scale {scale}, shift {shift}");
        let error = reports[0].error / scale;
        assert!(
            (error / first[0].error - 1.).abs() < 1e-5,
            "scale {scale}, shift {shift}"
        );
    }

    // An extent at or below 1e-30 locks every position.
    let mut tiny = mesh.clone();
    for p in &mut tiny.points {
        *p = p.map(|x| x * 1e-32);
    }
    let report = USUAL.of(&gpu, &tiny, &[job]).0[0];
    assert_eq!(
        (report.stop, report.triangles),
        (SimplificationStop::Constrained, mesh.faces())
    );
}

/// Builds a roof with separate vertices on each side of the ridge. Only vertices 4 and 7, the
/// two copies of its midpoint, can move.
fn roof() -> Mesh {
    let mut mesh = Mesh::default();
    for (x, z) in [(-1., 0.), (0., 1.), (0., 1.), (1., 0.)] {
        for y in 0..3 {
            mesh.points.push([x, y as f32, z, 0.]);
            let place = mesh
                .points
                .iter()
                .position(|p| *p == [x, y as f32, z, 0.])
                .unwrap() as u32;
            mesh.tags.push([place, u32::from(place != 4)]);
        }
    }
    for left in [0, 6] {
        for y in 0..2 {
            let v = left + y;
            mesh.indices.extend([v, v + 3, v + 4, v, v + 4, v + 1]);
        }
    }
    mesh
}

#[test]
#[ignore = "requires a GPU adapter"]
fn both_sides_of_a_seam_move_together() {
    let gpu = device();
    // Change both copies of the midpoint equally. Adding a large constant to every value should
    // leave their differences and the reported error unchanged.
    let values = |base: f32| -> Vec<f32> {
        (0..12)
            .map(|v| if v == 4 || v == 7 { base + 1. } else { base })
            .collect()
    };
    let mut errors = Vec::new();
    for permissive in [false, true] {
        for attributes in [None, Some(values(0.)), Some(values(4096.))] {
            let mesh = roof();
            // Use a small weight so a move along the ridge still costs less than one across it.
            let run = Run {
                attributes: attributes
                    .as_ref()
                    .map(|values| (&values[..], &[0.125][..])),
                ..USUAL
            };
            let job = SimplificationJob {
                permissive,
                ..mesh.job(0)
            };
            let (reports, out) = run.of(&gpu, &mesh, &[job]);
            assert_eq!(reports[0].triangles, 6);
            let kept = &out[..18];
            assert!(!kept.iter().any(|v| [4, 7].contains(v)));
            assert!(
                kept.chunks(3).all(|t| t.iter().all(|v| v / 6 == t[0] / 6)),
                "a crossed seam"
            );
            errors.push(reports[0].error);
        }
    }
    let [plain, near, far, loose, loose_near, loose_far] = errors[..] else {
        unreachable!()
    };
    assert!(plain < 1e-3 && loose < 1e-3, "{errors:?}");
    assert!(near > 0.05 && loose_near > 0.05, "{errors:?}");
    assert!(
        (near - far).abs() < 1e-5 && (loose_near - loose_far).abs() < 1e-5,
        "{errors:?}"
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn fitted_positions_lie_closer_to_the_original() {
    let gpu = device();
    let mut mesh = Mesh::ring(60, true);
    // Give each fourth component a distinct value to detect overwrites. Lock four vertices,
    // including two along the seam.
    for (v, point) in mesh.points.iter_mut().enumerate() {
        point[3] = v as f32;
    }
    let fixed = [30, 7200 + 45, 1000, 4321];
    for v in fixed {
        mesh.tags[v][1] = 1;
    }
    let job = SimplificationJob {
        avoid_contacts: true,
        ..mesh.job(mesh.faces() / 4)
    };
    let runtime = Runtime::new(&gpu.0);
    let run = |lanes, in_place: bool| {
        let (indices, positions) = (upload(&gpu, &mesh.indices), upload(&gpu, &mesh.points));
        let copy = upload(&gpu, &mesh.points);
        let fitted = if in_place { &positions } else { &copy };
        let source = SimplificationInput {
            positions: &positions,
            tags: &upload(&gpu, &mesh.tags),
            indices: &indices,
            attributes: None,
            fitted_positions: Some(fitted),
        };
        let pass = runtime
            .simplify_with_lanes(source, &[job], 24, lanes)
            .unwrap();
        let mut encoder = gpu.0.create_command_encoder(&Default::default());
        pass.encode(&mut encoder);
        let [indices, positions] = read(&gpu, encoder, [&indices, fitted]);
        let points: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&positions);
        (bytemuck::pod_collect_to_vec::<_, u32>(&indices), points)
    };
    let (indices, points) = run(64, false);
    for (lanes, in_place) in [(1, false), (3, false), (256, true)] {
        assert!(run(lanes, in_place) == (indices.clone(), points.clone()));
    }

    // Fitting must preserve the index list and move only unlocked positions still in use.
    let (reports, plain) = USUAL.of(&gpu, &mesh, &[job]);
    assert!(indices == plain);
    let kept = &indices[..3 * reports[0].triangles as usize];
    let used: HashSet<_> = kept.iter().map(|&v| mesh.place(v)).collect();
    let mut moved = 0;
    for (v, (old, new)) in mesh.points.iter().zip(&points).enumerate() {
        assert_eq!(old[3], new[3]);
        let place = mesh.place(v as u32);
        if fixed.iter().any(|&f| mesh.place(f as u32) == place) || !used.contains(&place) {
            assert_eq!(old, new, "vertex {v}");
        }
        assert_eq!(new[..3], points[place as usize][..3], "torn seam at {v}");
        moved += u32::from(old != new);
    }
    assert!(moved > 1000, "{moved} vertices moved");

    // Sample input vertices and compare their mean distance to the fitted and unfitted surfaces.
    let fitted = Mesh {
        points,
        ..mesh.clone()
    };
    let gap = |result: &Mesh| {
        let faces: Vec<_> = kept
            .chunks(3)
            .map(|t| [0, 1, 2].map(|k| result.corner(t[k])))
            .collect();
        let gaps = (0..7200).step_by(7).map(|v| {
            let p = mesh.corner(v);
            faces
                .iter()
                .map(|&[a, b, c]| point_to_triangle(p, a, b, c))
                .fold(f64::INFINITY, f64::min)
        });
        gaps.sum::<f64>()
    };
    let (before, after) = (gap(&mesh), gap(&fitted));
    assert!(
        after < 0.9 * before,
        "{after} is not much less than {before}"
    );
    let turned = kept.chunks(3).filter(|t| {
        let normal = |m: &Mesh| {
            let [a, b, c] = [0, 1, 2].map(|k| m.corner(t[k]));
            cross(sub(b, a), sub(c, a))
        };
        dot(normal(&mesh), normal(&fitted)) <= 0.
    });
    assert_eq!(turned.count(), 0);
}

// The sum of the per-job estimates must cover even the largest dispatch in the batch.
#[test]
fn workgroup_bounds_cover_every_dispatch() {
    let limits = wgpu::Limits::default();
    let job = |faces: u32, vertices| SimplificationJob {
        index_count: 3 * faces,
        vertices,
        ..Mesh::default().job(0)
    };
    for jobs in [
        vec![job(1, 3); 5],
        vec![job(20_000, 10_002)],
        vec![job(512, 1536), job(4, 4), job(512, 300)],
    ] {
        for lanes in [1, 64, 256] {
            let sizes = Sizes::of(&jobs, 3);
            let scans = Scans::new(sizes, lanes, &limits).unwrap();
            let mut plan = Schedule::new(sizes, &[1.; 3], lanes, &limits, &scans);
            plan.set_up();
            plan.merge(0);
            plan.fit();
            plan.publish();
            let steps = plan.steps.iter().flatten();
            let most = steps.map(|(_, grid)| grid.iter().map(|&n| u64::from(n)).product());
            let bound: u64 = jobs.iter().map(|job| job_workgroups(job, lanes)).sum();
            let most: u64 = most.max().unwrap();
            assert!(most <= bound, "{most} above {bound}, {lanes} lanes");
            // A loose bound would split batches too early.
            assert!(bound <= 2 * most, "{bound} above twice {most}");
        }
    }
}

// Only the most expensive merges, along the x axis, are allowed. With 250 vertices at
// the center, the search should reach its work limit before trying those merges.
#[test]
#[ignore = "requires a GPU adapter"]
fn the_search_at_crowded_positions_is_limited() {
    let gpu = device();
    for (pairs, triangles) in [(4, 6), (125, 250)] {
        let mut ends = vec![[[10., 0., 0.], [11., 0., 0.]]];
        ends.extend((1..pairs).map(|k| {
            let x = k as f32 / pairs as f32;
            [[x, 1., 0.], [x + 0.001, 1., 0.]]
        }));
        let report = simplify_center(&gpu, &ends, 0);
        assert_eq!(
            (report.stop, report.triangles),
            (SimplificationStop::Constrained, triangles),
            "{pairs} pairs"
        );
    }
}

// Permissive merges can move the center along the x axis, unless too many vertices share it.
#[test]
#[ignore = "requires a GPU adapter"]
fn permissive_merges_skip_the_most_crowded_positions() {
    let gpu = device();
    let above = |x: f32| [[x, 1., 0.], [x + 0.25, 1., 0.]];
    let ends = [
        [[1., 0., 0.], [2., 0., 0.]],
        above(-1.),
        above(0.),
        above(1.),
    ];
    for (unused, triangles) in [(0, 6), (248, 6), (249, 8)] {
        let report = simplify_center(&gpu, &ends, unused);
        assert_eq!(
            (report.stop, report.triangles),
            (SimplificationStop::Constrained, triangles),
            "{unused} more vertices"
        );
    }
}

/// Builds two triangles with opposite winding for each pair of endpoints and simplifies them
/// in permissive mode. Each triangle has its own vertex at the origin. Only the origin can move.
fn simplify_center(gpu: &Gpu, ends: &[[[f32; 3]; 2]], unused: u32) -> SimplificationReport {
    let (mut points, mut free, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    for &[a, b] in ends {
        let v = points.len() as u32;
        points.extend([[0.; 3], a, b, [0.; 3]]);
        free.extend([v, v + 3]);
        indices.extend([v, v + 1, v + 2, v + 3, v + 2, v + 1]);
    }
    // These vertices at the origin belong only to triangles without area.
    for _ in 0..unused {
        let v = points.len() as u32;
        points.push([0.; 3]);
        free.push(v);
        indices.extend([v; 3]);
    }
    let mut mesh = Mesh::small(&points, &free, &indices);
    let mut places = HashMap::new();
    for (v, p) in points.iter().enumerate() {
        let place = *places.entry(p.map(f32::to_bits)).or_insert(v as u32);
        mesh.tags[v][0] = place;
    }
    let values = vec![0.5; 16 * points.len()];
    let run = Run {
        attributes: Some((&values, &[1.; 16])),
        rounds: 4,
        ..USUAL
    };
    let job = SimplificationJob {
        permissive: true,
        ..mesh.job(0)
    };
    run.of(gpu, &mesh, &[job]).0[0]
}

// Use the same expected buffer sizes as `tests/niffer/simplification/batch.test.wesl`.
#[test]
fn table_sizes_match_the_shader() {
    let sizes = Sizes {
        corners: 12,
        vertices: 7,
        jobs: 2,
        attributes: 3,
    };
    assert_eq!(sizes.corner_words(), 72);
    assert_eq!(sizes.vertex_words(), 428);
    assert_eq!(sizes.fans(), 3248);
    assert_eq!(
        Sizes {
            attributes: 0,
            ..sizes
        }
        .vertex_words(),
        246
    );
}

// Compare reports and indices bit for bit across workgroup sizes, with and without a lock on one
// side of the seam.
#[test]
#[ignore = "requires a GPU adapter"]
fn every_lane_count_gives_the_same_bits() {
    use wgpu::{BufferUsages as Usage, util::DeviceExt};
    const SIDE: u32 = 24;
    let adapter = pollster::block_on(
        wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions::default()),
    )
    .unwrap();
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
    let buffer = |contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage: Usage::STORAGE | Usage::COPY_SRC,
            contents,
        })
    };

    // Duplicate the seam vertices while sharing their position IDs across the two halves.
    let half = SIDE / 2 + 1;
    let (mut points, mut tags, mut list) = (Vec::new(), Vec::new(), Vec::new());
    for side in 0..2 {
        for y in 0..=SIDE {
            for x in 0..half {
                let column = side * (half - 1) + x;
                let height = ((column * 37 + y * 53 + column * y * 11) % 17) as f32 * 0.05;
                points.push([column as f32, y as f32, height, 0.]);
                tags.push([y * (SIDE + 1) + column, 0]);
                if x + 1 < half && y < SIDE {
                    let v = (side * (SIDE + 1) + y) * half + x;
                    list.extend([v, v + 1, v + half + 1, v, v + half + 1, v + half]);
                }
            }
        }
    }
    let (vertices, corners) = (points.len() as u32, list.len() as u32);
    let locked = tags
        .iter()
        .map(|&[id, _]| [id, u32::from(id % (SIDE + 1) > 18)]);
    let tags: Vec<_> = tags.iter().copied().chain(locked).collect();
    points.extend_from_within(..);
    list.extend(list.clone().iter().map(|v| v + vertices));
    let points = buffer(bytemuck::cast_slice(&points));
    let tags = buffer(bytemuck::cast_slice(&tags));
    let jobs = |permissive| {
        [0, corners].map(|first_index| SimplificationJob {
            first_index,
            index_count: corners,
            vertices,
            goal: corners / 12,
            max_error: f32::INFINITY,
            permissive,
            avoid_contacts: false,
        })
    };
    // Give each vertex two components, with a sharp change in one of them.
    let values: Vec<_> = (0..2 * vertices)
        .map(|v| [(v * 29 % 13) as f32 * 0.1, f32::from(v % 7 > 3)])
        .collect();
    let values = buffer(bytemuck::cast_slice(&values));

    let runtime = Runtime::new(&device);
    let run = |lanes, shaded: bool, permissive: bool| {
        let indices = buffer(bytemuck::cast_slice(&list));
        let source = SimplificationInput {
            positions: &points,
            tags: &tags,
            indices: &indices,
            attributes: shaded.then_some(VertexAttributes {
                values: &values,
                weights: &[0.5, 0.25],
            }),
            fitted_positions: None,
        };
        let pass = runtime
            .simplify_with_lanes(source, &jobs(permissive), 24, lanes)
            .unwrap();
        let copy = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: indices.size() + pass.reports().size(),
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        pass.encode(&mut encoder);
        encoder.copy_buffer_to_buffer(pass.reports(), 0, &copy, 0, pass.reports().size());
        let after = pass.reports().size();
        encoder.copy_buffer_to_buffer(&indices, 0, &copy, after, indices.size());
        queue.submit([encoder.finish()]).unwrap();
        copy.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        bytemuck::cast_slice::<u8, u32>(&copy.get_mapped_range(..).unwrap()).to_vec()
    };
    // Check that both adding attributes and allowing seam changes affect the output.
    let mut results = Vec::new();
    for (shaded, permissive) in [(false, false), (true, false), (true, true)] {
        let one = run(1, shaded, permissive);
        for (job, report) in one[..8].chunks(4).enumerate() {
            let report = SimplificationReport::from_bytes(bytemuck::cast_slice(report)).unwrap();
            assert!(
                report.usable() && report.rounds > 1,
                "job {job}: {report:?}"
            );
            assert!(report.triangles < corners / 6, "job {job}: {report:?}");
        }
        for lanes in [3, 64, 128, 256] {
            let other = run(lanes, shaded, permissive);
            assert!(
                other == one,
                "{lanes} lanes, shaded {shaded}, permissive {permissive}"
            );
        }
        results.push(one);
    }
    assert!(results[0] != results[1] && results[1] != results[2]);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn attribute_weights_are_checked() {
    let (device, _) = device();
    let values = storage(&device, "values", 4);
    let check = |weights: &[f32]| {
        VertexAttributes {
            values: &values,
            weights,
        }
        .check()
    };
    assert_eq!(check(&[0., 1., 1e30]), Ok(()));
    assert_eq!(check(&[1.; 16]), Ok(()));
    for bad in [&[1.; 17][..], &[-0.5], &[f32::NAN], &[f32::INFINITY]] {
        assert_eq!(check(bad), Err(SetupError::InvalidAttributeWeights));
    }
}

#[test]
fn overlapping_and_overlong_jobs_are_refused() {
    let job = |first_index, index_count| SimplificationJob {
        first_index,
        index_count,
        vertices: 4,
        goal: 0,
        max_error: 0.,
        permissive: false,
        avoid_contacts: false,
    };
    assert_eq!(check_ranges(&[job(6, 6), job(0, 6)], 12), Ok(()));
    assert_eq!(check_ranges(&[job(3, 0), job(0, 6)], 6), Ok(()));
    // Exercise the per-job limit of 2^22 index entries.
    assert_eq!(check_ranges(&[job(0, 4_194_304)], 5_000_000), Ok(()));
    assert_eq!(
        check_ranges(&[job(0, 4_194_305)], 5_000_000),
        Err(SetupError::Limit {
            resource: "indices per job",
            needed: 4_194_305,
            limit: 4_194_304,
        })
    );
    assert_eq!(
        check_ranges(&[job(3, 6), job(0, 6)], 12),
        Err(SetupError::OverlappingJobs)
    );
    assert_eq!(
        check_ranges(&[job(6, 9)], 12),
        Err(SetupError::TooShort {
            resource: "indices",
            needed: 60,
            available: 48
        })
    );
}
