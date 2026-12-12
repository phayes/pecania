//! Replay GPU winner records without consuming its priority, compact
//! maps or quadric matrices. All indices in this model are stable IDs.
use super::*;
use mopmesh::workgroup::INVALID;
use std::collections::{BTreeMap, BTreeSet};

type Point = [u32; 4];
type Triangle = [u32; 3];
type Pair = (u32, u32);

fn edge(a: u32, b: u32) -> Pair {
    (a.min(b), a.max(b))
}
fn tie(id: u32) -> u32 {
    let x = id.wrapping_mul(2654435769);
    (x ^ (x >> 16)).wrapping_mul(0x85ebca6b)
}

struct Surface {
    points: Vec<Point>,
    faces: BTreeMap<u32, Triangle>,
    locked: BTreeSet<u32>,
    edges: BTreeMap<Pair, (u32, u32)>,
}

impl Surface {
    fn read(scene: &Scene, m: usize) -> Self {
        let d = scene.topology.layout().meshes()[m];
        let vb = scene.bases[m] as usize;
        let eb = vb + d.vertex_capacity as usize;
        let fb = eb + d.edge_capacity as usize;
        let id = |v: u32| scene.handles[vb + v as usize][0];
        let mut points = vec![[0; 4]; d.vertex_capacity as usize];
        for v in 0..d.vertex_count {
            points[id(v) as usize] = scene.labels[vb + v as usize];
        }
        let words = scene.topology.words();
        let end = |w: u32| id(words[(d.ev + w) as usize]);
        let mut faces = BTreeMap::new();
        let mut locked = BTreeSet::new();
        for i in 0..d.face_count {
            let t = [0, 1, 2].map(|k| end(words[(d.fe + 3 * i + k) as usize]));
            let row = fb + i as usize;
            let face = scene.handles[row][0];
            assert!(faces.insert(face, t).is_none());
            if scene.labels[row][1] != 0 {
                locked.insert(face);
            }
        }
        let mut edges = BTreeMap::new();
        for i in 0..d.edge_count {
            let endpoints = edge(end(2 * i), end(2 * i + 1));
            let row = eb + i as usize;
            assert!(
                edges
                    .insert(endpoints, (scene.handles[row][0], scene.labels[row][0]))
                    .is_none()
            );
        }
        Self {
            points,
            faces,
            locked,
            edges,
        }
    }
    fn area(&self, t: Triangle) -> i128 {
        let [a, b, c] = t.map(|v| self.points[v as usize].map(i128::from));
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    }

    // Each contribution is the squared scalar triple product, with
    // no expansion into a symmetric matrix or floating point division.
    fn cost(&self, members: impl Iterator<Item = u32>, keep: u32, weight: u32) -> i128 {
        let x = self.points[keep as usize];
        let mut total = 0;
        for id in members {
            let delta = (self.points[id as usize][3] >> 8) as i128 - (x[3] >> 8) as i128;
            total += i128::from(weight) * delta.pow(2);
            for t in self.faces.values().filter(|f| f.contains(&id)) {
                let [a, b, c] = t.map(|v| self.points[v as usize]);
                let diff = |p: Point| [0, 1, 2].map(|j| i128::from(p[j]) - i128::from(a[j]));
                let [i, j, k] = diff(b);
                let [l, m, n] = diff(c);
                let [u, v, w] = diff(x);
                total += (u * (j * n - k * m) + v * (k * l - i * n) + w * (i * m - j * l)).pow(2);
            }
        }
        total
    }

    fn winners(
        &self,
        original: &Self,
        clusters: &[Vec<u32>],
        [budget, weight]: [u32; 2],
    ) -> BTreeSet<Pair> {
        let mut degree: BTreeMap<Pair, usize> = BTreeMap::new();
        let mut neighbours = vec![BTreeSet::new(); self.points.len()];
        for &[a, b, c] in self.faces.values() {
            for (x, y) in [(a, b), (b, c), (c, a)] {
                *degree.entry(edge(x, y)).or_default() += 1;
                neighbours[x as usize].insert(y);
                neighbours[y as usize].insert(x);
            }
        }
        let mut bids = vec![];
        let mut claims = vec![None; self.points.len()];
        for (&(a, b), &(eid, _)) in &self.edges {
            // Planar fixture, all vertices on a boundary stay in place.
            // The opposite two vertices are the only allowed common link.
            if degree[&(a, b)] != 2
                || neighbours[a as usize]
                    .intersection(&neighbours[b as usize])
                    .count()
                    != 2
            {
                continue;
            }
            let mut candidates = vec![];
            for (keep, drop) in [(a, b), (b, a)] {
                let near = &neighbours[drop as usize];
                if self.points[drop as usize][3] & 3 != 0
                    || self.locked.iter().any(|id| self.faces[id].contains(&drop))
                    || near.iter().any(|&v| {
                        let e = edge(v, drop);
                        degree[&e] == 1
                            || self.edges[&e].1 != 0
                            || self.points[v as usize][3] & 2 != 0
                    })
                {
                    continue;
                }
                if self
                    .faces
                    .values()
                    .filter(|f| f.contains(&drop) && !f.contains(&keep))
                    .any(|t| self.area(t.map(|v| if v == drop { keep } else { v })) <= 0)
                {
                    continue;
                }
                let members = clusters[keep as usize]
                    .iter()
                    .chain(&clusters[drop as usize])
                    .copied();
                let cost = original.cost(members, keep, weight);
                if cost <= i128::from(budget) {
                    candidates.push((cost as u32, keep, drop));
                }
            }
            if let Some((cost, keep, drop)) = candidates.into_iter().min() {
                let key = Some((!cost, tie(eid)));
                let mut footprint = neighbours[drop as usize].clone();
                footprint.insert(drop);
                for &v in &footprint {
                    claims[v as usize] = claims[v as usize].max(key);
                }
                bids.push((key, footprint, (drop, keep)));
            }
        }
        bids.into_iter()
            .filter_map(|(key, footprint, pair)| {
                footprint
                    .iter()
                    .all(|&v| claims[v as usize] == key)
                    .then_some(pair)
            })
            .collect()
    }

    fn apply(&mut self, changes: &BTreeSet<Pair>, clusters: &mut [Vec<u32>]) {
        for &(drop, keep) in changes {
            let previous = std::mem::take(&mut clusters[drop as usize]);
            clusters[keep as usize].extend(previous);
            self.faces
                .retain(|_, t| !t.contains(&drop) || !t.contains(&keep));
            for t in self.faces.values_mut() {
                for v in t.iter_mut() {
                    if *v == drop {
                        *v = keep;
                    }
                }
            }
            let old: Vec<_> = self
                .edges
                .keys()
                .filter(|&&(a, b)| a == drop || b == drop)
                .copied()
                .collect();
            for (a, b) in old {
                let other = if a == drop { b } else { a };
                let data = self.edges.remove(&(a, b)).unwrap();
                assert_eq!(data.1, 0);
                if other != keep {
                    self.edges.entry(edge(keep, other)).or_insert(data);
                }
            }
        }
    }
}

fn replay(input: &Scene, out: &Output, m: usize, setting: [u32; 2]) {
    let original = Surface::read(input, m);
    let mut surface = Surface::read(input, m);
    let d = input.topology.layout().meshes()[m];
    let vb = input.bases[m] as usize;
    let mut clusters: Vec<_> = (0..d.vertex_capacity).map(|v| vec![v]).collect();
    let base = input.bases.len() + d.vertex_base as usize;
    let generation = |id: u32| input.handles[vb + id as usize][2];
    let mut rounds = 0;
    let mut edits = 0;
    let mut settled = false;
    for (step, rows) in out.trace.iter().enumerate() {
        let winners = if settled {
            BTreeSet::new()
        } else {
            surface.winners(&original, &clusters, setting)
        };
        let mut seen = BTreeSet::new();
        for &[b, old, a, new] in &rows[base..][..d.vertex_capacity as usize] {
            if b == INVALID {
                assert_eq!([old, a, new], [INVALID; 3]);
                continue;
            }
            assert_eq!((old, new), (generation(b), generation(a)));
            assert!(seen.insert((b, a)));
        }
        assert_eq!(seen, winners, "mesh {m} step {step}");
        if winners.is_empty() {
            settled = true;
        } else {
            rounds += 1;
            edits += winners.len() as u32;
        }
        assert_eq!(
            rows[m],
            [
                1,
                d.revision + rounds,
                winners.len() as u32,
                2 * winners.len() as u32
            ]
        );
        surface.apply(&winners, &mut clusters);
    }
    let state = out.states[m];
    assert_eq!((state.rounds, state.contracted), (rounds, edits));
    assert_eq!(state.status, if settled { SETTLED } else { RUNNING });
    let gpu = Surface::read(&out.scene, m);
    verify_quality(&original, &gpu, out.quality[m]);
    assert_eq!(gpu.faces, surface.faces);
    assert_eq!(gpu.locked, original.locked);
    for id in &original.locked {
        assert_eq!(gpu.faces[id], original.faces[id]);
    }
    assert_eq!(gpu.edges, surface.edges);
    let mut area = 0;
    for &t in gpu.faces.values() {
        for id in t {
            assert_eq!(gpu.points[id as usize], original.points[id as usize]);
        }
        assert!(gpu.area(t) > 0);
        area += gpu.area(t);
    }
    assert_eq!(
        area,
        original
            .faces
            .values()
            .map(|&t| original.area(t))
            .sum::<i128>()
    );
    for (i, group) in clusters.iter().enumerate() {
        assert_eq!(
            out.scene.handles[vb + i][2],
            generation(i as u32) + u32::from(group.is_empty())
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn every_winner_round_matches_full_replay() {
    let (device, queue) = support::device();
    let mut input = terrain(&[7, 9, 9, 9]);
    let settings = [[0, 0], [600, 0], [600, 1], [600, 1]];
    // Include generations and IDs from a previous permutation through
    // the free suffix. Cluster identity must survive all dense moves.
    let d = input.topology.layout().meshes()[3];
    let mut base = input.bases[3] as usize;
    for cap in [d.vertex_capacity, d.edge_capacity, d.face_capacity] {
        for i in 0..cap {
            let reverse = cap - 1 - i;
            input.handles[base + i as usize] = [reverse, reverse, 50 + i];
        }
        base += cap as usize;
    }
    let mut reference = None;
    for lanes in [1, 3, 64, 128, 256] {
        let output = run(&device, &queue, &input, &settings, lanes, 24);
        for (m, &spec) in settings.iter().enumerate() {
            replay(&input, &output, m, spec);
            assert_eq!(output.states[m].status, SETTLED);
        }
        assert_eq!(output.states[0].contracted, 0);
        assert!(output.states[1].contracted > 20);
        assert_ne!(
            Surface::read(&output.scene, 1).faces,
            Surface::read(&output.scene, 2).faces
        );
        let result = (
            output.scene.topology.words().to_vec(),
            output.scene.handles,
            output.scene.labels,
            output.quality,
            output.states,
            output.trace,
        );
        if let Some(first) = &reference {
            assert!(first == &result, "lane count {lanes}");
        } else {
            reference = Some(result);
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn round_limit_and_bad_inputs_do_not_masquerade_as_convergence() {
    let (device, queue) = support::device();
    let mut input = terrain(&[7, 7, 7]);
    let start = input.bases[2] as usize;
    input.labels[start + 3][2] = 128;
    let settings = [[600, 1], [100, 65536], [600, 1]];
    for limit in [0, 1, 3] {
        let out = run(&device, &queue, &input, &settings, 3, limit);
        replay(&input, &out, 0, settings[0]);
        assert_eq!(out.states[0].status, RUNNING);
        for m in [1, 2] {
            assert_eq!(out.quality[m], Quality::zeroed());
            assert_eq!(out.states[m].status, 3);
            assert_eq!(out.states[m].contracted, 0);
            let old = Surface::read(&input, m);
            let new = Surface::read(&out.scene, m);
            assert_eq!(old.faces, new.faces);
            assert_eq!(old.edges, new.edges);
            assert_eq!(old.points, new.points);
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn invalid_checks_cannot_replay_old_pairs_or_resume_a_failed_job() {
    let (device, queue) = support::device();
    let input = terrain(&[7, 7]);
    let settings = [[600, 1]; 2];
    let fresh = run(&device, &queue, &input, &settings, 3, 0);
    let once = run(&device, &queue, &input, &settings, 3, 1);
    let out = record(
        &device,
        &queue,
        &input,
        &settings,
        3,
        5,
        |step, after, encoder, checks| {
            let stride = ValidationReport::BYTES as u64;
            // Mesh 0: reject the second edit, leaving old payloads in the
            // first round's result buffer. Mesh 1: reject the first
            // postcondition, after mutation but before merging clusters.
            if step == 1 && !after {
                encoder.clear_buffer(checks, 0, Some(stride));
            }
            if step == 0 && after {
                encoder.clear_buffer(checks, stride, Some(stride));
            }
        },
    );
    assert!(out.states.iter().all(|s| s.status == 4));
    assert!(out.quality.iter().all(|q| *q == Quality::zeroed()));
    assert_eq!(out.states[0].rounds, 1);
    assert_eq!(out.states[1].rounds, 0);
    assert_eq!(out.scene.topology.words(), once.scene.topology.words());
    assert_eq!(out.scene.handles, once.scene.handles);
    assert_eq!(out.scene.labels, once.scene.labels);
    assert_eq!(out.trace[1][0], [2, 0, 0, 0]);
    let split = input.topology.layout().meshes()[1].vertex_base as usize;
    assert!(out.trace[0][2..2 + split].iter().any(|p| p[0] != INVALID));
    assert_eq!(&out.trace[1][2..2 + split], &out.trace[0][2..2 + split]);
    assert_eq!(&out.clusters[..split], &once.clusters[..split]);
    assert_eq!(&out.clusters[split..], &fresh.clusters[split..]);
}

// Clip every old edge to every new triangle in rational arithmetic.
// The two interpolants are linear on the clipped segment, so checking
// its two endpoints suffices. This does not solve line intersections
// pairwise or locate query points like the GPU implementation.
type Ratio = (i128, i128);
fn greater((a, b): Ratio, (c, d): Ratio) -> bool {
    a * d > c * b
}

fn weights(t: [Point; 3], p: Point) -> [i128; 3] {
    let delta = t.map(|v| [v[0] as i128 - p[0] as i128, v[1] as i128 - p[1] as i128]);
    [0, 1, 2].map(|i| {
        let [x, y] = delta[(i + 1) % 3];
        let [u, v] = delta[(i + 2) % 3];
        x * v - y * u
    })
}

fn clipped(a: [i128; 3], b: [i128; 3]) -> Option<[Ratio; 2]> {
    let (mut lo, mut hi) = ((0, 1), (1, 1));
    for (x, y) in a.into_iter().zip(b) {
        if x < 0 && y < 0 {
            return None;
        }
        if x < 0 && greater((-x, y - x), lo) {
            lo = (-x, y - x);
        }
        if y < 0 && greater(hi, (x, x - y)) {
            hi = (x, x - y);
        }
    }
    (!greater(lo, hi)).then_some([lo, hi])
}

fn verify_quality(before: &Surface, after: &Surface, got: Quality) {
    let mut expected = [(0, 1); 4];
    let value = |v: Point| [i128::from(v[2]), i128::from(v[3] >> 8)];
    for &(u, v) in before.edges.keys() {
        let endpoints = [u, v].map(|i| before.points[i as usize]);
        let [p, q] = endpoints.map(value);
        for &face in after.faces.values() {
            let t = face.map(|i| after.points[i as usize]);
            let [a, b] = endpoints.map(|pt| weights(t, pt));
            let area: i128 = a.iter().sum();
            assert!(area > 0);
            let Some(segment) = clipped(a, b) else {
                continue;
            };
            for (n, d) in segment {
                for k in 0..2 {
                    let old = (p[k] * (d - n) + q[k] * n) * area;
                    let new: i128 = (0..3)
                        .map(|i| (a[i] * (d - n) + b[i] * n) * value(t[i])[k])
                        .sum();
                    let ratio = ((new - old).abs(), area * d);
                    if greater(ratio, expected[2 + k]) {
                        expected[2 + k] = ratio;
                    }
                    if (n == 0 || n == d) && greater(ratio, expected[k]) {
                        expected[k] = ratio;
                    }
                }
            }
        }
    }
    for (got, (n, d)) in [got.samples, got.continuous]
        .as_flattened()
        .chunks_exact(2)
        .zip(expected)
    {
        assert_ne!(got[1], 0);
        assert_eq!(i128::from(got[0]) * d, i128::from(got[1]) * n);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn alternating_square_has_zero_sample_error_and_large_interior_error() {
    let (device, queue) = support::device();
    let positions = [
        [0u32, 0, 0, 0],
        [127, 0, 127, 255 << 8],
        [127, 127, 0, 0],
        [0, 127, 127, 255 << 8],
    ];
    let compare = |a: &[Triangle], b: &[Triangle], positions: [Point; 4]| {
        let original = Batch::build(&[MeshInput::new(4, a)]).unwrap();
        let flipped = Batch::build(&[MeshInput::new(4, b)]).unwrap();
        let old = storage(&device, "old diagonal", original.words());
        let pts = storage(&device, "sampled heights", &positions);
        let gpu = GpuBatch::upload(&device, &flipped).unwrap();
        let validator = Validator::with_rules(&device, 3, ValidationRules::simplicial()).unwrap();
        let check = validator.for_batch(&gpu).unwrap();
        let jobs = storage(&device, "base", &[[0u32; 4]]);
        let status = storage(
            &device,
            "settled",
            &[Control {
                status: SETTLED,
                ..Control::zeroed()
            }],
        );
        let errors = storage(&device, "height and scalar", &[Quality::zeroed()]);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("check crossing"),
            source: wgpu::ShaderSource::Wgsl(support::shader("simplify").into()),
        });
        let measure = Kernel::new(
            &device,
            &module,
            "measure",
            Some(WorkgroupConfig::linear(3)),
        )
        .bind(&[
            (0, gpu.mesh()),
            (1, &pts),
            (2, &jobs),
            (5, &status),
            (6, check.reports()),
            (8, &old),
            (9, &pts),
            (10, &errors),
        ]);
        let mut encoder = device.create_command_encoder(&Default::default());
        check.encode(&mut encoder);
        measure.encode(&mut encoder, 1);
        let words = support::finish(&device, &queue, encoder, &[&errors]);
        take::<Quality>(&mut words.as_slice(), 1)[0]
    };
    let a = [[0, 1, 2], [0, 2, 3]];
    let b = [[0, 1, 3], [1, 2, 3]];
    let reverse = |faces: [Triangle; 2]| faces.map(|[x, y, z]| [y, x, z]);
    let quality = compare(&a, &b, positions);
    assert_eq!(compare(&b, &a, positions), quality); // reverse D
    assert_eq!(compare(&reverse(a), &reverse(b), positions), quality);
    assert_eq!(compare(&a, &reverse(b), positions), Quality::zeroed());
    let mut collinear = positions;
    collinear[2] = [64, 63, 0, 0];
    assert_eq!(compare(&a, &b, collinear), Quality::zeroed());
    assert_eq!(quality.samples, [0, 1, 0, 1]);
    let [z, d, s, e] = quality.continuous;
    assert_ne!(d, 0);
    assert_ne!(e, 0);
    assert_eq!(z, 127 * d);
    assert_eq!(s, 255 * e);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn frozen_vertex_and_locked_face_survive_repeated_contractions() {
    let (device, queue) = support::device();
    let mut scene = terrain(&[9]);
    let d = scene.topology.layout().meshes()[0];
    let face_base = (d.vertex_capacity + d.edge_capacity) as usize;
    let frozen = 2 + 2 * 9;
    scene.labels[frozen][3] |= 2;
    scene.labels[face_base + 2 * (5 * 8 + 5)][1] = 1;
    let settings = [u32::MAX, 0];
    let out = run(&device, &queue, &scene, &[settings], 3, 24);
    assert!(out.states[0].contracted > 0);
    replay(&scene, &out, 0, settings);
    let star = |surface: Surface| {
        surface
            .faces
            .into_iter()
            .filter(|(_, t)| t.contains(&(frozen as u32)))
            .collect::<BTreeMap<_, _>>()
    };
    let before = star(Surface::read(&scene, 0));
    assert!(!before.is_empty());
    assert_eq!(star(Surface::read(&out.scene, 0)), before);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn invalid_cluster_ids_cannot_cross_mesh_boundaries_or_alias() {
    let (device, queue) = support::device();
    let mut scene = terrain(&[7, 7, 7]);
    scene.handles[0][0] = scene.topology.layout().meshes()[0].vertex_capacity;
    scene.handles[scene.bases[1] as usize][0] = 1; // duplicate ID
    let settings = [[600, 1]; 3];
    let out = run(&device, &queue, &scene, &settings, 3, 2);
    for m in 0..2 {
        assert_eq!(out.states[m].status, 3);
        assert_eq!(out.states[m].contracted, 0);
        assert_eq!(out.quality[m], Quality::zeroed());
    }
    replay(&scene, &out, 2, settings[2]);
}
