//! GPU tests of the query module (`shaders/workgroup/query.wesl`) through the
//! query kernel, against values computed on the CPU from each mesh's
//! triangles.
use super::kernel::{compile_with, try_compile_with};
use super::layout::{FlatBatch, INVALID};
use super::model::{self, Mesh};
use super::query::{OutputRows, QueryKernel, QueryOutputs, QueryParams, UNWRITTEN, run};
use super::tests::{Input, build, canary_batch, corruptions_refusing_all, mixed, models};
use crate::test_support;
use std::collections::{HashMap, HashSet};

/// States of a vertex walk; `VERTEX_FAN_*` in the shaders.
const FAN_DONE: u32 = 1;
const FAN_BROKEN: u32 = 2;
const FAN_LIMIT: u32 = 3;
/// Answers of the existing-edge check; `JOIN_*` in the shaders.
const JOIN_NO: u32 = 0;
const JOIN_YES: u32 = 1;
const JOIN_LIMIT: u32 = 2;
const JOIN_INVALID: u32 = 3;
/// The smoothing step the tests take.
const LAMBDA: f32 = 0.5;

/// Runs both entry points on `batch`'s own words and positions.
fn run_batch(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    kernel: &QueryKernel,
    batch: &FlatBatch,
    words: &[u32],
    positions: &[[f32; 4]],
    limit: u32,
) -> QueryOutputs {
    let params = QueryParams {
        mesh_count: batch.descs.len() as u32,
        limit,
        lambda: LAMBDA,
    };
    run(
        device,
        queue,
        kernel,
        words,
        positions,
        output_rows(batch),
        params,
    )
}

/// The output rows `batch`'s meshes need.
fn output_rows(batch: &FlatBatch) -> OutputRows {
    let last = batch.descs.last().unwrap();
    OutputRows {
        faces: (last.face_base + last.face_capacity) as usize,
        edges: (last.edge_base + last.edge_capacity) as usize,
    }
}

/// `a`'s cross product with `b`, in `f64`.
pub(super) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `v` scaled to unit length, or zero when its squared length is below
/// 2^-102, as Nibe's `normalize_or_zero` and `triangle_normal` do.
pub(super) fn normalize_or_zero(v: [f64; 3]) -> [f64; 3] {
    let squared = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if squared < 2f64.powi(-102) {
        return [0.; 3];
    }
    v.map(|x| x / squared.sqrt())
}

/// Asserts `got` is within a small tolerance of `want`.
pub(super) fn assert_close(got: [f32; 4], want: [f64; 4], what: &str) {
    for k in 0..4 {
        let tolerance = 2e-5 * want[k].abs().max(1.);
        assert!(
            (f64::from(got[k]) - want[k]).abs() <= tolerance,
            "{what}: {got:?}, expected {want:?}"
        );
    }
}

/// Checks every output row of mesh `m` against values computed on the CPU
/// from its triangles and, for diamonds and the existing-edge check, the
/// CPU model.
fn check_mesh_against_cpu(
    batch: &FlatBatch,
    mesh: &Mesh,
    input: &Input,
    m: usize,
    out: &QueryOutputs,
    limit: u32,
) {
    let d = batch.descs[m];
    let name = &input.name;
    let triangles = &input.triangles;
    let r = &mesh.relations;
    let p = |v: u32| input.positions[v as usize].map(f64::from);
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

    // Faces: centroid, area and normal, and neighbours across each edge.
    let directed: HashMap<[u32; 2], usize> = triangles
        .iter()
        .enumerate()
        .flat_map(|(f, t)| (0..3).map(move |i| ([t[i], t[(i + 1) % 3]], f)))
        .collect();
    let mut area_vectors = vec![[0f64; 3]; input.positions.len()];
    for (f, t) in triangles.iter().enumerate() {
        let [a, b, c] = t.map(p);
        let area_vector = cross(sub(b, a), sub(c, a));
        for &v in t {
            for k in 0..3 {
                area_vectors[v as usize][k] += area_vector[k];
            }
        }
        let half = 0.5 * area_vector.iter().map(|x| x * x).sum::<f64>().sqrt();
        let centroid = [0, 1, 2].map(|k| (a[k] + b[k] + c[k]) / 3.);
        let normal = normalize_or_zero(area_vector);
        let row = 2 * (d.face_base as usize + f);
        let what = format!("{name} face {f}");
        assert_close(
            out.face_geometry[row],
            [centroid[0], centroid[1], centroid[2], half],
            &what,
        );
        assert_close(
            out.face_geometry[row + 1],
            [normal[0], normal[1], normal[2], 0.],
            &what,
        );
        let across = [0, 1, 2].map(|i| {
            directed
                .get(&[t[(i + 1) % 3], t[i]])
                .map_or(INVALID, |&g| g as u32)
        });
        let at = 4 * (d.face_base as usize + f);
        assert_eq!(
            out.face_info[at..at + 4],
            [across[0], across[1], across[2], 0],
            "{what}"
        );
    }

    // Vertices: neighbours, boundary, and the largest edge and face met.
    let vertex_count = input.positions.len();
    let mut neighbours: Vec<HashSet<u32>> = vec![HashSet::new(); vertex_count];
    let mut boundary = vec![false; vertex_count];
    for &[a, b] in directed.keys() {
        neighbours[a as usize].insert(b);
        neighbours[b as usize].insert(a);
        if !directed.contains_key(&[b, a]) {
            boundary[a as usize] = true;
            boundary[b as usize] = true;
        }
    }
    let mut top_edge = vec![0u32; vertex_count];
    for e in 0..r.edge_count() {
        for v in [r.ev[2 * e], r.ev[2 * e + 1]] {
            top_edge[v as usize] = top_edge[v as usize].max(e as u32 + 1);
        }
    }
    let mut top_face = vec![0u32; vertex_count];
    for (f, t) in triangles.iter().enumerate() {
        for &v in t {
            top_face[v as usize] = top_face[v as usize].max(f as u32 + 1);
        }
    }
    for v in 0..vertex_count {
        let around = &neighbours[v];
        let valence = around.len() as u32;
        let top_far = around.iter().map(|&w| w + 1).max().unwrap_or(0);
        let at = 8 * (d.vertex_base as usize + v);
        let want = [
            valence,
            u32::from(boundary[v]),
            FAN_DONE,
            valence,
            top_edge[v],
            top_face[v],
            top_far,
            u32::from(boundary[v]),
        ];
        let what = format!("{name} vertex {v}");
        assert_eq!(out.vertex_info[at..at + 8], want, "{what}");

        // The normal, and one smoothing step for interior vertices.
        let row = d.vertex_base as usize + v;
        let n = normalize_or_zero(area_vectors[v]);
        assert_close(out.vertex_normals[row], [n[0], n[1], n[2], 1.], &what);
        let source = p(v as u32);
        let mut moved = source;
        if valence != 0 && !boundary[v] {
            for k in 0..3 {
                let mean = around.iter().map(|&w| p(w)[k]).sum::<f64>() / f64::from(valence);
                moved[k] += f64::from(LAMBDA) * (mean - source[k]);
            }
        }
        assert_close(out.smoothed[row], [moved[0], moved[1], moved[2], 1.], &what);
    }

    // Edges: boundary, diamond and existing-edge check, as the model says.
    for e in 0..r.edge_count() {
        let at = 4 * (d.edge_base as usize + e);
        assert_eq!(
            out.edge_info[at..at + 4],
            edge_row(mesh, e as u32, limit),
            "{name} edge {e}"
        );
    }
}

/// The topology kernel's four words for edge `e`, from the CPU model.
fn edge_row(mesh: &Mesh, e: u32, limit: u32) -> [u32; 4] {
    let faces = [
        mesh.relations.ef[2 * e as usize],
        mesh.relations.ef[2 * e as usize + 1],
    ];
    let boundary = u32::from(faces.contains(&INVALID));
    match mesh.quad(e) {
        Ok(q) => {
            let joined = match mesh.joined(&q, limit) {
                None => JOIN_NO,
                Some(model::JOINED) => JOIN_YES,
                Some(model::FAN_LIMIT) => JOIN_LIMIT,
                Some(_) => JOIN_INVALID,
            };
            [boundary, model::NOT_REQUESTED, joined, q.c]
        }
        Err(status) => [boundary, status, INVALID, INVALID],
    }
}

/// Checks that every output row the kernel must not write, for vertex, face
/// and edge rows from each mesh's count up to the next mesh's base, still
/// holds [`UNWRITTEN`].
fn check_unused_rows(batch: &FlatBatch, out: &QueryOutputs) {
    let unwritten = f32::from_bits(UNWRITTEN).to_bits();
    for (m, d) in batch.descs.iter().enumerate() {
        let spare = |base: u32, count: u32, capacity: u32| {
            (base + count) as usize..(base + capacity) as usize
        };
        for v in spare(d.vertex_base, d.vertex_count, d.vertex_capacity) {
            assert!(
                out.vertex_normals[v]
                    .iter()
                    .all(|x| x.to_bits() == unwritten),
                "mesh {m} vertex row {v}"
            );
            assert!(
                out.smoothed[v].iter().all(|x| x.to_bits() == unwritten),
                "mesh {m} vertex row {v}"
            );
            assert!(
                out.vertex_info[8 * v..8 * v + 8]
                    .iter()
                    .all(|&w| w == UNWRITTEN)
            );
        }
        for f in spare(d.face_base, d.face_count, d.face_capacity) {
            let rows = &out.face_geometry[2 * f..2 * f + 2];
            assert!(
                rows.iter().flatten().all(|x| x.to_bits() == unwritten),
                "mesh {m} face row {f}"
            );
            assert!(
                out.face_info[4 * f..4 * f + 4]
                    .iter()
                    .all(|&w| w == UNWRITTEN)
            );
        }
        for e in spare(d.edge_base, d.edge_count, d.edge_capacity) {
            assert!(
                out.edge_info[4 * e..4 * e + 4]
                    .iter()
                    .all(|&w| w == UNWRITTEN),
                "mesh {m} edge row {e}"
            );
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_queries_match_the_cpu_at_every_workgroup_size() {
    // Closed and open meshes, isolated vertices and spare rows; the same
    // outputs, bit for bit, at every workgroup size.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let mut inputs = mixed();
    inputs.retain(|i| i.name != "grid 65");
    let batch = build(&inputs);
    let limit = 4096;
    let mut first: Option<QueryOutputs> = None;
    for lanes in [1, 3, 64, 256] {
        let kernel = QueryKernel::new(&device, lanes);
        let out = run_batch(
            &device,
            &queue,
            &kernel,
            &batch,
            &batch.words,
            &batch.positions,
            limit,
        );
        match &first {
            Some(f) => assert_eq!(
                out.row_words(),
                f.row_words(),
                "{lanes} lanes differ from 1 lane"
            ),
            None => first = Some(out),
        }
    }

    // The CPU's answers, and untouched rows past every count.
    let out = first.unwrap();
    for (m, (mesh, input)) in models(&batch).iter().zip(&inputs).enumerate() {
        check_mesh_against_cpu(&batch, mesh, input, m, &out, limit);
    }
    check_unused_rows(&batch, &out);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_query_walks_stop_at_their_limit() {
    // A limit of three: vertices with more edges end at the limit after
    // three steps, and the existing-edge check gives up on larger fans.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let inputs: Vec<Input> = mixed()
        .into_iter()
        .filter(|i| i.name != "grid 65")
        .collect();
    let batch = build(&inputs);
    let kernel = QueryKernel::new(&device, 64);
    let out = run_batch(
        &device,
        &queue,
        &kernel,
        &batch,
        &batch.words,
        &batch.positions,
        3,
    );
    let mut limited = 0;
    for (m, (mesh, input)) in models(&batch).iter().zip(&inputs).enumerate() {
        let d = batch.descs[m];
        let mut valence = vec![0u32; input.positions.len()];
        mesh.relations
            .ev
            .iter()
            .for_each(|&v| valence[v as usize] += 1);
        for (v, &k) in valence.iter().enumerate() {
            let at = 8 * (d.vertex_base as usize + v);
            let info = &out.vertex_info[at..at + 4];
            if k > 3 {
                assert_eq!(
                    [info[0], info[2], info[3]],
                    [INVALID, FAN_LIMIT, 3],
                    "{} vertex {v}",
                    input.name
                );
                limited += 1;
            } else {
                assert_eq!(
                    [info[0], info[2], info[3]],
                    [k, FAN_DONE, k],
                    "{} vertex {v}",
                    input.name
                );
            }
        }
        for e in 0..mesh.relations.edge_count() {
            let at = 4 * (d.edge_base as usize + e);
            assert_eq!(
                out.edge_info[at..at + 4],
                edge_row(mesh, e as u32, 3),
                "{} edge {e}",
                input.name
            );
        }
    }
    assert!(limited > 100);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_query_kernel_refusing_every_mesh_writes_no_word() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let batch = canary_batch();
    let kernel = QueryKernel::new(&device, 64);
    let rows = output_rows(&batch);
    // Summary blocks for one mesh past the header's count too.
    let unwritten = QueryOutputs::unwritten(batch.positions.len(), rows, batch.descs.len() + 1);
    // The kernel binds no claim or edit buffer, so faults in those bases
    // alone do not concern it.
    let corruptions: Vec<_> = corruptions_refusing_all(&batch)
        .into_iter()
        .filter(|(name, _)| {
            !["claims ", "edits ", "statuses "]
                .iter()
                .any(|s| name.starts_with(s))
        })
        .collect();
    for (name, writes) in &corruptions {
        let mut words = batch.words.clone();
        writes.iter().for_each(|&(at, value)| words[at] = value);
        // One workgroup past the header's count as well.
        let params = QueryParams {
            mesh_count: batch.descs.len() as u32 + 1,
            limit: 4096,
            lambda: LAMBDA,
        };
        let out = run(
            &device,
            &queue,
            &kernel,
            &words,
            &batch.positions,
            rows,
            params,
        );
        assert!(
            out.words() == unwritten.words(),
            "{name}: an output word changed"
        );
    }
    assert!(corruptions.len() >= 25);
}

/// Every word of `batch`'s mesh buffer and positions that mesh 1's queries
/// must not read: mesh 1's rows from its counts up to its capacities, and
/// every relation row and position of meshes 0 and 2. Returns word indices
/// and position rows.
fn unread_by_mesh_1(batch: &FlatBatch) -> (Vec<usize>, Vec<usize>) {
    let mut words = Vec::new();
    let mut rows = Vec::new();
    for (m, d) in batch.descs.iter().enumerate() {
        let (first_vertex, first_edge, first_face) = if m == 1 {
            (d.vertex_count, d.edge_count, d.face_count)
        } else {
            (0, 0, 0)
        };
        let range = |start: u32, from: u32, to: u32, stride: u32| {
            (start + stride * from) as usize..(start + stride * to) as usize
        };
        words.extend(range(d.ev, first_edge, d.edge_capacity, 2));
        words.extend(range(d.fe, first_face, d.face_capacity, 3));
        words.extend(range(d.ef, first_edge, d.edge_capacity, 2));
        words.extend(range(d.ve, first_vertex, d.vertex_capacity, 1));
        rows.extend(range(d.vertex_base, first_vertex, d.vertex_capacity, 1));
    }
    (words, rows)
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_query_walks_on_broken_relations_stay_in_the_mesh() {
    // Mesh 1 with one relation word replaced at a time. Each case runs twice,
    // with different garbage in every word mesh 1 must not read: its outputs
    // must be the same both times, and every walk must end within its limit
    // having met only indices below their counts.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let batch = canary_batch();
    let d = batch.descs[1];
    let kernel = QueryKernel::new(&device, 64);
    let (unread_words, unread_rows) = unread_by_mesh_1(&batch);
    let garbage = |seed: u32, i: usize| match seed {
        0 => 0,
        _ => model::lowbias32(seed ^ i as u32) % 11,
    };

    // Words of each relation, and values in range, out of range and INVALID.
    let rows = [
        (d.ev, 2 * d.edge_count),
        (d.fe, 3 * d.face_count),
        (d.ef, 2 * d.edge_count),
        (d.ve, d.vertex_count),
    ];
    let mut cases = Vec::new();
    for (start, len) in rows {
        for i in (0..len).step_by(7) {
            let at = (start + i) as usize;
            let original = batch.words[at];
            for value in [
                INVALID,
                0,
                original ^ 1,
                original.wrapping_add(2),
                d.edge_count,
                d.vertex_count,
            ] {
                if value != original {
                    cases.push((at, value));
                }
            }
        }
    }
    let mut broken = 0;
    for limit in [3, 4096] {
        for &(at, value) in &cases {
            let mut outputs = Vec::new();
            for seed in [0, 1] {
                let mut words = batch.words.clone();
                words[at] = value;
                let mut positions = batch.positions.clone();
                for &i in &unread_words {
                    words[i] = garbage(seed, i);
                }
                for &row in &unread_rows {
                    positions[row] = [garbage(seed, row) as f32; 4];
                }
                outputs.push(run_batch(
                    &device, &queue, &kernel, &batch, &words, &positions, limit,
                ));
            }
            let case = format!("word {at} = {value}, limit {limit}");
            let mesh_1 = |out: &QueryOutputs| mesh_rows(&batch, 1, out);
            assert_eq!(
                mesh_1(&outputs[0]),
                mesh_1(&outputs[1]),
                "{case}: depends on unread words"
            );

            // Every walk ended, within its limit and the edge count, having
            // met only rows below the counts.
            let out = &outputs[0];
            for v in 0..d.vertex_count as usize {
                let at = 8 * (d.vertex_base as usize + v);
                let info = &out.vertex_info[at..at + 8];
                assert!(
                    [FAN_DONE, FAN_BROKEN, FAN_LIMIT].contains(&info[2]),
                    "{case} vertex {v}: {info:?}"
                );
                assert!(
                    info[3] <= limit.min(d.edge_count),
                    "{case} vertex {v}: {info:?}"
                );
                assert!(
                    info[4] <= d.edge_count && info[5] <= d.face_count && info[6] <= d.vertex_count,
                    "{case} vertex {v}: {info:?}"
                );
                broken += usize::from(info[2] == FAN_BROKEN);
            }

            // The existing-edge check answers as the CPU model does.
            let mut words = batch.words.clone();
            words[at] = value;
            let mesh = Mesh {
                relations: batch.relations(&words, 1),
                vertex_count: d.vertex_count,
            };
            for e in 0..d.edge_count {
                let at = 4 * (d.edge_base + e) as usize;
                assert_eq!(
                    out.edge_info[at..at + 4],
                    edge_row(&mesh, e, limit),
                    "{case}: edge {e}"
                );
            }
        }
    }
    println!("{} cases, {broken} broken walks", 2 * cases.len());
    assert!(broken > 0);
}

/// Small meshes where flips would duplicate edges, so the existing-edge
/// check finds joined corners: a tetrahedron, a 4 x 4 grid with a vertex of
/// three edges inserted into its first triangle, and a disk of three
/// triangles around one vertex.
fn joined_meshes() -> Vec<Input> {
    let tetrahedron = crate::test_support::fixtures::valid()
        .into_iter()
        .find(|f| f.name == "tetrahedron")
        .unwrap();
    let (mut positions, mut triangles) = crate::test_support::fixtures::grid(4);
    let [a, b, c] = triangles[0];
    positions.push([0.3, 0.3, 0.]);
    triangles[0] = [a, b, 16];
    triangles.extend([[b, c, 16], [c, a, 16]]);
    let input = |name: &str, positions: Vec<[f32; 3]>, triangles: Vec<[u32; 3]>| Input {
        name: name.into(),
        positions,
        triangles,
        spare: [0; 3],
    };
    vec![
        input("tetrahedron", tetrahedron.positions, tetrahedron.triangles),
        input("grid 4 with a vertex of three edges", positions, triangles),
        input(
            "three triangles",
            vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0.3, 0.3, 0.]],
            vec![[0, 1, 3], [1, 2, 3], [2, 0, 3]],
        ),
    ]
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_existing_edge_check_matches_the_model_on_broken_relations() {
    // Every relation word of every mesh replaced in turn by each of a few
    // values, at two limits: the GPU's diamond statuses and existing-edge
    // answers are the CPU model's, on meshes where both answers are common.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let inputs = joined_meshes();
    let batch = build(&inputs);
    let kernel = QueryKernel::new(&device, 64);

    // Each mesh's relation words, EV then FE then EF, as buffer indices.
    let words_of: Vec<Vec<usize>> = batch
        .descs
        .iter()
        .map(|d| {
            let range = |start: u32, len: u32| start as usize..(start + len) as usize;
            range(d.ev, 2 * d.edge_count)
                .chain(range(d.fe, 3 * d.face_count))
                .chain(range(d.ef, 2 * d.edge_count))
                .collect()
        })
        .collect();
    let longest = words_of.iter().map(Vec::len).max().unwrap();
    let mut answers = [0usize; 4];
    for i in 0..longest {
        for value in [Some(INVALID), Some(0), Some(1), Some(3), None] {
            // Word `i` of every mesh that has one, replaced at once; `None`
            // flips the word's lowest bit.
            let mut words = batch.words.clone();
            for list in &words_of {
                if let Some(&at) = list.get(i) {
                    words[at] = value.unwrap_or(words[at] ^ 1);
                }
            }
            for limit in [2, 4096] {
                let out = run_batch(
                    &device,
                    &queue,
                    &kernel,
                    &batch,
                    &words,
                    &batch.positions,
                    limit,
                );
                for (m, d) in batch.descs.iter().enumerate() {
                    let mesh = Mesh {
                        relations: batch.relations(&words, m),
                        vertex_count: d.vertex_count,
                    };
                    for e in 0..d.edge_count {
                        let at = 4 * (d.edge_base + e) as usize;
                        let want = edge_row(&mesh, e, limit);
                        let case = format!(
                            "{}: word {i} = {value:?}, limit {limit}, edge {e}",
                            inputs[m].name
                        );
                        assert_eq!(out.edge_info[at..at + 4], want, "{case}");
                        if want[2] != INVALID {
                            answers[want[2] as usize] += 1;
                        }
                    }
                }
            }
        }
    }
    println!("answers no, yes, limit, invalid: {answers:?}");
    assert!(answers.iter().all(|&n| n > 0));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_query_walk_that_crosses_into_invalid_is_broken() {
    // In one triangle, and around an interior vertex of a grid, the face
    // after the vertex's VE edge has the edge before it replaced by the FE
    // word 0xfffffffe, so the first crossing leads to the edge word INVALID.
    // The walk must end broken, not done, and valence must be INVALID.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let (grid_positions, grid_triangles) = crate::test_support::fixtures::grid(4);
    let inputs = [
        Input {
            name: "one triangle".into(),
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            triangles: vec![[0, 1, 2]],
            spare: [0; 3],
        },
        Input {
            name: "grid 4".into(),
            positions: grid_positions,
            triangles: grid_triangles,
            spare: [0; 3],
        },
    ];
    let batch = build(&inputs);
    let mut words = batch.words.clone();
    // Each mesh, vertex, and whether the vertex is on the boundary, which
    // depends only on VE and EF and so is still answered.
    let cases = [(0, 0u32, 1u32), (1, 5u32, 0u32)];
    for &(m, v, _) in &cases {
        let d = batch.descs[m];
        let r = batch.relations(&batch.words, m);
        let word = r.ve[v as usize];
        assert_ne!(word, INVALID);
        let face = r.ef[(2 * (word >> 1) + (word & 1)) as usize];
        let edges = &r.fe[3 * face as usize..][..3];
        let slot = edges.iter().position(|&w| w == word).unwrap();
        words[(d.fe + 3 * face) as usize + (slot + 2) % 3] = 0xffff_fffe;
    }
    let kernel = QueryKernel::new(&device, 64);
    let out = run_batch(
        &device,
        &queue,
        &kernel,
        &batch,
        &words,
        &batch.positions,
        4096,
    );
    for &(m, v, boundary) in &cases {
        let at = 8 * (batch.descs[m].vertex_base + v) as usize;
        assert_eq!(
            out.vertex_info[at..at + 4],
            [INVALID, boundary, FAN_BROKEN, 0],
            "{} vertex {v}: valence, boundary, end state, steps",
            inputs[m].name
        );
    }
}

/// The largest finite `f32`: an empty minimum, and negated, an empty maximum.
const LARGEST: f32 = f32::MAX;

/// Mesh `m`'s summary block computed on the CPU from its relations and
/// positions, with the total area in `f64` and the edge lengths in `f64`,
/// for comparison with a tolerance; everything else is exact.
fn cpu_summary(batch: &FlatBatch, m: usize) -> ([u32; 16], f64, [f64; 2]) {
    let d = batch.descs[m];
    let r = batch.relations(&batch.words, m);
    let position = |v: u32| batch.positions[(d.vertex_base + v) as usize];
    let p64 = |v: u32| position(v).map(f64::from);

    // Counts.
    let vertices = r.ve.iter().filter(|&&w| w != INVALID).count() as u32;
    let boundary = (0..r.edge_count())
        .filter(|&e| r.ef[2 * e] == INVALID || r.ef[2 * e + 1] == INVALID)
        .count() as u32;
    let (edges, faces) = (d.edge_count, d.face_count);
    let euler = vertices as i32 - edges as i32 + faces as i32;

    // Area, in f64.
    let mut area = 0f64;
    for t in r.triangles() {
        let [a, b, c] = t.map(p64);
        let n = cross(
            [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
            [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
        );
        area += 0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    }

    // Bounds of the vertices with an edge, exact in f32.
    let (mut low, mut high) = ([LARGEST; 3], [-LARGEST; 3]);
    for v in (0..d.vertex_count).filter(|&v| r.ve[v as usize] != INVALID) {
        for k in 0..3 {
            low[k] = low[k].min(position(v)[k]);
            high[k] = high[k].max(position(v)[k]);
        }
    }

    // Edge lengths, in f64.
    let (mut shortest, mut longest) = (f64::from(LARGEST), -f64::from(LARGEST));
    for e in 0..r.edge_count() {
        let (a, b) = (p64(r.ev[2 * e]), p64(r.ev[2 * e + 1]));
        let length = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
        shortest = shortest.min(length);
        longest = longest.max(length);
    }
    let bits = |x: f32| x.to_bits();
    let block = [
        0,
        vertices,
        d.vertex_count - vertices,
        edges,
        faces,
        boundary,
        euler as u32,
        0,
        bits(low[0]),
        bits(low[1]),
        bits(low[2]),
        bits(high[0]),
        bits(high[1]),
        bits(high[2]),
        0,
        0,
    ];
    (block, area, [shortest, longest])
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_summaries_match_the_cpu_at_every_workgroup_size() {
    // Closed and open meshes, isolated vertices, an empty mesh and meshes
    // with fewer elements than lanes. Counts, bounds and edge lengths are the
    // same at every workgroup size; the area's rounding may differ.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let inputs = mixed();
    let batch = build(&inputs);
    let mut first: Option<QueryOutputs> = None;
    for lanes in [1, 3, 64, 256] {
        let kernel = QueryKernel::new(&device, lanes);
        let out = run_batch(
            &device,
            &queue,
            &kernel,
            &batch,
            &batch.words,
            &batch.positions,
            4096,
        );
        for (m, input) in inputs.iter().enumerate() {
            let block = out.summary(m);
            let (want, area, lengths) = cpu_summary(&batch, m);
            let what = format!("{lanes} lanes, {}", input.name);

            // Exact words: no scratch missing, the counts and Euler
            // characteristic, and the bounding box.
            for k in (0..7).chain(8..14) {
                assert_eq!(block[k], want[k], "{what}: word {k}");
            }

            // The area within 1e-5 of the total, the edge lengths within
            // 1e-6 of each length; both exact when there is nothing.
            let got = f64::from(f32::from_bits(block[7]));
            assert!(
                (got - area).abs() <= 1e-5 * area.max(1e-3),
                "{what}: area {got}, expected {area}"
            );
            for (k, want) in [(14, lengths[0]), (15, lengths[1])] {
                let got = f64::from(f32::from_bits(block[k]));
                assert!(
                    (got - want).abs() <= 1e-6 * want.abs(),
                    "{what}: word {k} {got}, expected {want}"
                );
            }
        }
        match &first {
            Some(f) => {
                for (m, input) in inputs.iter().enumerate() {
                    let (a, b) = (out.summary(m), f.summary(m));
                    assert_eq!(
                        [&a[..7], &a[8..]],
                        [&b[..7], &b[8..]],
                        "{lanes} lanes, {}",
                        input.name
                    );
                }
            }
            None => first = Some(out),
        }
    }

    // The empty mesh: zero counts and area, and empty bounds and lengths.
    let empty = inputs.iter().position(|i| i.name == "empty").unwrap();
    let block = first.unwrap().summary(empty).to_vec();
    let (max, min) = (LARGEST.to_bits(), (-LARGEST).to_bits());
    assert_eq!(
        block,
        [
            0, 0, 0, 0, 0, 0, 0, 0, max, max, max, min, min, min, max, min
        ]
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_summary_reports_scratch_running_out() {
    // With workgroup scratch at one word per lane, the reductions that need
    // more run out, and every mesh's block says so: the bounding box needs
    // four words per lane, so three per lane are missing. The default
    // scratch is enough.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let inputs = mixed();
    let batch = build(&inputs);
    for lanes in [1, 64] {
        let short = QueryKernel::with_scratch(&device, lanes, lanes);
        let out = run_batch(
            &device,
            &queue,
            &short,
            &batch,
            &batch.words,
            &batch.positions,
            4096,
        );
        for (m, input) in inputs.iter().enumerate() {
            assert_eq!(
                out.summary(m)[0],
                3 * lanes,
                "{lanes} lanes, {}: the shortfall reported",
                input.name
            );
        }
        let enough = QueryKernel::with_scratch(&device, lanes, 4 * lanes);
        let out = run_batch(
            &device,
            &queue,
            &enough,
            &batch,
            &batch.words,
            &batch.positions,
            4096,
        );
        for (m, input) in inputs.iter().enumerate() {
            assert_eq!(out.summary(m)[0], 0, "{lanes} lanes, {}", input.name);
        }
    }
}

/// Every output word of mesh `m`'s rows below its counts.
fn mesh_rows(batch: &FlatBatch, m: usize, out: &QueryOutputs) -> Vec<u32> {
    let d = batch.descs[m];
    let (vb, vc) = (d.vertex_base as usize, d.vertex_count as usize);
    let (fb, fc) = (d.face_base as usize, d.face_count as usize);
    let (eb, ec) = (d.edge_base as usize, d.edge_count as usize);
    let floats = |rows: &[[f32; 4]]| -> Vec<u32> { bytemuck::cast_slice(rows).to_vec() };
    [
        floats(&out.face_geometry[2 * fb..2 * (fb + fc)]),
        floats(&out.vertex_normals[vb..vb + vc]),
        floats(&out.smoothed[vb..vb + vc]),
        out.vertex_info[8 * vb..8 * (vb + vc)].to_vec(),
        out.face_info[4 * fb..4 * (fb + fc)].to_vec(),
        out.edge_info[4 * eb..4 * (eb + ec)].to_vec(),
    ]
    .concat()
}

pub(super) fn link_example(name: &str, read_only: bool) -> String {
    let mut resolver = wesl::resolver::StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/shaders"
    ));
    for package in crate::shader_packages() {
        resolver.add_package(package);
    }
    let mut compiler = wesl::Compiler::default();
    compiler.options.features.set("mesh_read_only", read_only);
    if matches!(name, "workgroup_fused" | "workgroup_retained") {
        for feature in [
            "fused_boolean",
            "deferred_quality",
            "packed_split",
            "path_split",
            "fine_cut_ranges",
            "ranked_ears",
            "boundary_order",
            "wide_split",
            "linked_only",
            "local_links",
        ] {
            compiler.options.features.set(feature, true);
        }
    }
    compiler
        .with_resolver(resolver)
        .compile_module(&format!("package::{name}").parse().unwrap())
        .unwrap()
        .to_string()
}

#[test]
fn runtime_kernels_link_with_the_host_overrides() {
    use workgroup::config::WorkgroupConfig;
    let config = WorkgroupConfig::linear(64);
    for (wgsl, config) in [
        (
            include_str!(concat!(env!("OUT_DIR"), "/nibe_link.wgsl")),
            config,
        ),
        (
            include_str!(concat!(env!("OUT_DIR"), "/flat_flip.wgsl")),
            config,
        ),
        (QueryKernel::wgsl().as_str(), config.with_scratch_words(128)),
        (super::validation::wgsl().as_str(), config),
    ] {
        let module = naga::front::wgsl::parse_str(wgsl).unwrap();
        for (name, _) in config
            .pipeline_constants(&wesl::mangler::EscapeMangler)
            .unwrap()
        {
            assert!(
                module
                    .overrides
                    .iter()
                    .any(|(_, item)| item.name.as_ref() == Some(&name)),
                "missing override {name}"
            );
        }
    }
}

/// The application chooses its own binding order and last-lane writer.
/// Both entry points must replace earlier successes on the same buffers.
#[test]
#[ignore = "requires a GPU adapter"]
fn workgroup_counts_matches_packaged_summary_on_success_and_failure() {
    use crate::compute as pipeline;
    use crate::workgroup::{
        Batch, DESC_WORDS, HEADER_WORDS, MeshInput, SummaryReport, gpu::Summarizer,
    };
    use wgpu::util::DeviceExt;
    use workgroup::config::WorkgroupConfig;

    let (device, queue) = test_support::device(wgpu::Limits::default());
    let source = link_example("workgroup_counts", true);
    let module = |wgsl: &str| {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("summary comparison"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        })
    };
    let app = module(&source);
    let packaged = module(Summarizer::WGSL);
    let storage = |words: &[u32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("summary comparison"),
            contents: bytemuck::cast_slice(words),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        })
    };
    let batch = Batch::build(&[
        MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]]),
        MeshInput::new(4, &[[0, 1, 2]]),
    ])
    .unwrap();
    let mesh = storage(batch.words());
    let write = |at: usize, value: u32| {
        queue.write_buffer(&mesh, 4 * at as u64, bytemuck::bytes_of(&value))
    };
    let second = HEADER_WORDS + DESC_WORDS;
    write(second + 12, 17); // caller revision
    let ready = [[1, 0, 0, 4, 0, 5, 2, 4], [1, 0, 17, 3, 1, 3, 1, 3]];
    let refused = [2, 0, 0, 0, 0, 0, 0, 0];
    let short = [3, 1, 0, 0, 0, 0, 0, 0];
    let tail = [UNWRITTEN; SummaryReport::WORDS];
    for (shader, entry) in [(&packaged, "summarize"), (&app, "count")] {
        let results = storage(&[tail; 4].concat());
        let one = storage(&tail);
        for lanes in [1, 3, 64, 128, 256] {
            let prepare = |scratch| {
                let constants = super::WorkgroupConstants::new(
                    WorkgroupConfig::linear(lanes).with_scratch_words(scratch),
                );
                pipeline::compute_pipeline_with(
                    &device,
                    entry,
                    shader,
                    entry,
                    None,
                    crate::geometry_pipeline_options(&constants.as_wgpu()),
                )
            };
            let enough = prepare(2 * lanes);
            let small = prepare(2 * lanes - 1);
            let run = |kernel: &wgpu::ComputePipeline, output: &wgpu::Buffer, groups| {
                let bindings = if entry == "count" {
                    [output, &mesh]
                } else {
                    [&mesh, output]
                };
                let bindings = pipeline::bind_buffers(
                    &device,
                    entry,
                    &kernel.get_bind_group_layout(0),
                    &bindings,
                );
                let mut encoder = device.create_command_encoder(&Default::default());
                pipeline::dispatch(&mut encoder, entry, kernel, &bindings, groups);
                test_support::read_words(&device, &queue, encoder, output)
            };
            let check = |kernel, expected: [[u32; SummaryReport::WORDS]; 2]| {
                // Group 2 has a result but no mesh. Slot 3 is outside the dispatch.
                assert_eq!(
                    run(kernel, &results, 3),
                    [expected[0], expected[1], refused, tail].concat(),
                    "{entry} at {lanes} lanes"
                );
            };
            check(&enough, ready);
            write(second, INVALID); // corrupt just the second EV range
            check(&enough, [ready[0], refused]);
            check(&small, [short, refused]);
            write(second, batch.words()[second]);
            check(&enough, ready);
            check(&small, [short; 2]);
            // Group 1 has a valid mesh but no output slot.
            assert_eq!(run(&enough, &one, 2), ready[0]);
        }
    }
}

#[test]
fn flat_query_kernel_passes_naga_validation() {
    // Parsed and validated by Naga, the shader front end wgpu uses, without
    // a GPU.
    let wgsl = QueryKernel::wgsl();
    let module = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&wgsl)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&wgsl)));
}

#[test]
fn flat_query_kernel_links_read_only_and_the_flip_kernel_does_not() {
    // The query kernel binds the mesh read-only; linked with the condition,
    // every pointer to the mesh is read-only.
    let wgsl = QueryKernel::wgsl();
    assert!(wgsl.contains("var<storage, read> mesh: array<u32>"));
    assert!(wgsl.contains("= ptr<storage, array<u32>, read>;"));
    assert!(!wgsl.contains("ptr<storage, array<u32>, read_write>"));

    // Without the condition the same source keeps read-write pointers.
    let default = compile_with("flat_query", &[]);
    assert!(default.contains("= ptr<storage, array<u32>, read_write>;"));

    // The flip kernel writes the mesh, so with the condition its writers are
    // gone and it no longer links.
    let error = try_compile_with("flat_flip", &[("mesh_read_only", true)]).unwrap_err();
    println!("flat_flip with mesh_read_only: {error}");
    assert!(compile_with("flat_flip", &[]).contains("fn flip("));
}
