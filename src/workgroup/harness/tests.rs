//! GPU tests of the flat flip kernel against the CPU model and the
//! validator.
use super::kernel::{FlipKernel, GpuBatch, Params, Rule, compile, read_words, results, statuses};
use super::layout::{
    DESC_WORDS, FLIP_RESULT_WORDS, FlatBatch, HEADER_WORDS, INVALID, MAX_EDGE_CAPACITY,
    MESH_LAYOUT_VERSION, MESH_MAGIC, MeshDesc, MeshInput, MeshRelations, check_layout,
    flip_claim_words, flip_edit_words,
};
use super::model::{self, Mesh, PassCounts};
use super::validate::check_edited;
use crate::test_support::{self, fixtures};

/// Garbage that kernels must not read from scratch.
const DIRTY: u32 = 0xdead_beef;

/// A test input: positions, triangles and spare rows.
pub(super) struct Input {
    pub(super) name: String,
    pub(super) positions: Vec<[f32; 3]>,
    pub(super) triangles: Vec<[u32; 3]>,
    pub(super) spare: [u32; 3],
}

/// Every valid fixture (grids, a hole, a tetrahedron, an empty mesh, two
/// components, a collinear triangle, a 129-face fan, a 65 x 65 grid), the
/// generated benchmark meshes at about 512 faces (a sphere with high-valence
/// poles, a torus, an irregular grid), and a grid with spare rows.
pub(super) fn mixed() -> Vec<Input> {
    let mut inputs: Vec<Input> = fixtures::valid()
        .into_iter()
        .map(|f| Input {
            name: f.name.into(),
            positions: f.positions,
            triangles: f.triangles,
            spare: [0; 3],
        })
        .collect();
    inputs.extend(
        crate::test_support::bench_meshes::generated(512)
            .into_iter()
            .map(|m| Input {
                name: m.name,
                positions: m.positions,
                triangles: m.triangles,
                spare: [0; 3],
            }),
    );
    let (positions, triangles) = fixtures::grid(12);
    inputs.push(Input {
        name: "grid 12 with spare rows".into(),
        positions,
        triangles,
        spare: [3, 7, 5],
    });
    inputs.push(with_isolated_vertices("grid 7 with isolated vertices", 7));
    inputs
}

/// An `n` x `n` grid with two vertices no face uses before its own and one
/// after, whose VE entries are `INVALID`.
fn with_isolated_vertices(name: &str, n: u32) -> Input {
    let (grid_positions, grid_triangles) = fixtures::grid(n);
    let mut positions = vec![[-1., -1., 0.], [-2., -1., 0.]];
    positions.extend(grid_positions);
    positions.push([-3., -1., 0.]);
    Input {
        name: name.into(),
        positions,
        triangles: grid_triangles.iter().map(|t| t.map(|v| v + 2)).collect(),
        spare: [0; 3],
    }
}

pub(super) fn build(inputs: &[Input]) -> FlatBatch {
    let meshes: Vec<MeshInput> = inputs
        .iter()
        .map(|i| MeshInput {
            spare: i.spare,
            ..MeshInput::new(&i.positions, &i.triangles)
        })
        .collect();
    FlatBatch::build(&meshes).unwrap()
}

/// Each mesh of `batch` as the CPU model holds it.
pub(super) fn models(batch: &FlatBatch) -> Vec<Mesh> {
    (0..batch.descs.len())
        .map(|m| Mesh {
            relations: batch.relations(&batch.words, m),
            vertex_count: batch.descs[m].vertex_count,
        })
        .collect()
}

/// `batch`'s words with each mesh's relations replaced by `meshes`'.
fn expected_words(batch: &FlatBatch, meshes: &[Mesh]) -> Vec<u32> {
    let mut words = batch.words.clone();
    for (d, mesh) in batch.descs.iter().zip(meshes) {
        let r = &mesh.relations;
        words[d.ev as usize..][..r.ev.len()].copy_from_slice(&r.ev);
        words[d.fe as usize..][..r.fe.len()].copy_from_slice(&r.fe);
        words[d.ef as usize..][..r.ef.len()].copy_from_slice(&r.ef);
        words[d.ve as usize..][..r.ve.len()].copy_from_slice(&r.ve);
    }
    words
}

/// The model's answer for a rule the CPU can evaluate exactly.
fn model_rule(rule: Rule) -> impl FnMut(&Mesh, &model::Quad) -> bool {
    move |mesh: &Mesh, q: &model::Quad| match rule {
        Rule::All => true,
        Rule::Valence => {
            let valence = |v: u32| mesh.relations.ev.iter().filter(|&&w| w == v).count();
            valence(q.a) + valence(q.b) > valence(q.c) + valence(q.d) + 2
        }
        Rule::Delaunay => unreachable!("not exact on the CPU"),
    }
}

/// Runs one pass of `rule` on the GPU and on the model, and checks that
/// every word of the mesh buffer, every status and every result block
/// agree, and that every mesh is still valid. Returns the model's counts.
fn check_one_pass(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    kernel: &FlipKernel,
    inputs: &[Input],
    params: Params,
) -> Vec<PassCounts> {
    check_one_pass_on(device, queue, kernel, inputs, &build(inputs), params).0
}

/// [`check_one_pass`] on `batch`, which holds `inputs` but may have had
/// its VE words changed. Also returns the mesh words the GPU left.
fn check_one_pass_on(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    kernel: &FlipKernel,
    inputs: &[Input],
    batch: &FlatBatch,
    params: Params,
) -> (Vec<PassCounts>, Vec<u32>) {
    // The GPU, from dirty scratch.
    let gpu = GpuBatch::upload(device, batch, DIRTY);
    gpu.run(device, queue, kernel, params);
    let words = read_words(device, queue, &gpu.mesh);
    let edits = read_words(device, queue, &gpu.edits);

    // The model, mesh by mesh.
    let mut meshes = models(batch);
    let mut counts = Vec::new();
    for (m, mesh) in meshes.iter_mut().enumerate() {
        let name = &inputs[m].name;
        let mut wants = model_rule(params.rule);
        let (expected, c) = model::pass(
            mesh,
            &mut wants,
            params.seed,
            params.rounds,
            params.fan_limit,
        );
        let d = &batch.descs[m];
        assert_eq!(statuses(&edits, d), expected, "{name}: statuses");
        let r = results(&edits, d);
        assert_eq!(r.last, c, "{name}: counts");
        assert_eq!((r.passes, r.flips_total), (1, c.flipped), "{name}");
        assert_eq!(
            (r.converged, r.settled),
            (c.requested == 0, c.settled()),
            "{name}"
        );
        counts.push(c);
    }

    // Every word agrees, padding and neighbours included, and every mesh is
    // valid.
    assert_eq!(words, expected_words(batch, &meshes));
    check_valid(batch, inputs, &words);
    gpu.assert_valid(device, queue);
    (counts, words)
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_batch_matches_the_model_on_mixed_meshes() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let inputs = mixed();
    for lanes in [128, 256] {
        let kernel = FlipKernel::new(&device, lanes);
        for rule in [Rule::All, Rule::Valence] {
            for seed in [0, 0x9e37_79b9] {
                let counts =
                    check_one_pass(&device, &queue, &kernel, &inputs, Params::once(rule, seed));
                let flipped: u32 = counts.iter().map(|c| c.flipped).sum();
                println!("{lanes} lanes, {rule:?}, seed {seed:#x}: {flipped} flips");
                assert!(flipped > 0);
            }
        }
        // A fan limit of three steps gives up on the larger fans.
        let tight = Params {
            fan_limit: 3,
            ..Params::once(Rule::All, 2)
        };
        let counts = check_one_pass(&device, &queue, &kernel, &inputs, tight);
        assert!(counts.iter().map(|c| c.fan_limit).sum::<u32>() > 0);

        // The tetrahedron's flips would all duplicate an edge; the empty
        // mesh has nothing to offer.
        let counts = check_one_pass(
            &device,
            &queue,
            &kernel,
            &inputs,
            Params::once(Rule::All, 1),
        );
        let tetra = inputs.iter().position(|i| i.name == "tetrahedron").unwrap();
        assert_eq!((counts[tetra].requested, counts[tetra].joined), (6, 6));
        let empty = inputs.iter().position(|i| i.name == "empty").unwrap();
        assert_eq!(counts[empty], PassCounts::default());

        // Workgroups past the mesh count change nothing: mesh 0 keeps its
        // own results.
        let spare = Params {
            extra_workgroups: 5,
            ..Params::once(Rule::All, 1)
        };
        let counts = check_one_pass(&device, &queue, &kernel, &inputs, spare);
        assert!(counts[0].requested > 0);
    }
}

/// `batch` with every mesh's claim and edit scratch moved `gap` words
/// further in, so the first `gap` words of both scratch buffers belong to
/// no mesh.
fn with_scratch_gap(batch: &FlatBatch, gap: u32) -> FlatBatch {
    let mut out = batch.clone();
    for (m, d) in out.descs.iter_mut().enumerate() {
        d.claim_base += gap;
        d.edit_base += gap;
        let at = HEADER_WORDS + DESC_WORDS * m;
        out.words[at..at + DESC_WORDS].copy_from_slice(&d.words());
    }
    out.claim_words += gap;
    out.edit_words += gap;
    check_layout(&out.words, out.claim_words, out.edit_words).unwrap();
    out
}

/// The buffers a flip kernel may write.
#[derive(Clone, Debug, PartialEq)]
struct Written {
    mesh: Vec<u32>,
    claims: Vec<u32>,
    edits: Vec<u32>,
    valence: Vec<u32>,
}

impl Written {
    /// The buffers as `GpuBatch::upload` fills them with dirty scratch.
    fn uploaded(batch: &FlatBatch) -> Self {
        Self {
            mesh: batch.words.clone(),
            claims: vec![DIRTY; batch.claim_words.max(1) as usize],
            edits: vec![DIRTY; batch.edit_words.max(1) as usize],
            valence: vec![0; batch.positions.len().max(1)],
        }
    }

    fn read(device: &wgpu::Device, queue: &wgpu::Queue, gpu: &GpuBatch) -> Self {
        Self {
            mesh: read_words(device, queue, &gpu.mesh),
            claims: read_words(device, queue, &gpu.claims),
            edits: read_words(device, queue, &gpu.edits),
            valence: read_words(device, queue, &gpu.valence),
        }
    }
}

/// Runs one pass of `params` on `batch` from dirty scratch, expecting the
/// kernel to refuse the meshes in `refused`. Checks that every other mesh's
/// words, statuses and results match the model, and that no word outside
/// those meshes' rows and scratch changed in any buffer the kernel writes.
/// `batch.descs` must hold the true descriptors, whatever `batch.words`
/// holds. Failures name `label`.
fn check_pass_contained(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    kernel: &FlipKernel,
    label: &str,
    batch: &FlatBatch,
    params: Params,
    refused: &[usize],
) {
    // The GPU.
    let gpu = GpuBatch::upload(device, batch, DIRTY);
    gpu.run(device, queue, kernel, params);
    let before = Written::uploaded(batch);
    let after = Written::read(device, queue, &gpu);
    for (m, report) in gpu.validate(device, queue).iter().enumerate() {
        if !refused.contains(&m) {
            assert!(report.valid(), "{label}: mesh {m} {report:?}");
        }
    }

    // The model on the meshes that run; the refused ones stay as they were.
    let mut meshes = models(batch);
    let mut claims = vec![false; before.claims.len()];
    let mut edits = vec![false; before.edits.len()];
    let mut valence = vec![false; before.valence.len()];
    for (m, mesh) in meshes.iter_mut().enumerate() {
        if refused.contains(&m) {
            continue;
        }
        let d = &batch.descs[m];
        let mut wants = model_rule(params.rule);
        let (expected, c) = model::pass(
            mesh,
            &mut wants,
            params.seed,
            params.rounds,
            params.fan_limit,
        );
        assert_eq!(
            statuses(&after.edits, d),
            expected,
            "{label}: mesh {m} statuses"
        );
        assert_eq!(results(&after.edits, d).last, c, "{label}: mesh {m} counts");

        // The words this mesh may write.
        let allow = |mask: &mut [bool], start: u32, len: u64| {
            mask[start as usize..][..len as usize].fill(true);
        };
        allow(
            &mut claims,
            d.claim_base,
            flip_claim_words(d.vertex_capacity),
        );
        allow(&mut edits, d.edit_base, flip_edit_words(d.edge_capacity));
        allow(&mut valence, d.vertex_base, u64::from(d.vertex_count));
    }

    // The mesh buffer word for word; the scratch and valence words outside
    // what running meshes may write, unchanged.
    assert_eq!(
        after.mesh,
        expected_words(batch, &meshes),
        "{label}: mesh words"
    );
    let lists = [
        ("claims", &before.claims, &after.claims, &claims),
        ("edits", &before.edits, &after.edits, &edits),
        ("valence", &before.valence, &after.valence, &valence),
    ];
    for (name, before, after, allowed) in lists {
        let changed = (0..before.len()).find(|&i| !allowed[i] && before[i] != after[i]);
        assert_eq!(
            changed, None,
            "{label}: a {name} word outside every running mesh changed"
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_kernel_refuses_meshes_past_the_header_count() {
    // The kernel is told about two more meshes than the header holds; the
    // first words of each scratch buffer belong to no mesh.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let inputs = mixed();
    let batch = with_scratch_gap(&build(&inputs), FLIP_RESULT_WORDS);
    let params = Params {
        extra_meshes: 2,
        ..Params::once(Rule::Valence, 1)
    };
    for lanes in [1, 128] {
        let kernel = FlipKernel::new(&device, lanes);
        check_pass_contained(
            &device,
            &queue,
            &kernel,
            "extra meshes",
            &batch,
            params,
            &[],
        );
    }
}

/// A batch of three grids, the middle one with spare rows, for corrupting
/// the middle mesh's descriptor while its neighbours serve as canaries. The
/// first result block's worth of each scratch buffer belongs to no mesh, so
/// a stray result block is seen.
pub(super) fn canary_batch() -> FlatBatch {
    let inputs: Vec<Input> = [(6, [0; 3]), (5, [2, 3, 1]), (4, [0; 3])]
        .into_iter()
        .map(|(n, spare)| {
            let (positions, triangles) = fixtures::grid(n);
            Input {
                name: format!("grid {n}"),
                positions,
                triangles,
                spare,
            }
        })
        .collect();
    with_scratch_gap(&build(&inputs), FLIP_RESULT_WORDS)
}

/// One-word corruptions of `batch`'s header or of mesh 1's descriptor, each
/// with a name and the meshes the kernel must refuse. Each is wrong in
/// itself, not only by overlapping another mesh; several wrap in `u32` so
/// that a check written as `start + length <= limit` would pass them.
fn corruptions(batch: &FlatBatch) -> Vec<(String, usize, u32, Vec<usize>)> {
    let mut list = header_corruptions(batch);
    list.extend(
        descriptor_corruptions(batch, 1)
            .into_iter()
            .map(|(name, at, value)| (name.into(), at, value, vec![1])),
    );
    list
}

/// Corruptions that leave every mesh of `batch` refused, each a name and the
/// words to write: every header corruption that refuses all meshes, and each
/// descriptor corruption applied to every mesh at once.
pub(super) fn corruptions_refusing_all(batch: &FlatBatch) -> Vec<(String, Vec<(usize, u32)>)> {
    let every: Vec<usize> = (0..batch.descs.len()).collect();
    let mut list: Vec<(String, Vec<(usize, u32)>)> = header_corruptions(batch)
        .into_iter()
        .filter(|(_, _, _, refused)| *refused == every)
        .map(|(name, at, value, _)| (name, vec![(at, value)]))
        .collect();
    let per_mesh: Vec<_> = every
        .iter()
        .map(|&m| descriptor_corruptions(batch, m))
        .collect();
    for (i, &(name, _, _)) in per_mesh[0].iter().enumerate() {
        let writes = per_mesh.iter().map(|list| (list[i].1, list[i].2));
        list.push((format!("{name}, every mesh"), writes.collect()));
    }
    list
}

/// A start whose range of `len` words ends at word 10 after wrapping in
/// `u32`.
fn wrapping_start(len: u64) -> u32 {
    0u32.wrapping_sub(len as u32).wrapping_add(10)
}

/// One-word corruptions of `batch`'s header, each with a name and the meshes
/// the kernel must refuse.
fn header_corruptions(batch: &FlatBatch) -> Vec<(String, usize, u32, Vec<usize>)> {
    let total = batch.words.len() as u32;
    let all: Vec<usize> = (0..batch.descs.len()).collect();
    vec![
        // The header.
        ("magic".into(), 0, MESH_MAGIC ^ 1, all.clone()),
        ("version".into(), 1, MESH_LAYOUT_VERSION + 1, all.clone()),
        ("total past the buffer".into(), 2, total + 1, all.clone()),
        (
            "mesh count past the buffer".into(),
            3,
            0x1000_0000,
            all.clone(),
        ),
        ("mesh count short of mesh 2".into(), 3, 2, vec![2]),
        ("descriptor base in the header".into(), 4, 7, all.clone()),
        ("descriptor base past the end".into(), 4, total, all.clone()),
        (
            "descriptor stride".into(),
            5,
            DESC_WORDS as u32 - 1,
            all.clone(),
        ),
    ]
}

/// One-word corruptions of mesh `m`'s descriptor in `batch`, each a name,
/// the word to write and its value.
fn descriptor_corruptions(batch: &FlatBatch, m: usize) -> Vec<(&'static str, usize, u32)> {
    let d = batch.descs[m];
    let field = |f: usize| HEADER_WORDS + DESC_WORDS * m + f;
    let total = batch.words.len() as u32;
    let prefix = (HEADER_WORDS + DESC_WORDS * batch.descs.len()) as u32;
    let wrapping = wrapping_start;
    // A vertex capacity whose claim words wrap to at most two.
    let wrapping_vertices = (u32::MAX / 33 * 32..)
        .find(|&v| flip_claim_words(v) % (1 << 32) <= 2)
        .unwrap();
    let list = [
        // Counts and capacities.
        ("vertex count", 3, d.vertex_capacity + 1),
        ("edge count", 4, d.edge_capacity + 1),
        ("face count", 5, d.face_capacity + 1),
        ("edge capacity past the limit", 7, MAX_EDGE_CAPACITY + 1),
        ("vertex base wraps", 9, u32::MAX),
        ("edge base wraps", 10, u32::MAX),
        ("face base wraps", 11, u32::MAX),
        // Relations outside the buffer, in the prefix, wrapping, or
        // overlapping each other.
        ("EV in the header", 0, 0),
        ("EV in the descriptor table", 0, prefix - 1),
        ("FE past the end", 1, total),
        ("EF running past the end", 2, total - 1),
        ("EV wrapping", 0, wrapping(2 * u64::from(d.edge_capacity))),
        ("FE wrapping", 1, wrapping(3 * u64::from(d.face_capacity))),
        ("EF wrapping", 2, wrapping(2 * u64::from(d.edge_capacity))),
        ("FE inside EV", 1, d.ev + 1),
        ("EF on FE", 2, d.fe),
        ("VE past the end", 15, total),
        ("VE wrapping", 15, wrapping(u64::from(d.vertex_capacity))),
        ("VE inside EF", 15, d.ef + 1),
        ("EV on VE", 0, d.ve),
        // Scratch outside its buffer, or wrapping.
        ("claims past the end", 13, batch.claim_words),
        ("claims running past the end", 13, batch.claim_words - 1),
        (
            "claims wrapping",
            13,
            wrapping(flip_claim_words(d.vertex_capacity)),
        ),
        ("claim size wrapping", 6, wrapping_vertices),
        ("edits past the end", 14, batch.edit_words),
        (
            "statuses past the end",
            14,
            batch.edit_words - FLIP_RESULT_WORDS,
        ),
        (
            "edits wrapping",
            14,
            wrapping(flip_edit_words(d.edge_capacity)),
        ),
    ];
    // Both flip drivers run the topology validator on their outputs.
    // A corrupt claim base must fail even the validator's shorter live
    // range check so it can never alias another workgroup's claims.
    for &(name, index, value) in &list {
        if index == 13 {
            assert!(
                u64::from(value) + u64::from(d.vertex_count) > u64::from(batch.claim_words),
                "{name} could write another mesh's validation scratch"
            );
        }
    }
    list.into_iter()
        .map(|(name, f, value)| (name, field(f), value))
        .collect()
}

/// The first word that differs between buffer lists of equal shape, as the
/// buffer's name, the index and both values; `None` if every word matches.
fn first_change(
    before: &[(&'static str, &[u32])],
    after: &[(&'static str, &[u32])],
) -> Option<(&'static str, usize, u32, u32)> {
    before.iter().zip(after).find_map(|(&(name, b), &(_, a))| {
        assert_eq!(a.len(), b.len(), "{name}: length");
        (0..b.len())
            .find(|&i| a[i] != b[i])
            .map(|i| (name, i, b[i], a[i]))
    })
}

/// Named buffers borrowed as slices, for [`first_change`].
fn as_slices<'a>(buffers: &'a [(&'static str, Vec<u32>)]) -> Vec<(&'static str, &'a [u32])> {
    buffers.iter().map(|(n, w)| (*n, &w[..])).collect()
}

impl Written {
    fn buffers(&self) -> [(&'static str, &[u32]); 4] {
        [
            ("mesh", &self.mesh),
            ("claims", &self.claims),
            ("edits", &self.edits),
            ("valence", &self.valence),
        ]
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_kernel_refusing_every_mesh_writes_no_word() {
    // Every mesh refused, one workgroup past the header's count as well:
    // nothing at all may change, neighbours' unused rows and scratch
    // included.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let batch = canary_batch();
    let kernel = FlipKernel::new(&device, 64);
    let params = Params {
        extra_meshes: 1,
        ..Params::once(Rule::Valence, 3)
    };
    let corruptions = corruptions_refusing_all(&batch);
    for (name, writes) in &corruptions {
        let mut corrupt = batch.clone();
        writes
            .iter()
            .for_each(|&(at, value)| corrupt.words[at] = value);
        let gpu = GpuBatch::upload(&device, &corrupt, DIRTY);
        gpu.run(&device, &queue, &kernel, params);
        let (before, after) = (
            Written::uploaded(&corrupt),
            Written::read(&device, &queue, &gpu),
        );
        // Validation ignores edit scratch. A refused flip can still have
        // valid topology, but must not have damaged it.
        for report in gpu.validate(&device, &queue) {
            assert!(!report.invalid_topology(), "{name} {report:?}");
        }
        assert_eq!(
            first_change(&before.buffers(), &after.buffers()),
            None,
            "{name}: (buffer, index, uploaded, read back)"
        );
    }
    assert!(corruptions.len() > 30);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_valence_rule_skips_endpoints_out_of_range() {
    // Only mesh 1 runs: its neighbours' vertex counts exceed their
    // capacities, so they are refused and their valence rows must stay zero.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let mut batch = canary_batch();
    let (d, next) = (batch.descs[1], batch.descs[2]);
    for m in [0, 2] {
        batch.words[HEADER_WORDS + DESC_WORDS * m + 3] = batch.descs[m].vertex_capacity + 1;
    }
    assert!(d.vertex_capacity > d.vertex_count);
    let kernel = FlipKernel::new(&device, 64);
    let params = Params::once(Rule::Valence, 3);

    // One end of edge 0 at the vertex count (a spare row of mesh 1), at the
    // first row of mesh 2, or INVALID (which wraps to mesh 0's last row).
    let values = [
        ("the vertex count", d.vertex_count),
        ("the next mesh's rows", next.vertex_base - d.vertex_base),
        ("INVALID", INVALID),
    ];
    for (what, value) in values {
        for end in 0..2 {
            let mut corrupt = batch.clone();
            corrupt.words[d.ev as usize + end] = value;
            let gpu = GpuBatch::upload(&device, &corrupt, DIRTY);
            gpu.run(&device, &queue, &kernel, params);
            let (before, after) = (
                Written::uploaded(&corrupt),
                Written::read(&device, &queue, &gpu),
            );
            assert!(gpu.validate(&device, &queue)[1].invalid_topology());

            // Mesh 1 may write its own relations, scratch and live valence
            // rows; nothing else may change.
            let mut mesh = vec![false; before.mesh.len()];
            let mut claims = vec![false; before.claims.len()];
            let mut edits = vec![false; before.edits.len()];
            let mut valence = vec![false; before.valence.len()];
            let allow = |mask: &mut [bool], start: u32, len: u64| {
                mask[start as usize..][..len as usize].fill(true);
            };
            let (vcap, ecap, fcap) = (
                u64::from(d.vertex_capacity),
                u64::from(d.edge_capacity),
                u64::from(d.face_capacity),
            );
            allow(&mut mesh, d.ev, 2 * ecap);
            allow(&mut mesh, d.fe, 3 * fcap);
            allow(&mut mesh, d.ef, 2 * ecap);
            allow(&mut mesh, d.ve, vcap);
            allow(
                &mut claims,
                d.claim_base,
                flip_claim_words(d.vertex_capacity),
            );
            allow(&mut edits, d.edit_base, flip_edit_words(d.edge_capacity));
            allow(&mut valence, d.vertex_base, u64::from(d.vertex_count));
            let lists = [
                ("mesh", &before.mesh, &after.mesh, &mesh),
                ("claims", &before.claims, &after.claims, &claims),
                ("edits", &before.edits, &after.edits, &edits),
                ("valence", &before.valence, &after.valence, &valence),
            ];
            for (name, before, after, allowed) in lists {
                let changed = (0..before.len())
                    .find(|&i| !allowed[i] && before[i] != after[i])
                    .map(|i| (i, before[i], after[i]));
                assert_eq!(
                    changed, None,
                    "end {end} at {what}: a {name} word outside mesh 1 changed (index, before, after)"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_kernel_refuses_a_corrupt_descriptor_and_writes_nothing() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let batch = canary_batch();
    let kernel = FlipKernel::new(&device, 64);
    let corruptions = corruptions(&batch);
    for (name, at, value, refused) in &corruptions {
        let mut corrupt = batch.clone();
        corrupt.words[*at] = *value;
        println!("{name}: refuses {refused:?}");
        let params = Params::once(Rule::Valence, 3);
        check_pass_contained(&device, &queue, &kernel, name, &corrupt, params, refused);
    }
    assert!(corruptions.len() > 25);
}

/// Two interior vertices, 0 and 1, joined by the edge 0 -> 1, whose
/// opposite corners 2 and 3 lie on the boundary with vertices 4 and 5: six
/// faces and a boundary of four edges.
fn two_interior_vertices() -> Input {
    Input {
        name: "two interior vertices".into(),
        positions: vec![
            [-0.5, 0., 0.],
            [0.5, 0., 0.],
            [0., 1., 0.],
            [0., -1., 0.],
            [2., 0., 0.],
            [-2., 0., 0.],
        ],
        triangles: vec![
            [0, 1, 2],
            [1, 0, 3],
            [1, 4, 2],
            [3, 4, 1],
            [0, 2, 5],
            [0, 5, 3],
        ],
        spare: [0; 3],
    }
}

/// The edge of `r` joining `u` and `v`, in either order.
fn edge_between(r: &MeshRelations, u: u32, v: u32) -> u32 {
    (0..r.edge_count())
        .find(|&e| {
            let ends = [r.ev[2 * e], r.ev[2 * e + 1]];
            ends == [u, v] || ends == [v, u]
        })
        .unwrap() as u32
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_flip_repairs_every_interior_entry_naming_its_edge() {
    // Both interior vertices name edge 0 -> 1, and the seed is one under
    // which the model flips it.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let inputs = [two_interior_vertices()];
    let mut batch = build(&inputs);
    let d = batch.descs[0];
    let before = batch.relations(&batch.words, 0);
    let ab = edge_between(&before, 0, 1);
    assert_eq!(before.ev[2 * ab as usize..][..2], [0, 1]);
    batch.words[d.ve as usize] = ab << 1;
    batch.words[d.ve as usize + 1] = ab << 1 | 1;
    batch.relations(&batch.words, 0).check().unwrap();
    let seed = (0..)
        .find(|&seed| {
            let (statuses, _) = model::pass(
                &mut models(&batch)[0],
                &mut |_, _| true,
                seed,
                u32::MAX,
                4096,
            );
            statuses[ab as usize] == model::FLIPPED
        })
        .unwrap();

    // The GPU matches the model, and each entry moved to the outer edge
    // that starts at its vertex: 0 -> 3 and 1 -> 2.
    for lanes in [1, 64] {
        let kernel = FlipKernel::new(&device, lanes);
        let params = Params::once(Rule::All, seed);
        let (_, words) = check_one_pass_on(&device, &queue, &kernel, &inputs, &batch, params);
        let after = batch.relations(&words, 0);
        let start = |word: u32| after.ev[(2 * (word >> 1) + (word & 1)) as usize];
        let far = |word: u32| after.ev[(2 * (word >> 1) + 1 - (word & 1)) as usize];
        assert_eq!(after.ev[2 * ab as usize..][..2], [2, 3], "{lanes} lanes");
        assert_eq!(
            (start(after.ve[0]), far(after.ve[0])),
            (0, 3),
            "{lanes} lanes"
        );
        assert_eq!(
            (start(after.ve[1]), far(after.ve[1])),
            (1, 2),
            "{lanes} lanes"
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_flips_keep_boundary_entries_and_repair_interior_ones() {
    // One pass flipping every edge it can, on meshes with and without
    // boundaries.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let inputs = mixed();
    let batch = build(&inputs);
    let kernel = FlipKernel::new(&device, 128);
    let params = Params::once(Rule::All, 5);
    let (_, words) = check_one_pass_on(&device, &queue, &kernel, &inputs, &batch, params);

    // Boundary vertices keep their entries, even next to a flipped edge;
    // some interior entries named a flipped edge and were moved.
    let (mut boundary_ends, mut repaired) = (0, 0);
    for (m, input) in inputs.iter().enumerate() {
        let before = batch.relations(&batch.words, m);
        let after = batch.relations(&words, m);
        let mut boundary = vec![false; before.ve.len()];
        for e in 0..before.edge_count() {
            if before.ef[2 * e] == INVALID || before.ef[2 * e + 1] == INVALID {
                boundary[before.ev[2 * e] as usize] = true;
                boundary[before.ev[2 * e + 1] as usize] = true;
            }
        }
        for e in 0..before.edge_count() {
            if before.ev[2 * e..][..2] != after.ev[2 * e..][..2] {
                let ends = [before.ev[2 * e] as usize, before.ev[2 * e + 1] as usize];
                boundary_ends += ends.iter().filter(|&&v| boundary[v]).count();
                repaired += ends
                    .iter()
                    .filter(|&&v| before.ve[v] >> 1 == e as u32)
                    .count();
            }
        }
        for v in (0..before.ve.len()).filter(|&v| boundary[v]) {
            assert_eq!(after.ve[v], before.ve[v], "{}: vertex {v}", input.name);
        }
    }
    println!("{boundary_ends} boundary ends of flipped edges, {repaired} entries repaired");
    assert!(boundary_ends > 0 && repaired > 0);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_batch_handles_a_mesh_over_65535_edges() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let (positions, triangles) = fixtures::grid(200);
    let (small_p, small_t) = fixtures::grid(5);
    let inputs = [
        Input {
            name: "grid 5".into(),
            positions: small_p,
            triangles: small_t,
            spare: [0; 3],
        },
        Input {
            name: "grid 200".into(),
            positions,
            triangles,
            spare: [0; 3],
        },
    ];
    assert!(build(&inputs).descs[1].edge_count > 65_535);
    for lanes in [128, 256] {
        let kernel = FlipKernel::new(&device, lanes);
        let counts = check_one_pass(
            &device,
            &queue,
            &kernel,
            &inputs,
            Params::once(Rule::All, 5),
        );
        println!("{lanes} lanes: grid 200 {:?}", counts[1]);
        assert!(counts[1].flipped > 1000);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_attribute_path_matches_and_checks_catch_a_missed_relation() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let kernel = FlipKernel::from_wgsl(&device, &compile("flat_flip_fault"), 128);
    let inputs = mixed();

    // Without the fault, applying one flip at a time matches the model.
    check_one_pass(
        &device,
        &queue,
        &kernel,
        &inputs,
        Params::once(Rule::All, 3),
    );

    // With it, every mesh that flipped anything fails the relation check.
    let batch = build(&inputs);
    let gpu = GpuBatch::upload(&device, &batch, DIRTY);
    gpu.run(
        &device,
        &queue,
        &kernel,
        Params {
            fault: true,
            ..Params::once(Rule::All, 3)
        },
    );
    let words = read_words(&device, &queue, &gpu.mesh);
    let edits = read_words(&device, &queue, &gpu.edits);
    let reports = gpu.validate(&device, &queue);
    let mut caught = 0;
    for (m, d) in batch.descs.iter().enumerate() {
        let fault = batch.relations(&words, m).check();
        if results(&edits, d).last.flipped > 0 {
            assert!(reports[m].invalid_topology(), "mesh {m} {:?}", reports[m]);
            let fault = fault.unwrap_err();
            assert!(fault.contains("EF slot"), "{fault}");
            caught += 1;
        } else {
            assert!(reports[m].valid());
            fault.unwrap();
        }
    }
    assert!(caught >= 5);
}

/// Settles every mesh of `batch` on the CPU with `params`' rule, seed,
/// rounds and fan limit, for at most `max_passes` passes each.
fn model_settle(
    batch: &FlatBatch,
    params: Params,
    max_passes: u32,
) -> (Vec<Mesh>, Vec<model::Settle>) {
    let mut meshes = models(batch);
    let settles = meshes
        .iter_mut()
        .map(|mesh| {
            let mut wants = model_rule(params.rule);
            model::settle(
                mesh,
                &mut wants,
                params.seed,
                params.rounds,
                params.fan_limit,
                max_passes,
            )
        })
        .collect();
    (meshes, settles)
}

/// Checks that every mesh read back in `words` is valid.
fn check_valid(batch: &FlatBatch, inputs: &[Input], words: &[u32]) {
    let descs =
        super::packed::validate_packed(words, batch.claim_words, batch.edit_words, &[]).unwrap();
    assert_eq!(descs, batch.descs);
    for (m, input) in inputs.iter().enumerate() {
        let r = batch.relations(words, m);
        r.check().unwrap_or_else(|e| panic!("{}: {e}", input.name));
        check_edited(&input.triangles, input.positions.len(), &r.triangles())
            .unwrap_or_else(|e| panic!("{}: {e}", input.name));
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_settle_in_one_dispatch_matches_the_model() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let inputs = mixed();
    let batch = build(&inputs);
    for lanes in [128, 256] {
        let kernel = FlipKernel::new(&device, lanes);
        for rounds in [1, 3, u32::MAX] {
            // One dispatch of up to 500 passes, from dirty scratch.
            let params = Params {
                rounds,
                passes: 500,
                ..Params::once(Rule::Valence, 11)
            };
            let gpu = GpuBatch::upload(&device, &batch, DIRTY);
            gpu.run(&device, &queue, &kernel, params);
            let words = read_words(&device, &queue, &gpu.mesh);
            let edits = read_words(&device, &queue, &gpu.edits);

            // The same passes, flips, counts and final mesh as the model.
            let (meshes, settles) = model_settle(&batch, params, params.passes);
            assert_eq!(words, expected_words(&batch, &meshes));
            for (m, (d, s)) in batch.descs.iter().zip(&settles).enumerate() {
                let r = results(&edits, d);
                let name = &inputs[m].name;
                assert!(s.last.settled(), "{name}: the model did not settle");
                assert_eq!(
                    (r.passes, r.flips_total, r.last),
                    (s.passes, s.flips_total, s.last),
                    "{name}"
                );
                assert!(r.settled, "{name}");
                assert_eq!(r.converged, s.last.requested == 0, "{name}");
            }
            check_valid(&batch, &inputs, &words);
            gpu.assert_valid(&device, &queue);

            // Meshes in one batch finish after different numbers of passes.
            let passes: Vec<u32> = settles.iter().map(|s| s.passes).collect();
            println!("{lanes} lanes, {rounds} rounds: passes {passes:?}");
            assert!(passes.iter().max() > passes.iter().min());
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_recorded_one_round_dispatches_settle_like_the_model() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let inputs = mixed();
    let batch = build(&inputs);
    let kernel = FlipKernel::new(&device, 128);

    // One pass of one round per dispatch: as many dispatches as the slowest
    // mesh needs passes, and ten more, recorded before any runs.
    let params = Params {
        rounds: 1,
        ..Params::once(Rule::Valence, 23)
    };
    let (meshes, settles) = model_settle(&batch, params, 10_000);
    let needed = settles.iter().map(|s| s.passes).max().unwrap();
    let gpu = GpuBatch::upload(&device, &batch, DIRTY);
    let mut encoder = device.create_command_encoder(&Default::default());
    for _ in 0..needed + 10 {
        gpu.encode(&device, &mut encoder, &kernel, params);
    }
    queue.submit([encoder.finish()]);

    // The extra dispatches changed nothing: the final mesh is the model's,
    // and every mesh's last dispatch settled without flipping.
    let words = read_words(&device, &queue, &gpu.mesh);
    let edits = read_words(&device, &queue, &gpu.edits);
    println!("{needed} dispatches needed, {} recorded", needed + 10);
    assert!(needed > 3);
    assert_eq!(words, expected_words(&batch, &meshes));
    for (m, d) in batch.descs.iter().enumerate() {
        let r = results(&edits, d);
        assert!(
            r.settled && r.flips_total == 0 && r.passes == 1,
            "{}: {r:?}",
            inputs[m].name
        );
        assert_eq!(r.last, settles[m].last, "{}", inputs[m].name);
    }
    check_valid(&batch, &inputs, &words);

    // The scratch, left as the last dispatch wrote it, serves a different
    // rule's batch, which still matches the model.
    let mut after = meshes.clone();
    gpu.run(&device, &queue, &kernel, Params::once(Rule::All, 4));
    let edits = read_words(&device, &queue, &gpu.edits);
    for (m, mesh) in after.iter_mut().enumerate() {
        let mut wants = model_rule(Rule::All);
        let (expected, counts) = model::pass(mesh, &mut wants, 4, u32::MAX, 4096);
        assert_eq!(
            statuses(&edits, &batch.descs[m]),
            expected,
            "{}",
            inputs[m].name
        );
        assert_eq!(
            results(&edits, &batch.descs[m]).last,
            counts,
            "{}",
            inputs[m].name
        );
    }
    assert_eq!(
        read_words(&device, &queue, &gpu.mesh),
        expected_words(&batch, &after)
    );
    gpu.assert_valid(&device, &queue);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_delaunay_settles_in_one_dispatch() {
    // The generated meshes sheared along x, so most of them need many flips.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let inputs: Vec<Input> = crate::test_support::bench_meshes::generated(2048)
        .into_iter()
        .map(|m| Input {
            name: format!("sheared {}", m.name),
            positions: m
                .positions
                .iter()
                .map(|&[x, y, z]| [x + 0.7 * y, y, z])
                .collect(),
            triangles: m.triangles,
            spare: [0; 3],
        })
        .collect();
    let batch = build(&inputs);
    for lanes in [128, 256] {
        let kernel = FlipKernel::new(&device, lanes);
        let gpu = GpuBatch::upload(&device, &batch, DIRTY);
        let params = Params {
            rounds: 64,
            passes: 256,
            ..Params::once(Rule::Delaunay, 7)
        };
        gpu.run(&device, &queue, &kernel, params);
        let words = read_words(&device, &queue, &gpu.mesh);
        let edits = read_words(&device, &queue, &gpu.edits);
        check_valid(&batch, &inputs, &words);
        gpu.assert_valid(&device, &queue);

        // Every mesh settled, and only edges that cannot flip still fail
        // the rule, judged by the CPU's arithmetic.
        for (m, d) in batch.descs.iter().enumerate() {
            let r = results(&edits, d);
            let triangles = batch.relations(&words, m).triangles();
            let left =
                super::validate::violations(&batch.positions[d.vertex_base as usize..], &triangles);
            println!("{lanes} lanes, {}: {r:?}, left {left:?}", inputs[m].name);
            assert!(r.settled && r.passes < params.passes, "{}", inputs[m].name);
            assert_eq!(left.total, left.blocked, "{}", inputs[m].name);
        }
    }
}

/// Writes the WGSL of the flat flip, query and validation kernels and the Nibe link
/// kernel for checking with Tint, to the directory named by
/// `MOPMESH_WGSL_EXPORT`, or to `flat-wgsl` in the build
/// script's output directory if it is unset, and prints the directory.
///
/// Run: `MOPMESH_WGSL_EXPORT=target/flat-wgsl cargo test --release --lib
/// flat_export_wgsl -- --ignored --nocapture`, then
/// `python3 /opt/nibe/tools/tint-check/check.py target/flat-wgsl` and
/// `tint --format wgsl -o /dev/null` on each file. Use a new or empty
/// directory.
#[test]
#[ignore = "writes files; run on request"]
fn flat_export_wgsl() {
    let dir = std::env::var_os("MOPMESH_WGSL_EXPORT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("OUT_DIR")).join("flat-wgsl"));
    std::fs::create_dir_all(&dir).unwrap();
    println!("flat WGSL written to {}", dir.display());
    let write = |file: &str, wgsl: &str| std::fs::write(dir.join(file), wgsl).unwrap();
    // Export the exact linked shaders, including each entry's build
    // features. Keep new packaged kernels in the Tint suite by default.
    let linked: &[(&str, &str)] = include!(concat!(env!("OUT_DIR"), "/runtime_shaders.rs"));
    for &(name, source) in linked {
        if name.starts_with("flat_") || name == "nibe_link.wgsl" {
            write(name, source);
        }
    }
    write("flat_flip_fault.wgsl", &compile("flat_flip_fault"));
    write(
        "flat_patch_faces.wgsl",
        &link_test_shader("flat_patch_faces"),
    );
    write("flat_consumer.wgsl", &link_test_shader("flat_consumer"));
    write("flat_retire.wgsl", &link_test_shader("flat_retire"));
    write("flat_collapse.wgsl", &link_test_shader("flat_collapse"));
    write("flat_select.wgsl", &link_test_shader("flat_select"));
    write("flat_qem.wgsl", &link_test_shader("flat_qem"));
    write("flat_endpoint.wgsl", &link_test_shader("flat_endpoint"));
    write("flat_projection.wgsl", &link_test_shader("flat_projection"));
    write("flat_contact.wgsl", &link_test_shader("flat_contact"));
    write("flat_cuts.wgsl", &link_test_shader("flat_cuts"));
    write(
        "flat_quad.wgsl",
        &link_test_features(
            "flat_quad",
            &[
                "ranked_ears",
                "boundary_order",
                "path_split",
                "deferred_quality",
                "packed_split",
            ],
        ),
    );
    write("flat_chords.wgsl", &link_test_shader("flat_chords"));
    write(
        "flat_chord_capture.wgsl",
        &link_test_shader("flat_chord_capture"),
    );
    write("flat_preview.wgsl", &link_test_shader("flat_preview"));
    write("flat_repair.wgsl", &link_test_shader("flat_repair"));
    write(
        "flat_repair_owners.wgsl",
        &link_test_features("flat_repair_owners", &["bench_owner_audit"]),
    );
    write("flat_packed_heads.wgsl", &packed_heads_shader());
    write("flat_tolerance.wgsl", &link_test_shader("flat_tolerance"));
    write("flat_field.wgsl", &link_test_shader("flat_field"));
    write(
        "flat_prepared_bench.wgsl",
        &link_test_shader("flat_prepared_bench"),
    );
    write("flat_remesh.wgsl", &link_test_shader("flat_remesh"));
    write(
        "flat_remesh_motion.wgsl",
        &link_test_shader("flat_remesh_motion"),
    );
    write(
        "flat_remesh_trial.wgsl",
        &link_test_shader("flat_remesh_trial"),
    );
    write("flat_greedy.wgsl", &link_test_shader("flat_greedy"));
    write("flat_compact.wgsl", &link_test_shader("flat_compact"));
    write("flat_priority.wgsl", &link_test_shader("flat_priority"));
    write("flat_grid.wgsl", &link_test_shader("flat_grid"));
    write(
        "flat_legalize_lanes.wgsl",
        &link_test_shader("flat_legalize_lanes"),
    );
    write("flat_fan_cache.wgsl", &link_test_shader("flat_fan_cache"));
    write("flat_height.wgsl", &link_test_shader("flat_height"));
    write(
        "flat_normal_jobs.wgsl",
        &link_test_shader("flat_normal_jobs"),
    );
    for (name, read_only) in [
        ("workgroup_counts", true),
        ("workgroup_smooth", true),
        ("workgroup_analysis", true),
        ("workgroup_relax", true),
        ("workgroup_projection", true),
        ("workgroup_prepared", false),
        ("workgroup_curves", false),
        ("workgroup_boolean", false),
        ("workgroup_fused", false),
        ("workgroup_retained", false),
        ("workgroup_indexed", false),
        ("workgroup_mesh_checks", false),
        ("workgroup_sign_comparison", false),
        ("workgroup_remeshing", true),
        ("workgroup_simplification", true),
        ("workgroup_curvature", true),
        ("workgroup_inspection", true),
        ("workgroup_components", true),
        ("workgroup_boundaries", true),
        ("workgroup_legalize", false),
        ("generated", false),
        ("contract", false),
        ("coarsen", false),
        ("simplify", false),
        ("patch_pair", false),
        ("patch_junction", false),
        ("patch_junction_edit", false),
        ("patch_junction_consume", false),
        ("workgroup", false),
        ("insert", false),
        ("split", false),
        ("recover", false),
        ("heightfield", false),
    ] {
        write(
            &format!("{name}.wgsl"),
            &super::query_tests::link_example(name, read_only),
        );
    }
    write("flat_query.wgsl", &super::query::QueryKernel::wgsl());
    write("flat_measure.wgsl", &super::bench::wgsl());
}

/// Links a test shader as a downstream crate would:
/// against MOPMesh and both shader dependencies.
pub(crate) fn link_test_shader(name: &str) -> String {
    link_test_features(name, &[])
}

fn packed_heads_shader() -> String {
    link_test_features(
        "flat_packed_heads",
        &[
            "deferred_quality",
            "local_links",
            "compact_link_heads",
            "bench_packed_heads",
            "bench_head_probe",
            "wide_split",
        ],
    )
}

#[test]
fn packed_heads_link_and_validate() {
    let module = naga::front::wgsl::parse_str(&packed_heads_shader()).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
}

#[test]
fn repair_owners_link_and_validate() {
    for flags in [
        &[][..],
        &["subgroups"][..],
        &["subgroups", "bench_shared_masks"][..],
        &["bench_owner_table"][..],
        &["subgroups", "bench_owner_table"][..],
    ] {
        for audit in [false, true] {
            let mut opts = flags.to_vec();
            if audit {
                opts.push("bench_owner_audit");
            }
            let source = link_test_features("flat_repair_owners", &opts);
            let module = naga::front::wgsl::parse_str(&source).unwrap();
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::SUBGROUP,
            )
            .validate(&module)
            .unwrap();
        }
    }
}

#[test]
fn chord_subgroups_link_and_validate() {
    for flags in [
        &["subgroups"][..],
        &["subgroups", "bench_queue", "bench_sign_audit"][..],
    ] {
        let source = link_test_features("flat_chords", flags);
        assert!(source.contains("subgroupBallot("));
        let module = naga::front::wgsl::parse_str(&source).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::SUBGROUP,
        )
        .validate(&module)
        .unwrap();
    }
}

fn link_test_features(name: &str, flags: &[&str]) -> String {
    let mut resolver = wesl::resolver::StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shaders"
    ));
    for package in crate::shader_packages() {
        resolver.add_package(package);
    }
    let mut compiler = wesl::Compiler::default();
    for &flag in flags {
        compiler.options.features.set(flag, true);
    }
    // Export portable variants. The Metal tests additionally cover
    // native narrow storage and half-precision arithmetic.
    if name == "flat_chord_capture" {
        for f in [
            "wide_split",
            "path_split",
            "deferred_quality",
            "bench_paths_only",
            "bench_chord_capture",
        ] {
            compiler.options.features.set(f, true);
        }
    }
    if name == "flat_preview" {
        for f in [
            "bench_packed_preview",
            "bench_integer_visibility",
            "bench_gap_check",
            "path_split",
        ] {
            compiler.options.features.set(f, true);
        }
    }
    if name == "flat_repair" {
        compiler.options.features.set("bench_membership", true);
    }
    if matches!(
        name,
        "flat_normal_jobs" | "flat_fan_cache" | "flat_prepared_bench"
    ) {
        compiler.options.features.set("mesh_read_only", true);
    }
    compiler
        .with_resolver(resolver)
        .compile_module(&format!("package::{name}").parse().unwrap())
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .to_string()
}

/// Whether the consumer test locks mesh-local vertex `v`.
fn consumer_locked(v: u32) -> bool {
    v % 7 == 3
}

/// Whether the consumer test sets the request bit of the edge at
/// `global_edge`, an index into the caller's per-edge arrays.
fn consumer_wanted(global_edge: u32) -> bool {
    model::lowbias32(3 * global_edge + 1) & 1 == 1
}

/// The consumer's rule on mesh `d`, for the model.
fn consumer_rule(d: MeshDesc) -> impl FnMut(&Mesh, &model::Quad) -> bool {
    move |_: &Mesh, q: &model::Quad| {
        consumer_wanted(d.edge_base + q.edge) && !consumer_locked(q.c) && !consumer_locked(q.d)
    }
}

/// The consumer kernel's storage buffers, in its binding order.
#[derive(Clone, Debug)]
struct ConsumerBuffers {
    mesh: Vec<u32>,
    claims: Vec<u32>,
    edits: Vec<u32>,
    positions: Vec<[f32; 4]>,
    requests: Vec<u32>,
    corner_uv: Vec<[f32; 2]>,
    flips: Vec<u32>,
    valence: Vec<u32>,
}

impl ConsumerBuffers {
    /// `batch` with dirty scratch, locked vertices, request bits, corner
    /// values equal to their vertex's (x, y), zero flip counts, and
    /// valences, all at the meshes' bases. `batch.descs` must hold the true
    /// descriptors, whatever `batch.words` holds.
    fn new(batch: &FlatBatch) -> Self {
        // Per-vertex and per-corner values.
        let mut positions = batch.positions.clone();
        let mut corner_uv = Vec::new();
        let mut valence = vec![0u32; positions.len()];
        for (m, d) in batch.descs.iter().enumerate() {
            let base = d.vertex_base as usize;
            for v in 0..d.vertex_count {
                positions[base + v as usize][3] = if consumer_locked(v) { 0. } else { 1. };
            }
            corner_uv.resize(3 * d.face_base as usize, [0f32; 2]);
            let r = batch.relations(&batch.words, m);
            for t in r.triangles() {
                corner_uv.extend(t.map(|v| {
                    [
                        positions[base + v as usize][0],
                        positions[base + v as usize][1],
                    ]
                }));
            }
            r.ev.iter().for_each(|&v| valence[base + v as usize] += 1);
        }

        // Per-edge request bits and flip counts.
        let last = batch.descs.last().unwrap();
        let edge_rows = (last.edge_base + last.edge_capacity) as usize;
        corner_uv.resize(3 * (last.face_base + last.face_capacity) as usize, [0.; 2]);
        let mut requests = vec![0u32; edge_rows.div_ceil(32)];
        for e in 0..edge_rows as u32 {
            if consumer_wanted(e) {
                requests[e as usize / 32] |= 1 << (e % 32);
            }
        }
        Self {
            mesh: batch.words.clone(),
            claims: vec![DIRTY; batch.claim_words as usize],
            edits: vec![DIRTY; batch.edit_words as usize],
            positions,
            requests,
            corner_uv,
            flips: vec![0; edge_rows],
            valence,
        }
    }
}

/// The consumer's pipeline at 128 lanes.
fn consumer_pipeline(device: &wgpu::Device) -> wgpu::ComputePipeline {
    use workgroup::config::WorkgroupConfig;
    let wgsl = link_test_shader("flat_consumer");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("flat consumer"),
        source: wgpu::ShaderSource::Wgsl(wgsl.as_str().into()),
    });
    let constants = super::WorkgroupConstants::new(WorkgroupConfig::linear(128));
    crate::compute::compute_pipeline_with(
        device,
        "flat consumer",
        &module,
        "flip",
        None,
        crate::geometry_pipeline_options(&constants.as_wgpu()),
    )
}

/// Dispatches `workgroups` workgroups of the consumer on `input`, with seed 9
/// and 1000 rounds, and returns the buffers read back.
fn run_consumer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline: &wgpu::ComputePipeline,
    input: &ConsumerBuffers,
    workgroups: u32,
    edited: impl Fn(usize) -> bool,
) -> ConsumerBuffers {
    use wgpu::util::DeviceExt;

    // Buffers, bound in the consumer's order.
    let storage = |contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("flat consumer"),
            contents,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    };
    let buffers = [
        storage(bytemuck::cast_slice(&input.mesh)),
        storage(bytemuck::cast_slice(&input.claims)),
        storage(bytemuck::cast_slice(&input.edits)),
        storage(bytemuck::cast_slice(&input.positions)),
        storage(bytemuck::cast_slice(&input.requests)),
        storage(bytemuck::cast_slice(&input.corner_uv)),
        storage(bytemuck::cast_slice(&input.flips)),
        storage(bytemuck::cast_slice(&input.valence)),
    ];
    let settings = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("flat consumer settings"),
        contents: bytemuck::cast_slice(&[9u32, 1000]),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    // One dispatch.
    let mut bound: Vec<&wgpu::Buffer> = buffers.iter().collect();
    bound.push(&settings);
    let bindings = crate::compute::bind_buffers(
        device,
        "flat consumer",
        &pipeline.get_bind_group_layout(0),
        &bound,
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    crate::compute::dispatch(
        &mut encoder,
        "flat consumer",
        pipeline,
        &bindings,
        workgroups,
    );
    queue.submit([encoder.finish()]);

    // Read back.
    let read = |i: usize| read_words(device, queue, &buffers[i]);
    let after = ConsumerBuffers {
        mesh: read(0),
        claims: read(1),
        edits: read(2),
        positions: bytemuck::cast_slice(&read(3)).to_vec(),
        requests: read(4),
        corner_uv: bytemuck::cast_slice(&read(5)).to_vec(),
        flips: read(6),
        valence: read(7),
    };
    // Keep the claim readback above intact for the containment check.
    let validator = super::validation::Validator::new(
        device,
        64,
        &buffers[0],
        &buffers[1],
        workgroups as usize,
    );
    for (m, report) in validator.run(device, queue).iter().enumerate() {
        assert!(!report.invalid_topology(), "consumer mesh {m}: {report:?}");
        if edited(m) {
            assert!(report.valid(), "consumer mesh {m}: {report:?}");
        }
    }
    after
}

impl ConsumerBuffers {
    /// The buffers the consumer may write, corner values as raw words.
    fn writable(&self) -> [(&'static str, Vec<u32>); 6] {
        [
            ("mesh", self.mesh.clone()),
            ("claims", self.claims.clone()),
            ("edits", self.edits.clone()),
            ("corners", bytemuck::cast_slice(&self.corner_uv).to_vec()),
            ("flips", self.flips.clone()),
            ("valence", self.valence.clone()),
        ]
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_consumer_refusing_every_mesh_writes_no_word() {
    // Every mesh refused, one workgroup past the header's count as well:
    // nothing at all may change, neighbours' corner values, flip counts and
    // scratch included.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let pipeline = consumer_pipeline(&device);
    let batch = canary_batch();
    let corruptions = corruptions_refusing_all(&batch);
    for (name, writes) in &corruptions {
        let mut corrupt = batch.clone();
        writes
            .iter()
            .for_each(|&(at, value)| corrupt.words[at] = value);
        let before = ConsumerBuffers::new(&corrupt);
        let workgroups = batch.descs.len() as u32 + 1;
        let after = run_consumer(&device, &queue, &pipeline, &before, workgroups, |_| false);
        let (before, after) = (before.writable(), after.writable());
        assert_eq!(
            first_change(&as_slices(&before), &as_slices(&after)),
            None,
            "{name}: (buffer, index, uploaded, read back)"
        );
    }
    assert!(corruptions.len() > 30);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_consumer_refuses_a_corrupt_descriptor_and_writes_nothing() {
    // One workgroup more than the header has meshes, every time.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let pipeline = consumer_pipeline(&device);
    let batch = canary_batch();
    for (name, at, value, refused) in corruptions(&batch) {
        let mut corrupt = batch.clone();
        corrupt.words[at] = value;
        let before = ConsumerBuffers::new(&corrupt);
        let workgroups = batch.descs.len() as u32 + 1;
        let after = run_consumer(&device, &queue, &pipeline, &before, workgroups, |m| {
            m < batch.descs.len() && !refused.contains(&m)
        });

        // The meshes that run match the model; mark what they may write.
        let mut meshes = models(&corrupt);
        let mut claims = vec![false; before.claims.len()];
        let mut edits = vec![false; before.edits.len()];
        let mut corners = vec![false; before.corner_uv.len()];
        let mut flips = vec![false; before.flips.len()];
        let mut valence = vec![false; before.valence.len()];
        for (m, mesh) in meshes.iter_mut().enumerate() {
            if refused.contains(&m) {
                continue;
            }
            let d = batch.descs[m];
            let (expected, _) = model::pass(mesh, &mut consumer_rule(d), 9, 1000, 4096);
            assert_eq!(statuses(&after.edits, &d), expected, "{name}: mesh {m}");
            let allow = |mask: &mut [bool], start: u32, len: u64| {
                mask[start as usize..][..len as usize].fill(true);
            };
            allow(
                &mut claims,
                d.claim_base,
                flip_claim_words(d.vertex_capacity),
            );
            allow(&mut edits, d.edit_base, flip_edit_words(d.edge_capacity));
            allow(&mut corners, 3 * d.face_base, 3 * u64::from(d.face_count));
            allow(&mut flips, d.edge_base, u64::from(d.edge_count));
            allow(&mut valence, d.vertex_base, u64::from(d.vertex_count));
        }

        // Nothing else changed.
        assert_eq!(after.mesh, expected_words(&corrupt, &meshes), "{name}");
        let bits = |uv: &[[f32; 2]]| -> Vec<u32> { bytemuck::cast_slice(uv).to_vec() };
        let corner_words: Vec<bool> = corners.iter().flat_map(|&c| [c, c]).collect();
        let lists = [
            ("claims", before.claims, after.claims, claims),
            ("edits", before.edits, after.edits, edits),
            (
                "corners",
                bits(&before.corner_uv),
                bits(&after.corner_uv),
                corner_words,
            ),
            ("flips", before.flips, after.flips, flips),
            ("valence", before.valence, after.valence, valence),
        ];
        for (buffer, before, after, allowed) in lists {
            let changed: Vec<(usize, u32, u32)> = (0..before.len())
                .filter(|&i| !allowed[i] && before[i] != after[i])
                .map(|i| (i, before[i], after[i]))
                .collect();
            assert_eq!(
                changed,
                [],
                "{name}: {buffer} words outside every running mesh changed (index, before, after)"
            );
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_consumer_flips_with_its_own_rule_and_attributes() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let mut inputs = mixed();
    inputs.retain(|i| i.name != "grid 65");
    let batch = build(&inputs);
    let before = ConsumerBuffers::new(&batch);
    let positions = &before.positions;
    let pipeline = consumer_pipeline(&device);
    let after = run_consumer(
        &device,
        &queue,
        &pipeline,
        &before,
        batch.descs.len() as u32,
        |_| true,
    );
    let (words, edits, uv, flips, got_valence) = (
        &after.mesh,
        &after.edits,
        &after.corner_uv,
        &after.flips,
        &after.valence,
    );

    // The mesh and statuses match the model with the same rule.
    let mut meshes = models(&batch);
    let mut flipped = 0;
    for (m, mesh) in meshes.iter_mut().enumerate() {
        let d = batch.descs[m];
        let (expected, counts) = model::pass(mesh, &mut consumer_rule(d), 9, 1000, 4096);
        assert_eq!(statuses(edits, &d), expected, "{}", inputs[m].name);
        flipped += counts.flipped;

        // Each flipped edge counted once and no other.
        for (e, &s) in expected.iter().enumerate() {
            assert_eq!(
                flips[d.edge_base as usize + e],
                u32::from(s == model::FLIPPED)
            );
        }
    }
    assert_eq!(*words, expected_words(&batch, &meshes));
    check_valid(&batch, &inputs, words);
    println!("flat consumer: {flipped} flips");
    assert!(flipped > 50);

    // Every corner holds its own vertex's value, and every valence is the
    // edited mesh's.
    for (m, d) in batch.descs.iter().enumerate() {
        let base = d.vertex_base as usize;
        let r = batch.relations(words, m);
        let mut counted = vec![0u32; d.vertex_count as usize];
        r.ev.iter().for_each(|&v| counted[v as usize] += 1);
        assert_eq!(
            &got_valence[base..][..counted.len()],
            &counted[..],
            "{}",
            inputs[m].name
        );
        for (f, t) in r.triangles().iter().enumerate() {
            for (k, &v) in t.iter().enumerate() {
                let p = positions[base + v as usize];
                assert_eq!(
                    uv[3 * (d.face_base as usize + f) + k],
                    [p[0], p[1]],
                    "{} face {f}",
                    inputs[m].name
                );
            }
        }
    }
}

mod priority;
