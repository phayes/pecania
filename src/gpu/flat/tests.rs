//! GPU tests of the flat flip kernel against the CPU model and the
//! validator.
use super::kernel::{FlipKernel, GpuBatch, Params, Rule, compile, read_words, results, statuses};
use super::layout::{FlatBatch, MeshInput, MeshRelations};
use super::model::{self, Mesh, PassCounts};
use super::validate::check_edited;
use crate::gpu::test_support::{self, fixtures};

/// Garbage that kernels must not read from scratch.
const DIRTY: u32 = 0xdead_beef;

/// A test input: positions, triangles and spare rows.
struct Input {
    name: String,
    positions: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    spare: [u32; 3],
}

/// Every valid fixture (grids, a hole, a tetrahedron, an empty mesh, two
/// components, a collinear triangle, a 129-face fan, a 65 x 65 grid), the
/// generated benchmark meshes at about 512 faces (a sphere with high-valence
/// poles, a torus, an irregular grid), and a grid with spare rows.
fn mixed() -> Vec<Input> {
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
        crate::gpu::bench_meshes::generated(512)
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
    inputs
}

fn build(inputs: &[Input]) -> FlatBatch {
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
fn models(batch: &FlatBatch) -> Vec<Mesh> {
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
    // The GPU, from dirty scratch.
    let batch = build(inputs);
    let gpu = GpuBatch::upload(device, &batch, DIRTY);
    gpu.run(device, queue, kernel, params);
    let words = read_words(device, queue, &gpu.mesh);
    let edits = read_words(device, queue, &gpu.edits);

    // The model, mesh by mesh.
    let mut meshes = models(&batch);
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
    assert_eq!(words, expected_words(&batch, &meshes));
    for (m, input) in inputs.iter().enumerate() {
        let r: MeshRelations = batch.relations(&words, m);
        r.check().unwrap_or_else(|e| panic!("{}: {e}", input.name));
        check_edited(&input.triangles, input.positions.len(), &r.triangles())
            .unwrap_or_else(|e| panic!("{}: {e}", input.name));
    }
    counts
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
    }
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
    let mut caught = 0;
    for (m, d) in batch.descs.iter().enumerate() {
        let fault = batch.relations(&words, m).check();
        if results(&edits, d).last.flipped > 0 {
            let fault = fault.unwrap_err();
            assert!(fault.contains("EF slot"), "{fault}");
            caught += 1;
        } else {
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
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_delaunay_settles_in_one_dispatch() {
    // The generated meshes sheared along x, so most of them need many flips.
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let inputs: Vec<Input> = crate::gpu::bench_meshes::generated(2048)
        .into_iter()
        .map(|m| Input {
            name: format!("sheared {}", m.name),
            positions: m.positions.iter().map(|&[x, y, z]| [x + 0.7 * y, y, z]).collect(),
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

/// Writes the WGSL of the flat flip kernels for checking with Tint, to the
/// directory named by `MOPMESH_WGSL_EXPORT`, or to `flat-wgsl` in the build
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
    write(
        "flat_flip.wgsl",
        include_str!(concat!(env!("OUT_DIR"), "/flat_flip.wgsl")),
    );
    write("flat_flip_fault.wgsl", &compile("flat_flip_fault"));
}
