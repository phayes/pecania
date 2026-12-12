//! Gate A. Time the actual validation kernel and the four reductions,
//! separately and together. Keep allocations, linking and readback out
//! of the timed passes. See docs/workgroup_gate_a.md for the protocol.
use super::kernel::{GpuBatch, compile_with, read_words};
use super::layout::{FlatBatch, MeshInput};
use super::query::{SUMMARY_WORDS, UNWRITTEN};
use super::spike_mesh;
use super::timing::PassTimer;
use super::validation::Validator;
use crate::test_support::bench_meshes::BenchMesh;
use crate::{compute as pipeline, test_support};
use wgpu::util::DeviceExt;
use workgroup::config::WorkgroupConfig;

pub(super) fn wgsl() -> String {
    compile_with(
        "flat_query",
        &[("mesh_read_only", true), ("bench_reductions", true)],
    )
}

struct Reductions {
    summary: wgpu::ComputePipeline,
    single: wgpu::ComputePipeline,
}

impl Reductions {
    fn new(device: &wgpu::Device, lanes: u32) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("measure flat reductions"),
            source: wgpu::ShaderSource::Wgsl(wgsl().into()),
        });
        let constants = super::WorkgroupConstants::new(WorkgroupConfig::linear(lanes));
        let entry = |name| {
            pipeline::compute_pipeline_with(
                device,
                "flat reductions",
                &module,
                name,
                None,
                wgpu::PipelineCompilationOptions {
                    constants: &constants.as_wgpu(),
                    ..Default::default()
                },
            )
        };
        Self {
            summary: entry("summary"),
            single: entry("measure"),
        }
    }

    /// Exercise every reduction on the same batch. Check the isolated
    /// results against the summary already tested against the CPU.
    fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batch: &FlatBatch,
        mesh: &wgpu::Buffer,
        mut measure: impl FnMut(&str, &wgpu::ComputePipeline, &wgpu::BindGroup),
    ) {
        let count = batch.descs.len();
        let upload = |label, words: &[u32], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(words),
                usage,
            })
        };
        let positions = upload(
            "positions",
            bytemuck::cast_slice(&batch.positions),
            wgpu::BufferUsages::STORAGE,
        );
        let mut reference = Vec::new();
        for (op, (name, range)) in [
            ("summary", 1..16),
            ("counts", 1..6),
            ("area", 7..8),
            ("bounds", 8..14),
            ("lengths", 14..16),
        ]
        .into_iter()
        .enumerate()
        {
            let kernel = if op == 0 { &self.summary } else { &self.single };
            let params = upload(
                "summary parameters",
                &[count as u32, op as u32, 0, 0],
                wgpu::BufferUsages::UNIFORM,
            );
            let output = upload(
                "summaries",
                &vec![UNWRITTEN; SUMMARY_WORDS * count],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let bindings = pipeline::bind_buffers_at(
                device,
                "measure",
                &kernel.get_bind_group_layout(0),
                &[(0, mesh), (1, &positions), (8, &params), (9, &output)],
            );
            measure(name, kernel, &bindings);
            let result = read_words(device, queue, &output);
            for (i, block) in result.as_chunks::<SUMMARY_WORDS>().0.iter().enumerate() {
                assert_eq!(block[0], 0, "{name} mesh {i} refused or exhausted scratch");
                if op != 0 {
                    let start = i * SUMMARY_WORDS;
                    assert_eq!(
                        &block[range.clone()],
                        &reference[start + range.start..start + range.end],
                        "{name} mesh {i}"
                    );
                }
            }
            if op == 0 {
                reference = result;
            }
        }
    }
}

fn packed(inputs: &[&BenchMesh]) -> FlatBatch {
    let meshes: Vec<_> = inputs
        .iter()
        .map(|m| MeshInput::new(&m.positions, &m.triangles))
        .collect();
    FlatBatch::build(&meshes).unwrap()
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_individual_reductions_match_summary() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let inputs = spike_mesh::inputs(512);
    let batch = packed(&inputs.iter().collect::<Vec<_>>());
    let gpu = GpuBatch::upload(&device, &batch, UNWRITTEN);
    let reductions = Reductions::new(&device, 128);
    reductions.run(
        &device,
        &queue,
        &batch,
        &gpu.mesh,
        |name, kernel, bindings| {
            let mut encoder = device.create_command_encoder(&Default::default());
            pipeline::dispatch(&mut encoder, name, kernel, bindings, inputs.len() as u32);
            queue.submit([encoder.finish()]);
        },
    );
}

#[test]
#[ignore = "benchmark; run in release with --ignored --nocapture"]
fn flat_validation_reductions_benchmark() {
    if std::env::var_os("MOPMESH_BENCH").is_none() {
        return;
    }
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))
    .unwrap();
    let info = adapter.get_info();
    println!(
        "{} {:?}, 9 calibrated samples after 2 warmups",
        info.name, info.backend
    );
    let timer = PassTimer::new(&device, &queue);
    let small = spike_mesh::inputs(128);
    let medium = spike_mesh::inputs(1024);
    let big = spike_mesh::inputs(8192);
    let mut skewed = vec![&small[0]; 64];
    skewed[63] = &big[1];
    let cases = [
        ("small", vec![&small[0]; 64]),
        ("medium", vec![&medium[0]; 64]),
        ("large", vec![&big[0]; 64]),
        ("poles", vec![&big[1]; 64]),
        ("one", vec![&big[1]]),
        ("skewed", skewed),
    ];
    println!("batch,meshes,faces,lanes,operation,min_us,median_us,max_us,faces_per_us,dispatches");
    for lanes in [128, 256] {
        let reductions = Reductions::new(&device, lanes);
        for (label, inputs) in &cases {
            let b = packed(inputs);
            let count = inputs.len();
            let faces: usize = inputs.iter().map(|m| m.triangles.len()).sum();
            let gpu = GpuBatch::upload(&device, &b, UNWRITTEN);
            let time = |name: &str, encode: &dyn Fn(&mut wgpu::CommandEncoder)| {
                let sample_us = |passes: u32| {
                    let sample = timer.sample(&device, &queue, |encoder| {
                        for _ in 0..passes {
                            encode(encoder);
                        }
                    });
                    assert_eq!(sample.passes, passes);
                    sample.gpu.as_secs_f64() * 1e6 / f64::from(passes)
                };
                // Keep the GPU busy for about 4 ms even on light rows.
                // PassTimer can record at most 256 passes per submission.
                let mut pilots = [sample_us(8), sample_us(8), sample_us(8)];
                pilots.sort_by(f64::total_cmp);
                let passes = (4000. / pilots[1]).ceil().clamp(1., 256.) as u32;
                sample_us(passes);
                sample_us(passes);
                let mut us = [0.; 9].map(|_| sample_us(passes));
                us.sort_by(f64::total_cmp);
                assert!(us[4] > 0., "missing timestamps for {name}");
                println!(
                    "{label},{count},{faces},{lanes},{name},{:.3},{:.3},{:.3},{:.3},{passes}",
                    us[0],
                    us[4],
                    us[8],
                    faces as f64 / us[4]
                );
            };
            let validator = Validator::new(&device, lanes, &gpu.mesh, &gpu.claims, count);
            time("validate", &|encoder| validator.encode(encoder));
            assert!(validator.run(&device, &queue).iter().all(|r| r.valid()));
            reductions.run(&device, &queue, &b, &gpu.mesh, |name, kernel, bindings| {
                time(name, &|encoder| {
                    pipeline::dispatch(encoder, name, kernel, bindings, count as u32)
                });
            });
        }
    }
}

/// Retest the noisiest Gate A rows in pairs. The control WGSL must have
/// the flip kernel's bindings, entry point, overrides and layout version.
#[test]
#[ignore = "benchmark; set MOPMESH_COMPARE_FLIP to the control WGSL"]
fn flat_paired_flip_benchmark() {
    use super::kernel::{FlipKernel, Params, Rule};
    let Some(path) = std::env::var_os("MOPMESH_COMPARE_FLIP") else {
        return;
    };
    let source = std::fs::read_to_string(path).unwrap();
    assert!(
        source.trim() != include_str!(concat!(env!("OUT_DIR"), "/flat_flip.wgsl")).trim(),
        "the supplied control is the current flip shader"
    );
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TIMESTAMP_QUERY,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .unwrap();
    let timer = PassTimer::new(&device, &queue);
    for input in spike_mesh::inputs(8192).iter().skip(1).step_by(2) {
        let copies: Vec<_> = (0..256).map(|i| spike_mesh::varied(input, i)).collect();
        let batch = packed(&copies.iter().collect::<Vec<_>>());
        for lanes in [128, 256] {
            let kernels = [
                FlipKernel::from_wgsl_with(&device, &source, lanes, false),
                FlipKernel::without_zero_fill(&device, lanes),
            ];
            let mut params = Params::once(Rule::All, 0);
            params.rounds = 48;
            let mut ratios = Vec::new();
            for i in 0..22 {
                let order = if i % 2 == 0 { [0, 1] } else { [1, 0] };
                let mut times = [0.; 2];
                let mut first = None;
                for k in order {
                    let gpu = GpuBatch::upload(&device, &batch, 0);
                    crate::test_support::wait(&device);
                    let sample = timer.sample(&device, &queue, |encoder| {
                        gpu.encode(&device, encoder, &kernels[k], params)
                    });
                    assert_eq!(sample.passes, 1);
                    times[k] = sample.gpu.as_secs_f64() * 1e3;
                    let results = gpu.result_blocks(&device, &queue);
                    assert!(
                        results
                            .iter()
                            .all(|r| r.last.retry == 0 && r.last.invalid == 0 && r.passes == 1)
                    );
                    if let Some(previous) = &first {
                        assert_eq!(previous, &results);
                    } else {
                        first = Some(results);
                    }
                }
                if i >= 2 {
                    println!(
                        "pair,{},{lanes},{i},{:.3},{:.3}",
                        input.name, times[0], times[1]
                    );
                    ratios.push(times[1] / times[0]);
                }
            }
            ratios.sort_by(f64::total_cmp);
            println!(
                "paired,{},{} lanes,median ratio {:.3},faster {}/20",
                input.name,
                lanes,
                (ratios[9] + ratios[10]) * 0.5,
                ratios.iter().filter(|&&r| r < 1.).count()
            );
        }
    }
}
