use super::device;
use wgpu::util::DeviceExt;

/// The shader maps one input row to N result words in a 64-lane dispatch.
#[allow(dead_code)]
pub fn run<const N: usize>(name: &str, cases: &[impl bytemuck::Pod]) -> Vec<[u32; N]> {
    run_sized(
        name,
        cases,
        cases.len(),
        (cases.len() as u32).div_ceil(64),
        false,
    )
}

/// Arbitrary input and output row counts for a batch of independent meshes.
pub fn run_sized<const N: usize>(
    name: &str,
    cases: &[impl bytemuck::Pod],
    rows: usize,
    groups: u32,
    read_only: bool,
) -> Vec<[u32; N]> {
    run_configured(name, cases, rows, groups, read_only, None)
}

pub fn run_configured<const N: usize>(
    name: &str,
    cases: &[impl bytemuck::Pod],
    rows: usize,
    groups: u32,
    read_only: bool,
    config: Option<workgroup::config::WorkgroupConfig>,
) -> Vec<[u32; N]> {
    let (device, queue) = device::gpu_device();
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cases"),
        contents: bytemuck::cast_slice(cases),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("decisions"),
        contents: bytemuck::cast_slice(&vec![u32::MAX; N * rows]),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let mut resolver = wesl::resolver::StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shaders"
    ));
    for package in mopmesh::shader_packages() {
        resolver.add_package(package);
    }
    let mut compiler = wesl::Compiler::default();
    if read_only {
        compiler.options.features.set("mesh_read_only", true);
    }
    let wgsl = compiler
        .with_resolver(resolver)
        .compile_module(&format!("package::{name}").parse().unwrap())
        .unwrap()
        .to_string();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let names = config
        .map(|c| c.pipeline_constants(&wesl::mangler::EscapeMangler).unwrap())
        .unwrap_or_default();
    let constants: Vec<_> = names
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .collect();
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        module: &module,
        entry_point: Some("classify"),
        layout: None,
        cache: None,
        compilation_options: wgpu::PipelineCompilationOptions {
            metal_strict_math: true,
            constants: &constants,
            ..Default::default()
        },
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    let decisions = device::read_words(&device, &queue, encoder, &output);
    assert_eq!(decisions.len(), N * rows);
    decisions.as_chunks::<N>().0.to_vec()
}
