//! Application-side wgpu plumbing for custom workgroup shaders.
#[path = "buffers.rs"]
mod buffers;
pub use buffers::{device, finish, storage, take};
use mopmesh::wgpu;
use workgroup::config::WorkgroupConfig;

pub fn shader(name: &str) -> String {
    let mut resolver = wesl::resolver::StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/shaders"
    ));
    for package in mopmesh::shader_packages() {
        resolver.add_package(package);
    }
    wesl::Compiler::default()
        .with_resolver(resolver)
        .compile_module(&format!("package::{name}").parse().unwrap())
        .unwrap_or_else(|e| panic!("link {name}: {e}"))
        .to_string()
}

pub enum Dispatch<'a> {
    Meshes(u32),
    Indirect(&'a wgpu::Buffer),
}
impl From<u32> for Dispatch<'_> {
    fn from(value: u32) -> Self {
        Self::Meshes(value)
    }
}
impl<'a> From<&'a wgpu::Buffer> for Dispatch<'a> {
    fn from(value: &'a wgpu::Buffer) -> Self {
        Self::Indirect(value)
    }
}

/// One entry point and its resources, reusable across command encoders.
pub struct Pass {
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
}

impl Pass {
    pub fn new(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        name: &str,
        config: Option<WorkgroupConfig>,
        buffers: &[(u32, &wgpu::Buffer)],
    ) -> Self {
        let names = config
            .map(|cfg| {
                cfg.pipeline_constants(&wesl::mangler::EscapeMangler)
                    .unwrap()
            })
            .unwrap_or_default();
        let constants: Vec<_> = names
            .iter()
            .map(|(name, value)| (name.as_str(), *value))
            .collect();
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            module,
            entry_point: Some(name),
            layout: None,
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
        });
        let entries: Vec<_> = buffers
            .iter()
            .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(name),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Self { pipeline, bindings }
    }

    pub fn encode<'a>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dispatch: impl Into<Dispatch<'a>>,
    ) {
        self.encode_timed(encoder, dispatch, None);
    }

    pub fn encode_timed<'a>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dispatch: impl Into<Dispatch<'a>>,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        match dispatch.into() {
            Dispatch::Meshes(meshes) => pass.dispatch_workgroups(meshes, 1, 1),
            Dispatch::Indirect(args) => pass.dispatch_workgroups_indirect(args, 0),
        }
    }
}
