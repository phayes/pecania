//! Application-side wgpu plumbing for custom workgroup shaders.
#[path = "buffers.rs"]
mod buffers;
pub use buffers::{storage, take};
use mopmesh::wgpu;
use workgroup::config::WorkgroupConfig;

pub fn device() -> (wgpu::Device, wgpu::Queue) {
    buffers::device().expect("GPU device required")
}

pub fn finish(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: wgpu::CommandEncoder,
    buffers: &[&wgpu::Buffer],
) -> Vec<u32> {
    buffers::finish(device, queue, encoder, buffers).expect("GPU submission and readback")
}

pub fn shader(name: &str) -> String {
    shader_from(
        concat!(env!("CARGO_MANIFEST_DIR"), "/examples/shaders"),
        name,
    )
}

pub fn shader_from(directory: &str, name: &str) -> String {
    shader_features(directory, name, &[])
}

pub fn shader_features(directory: &str, name: &str, features: &[&str]) -> String {
    let mut options = wesl::CompileOptions::default();
    for feature in features {
        options.features.set(*feature, true);
    }
    let mut resolver = wesl::resolver::StandardResolver::new(directory);
    for package in mopmesh::shader_packages() {
        resolver.add_package(package);
    }
    wesl::Compiler::new(options)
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

/// Prepared once per device, module, entry point and set of overrides.
/// Keep the inferred layout with the exact pipeline that created it.
pub struct Kernel {
    device: wgpu::Device,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    name: String,
}

impl Kernel {
    pub fn new(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        name: &str,
        config: Option<WorkgroupConfig>,
    ) -> Self {
        Self::specialized(device, module, name, config, &[])
    }

    pub fn specialized(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        name: &str,
        config: Option<WorkgroupConfig>,
        overrides: &[(&str, f64)],
    ) -> Self {
        let names = config
            .map(|cfg| {
                cfg.pipeline_constants(&wesl::mangler::EscapeMangler)
                    .unwrap()
            })
            .unwrap_or_default();
        let mut constants: Vec<_> = names
            .iter()
            .map(|(name, value)| (name.as_str(), *value))
            .collect();
        constants.extend_from_slice(overrides);
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            module,
            entry_point: Some(name),
            layout: None,
            cache: None,
            compilation_options: mopmesh::geometry_pipeline_options(&constants),
        });
        Self {
            device: device.clone(),
            layout: pipeline.get_bind_group_layout(0),
            pipeline,
            name: name.into(),
        }
    }

    /// Rebind after replacing any allocation, including during growth.
    pub fn bind(&self, buffers: &[(u32, &wgpu::Buffer)]) -> Pass {
        let entries: Vec<_> = buffers
            .iter()
            .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&self.name),
            layout: &self.layout,
            entries: &entries,
        });
        Pass {
            pipeline: self.pipeline.clone(),
            bindings,
        }
    }
}

impl Pass {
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
        self.dispatch(&mut pass, dispatch);
    }

    pub fn dispatch<'a>(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        dispatch: impl Into<Dispatch<'a>>,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        match dispatch.into() {
            Dispatch::Meshes(meshes) => pass.dispatch_workgroups(meshes, 1, 1),
            Dispatch::Indirect(args) => pass.dispatch_workgroups_indirect(args, 0),
        }
    }
}
