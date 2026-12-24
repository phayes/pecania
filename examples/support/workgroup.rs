//! Application-side wgpu plumbing for custom workgroup shaders.
#[path = "buffers.rs"]
mod buffers;
use pecania::wgpu;
use wgpu::util::DeviceExt;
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

pub fn storage<T: bytemuck::Pod>(device: &wgpu::Device, name: &str, values: &[T]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(name),
        contents: bytemuck::cast_slice(values),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
    })
}

// All these types have four-byte alignment on the host.
pub fn take<T: bytemuck::Pod>(words: &mut &[u32], len: usize) -> Vec<T> {
    let (head, tail) = words.split_at(len * size_of::<T>() / 4);
    *words = tail;
    bytemuck::cast_slice(head).to_vec()
}

pub fn shader(name: &str) -> String {
    linked("examples/shaders", name, &[])
}

/// Returns linked shader source for module `name` in the repository-relative `folder`, with the
/// WESL `features` turned on. Panics if the module name is invalid or linking fails.
pub fn linked(folder: &str, name: &str, features: &[&str]) -> String {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut resolver = wesl::resolver::StandardResolver::new(root.join(folder));
    for package in pecania::shader_packages() {
        resolver.add_package(package);
    }
    let mut options = wesl::CompileOptions::default();
    for feature in features {
        options.features.set(feature, true);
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

impl Pass {
    pub fn new(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        name: &str,
        config: WorkgroupConfig,
        buffers: &[(u32, &wgpu::Buffer)],
    ) -> Self {
        let names = config
            .pipeline_constants(&wesl::mangler::EscapeMangler)
            .unwrap();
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
            compilation_options: pecania::geometry_pipeline_options(&constants),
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
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        match dispatch.into() {
            Dispatch::Meshes(meshes) => pass.dispatch_workgroups(meshes, 1, 1),
            Dispatch::Indirect(args) => pass.dispatch_workgroups_indirect(args, 0),
        }
    }
}
