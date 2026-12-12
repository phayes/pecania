//! Application-side wgpu plumbing for the workgroup examples.
use mopmesh::wgpu::{self, util::DeviceExt};
use workgroup::config::WorkgroupConfig;

pub fn device() -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
        .expect("GPU adapter required");
    pollster::block_on(adapter.request_device(&Default::default())).unwrap()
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
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        match dispatch.into() {
            Dispatch::Meshes(meshes) => pass.dispatch_workgroups(meshes, 1, 1),
            Dispatch::Indirect(args) => pass.dispatch_workgroups_indirect(args, 0),
        }
    }
}

/// Append copies, submit once and map the combined output once.
pub fn finish(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut encoder: wgpu::CommandEncoder,
    buffers: &[&wgpu::Buffer],
) -> Vec<u32> {
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("combined output"),
        size: buffers.iter().map(|b| b.size()).sum(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut offset = 0;
    for buffer in buffers {
        encoder.copy_buffer_to_buffer(buffer, 0, &readback, offset, buffer.size());
        offset += buffer.size();
    }
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(30)),
        })
        .unwrap();
    rx.recv().unwrap().unwrap();
    let words = bytemuck::cast_slice(&readback.slice(..).get_mapped_range().unwrap()).to_vec();
    readback.unmap();
    words
}

// All these types have four-byte alignment on the host.
pub fn take<T: bytemuck::Pod>(words: &mut &[u32], len: usize) -> Vec<T> {
    let (head, tail) = words.split_at(len * size_of::<T>() / 4);
    *words = tail;
    bytemuck::cast_slice(head).to_vec()
}
