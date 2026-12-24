//! Set up Pecania's GPU benchmarks and copy results back to the CPU.
use crate::meshes::Shape;
use pecania::wgpu::{self, util::DeviceExt};
use pecania::workgroup::{Counts, gpu};
use pollster::block_on;

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl Gpu {
    pub fn new() -> Self {
        let adapter =
            block_on(wgpu::Instance::default().request_adapter(&Default::default())).unwrap();
        println!(
            "{} {:?}",
            adapter.get_info().name,
            adapter.get_info().backend
        );
        let available = adapter.limits();
        let limits = wgpu::Limits {
            // Only the Boolean benchmark needs more than eight storage buffers per stage.
            max_storage_buffers_per_shader_stage: available
                .max_storage_buffers_per_shader_stage
                .min(20),
            max_storage_buffer_binding_size: available.max_storage_buffer_binding_size,
            max_buffer_size: available.max_buffer_size,
            ..Default::default()
        };
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            required_features: adapter.features() & wgpu::Features::SUBGROUP,
            ..Default::default()
        }))
        .unwrap();
        Self { device, queue }
    }

    pub fn buffer<T: bytemuck::Pod>(&self, data: &[T]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                contents: bytemuck::cast_slice(data),
            })
    }

    pub fn encoder(&self) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&Default::default())
    }

    /// Wait for the submitted commands to finish so timing includes GPU execution.
    pub fn wait(&self, encoder: wgpu::CommandEncoder) {
        self.queue.submit([encoder.finish()]);
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }

    /// Run the commands and return the requested bytes from the start of each
    /// buffer as one list of 32-bit words, in input order.
    pub fn read(
        &self,
        mut encoder: wgpu::CommandEncoder,
        parts: &[(&wgpu::Buffer, u64)],
    ) -> Vec<u32> {
        let out = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: parts.iter().map(|part| part.1).sum(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut at = 0;
        for (buffer, bytes) in parts {
            encoder.copy_buffer_to_buffer(buffer, 0, &out, at, *bytes);
            at += bytes;
        }
        self.queue.submit([encoder.finish()]);
        out.slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        bytemuck::cast_slice(&out.slice(..).get_mapped_range().unwrap()).to_vec()
    }

    /// Upload each closed mesh to its own batch slot and build its edge and face connections.
    pub fn build(&self, shapes: &[Shape]) -> (gpu::GpuBatch, gpu::Positions) {
        let counts: Vec<_> = shapes
            .iter()
            .map(|shape| Counts {
                vertices: shape.positions.len() as u32,
                edges: 3 * shape.faces.len() as u32 / 2,
                faces: shape.faces.len() as u32,
            })
            .collect();
        let sizes: Vec<_> = counts.iter().map(|c| [c.vertices, c.faces]).collect();
        let faces: Vec<_> = shapes
            .iter()
            .flat_map(|s| s.faces.iter().copied())
            .collect();
        let points: Vec<_> = shapes.iter().flat_map(Shape::padded).collect();

        let mut encoder = self.encoder();
        let batch = gpu::GpuBatch::allocate_empty(&self.device, &mut encoder, &counts).unwrap();
        let builder = gpu::TriangleBuilder::new(&self.device, 256).unwrap();
        let build = builder
            .for_batch(&batch, &self.buffer(&sizes), &self.buffer(&faces))
            .unwrap();
        build.encode(&mut encoder);
        let positions = batch.positions(&self.buffer(&points)).unwrap();
        positions.mark_written(&mut encoder);
        self.wait(encoder);
        (batch, positions)
    }
}
