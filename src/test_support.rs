//! Fixtures and device helpers shared across the private test suites.
pub(crate) mod bench_meshes;

#[path = "../tests/support/fixtures.rs"]
pub mod fixtures;

/// Creates a device and queue on the default adapter with `limits`; pass
/// `wgpu::Limits::default()` to test against portable WebGPU limits. Panics if no
/// adapter is available, so an opt-in GPU test never passes without running.
pub fn device(limits: wgpu::Limits) -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
        .expect("GPU adapter required for this test");
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        ..Default::default()
    }))
    .unwrap()
}

/// Read an entire buffer after all previously submitted work.
#[cfg(feature = "workgroup-gpu")]
pub fn read_buffer(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<u32> {
    read_words(
        device,
        queue,
        device.create_command_encoder(&Default::default()),
        buffer,
    )
}

/// Copies `buffer` (which needs `COPY_SRC` usage) to the host after submitting
/// `encoder`, and waits for the result.
pub fn read_words(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut encoder: wgpu::CommandEncoder,
    buffer: &wgpu::Buffer,
) -> Vec<u32> {
    // Copy into a mappable buffer and submit.
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test readback"),
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, buffer.size());
    queue.submit([encoder.finish()]);

    // Map and wait.
    let (tx, rx) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
    wait(device);
    rx.recv().unwrap().unwrap();
    let words = bytemuck::cast_slice(&readback.slice(..).get_mapped_range().unwrap()).to_vec();
    readback.unmap();
    words
}

/// Blocks until the GPU finishes all submitted work.
pub(super) fn wait(device: &wgpu::Device) {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(120)),
        })
        .unwrap();
}
