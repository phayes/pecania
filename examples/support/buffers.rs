//! Native example helpers for device creation and final readback.
use pecania::wgpu;

pub fn device() -> Result<(wgpu::Device, wgpu::Queue), Box<dyn std::error::Error>> {
    device_with_limits(wgpu::Limits::default())
}

pub fn device_with_limits(
    required_limits: wgpu::Limits,
) -> Result<(wgpu::Device, wgpu::Queue), Box<dyn std::error::Error>> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    // The meshlet renderer can use this feature. Nothing else needs it.
    let required_features = adapter.features() & wgpu::Features::PRIMITIVE_INDEX;
    Ok(pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            required_features,
            required_limits,
            ..Default::default()
        },
    ))?)
}

/// Append copies, submit once and map the combined output once.
pub fn finish(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut encoder: wgpu::CommandEncoder,
    buffers: &[&wgpu::Buffer],
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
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
    let submission = queue
        .submit([encoder.finish()])
        .ok_or("native submission failed")?;
    let (tx, rx) = std::sync::mpsc::channel();
    readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: Some(std::time::Duration::from_secs(30)),
    })?;
    rx.try_recv()??;
    let words = bytemuck::cast_slice(&readback.slice(..).get_mapped_range()?).to_vec();
    readback.unmap();
    Ok(words)
}
