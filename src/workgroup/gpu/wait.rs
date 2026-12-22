//! Submitting commands and waiting for what they produce. Only for operations that
//! are documented to block.
use std::fmt::Display;

/// Submits the commands without waiting. The error is a message for the user.
pub(super) fn submit(
    queue: &wgpu::Queue,
    encoder: wgpu::CommandEncoder,
) -> Result<wgpu::SubmissionIndex, String> {
    let submission = queue.submit([encoder.finish()]);
    submission.ok_or_else(|| "submission failed".into())
}

/// Submits the commands, waits, and returns the first bytes of each buffer. The
/// byte counts must be multiples of four. The error is a message for the user.
pub(super) fn read<const N: usize>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut encoder: wgpu::CommandEncoder,
    buffers: [(&wgpu::Buffer, u64); N],
) -> Result<[Vec<u8>; N], String> {
    let copies = buffers.map(|(buffer, bytes)| {
        let copy = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("meshlet readback"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(buffer, 0, &copy, 0, bytes);
        copy
    });
    let submission = submit(queue, encoder)?;
    let (sender, receiver) = std::sync::mpsc::channel();
    for copy in &copies {
        let sender = sender.clone();
        copy.map_async(wgpu::MapMode::Read, .., move |result| {
            _ = sender.send(result);
        });
    }
    // If another thread polls the device, it may run the callbacks a little later.
    // Without this sender, waiting for them cannot last forever.
    drop(sender);
    let failed = |error: &dyn Display| error.to_string();
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .map_err(|error| failed(&error))?;
    for _ in 0..N {
        let mapped = receiver.recv().map_err(|error| failed(&error))?;
        mapped.map_err(|error| failed(&error))?;
    }
    let mut contents = [const { Vec::new() }; N];
    for (bytes, copy) in contents.iter_mut().zip(&copies) {
        let range = copy.get_mapped_range(..).map_err(|error| failed(&error))?;
        bytes.extend_from_slice(&range);
    }
    Ok(contents)
}
