//! Submission and readback helpers for operations that allow blocking.
use std::{fmt::Display, time::Duration};

/// How long to wait before asking whether the GPU is done.
const PAUSE: Duration = Duration::from_micros(200);

/// Submits without waiting and returns the submission index or an error message.
pub(super) fn submit(
    queue: &wgpu::Queue,
    encoder: wgpu::CommandEncoder,
) -> Result<wgpu::SubmissionIndex, String> {
    let submission = queue.submit([encoder.finish()]);
    submission.ok_or_else(|| "submission failed".into())
}

/// Copies the requested prefix of each buffer, submits the commands and waits for the copies.
/// Pass byte counts divisible by four. Returns contents in input order or an error message.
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
    // Another thread may run the callbacks. Drop our sender so the receiver detects
    // disconnection if the callbacks drop theirs without sending.
    drop(sender);
    let failed = |error: &dyn Display| error.to_string();
    // wgpu holds a lock while it waits. An app can't show a frame in a window during that time,
    // so ask without waiting, again and again. Unlike `PollType::Poll`, this can't go on forever
    // after the device is lost: wgpu panics then, as in its own waits.
    let done = wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: Some(Duration::ZERO),
    };
    loop {
        match device.poll(done.clone()) {
            Ok(_) => break,
            Err(wgpu::PollError::Timeout) => std::thread::sleep(PAUSE),
            Err(error) => return Err(failed(&error)),
        }
    }
    // Another thread may still be running the callbacks.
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
