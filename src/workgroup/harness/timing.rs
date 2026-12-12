//! Timing for the workgroup kernels and the cross-tier comparison.
use crate::compute::instrument::{PASS_TIMESTAMPS, PassTimestamps};
use crate::test_support::wait;
use std::time::Duration;

/// The most compute passes one timed submission records.
const MAX_PASSES: u32 = 256;

/// What one timed submission cost.
pub struct Sample {
    /// Wall time from recording to GPU completion.
    #[cfg(feature = "patch-gpu")]
    pub wall: Duration,
    /// Sum of the GPU time of every compute pass.
    pub gpu: Duration,
    /// GPU time from the earliest pass start to the latest end, which
    /// also covers buffer clears and copies between passes.
    pub span: Duration,
    /// Number of compute passes recorded.
    pub passes: u32,
}

/// Timestamp queries for the compute passes of one submission.
pub struct PassTimer {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    period_ns: f64,
}
impl PassTimer {
    /// `device` needs `Features::TIMESTAMP_QUERY`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let buffer = |label, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 16 * u64::from(MAX_PASSES),
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("spike timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2 * MAX_PASSES,
            }),
            resolve: buffer(
                "spike timestamp resolve",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            ),
            readback: buffer(
                "spike timestamps",
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            ),
            period_ns: f64::from(queue.get_timestamp_period()),
        }
    }

    /// Records `record` into a new encoder, submits it and waits. Every
    /// compute pass that `record` begins through `crate::compute`,
    /// including the patch runtime's wrappers, is timed.
    pub fn sample(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        record: impl FnOnce(&mut wgpu::CommandEncoder),
    ) -> Sample {
        // Time every pass the closure records.
        #[cfg(feature = "patch-gpu")]
        let start = std::time::Instant::now();
        let mut encoder = device.create_command_encoder(&Default::default());
        PASS_TIMESTAMPS.set(Some(PassTimestamps {
            set: self.set.clone(),
            capacity: MAX_PASSES,
            passes: 0,
            labels: Vec::new(),
        }));
        record(&mut encoder);
        let passes = PASS_TIMESTAMPS.take().map_or(0, |t| t.passes);
        assert!(passes <= MAX_PASSES, "{passes} passes; raise MAX_PASSES");
        if passes > 0 {
            encoder.resolve_query_set(&self.set, 0..2 * passes, &self.resolve, 0);
            encoder.copy_buffer_to_buffer(
                &self.resolve,
                0,
                &self.readback,
                0,
                16 * u64::from(passes),
            );
        }
        queue
            .submit([encoder.finish()])
            .expect("native benchmark submission failed");
        wait(device);
        let mut sample = Sample {
            #[cfg(feature = "patch-gpu")]
            wall: start.elapsed(),
            gpu: Duration::ZERO,
            span: Duration::ZERO,
            passes,
        };
        if passes == 0 {
            return sample;
        }

        // Read each pass's start and end after the wall clock stops.
        let slice = self.readback.slice(..16 * u64::from(passes));
        slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
        wait(device);
        let stamps =
            bytemuck::cast_slice::<u8, [u64; 2]>(&slice.get_mapped_range().unwrap()).to_vec();
        self.readback.unmap();
        let duration = |start: u64, end: u64| {
            let ticks = end.checked_sub(start).expect("inverted GPU timestamps");
            Duration::from_nanos((ticks as f64 * self.period_ns) as u64)
        };
        // A later, independent pass can overlap an earlier pass.
        let first = stamps.iter().map(|s| s[0]).min().unwrap();
        let last = stamps.iter().map(|s| s[1]).max().unwrap();
        sample.span = duration(first, last);
        sample.gpu = stamps.iter().map(|[s, e]| duration(*s, *e)).sum();
        sample
    }
}
