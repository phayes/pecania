//! Spike helpers shared by the workgroup-mesh kernels and their benchmark:
//! compiling spike shaders, reading buffers back, and timing compute passes.
use super::bench::wait;
use super::pipeline::instrument::{PASS_TIMESTAMPS, PassTimestamps};
use std::time::{Duration, Instant};

/// Compiles `runtime_shaders/<name>.wesl` to WGSL, with each `(name, value)`
/// in `constants` importable as `constants::<name>`. `FAULT`, which the
/// flat-mesh module reads, is 0 unless given. Shaders may import Nibe as
/// `nibe_gpu::...`. Panics on a WESL error.
pub fn compile(name: &str, constants: &[(&str, u32)]) -> String {
    let mut resolver = wesl::resolver::StandardResolver::new(env!("CARGO_MANIFEST_DIR"));
    resolver.add_package(&nibe_gpu::nibe_gpu::PACKAGE);
    resolver.add_constant("FAULT", 0u32);
    for &(constant, value) in constants {
        resolver.add_constant(constant, value);
    }
    wesl::Compiler::new(super::test_support::wesl_options())
        .with_resolver(resolver)
        .compile_module(&format!("package::runtime_shaders::{name}").parse().unwrap())
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .to_string()
}

/// Writes the WGSL of the spike kernels at 128 and 256 lanes (variant A with
/// and without `FAULT`), the pointer check, and the Nibe link kernel, for
/// checking with Nibe's
/// `tools/tint-check`. Writes to the directory named by
/// `MOPMESH_WGSL_EXPORT`, or to `wgsl-tint` in the build script's output
/// directory if it is unset, and prints the directory.
///
/// Run: `MOPMESH_WGSL_EXPORT=target/wgsl-tint cargo test --release --lib
/// spike_export_wgsl -- --ignored --nocapture`. Use a new or empty directory.
#[test]
#[ignore = "writes files; run on request"]
fn spike_export_wgsl() {
    let dir = std::env::var_os("MOPMESH_WGSL_EXPORT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("OUT_DIR")).join("wgsl-tint"));
    std::fs::create_dir_all(&dir).unwrap();
    println!("spike WGSL written to {}", dir.display());
    let write = |file: String, wgsl: &str| std::fs::write(dir.join(file), wgsl).unwrap();
    for lanes in [128, 256] {
        for fault in [0, 1] {
            let wgsl = compile("spike_a", &[("LANES", lanes), ("FAULT", fault)]);
            write(format!("spike_a-lanes={lanes}-fault={fault}.wgsl"), &wgsl);
        }
        for name in ["spike_b", "spike_b2"] {
            let wgsl = compile(name, &[("LANES", lanes)]);
            write(format!("{name}-lanes={lanes}.wgsl"), &wgsl);
        }
    }
    write(
        "spike_pointers.wgsl".into(),
        &compile("spike_pointers", &[]),
    );
    write(
        "nibe_link.wgsl".into(),
        include_str!(concat!(env!("OUT_DIR"), "/nibe_link.wgsl")),
    );
}

/// Copies the whole of `buffer`, which needs `COPY_SRC` usage and a size
/// that is a multiple of four bytes, back to the CPU as words. Blocks until
/// the GPU has finished all submitted work.
pub fn read_words(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<u32> {
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("spike readback"),
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, buffer.size());
    queue.submit([encoder.finish()]);
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
    wait(device);
    let words = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
    readback.unmap();
    words
}

/// The most compute passes one timed submission records.
const MAX_PASSES: u32 = 256;

/// What one timed submission cost.
pub struct Sample {
    /// Wall time from recording to GPU completion.
    pub wall: Duration,
    /// Sum of the GPU time of every compute pass.
    pub gpu: Duration,
    /// GPU time from the first pass's start to the last one's end, which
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
    /// compute pass that `record` begins through `pipeline`'s dispatch
    /// helpers is timed; passes begun any other way are not seen.
    pub fn sample(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        record: impl FnOnce(&mut wgpu::CommandEncoder),
    ) -> Sample {
        // Time every pass the closure records.
        let start = Instant::now();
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
        queue.submit([encoder.finish()]);
        wait(device);
        let wall = start.elapsed();
        let mut sample = Sample {
            wall,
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
            Duration::from_nanos((end.saturating_sub(start) as f64 * self.period_ns) as u64)
        };
        sample.span = duration(stamps[0][0], stamps[stamps.len() - 1][1]);
        sample.gpu = stamps.iter().map(|[s, e]| duration(*s, *e)).sum();
        sample
    }
}
