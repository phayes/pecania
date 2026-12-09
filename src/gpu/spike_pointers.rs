//! Spike, step 0: checks that functions taking storage pointers compile
//! through `wesl` and run correctly on this device.
//!
//! Run: `cargo test --lib spike_storage_pointers -- --ignored --nocapture`.
use super::spike_support::{compile, read_words};
use super::{pipeline, test_support};
use wgpu::util::DeviceExt;

#[test]
#[ignore = "requires a GPU adapter"]
fn spike_storage_pointers_run() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let wgsl = compile("spike_pointers", &[]);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("spike pointers"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline =
        pipeline::compute_pipeline_no_zero_fill(&device, "spike pointers", &module, "main", None);

    // 1000 words, and four maxima plus one counter, all starting at zero
    // except the words, which start at their index.
    let n = 1000u32;
    let input: Vec<u32> = (0..n).collect();
    let buffer = |contents: &[u32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("spike pointers"),
            contents: bytemuck::cast_slice(contents),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    };
    let words = buffer(&input);
    let maxima = buffer(&[0; 5]);
    let bindings = pipeline::bind_buffers(
        &device,
        "spike pointers",
        &pipeline.get_bind_group_layout(0),
        &[&words, &maxima],
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    pipeline::dispatch(
        &mut encoder,
        "spike pointers",
        &pipeline,
        &bindings,
        n.div_ceil(64),
    );
    queue.submit([encoder.finish()]);

    // Every word was rewritten once, each maximum holds the largest index
    // of its residue class plus one, and every invocation in range counted.
    let expected: Vec<u32> = (0..n).map(|i| 2 * i + 1).collect();
    assert_eq!(read_words(&device, &queue, &words), expected);
    assert_eq!(
        read_words(&device, &queue, &maxima),
        [997, 998, 999, 1000, n]
    );
}
