//! Checks that a kernel compiled by the build script links Nibe and runs
//! correctly: a workgroup reduction, which uses Nibe's workgroup scratch, and
//! a storage-pointer bitset function from `collections::device`.
//!
//! Run: `cargo test --release --lib nibe_link -- --ignored --nocapture`.
use super::spike_support::read_words;
use super::{pipeline, test_support};
use wesl::Mangler;
use wgpu::util::DeviceExt;

/// Words in the `flags` bitset, so values claim bits modulo `32 * FLAG_WORDS`.
const FLAG_WORDS: u32 = 8;

/// Runs `runtime_shaders/nibe_link.wesl` over `values` with `lanes`
/// invocations per workgroup. Returns `(sum, newly_set)` for each workgroup
/// and the final bitset words.
fn run(lanes: u32, values: &[u32]) -> (Vec<[u32; 2]>, Vec<u32>) {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let module = pipeline::shader_module(
        &device,
        "Nibe link",
        include_str!(concat!(env!("OUT_DIR"), "/nibe_link.wgsl")),
    );

    // Nibe's workgroup size is an override under its linked name; the
    // reductions need zero-filled workgroup memory, the default.
    let context = "nibe_gpu::workgroup::context".parse().unwrap();
    let size = wesl::mangler::EscapeMangler.mangle(&context, "WORKGROUP_SIZE");
    let constants = [(size.as_str(), f64::from(lanes))];
    let pipeline = pipeline::compute_pipeline_with(
        &device,
        "Nibe link",
        &module,
        "main",
        None,
        wgpu::PipelineCompilationOptions {
            constants: &constants,
            ..Default::default()
        },
    );

    // Bind the values, a clear bitset and two result words per workgroup.
    let groups = (values.len() as u32).div_ceil(lanes);
    let buffer = |contents: &[u32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Nibe link"),
            contents: bytemuck::cast_slice(contents),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    };
    let input = buffer(values);
    let flags = buffer(&vec![0; FLAG_WORDS as usize]);
    let results = buffer(&vec![u32::MAX; 2 * groups as usize]);
    let bindings = pipeline::bind_buffers(
        &device,
        "Nibe link",
        &pipeline.get_bind_group_layout(0),
        &[&input, &flags, &results],
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    pipeline::dispatch(&mut encoder, "Nibe link", &pipeline, &bindings, groups);
    queue.submit([encoder.finish()]);

    let words = read_words(&device, &queue, &results);
    let (pairs, rest) = words.as_chunks::<2>();
    assert!(rest.is_empty());
    (pairs.to_vec(), read_words(&device, &queue, &flags))
}

#[test]
#[ignore = "requires a GPU adapter"]
fn nibe_link_reduces_and_sets_bits() {
    // 1,000 pseudo-random values below 2^20, so no workgroup sum overflows,
    // and with repeats modulo the bitset's 256 bits.
    let mut state = 0x2545_f491_u32;
    let values: Vec<u32> = (0..1000)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state >> 12
        })
        .collect();
    let bits = 32 * FLAG_WORDS;
    let mut expected_flags = vec![0u32; FLAG_WORDS as usize];
    for &v in &values {
        let bit = v % bits;
        expected_flags[(bit / 32) as usize] |= 1 << (bit % 32);
    }
    let distinct: u32 = expected_flags.iter().map(|w| w.count_ones()).sum();
    assert!(distinct < values.len() as u32 && distinct > bits / 2);

    for lanes in [64, 256] {
        let (pairs, flags) = run(lanes, &values);

        // Each workgroup's sum matches the CPU, and every distinct bit was
        // newly set by exactly one invocation across all workgroups.
        let sums: Vec<u32> = values
            .chunks(lanes as usize)
            .map(|chunk| chunk.iter().sum())
            .collect();
        assert_eq!(pairs.iter().map(|p| p[0]).collect::<Vec<_>>(), sums);
        assert_eq!(pairs.iter().map(|p| p[1]).sum::<u32>(), distinct);
        assert_eq!(flags, expected_flags, "{lanes} lanes");
    }
}
