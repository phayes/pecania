//! Checks, as a downstream crate, that MOPMesh's WESL package carries Nibe as
//! a dependency and that a consumer kernel linking both packages compiles and
//! runs correctly.
use wesl::Mangler;
use wgpu::util::DeviceExt;

#[path = "support/wesl_options.rs"]
mod wesl_options;

/// Words in the consumer's `flags` bitset, so values claim bits modulo
/// `32 * FLAG_WORDS`.
const FLAG_WORDS: u32 = 8;

#[test]
fn mopmesh_package_depends_on_nibe() {
    let names: Vec<_> = mopmesh::mopmesh::PACKAGE
        .dependencies
        .iter()
        .map(|dependency| dependency.root.name)
        .collect();
    assert_eq!(names, ["nibe_gpu"]);
}

/// Links `tests/shaders/nibe_consumer.wesl` against MOPMesh's and Nibe's
/// packages, with the pointer flag on or off.
fn link_consumer(pointers: bool) -> Result<String, String> {
    let mut options = wesl_options::wesl_options();
    options
        .features
        .set("unrestricted_pointer_parameters", pointers);
    let mut resolver = wesl::resolver::StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shaders"
    ));
    resolver.add_package(&mopmesh::mopmesh::PACKAGE);
    resolver.add_package(&nibe_gpu::nibe_gpu::PACKAGE);
    wesl::Compiler::new(options)
        .with_resolver(resolver)
        .compile_module(&"package::nibe_consumer".parse().unwrap())
        .map(|wgsl| wgsl.to_string())
        .map_err(|e| e.to_string())
}

#[test]
fn consumer_links_and_validates_with_the_pointer_flag() {
    let wgsl = link_consumer(true).expect("consumer links");
    let module = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&wgsl)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("valid WGSL");
}

/// The flat-mesh consumer, which calls MOPMesh's `flat` functions with
/// Nibe's `WorkgroupContext`, links into valid WGSL with one Nibe instance:
/// a single workgroup-size override under Nibe's own name.
#[test]
fn flat_consumer_links_with_one_nibe_instance() {
    let mut resolver = wesl::resolver::StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shaders"
    ));
    resolver.add_package(&mopmesh::mopmesh::PACKAGE);
    resolver.add_package(&nibe_gpu::nibe_gpu::PACKAGE);
    let wgsl = wesl::Compiler::new(wesl_options::wesl_options())
        .with_resolver(resolver)
        .compile_module(&"package::flat_consumer".parse().unwrap())
        .expect("flat consumer links")
        .to_string();
    let module = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&wgsl)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("valid WGSL");
    let sizes: Vec<&str> = wgsl
        .lines()
        .filter(|line| line.starts_with("override") && line.contains("WORKGROUP_SIZE:"))
        .collect();
    assert_eq!(sizes.len(), 1, "{sizes:?}");
    assert!(
        sizes[0].contains("_1nibe_gpu_workgroup_context__1WORKGROUP_SIZE"),
        "{sizes:?}"
    );
}

#[test]
fn consumer_needs_the_pointer_flag() {
    let error = link_consumer(false).expect_err("bitset_try_set is gated");
    assert!(error.contains("bitset_try_set"), "{error}");
}

#[test]
#[ignore = "requires a GPU adapter; run cargo test --test nibe_package -- --ignored --nocapture"]
fn consumer_reduces_and_sets_bits() {
    let wgsl = link_consumer(true).expect("consumer links");
    let (device, queue) = gpu_device();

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

    for lanes in [64u32, 256] {
        let pipeline = consumer_pipeline(&device, &wgsl, lanes);

        // Bind the values, a clear bitset and two result words per workgroup.
        let groups = (values.len() as u32).div_ceil(lanes);
        let buffer = |contents: &[u32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Nibe consumer"),
                contents: bytemuck::cast_slice(contents),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            })
        };
        let input = buffer(&values);
        let flags = buffer(&vec![0; FLAG_WORDS as usize]);
        let results = buffer(&vec![u32::MAX; 2 * groups as usize]);
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Nibe consumer"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[&input, &flags, &results]
                .iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        queue.submit([encoder.finish()]);

        // Each workgroup's sum matches the CPU, and every distinct bit was
        // newly set by exactly one invocation across all workgroups.
        let words = read_words(&device, &queue, &results);
        let (pairs, rest) = words.as_chunks::<2>();
        assert!(rest.is_empty());
        let sums: Vec<u32> = values
            .chunks(lanes as usize)
            .map(|chunk| chunk.iter().sum())
            .collect();
        assert_eq!(pairs.iter().map(|p| p[0]).collect::<Vec<_>>(), sums);
        assert_eq!(pairs.iter().map(|p| p[1]).sum::<u32>(), distinct);
        assert_eq!(
            read_words(&device, &queue, &flags),
            expected_flags,
            "{lanes} lanes"
        );
    }
}

/// Creates the consumer's pipeline with Nibe's `WORKGROUP_SIZE` set to
/// `lanes`, under its linked name, and workgroup memory zero-filled, which
/// Nibe's scratch requires.
fn consumer_pipeline(device: &wgpu::Device, wgsl: &str, lanes: u32) -> wgpu::ComputePipeline {
    let context = "nibe_gpu::workgroup::context".parse().unwrap();
    let size = wesl::mangler::EscapeMangler.mangle(&context, "WORKGROUP_SIZE");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Nibe consumer"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Nibe consumer"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &[(size.as_str(), f64::from(lanes))],
            zero_initialize_workgroup_memory: true,
        },
        cache: None,
    })
}

fn read_words(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<u32> {
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test readback"),
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, buffer.size());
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

fn gpu_device() -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
        .expect("GPU adapter required for this test");
    pollster::block_on(adapter.request_device(&Default::default())).unwrap()
}
