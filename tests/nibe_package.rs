//! Link and run shaders as a downstream user of all three WESL packages.
use wgpu::util::DeviceExt;
use workgroup::config::WorkgroupConfig;

/// Words in the consumer's `flags` bitset, so values claim bits modulo
/// `32 * FLAG_WORDS`.
const FLAG_WORDS: u32 = 8;

#[test]
fn mopmesh_package_depends_on_nibe_and_workgroup() {
    let mut names: Vec<_> = mopmesh::mopmesh::PACKAGE
        .dependencies
        .iter()
        .map(|dependency| dependency.root.name)
        .collect();
    names.sort_unstable();
    assert_eq!(names, ["nibe_gpu", "workgroup"]);
}

fn link_consumer(name: &str) -> String {
    let mut resolver = wesl::resolver::StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shaders"
    ));
    for package in mopmesh::shader_packages() {
        resolver.add_package(package);
    }
    wesl::Compiler::default()
        .with_resolver(resolver)
        .compile_module(&format!("package::{name}").parse().unwrap())
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .to_string()
}

fn validate(wgsl: &str) -> naga::Module {
    let module =
        naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| panic!("{}", e.emit_to_string(wgsl)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("valid WGSL");
    module
}

#[test]
fn flat_consumer_and_library_share_the_workgroup_size() {
    let module = validate(&link_consumer("flat_consumer"));
    let config = WorkgroupConfig::linear(128);
    let constants = config
        .pipeline_constants(&wesl::mangler::EscapeMangler)
        .unwrap();
    // A second instance would leave an extra size override or use a name
    // that the host configuration cannot set.
    let sizes: Vec<_> = module
        .overrides
        .iter()
        .filter_map(|(_, item)| item.name.as_deref())
        .filter(|name| name.ends_with("WORKGROUP_SIZE"))
        .collect();
    assert_eq!(sizes, [constants[0].0.as_str()]);
}

#[test]
fn consumer_links_with_the_host_scratch_override() {
    let module = validate(&link_consumer("nibe_consumer"));
    let config = WorkgroupConfig::linear(64).with_scratch_words(32);
    for (name, _) in config
        .pipeline_constants(&wesl::mangler::EscapeMangler)
        .unwrap()
    {
        assert!(
            module
                .overrides
                .iter()
                .any(|(_, item)| item.name.as_ref() == Some(&name)),
            "{name}"
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter; run cargo test --test nibe_package -- --ignored --nocapture"]
fn consumer_reduces_and_sets_bits() {
    let wgsl = link_consumer("nibe_consumer");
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

    for (lanes, scratch) in [(64u32, None), (256, None), (64, Some(32))] {
        let config = WorkgroupConfig::linear(lanes);
        let config = scratch.map_or(config, |words| config.with_scratch_words(words));
        let pipeline = consumer_pipeline(&device, &wgsl, config);

        // Bind the values, a clear bitset and three result words per workgroup.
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
        let results = buffer(&vec![u32::MAX; 3 * groups as usize]);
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

        let words = read_words(&device, &queue, &results);
        let (rows, rest) = words.as_chunks::<3>();
        assert!(rest.is_empty());
        // Nibe needs one word per lane. The consumer must observe a failed
        // allocation through its own import of workgroup::scratch.
        let missing = lanes.saturating_sub(scratch.unwrap_or(lanes));
        for row in rows {
            assert_eq!(row[2], missing);
        }
        if missing != 0 {
            continue;
        }
        // Each workgroup's sum matches the CPU, and every distinct bit was
        // newly set by exactly one invocation across all workgroups.
        let sums: Vec<u32> = values
            .chunks(lanes as usize)
            .map(|chunk| chunk.iter().sum())
            .collect();
        assert_eq!(rows.iter().map(|p| p[0]).collect::<Vec<_>>(), sums);
        assert_eq!(rows.iter().map(|p| p[1]).sum::<u32>(), distinct);
        assert_eq!(
            read_words(&device, &queue, &flags),
            expected_flags,
            "{lanes} lanes"
        );
    }
}

/// Create a pipeline with the shared workgroup size and zero-filled scratch.
fn consumer_pipeline(
    device: &wgpu::Device,
    wgsl: &str,
    config: WorkgroupConfig,
) -> wgpu::ComputePipeline {
    let overrides = config
        .pipeline_constants(&wesl::mangler::EscapeMangler)
        .unwrap();
    let constants: Vec<_> = overrides.iter().map(|(k, v)| (k.as_str(), *v)).collect();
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
            constants: &constants,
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
