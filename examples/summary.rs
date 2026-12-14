//! Topology in, one summary per mesh out. Native Rust, no application shader.
//! cargo run --release --features workgroup-gpu --example summary
use mopmesh::{
    wgpu,
    workgroup::{
        BuildReport, Counts, SummaryReport,
        gpu::{GpuBatch, TriangleBuilder},
    },
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let info = adapter.get_info();
    println!(
        "Adapter {} ({:?}, {:?})",
        info.name, info.backend, info.device_type
    );
    let driver = format!("{} {}", info.driver, info.driver_info);
    if !driver.trim().is_empty() {
        println!("Driver {}", driver.trim());
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))?;

    use wgpu::util::DeviceExt;
    let storage = |data: &[u32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage: wgpu::BufferUsages::STORAGE,
            contents: bytemuck::cast_slice(data),
        })
    };
    // Vertex IDs are local. The second mesh has one isolated vertex.
    let counts = storage(&[4, 2, 4, 1]);
    let triangles = storage(&[0, 1, 2, 0, 2, 3, 0, 1, 2]);
    let capacities = [
        Counts {
            vertices: 4,
            edges: 6,
            faces: 2,
        },
        Counts {
            vertices: 4,
            edges: 3,
            faces: 1,
        },
    ];
    let mut encoder = device.create_command_encoder(&Default::default());
    let gpu = GpuBatch::allocate_empty(&device, &mut encoder, &capacities)?;
    let build = TriangleBuilder::new(&device, 64)?.for_batch(&gpu, &counts, &triangles)?;
    let mut built = build.prepare_readback()?;
    build.encode(&mut encoder);
    built.encode(&mut encoder)?;
    // Failed construction leaves an empty mesh. Its summary is safe to
    // compute but only meaningful after checking the build result.
    let pass = gpu.summarize()?;

    // A GPU consumer can use pass.reports() directly. Here we want
    // the results on the CPU, so prepare staging and record a copy.
    let mut copy = pass.prepare_readback()?;
    pass.encode(&mut encoder);
    copy.encode(&mut encoder)?;
    let submission = queue
        .submit([encoder.finish()])
        .ok_or("native summary submission failed")?;
    device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: Some(std::time::Duration::from_secs(30)),
    })?;
    for result in built.try_readback()?.ok_or("build map still pending")? {
        if !matches!(result, BuildReport::Built { .. }) {
            return Err(format!("build failed: {result:?}").into());
        }
    }
    let reports = copy.try_readback()?.ok_or("summary map still pending")?;
    assert_eq!(reports.len(), 2);
    for (id, report) in reports.into_iter().enumerate() {
        let SummaryReport::Ready(stats) = report else {
            return Err(format!("mesh {id} failed with {report:?}").into());
        };
        println!(
            "mesh {id}   faces {}   boundary edges {}   isolated vertices {}   Euler {}",
            stats.counts.faces,
            stats.boundary_edges,
            stats.isolated_vertices,
            stats.euler_characteristic()
        );
        assert_eq!(
            (
                stats.counts.faces,
                stats.boundary_edges,
                stats.isolated_vertices,
                stats.euler_characteristic()
            ),
            [(2, 4, 0, 1), (1, 3, 1, 1)][id]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a GPU adapter"]
fn two_meshes_in_one_submission() {
    main().unwrap();
}
