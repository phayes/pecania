//! Topology in, one summary per mesh out. Native Rust, no application shader.
//! cargo run --release --example summary
use mopmesh::{
    wgpu,
    workgroup::{Batch, MeshInput, SummaryReport},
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

    // Local vertex IDs start at zero in each mesh. Vertex 3 of the
    // second mesh is isolated. Batch::build checks connectivity on the CPU.
    let batch = Batch::build(&[
        MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]]),
        MeshInput::new(4, &[[0, 1, 2]]),
    ])?;
    let gpu = batch.upload(&device)?;
    let pass = gpu.summarize()?;

    // A GPU consumer can use pass.reports() directly. Here we want
    // the results on the CPU, so prepare staging and record a copy.
    let mut copy = pass.prepare_readback()?;
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    copy.encode(&mut encoder)?;
    let submission = queue
        .submit([encoder.finish()])
        .ok_or("native summary submission failed")?;
    device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: Some(std::time::Duration::from_secs(30)),
    })?;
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
