//! Topology in, one summary per mesh out. Native Rust, no application shader.
//! cargo run --release --no-default-features --features flat-gpu --example summary
use mopmesh::{
    flat::{
        Batch, MeshInput, SummaryReport,
        gpu::{GpuBatch, Summarizer},
    },
    wgpu,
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
    let gpu = GpuBatch::upload(&device, &batch)?;
    let summarize = Summarizer::new(&device, 64)?;
    let pass = summarize.for_batch(&gpu)?;

    let mut encoder = device.create_command_encoder(&Default::default());
    if pass.is_empty() {
        return Ok(());
    }
    pass.encode(&mut encoder);
    // A GPU consumer can bind pass.reports() here. For this example
    // we copy the two output slots and submit once.
    let size = pass.output_bytes();
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("summaries"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(pass.reports(), 0, &staging, 0, size);
    let submission = queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging
        .slice(..size)
        .map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
    device.poll(wgpu::PollType::Wait {
        submission_index: submission,
        timeout: Some(std::time::Duration::from_secs(30)),
    })?;
    rx.try_recv()??;
    let data = staging.slice(..size).get_mapped_range()?;
    let (slots, remainder) = data.as_chunks::<{ SummaryReport::BYTES }>();
    assert!(remainder.is_empty());
    assert_eq!(slots.len(), 2);
    for (id, slot) in slots.iter().enumerate() {
        let report = SummaryReport::from_bytes(slot).ok_or("invalid summary")?;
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
    drop(data);
    staging.unmap();
    Ok(())
}

#[test]
#[ignore = "requires a GPU adapter"]
fn two_meshes_in_one_submission() {
    main().unwrap();
}
