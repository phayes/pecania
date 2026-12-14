//! Two unit spheres with a gap of 0.2. Change width independently of cell size.
//! cargo run --release --features workgroup-gpu --example field_blend
#[path = "support/buffers.rs"]
mod support;
use pecania::workgroup::{
    BlendJob, BlendReport, BlendStatus, BooleanOp, Extractor, FieldReport, FieldSource,
    FieldStatus, SampleGrid, gpu::Runtime,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (device, queue) = support::device()?;
    let runtime = Runtime::new(&device);
    let sphere = |x| FieldSource::Sphere {
        center: [x, 4., 4.],
        radius: 1.,
    };
    for step in [0.2f32, 0.125] {
        let radius = [
            (2.6 / step).ceil() as u32,
            (1.6 / step).ceil() as u32,
            (1.6 / step).ceil() as u32,
        ];
        let grid = SampleGrid::dense(
            radius.map(|n| 2 * n + 1),
            radius.map(|n| 4. - step * n as f32),
            step,
        );
        let pair = BlendJob::new(grid, sphere(2.9), sphere(5.1), BooleanOp::Union);
        let jobs = [0., 0.2, 0.4, 0.5, 1.9].map(|width| pair.smooth(width));
        let mut encoder = device.create_command_encoder(&Default::default());
        let combined = runtime.compose(&jobs, None, None)?.encode(&mut encoder);
        let out = combined
            .extract(Extractor::default(), 10240)?
            .encode(&mut encoder);
        let data = support::finish(
            &device,
            &queue,
            encoder,
            &[combined.reports(), out.reports()],
        )?;
        let (blends, meshes) = data.split_at(jobs.len() * 8);
        for (i, job) in jobs.iter().enumerate() {
            let blend = BlendReport::from_bytes(bytemuck::cast_slice(&blends[i * 8..][..8]))
                .ok_or("bad composition report")?;
            let mesh = FieldReport::from_bytes(bytemuck::cast_slice(&meshes[i * 16..][..16]))
                .ok_or("bad extraction report")?;
            if blend.status == BlendStatus::Contact {
                assert_ne!(mesh.status, FieldStatus::Valid);
                println!("step {step}  width {}  singular contact", job.width);
                continue;
            }
            if blend.status != BlendStatus::Ready || mesh.status != FieldStatus::Valid {
                return Err(format!("field {} failed with {blend:?} {mesh:?}", i).into());
            }
            println!(
                "step {step}  width {}  {} components  {} triangles",
                job.width, mesh.components, mesh.faces
            );
        }
    }
    Ok(())
}
