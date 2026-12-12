//! Change only one of two projected quads. No custom shader required.
//! cargo run --release --no-default-features --features flat-gpu --example legalize
#[path = "support/buffers.rs"]
mod buffers;

use buffers::{device, finish, storage, take};
use mopmesh::flat::{
    Batch, LegalizationReport, MeshInput, SummaryReport,
    gpu::{GpuBatch, GridLegalizer, Summarizer},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (device, queue) = device();
    let quad = MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]]);
    let batch = Batch::build(&[quad, quad])?;
    let gpu = GpuBatch::upload(&device, &batch)?;
    let points = [[0i32, 0], [2, 0], [3, 2], [0, 1]].repeat(2);
    let xy = storage(&device, "grid points", &points);

    // Preserve the diagonal between vertices 0 and 2 in mesh 1.
    let mut flags = vec![0u32; batch.layout().sizes().rows.edges as usize];
    let d = batch.layout().meshes()[1];
    for e in 0..d.edge_count {
        let at = (d.ev + 2 * e) as usize;
        if matches!(batch.words()[at..at + 2], [0, 2] | [2, 0]) {
            flags[(d.edge_base + e) as usize] = 1;
        }
    }
    let locked = storage(&device, "protected edges", &flags);
    let summarize = Summarizer::new(&device, 64)?;
    let before = summarize.for_batch(&gpu)?;
    let edit = GridLegalizer::new(&device, 64, 16)?.for_batch(&gpu, &xy, Some(&locked))?;
    let after = summarize.for_batch(&gpu)?;

    let mut encoder = device.create_command_encoder(&Default::default());
    before.encode(&mut encoder);
    edit.encode(&mut encoder);
    after.encode(&mut encoder);
    let words = finish(
        &device,
        &queue,
        encoder,
        &[before.reports(), edit.reports(), after.reports()],
    );
    let mut rest = words.as_slice();
    let old = take::<[u32; SummaryReport::WORDS]>(&mut rest, 2);
    let results = take::<[u32; LegalizationReport::WORDS]>(&mut rest, 2);
    let new = take::<[u32; SummaryReport::WORDS]>(&mut rest, 2);
    for i in 0..2 {
        let (Some(SummaryReport::Ready(a)), Some(SummaryReport::Ready(b))) = (
            SummaryReport::from_words(&old[i]),
            SummaryReport::from_words(&new[i]),
        ) else {
            return Err("summary failed".into());
        };
        let report = LegalizationReport::from_words(&results[i]).ok_or("missing report")?;
        let LegalizationReport::Converged(progress) = report else {
            return Err(format!("mesh {i} requires attention {report:?}").into());
        };
        assert_eq!(progress.flips, u32::from(i == 0));
        assert_eq!((a.revision, b.revision), (0, u32::from(i == 0)));
        assert_eq!(progress.revision, b.revision);
        assert_eq!(a.counts, b.counts);
        println!(
            "mesh {i}   flips {}   revision {} -> {}   remaining {}",
            progress.flips, a.revision, b.revision, progress.remaining
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a GPU adapter"]
fn protected_diagonal_survives() {
    main().unwrap();
}
