//! Independent reference for the Phase 4.0 junction experiment.
//! cargo run --release --example patch_junction
#[cfg(all(test, feature = "workgroup-gpu"))]
mod edit_tests;
#[cfg(feature = "workgroup-gpu")]
mod gpu;
// Only this module crosses the temporary consumer's crate boundary.
#[cfg(feature = "workgroup-gpu")]
pub use gpu::edit::device;
#[cfg(all(test, feature = "workgroup-gpu"))]
mod gpu_tests;
mod reference;
#[cfg(feature = "workgroup-gpu")]
mod split;
#[cfg(feature = "workgroup-gpu")]
#[path = "../support/workgroup.rs"]
mod support;
mod surface;
#[cfg(test)]
mod tests;

use mopmesh::workgroup::{Batch, Counts, INVALID, MeshDesc, MeshInput, ValidationRules};
use reference::Reference;
use std::collections::{BTreeMap, BTreeSet};
use surface::{Snapshot, Surface};

type Triangle = [u32; 3];
type Edge = [u32; 2];
// Global ID, owner patch, revision, coordinates / edge label / material.
type Row = [u32; 4];
const VERTEX: usize = 0;
const EDGE: usize = 1;
const FACE: usize = 2;

fn strict(batch: &Batch) {
    let sizes = batch.layout().sizes();
    ValidationRules::simplicial()
        .validate_packed(batch.words(), sizes.claim_words, sizes.edit_words, &[])
        .unwrap();
}

#[cfg(feature = "workgroup-gpu")]
fn capacities(b: &Snapshot) -> Vec<Counts> {
    b.topology
        .layout()
        .meshes()
        .iter()
        .map(|d| Counts {
            vertices: d.vertex_capacity,
            edges: d.edge_capacity,
            faces: d.face_capacity,
        })
        .collect()
}

fn main() {
    let surfaces = [
        Surface::grid(3, 1, 0),
        Surface::grid(4, 1, 0),
        Surface::grid(3, 2, 0),
    ];
    let snapshot = Snapshot::pack(&surfaces, |_, _, _| {});
    let references = surfaces.each_ref().map(Reference::new);
    let mut start = 0;
    for (s, reference) in surfaces.iter().zip(&references) {
        let patches = snapshot.patches(start, s.patches);
        assert_eq!(reference.inspect(patches), reference::Report::clean());
        reference.reconstruct(patches);
        println!(
            "{} patches, {} junction(s), {} owner faces verified",
            s.patches,
            s.centers.len(),
            s.faces.len()
        );
        start += s.patches;
    }
    #[cfg(feature = "workgroup-gpu")]
    {
        let (device, queue) = support::device();
        let results = gpu::inspect(
            &device,
            &queue,
            &snapshot,
            &references,
            64,
            Default::default(),
        );
        assert_eq!(results, [reference::Report::clean(); 3]);
        println!("GPU validated all three surfaces before reading them");
        let jobs = surfaces.each_ref().map(gpu::edit::jobs);
        let trial = gpu::edit::round(&device, &queue, &snapshot, &references, &jobs, 64);
        strict(&trial.snapshot.topology);
        let mut start = 0;
        for (i, plans) in trial.plans.iter().enumerate() {
            let accepted: Vec<_> = plans
                .iter()
                .filter(|p| p.status == gpu::edit::WON)
                .map(|p| p.edge)
                .collect();
            let s = &surfaces[i];
            assert_eq!(
                trial.decisions[i],
                [1, 1, gpu::edit::PUBLISHED, 0],
                "plans {plans:?}"
            );
            let edges: Vec<_> = jobs[i][1..]
                .iter()
                .take(s.centers.len())
                .map(|r| r[0])
                .collect();
            assert_eq!(accepted, edges);
            let expected = split::reference(s, &edges, 1);
            trial.check_table(i, &expected);
            let patches = trial.snapshot.patches(start, s.patches);
            assert_eq!(expected.inspect(patches), reference::Report::clean());
            expected.reconstruct(patches);
            start += s.patches;
            println!("Surface {i} published splits of edges {accepted:?} at revision 1");
        }
        // Starve just the third copy of a seam. The GPU selects the
        // requests for the expanded allocation without a host decision.
        let small = Snapshot::pack(&surfaces[..1], |_, side, p| {
            if side == 2 {
                p.spare.edges = 2;
            }
        });
        // A caller can observe a final outcome without reading the
        // scheduler's masks or interpreting a speculative winner.
        use gpu::edit::device::{Outcome, SplitReport, SplitRequest, Splits};
        let request = SplitRequest {
            surface: 0,
            edge: jobs[0][1][0],
            revision: 0,
            tag: 7,
        };
        let splits = Splits::prepare(&device, &small, &references[..1], &[request], 64).unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        splits.encode(&mut encoder);
        let words = support::finish(&device, &queue, encoder, &[splits.reports()]);
        let report = SplitReport::for_request(request, &words).unwrap();
        assert_eq!(report.outcome, Outcome::NeedsCapacity);
        assert!(report.can_retry());
        println!("One short patch kept the entire surface at revision 0");
        // Separately exercise preplanned growth without a host readback.
        let space = capacities(&snapshot);
        let retry = gpu::edit::retry(
            &device,
            &queue,
            &small,
            &references[..1],
            &jobs[..1],
            &space[..3],
            64,
        );
        assert_eq!(retry.first.decisions[0], [0, 0, 1, 0]);
        assert_eq!(retry.scheduled[0], jobs[0]);
        references[0].reconstruct(retry.relocated.patches(0, 3));
        assert_eq!(retry.second.decisions[0], [1, 1, gpu::edit::PUBLISHED, 0]);
        split::reference(&surfaces[0], &[jobs[0][1][0]], 1)
            .reconstruct(retry.second.snapshot.patches(0, 3));
        println!("Repacked three patches and published one retry in a single submission");
    }
}
