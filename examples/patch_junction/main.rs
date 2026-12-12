//! Independent reference for the Phase 4.0 junction experiment.
//! cargo run --release --example patch_junction
#[cfg(feature = "workgroup-gpu")]
mod gpu;
#[cfg(all(test, feature = "workgroup-gpu"))]
mod gpu_tests;
mod reference;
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
    }
}
