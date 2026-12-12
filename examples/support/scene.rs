//! Shared storage for the contraction and simplification consumers.
use mopmesh::workgroup::Batch;

pub struct Scene {
    pub topology: Batch,
    // Local ID of row i, row of local ID i, generation of local ID i.
    pub handles: Vec<[u32; 3]>,
    // Preserve a label plus three per-corner samples. Positions, UVs,
    // crease flags etc. would need their own application-specific policy.
    pub labels: Vec<[u32; 4]>,
    pub bases: Vec<u32>,
}

impl Scene {
    pub fn new(topology: Batch) -> Self {
        let mut handles = vec![];
        let mut labels = vec![];
        let mut bases = vec![];
        for d in topology.layout().meshes() {
            // Each handle takes three words. Prove all offsets fit before
            // emitting any labels or passing the base to the shader.
            let end = handles.len() as u64
                + u64::from(d.vertex_capacity)
                + u64::from(d.edge_capacity)
                + u64::from(d.face_capacity);
            assert!(end <= u64::from(u32::MAX / 3));
            bases.push(handles.len() as u32);
            for capacity in [d.vertex_capacity, d.edge_capacity, d.face_capacity] {
                for i in 0..capacity {
                    handles.push([i, i, 0]);
                    let k = u32::try_from(labels.len()).unwrap();
                    labels.push([k, 3 * k, 3 * k + 1, 3 * k + 2]);
                }
            }
        }
        Self {
            topology,
            handles,
            labels,
            bases,
        }
    }
}
