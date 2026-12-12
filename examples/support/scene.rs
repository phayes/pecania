//! Shared storage for the contraction and simplification consumers.
use mopmesh::flat::Batch;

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
            bases.push(u32::try_from(handles.len()).unwrap());
            for capacity in [d.vertex_capacity, d.edge_capacity, d.face_capacity] {
                for i in 0..capacity {
                    handles.push([i, i, 0]);
                    let k = u32::try_from(labels.len()).unwrap();
                    labels.push([k, 3 * k, 3 * k + 1, 3 * k + 2]);
                }
            }
        }
        assert!(handles.len() <= u32::MAX as usize / 3);
        Self {
            topology,
            handles,
            labels,
            bases,
        }
    }
}
