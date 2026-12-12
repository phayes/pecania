//! Adapt test inputs with float positions to the public topology packer.
pub use crate::workgroup::layout::*;
use crate::workgroup::{Batch, Counts, MeshInput as TopologyInput};

/// One mesh to lay out.
#[derive(Clone, Copy, Debug)]
pub struct MeshInput<'a> {
    pub positions: &'a [[f32; 3]],
    /// Consistently wound triangles over `0..positions.len()`.
    pub triangles: &'a [[u32; 3]],
    /// Rows to reserve beyond the counts: vertices, edges, faces.
    pub spare: [u32; 3],
}

impl<'a> MeshInput<'a> {
    /// A mesh with no spare rows.
    pub fn new(positions: &'a [[f32; 3]], triangles: &'a [[u32; 3]]) -> Self {
        Self {
            positions,
            triangles,
            spare: [0; 3],
        }
    }
}

/// A batch of meshes in the packed layout, with the sizes of the scratch
/// buffers the flip functions need.
#[derive(Clone, Debug)]
pub struct FlatBatch {
    /// The packed mesh buffer.
    pub words: Vec<u32>,
    /// Each mesh's descriptor, as written into `words`.
    pub descs: Vec<MeshDesc>,
    /// Positions at each mesh's `vertex_base`; spare rows are NaN.
    pub positions: Vec<[f32; 4]>,
    /// Words the claim buffer needs.
    pub claim_words: u32,
    /// Words the edit buffer needs.
    pub edit_words: u32,
}

impl FlatBatch {
    /// Lays `meshes` out one after another. Every count is the mesh's own;
    /// capacities add its spare rows, whose relation words are
    /// [`INVALID`]. Attribute, claim and edit bases are prefix sums of the
    /// meshes before. Returns the first mesh that is out of range or not
    /// manifold, or [`LayoutError::TooLarge`] if a size overflows `u32`.
    pub fn build(meshes: &[MeshInput]) -> Result<Self, LayoutError> {
        let inputs: Vec<_> = meshes
            .iter()
            .map(|mesh| {
                let vertex_count =
                    u32::try_from(mesh.positions.len()).map_err(|_| LayoutError::TooLarge)?;
                let [vertices, edges, faces] = mesh.spare;
                Ok(
                    TopologyInput::new(vertex_count, mesh.triangles).with_spare(Counts {
                        vertices,
                        edges,
                        faces,
                    }),
                )
            })
            .collect::<Result<_, LayoutError>>()?;
        let batch = Batch::build(&inputs)?;
        let sizes = batch.layout().sizes();
        let descs = batch.layout().meshes().to_vec();
        let vertex_base = sizes.rows.vertices;
        // Positions at each vertex base, spare rows NaN.
        let mut positions = vec![[f32::NAN; 4]; vertex_base as usize];
        for (mesh, d) in meshes.iter().zip(&descs) {
            for (i, &[x, y, z]) in mesh.positions.iter().enumerate() {
                positions[d.vertex_base as usize + i] = [x, y, z, 1.];
            }
        }
        Ok(Self {
            words: batch.into_words(),
            descs,
            positions,
            claim_words: sizes.claim_words,
            edit_words: sizes.edit_words,
        })
    }

    /// Reads mesh `m`'s relations out of `words`, a packed buffer with this
    /// batch's descriptors, such as one read back from the GPU.
    pub fn relations(&self, words: &[u32], m: usize) -> MeshRelations {
        MeshRelations::read(words, &self.descs[m])
    }
}

impl MeshRelations {
    fn read(words: &[u32], d: &MeshDesc) -> Self {
        let range = |start: u32, len: u32| words[start as usize..][..len as usize].to_vec();
        MeshRelations {
            ev: range(d.ev, 2 * d.edge_count),
            fe: range(d.fe, 3 * d.face_count),
            ef: range(d.ef, 2 * d.edge_count),
            ve: range(d.ve, d.vertex_count),
        }
    }
}

/// One mesh's relations with mesh-local IDs, before packing or after
/// reading a packed buffer back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MeshRelations {
    /// Two vertices per edge, in the edge's stored order.
    pub ev: Vec<u32>,
    /// Three words per face in winding order: `edge << 1 | reversed`.
    pub fe: Vec<u32>,
    /// Two faces per edge: the one running it in stored order, then the one
    /// running it reversed. A missing face is [`INVALID`].
    pub ef: Vec<u32>,
    /// One word per vertex, `edge << 1 | end`, where `ev[2 * edge + end]`
    /// is the vertex. A boundary vertex names the boundary edge that leaves
    /// it with a face on its side; a vertex with no edge holds [`INVALID`].
    pub ve: Vec<u32>,
}

impl MeshRelations {
    pub fn build(vertex_count: usize, triangles: &[[u32; 3]]) -> Self {
        let batch = Batch::build(&[TopologyInput::new(
            vertex_count.try_into().unwrap(),
            triangles,
        )])
        .unwrap();
        Self::read(batch.words(), &batch.layout().meshes()[0])
    }

    pub fn edge_count(&self) -> usize {
        self.ev.len() / 2
    }

    #[cfg(test)]
    pub fn face_count(&self) -> usize {
        self.fe.len() / 3
    }

    /// Each face's three corners in winding order, read through FE and EV.
    #[cfg(test)]
    pub fn triangles(&self) -> Vec<[u32; 3]> {
        self.fe
            .as_chunks::<3>()
            .0
            .iter()
            .map(|face| face.map(|w| self.ev[(2 * (w >> 1) + (w & 1)) as usize]))
            .collect()
    }
}
