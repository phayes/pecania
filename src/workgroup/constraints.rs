//! Build application masks from a validated topology snapshot.
use super::{AccessError, Batch, ElementValues, access::check_id};
use crate::ElementKind;
use std::collections::HashMap;

/// Caller-owned protection masks for one CPU snapshot. All IDs are mesh-local.
/// Marking a face also protects its edges. Protecting an edge also pins both
/// endpoints. The converse does not hold. Repeated marks have no effect.
///
/// Pass the relevant masks to each operation. Marking does not modify the
/// topology, upload buffers, or transfer flags across edits. After edits,
/// remap by identity or rebuild from the new topology before reuse.
#[derive(Debug)]
pub struct Constraints<'a> {
    batch: &'a Batch,
    vertices: ElementValues<u32>,
    edges: ElementValues<u32>,
    faces: ElementValues<u32>,
}

impl Batch {
    /// Allocate zeroed u32 masks for vertex, edge and face capacities,
    /// including gaps. Check `batch.layout().sizes().rows` first on imported
    /// layouts, as gaps can be large. The individual [layout](Self::layout)
    /// value arrays are available when only one mask is needed.
    ///
    /// ```
    /// use mopmesh::workgroup::{Batch, MeshInput};
    /// let batch = Batch::build(&[MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]])])?;
    /// let mut marks = batch.constraints()?;
    /// marks.protect_polyline(0, &[1, 0, 2])?;
    /// assert_eq!(marks.pinned_vertices().mesh(0)?, &[1, 1, 1, 0]);
    /// let diagonal = batch.mesh(0)?.edge_between(0, 2)?;
    /// assert_eq!(*marks.protected_edges().get(0, diagonal)?, 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn constraints(&self) -> Result<Constraints<'_>, AccessError> {
        let layout = self.layout();
        Ok(Constraints {
            batch: self,
            vertices: layout.vertex_values(0)?,
            edges: layout.edge_values(0)?,
            faces: layout.face_values(0)?,
        })
    }
}

impl Constraints<'_> {
    /// Pin one live vertex, including an isolated one.
    pub fn pin_vertex(&mut self, mesh: usize, vertex: u32) -> Result<(), AccessError> {
        let d = self.batch.layout().descriptor(mesh)?;
        check_id(mesh, ElementKind::Vertex, vertex, d.vertex_count)?;
        self.vertices.set(mesh, vertex, 1)
    }

    /// Mark one live edge by ID and pin both endpoints. For a vertex pair
    /// use [Self::protect_polyline] with two vertices.
    pub fn protect_edge(&mut self, mesh: usize, edge: u32) -> Result<(), AccessError> {
        let view = self.batch.mesh(mesh)?;
        check_id(mesh, ElementKind::Edge, edge, view.edges().len() as u32)?;
        self.edges.set(mesh, edge, 1)?;
        for v in view.edges()[edge as usize] {
            self.vertices.set(mesh, v, 1)?;
        }
        Ok(())
    }

    /// Mark a live triangle, all three edges and all three vertices.
    pub fn protect_face(&mut self, mesh: usize, face: u32) -> Result<(), AccessError> {
        for edge in self.batch.mesh(mesh)?.face_edges(face)? {
            self.protect_edge(mesh, edge)?;
        }
        self.faces.set(mesh, face, 1)
    }

    /// Mark a chain of existing edges and pin all its vertices. List at least
    /// two vertices. Repeat the first at the end for a closed loop. Either
    /// orientation and repeated traversals are fine. A missing segment or
    /// invalid ID leaves all masks unchanged. No edges are created.
    ///
    /// Scans live edges at most once per call, with scratch proportional to
    /// the path length. For many paths on one mesh, consider indexing
    /// [the edges](super::MeshView::edges) once and using [Self::protect_edge].
    pub fn protect_polyline(&mut self, mesh: usize, path: &[u32]) -> Result<(), AccessError> {
        let view = self.batch.mesh(mesh)?;
        if path.len() < 2 {
            return Err(AccessError::PolylineTooShort {
                mesh,
                vertices: path.len(),
            });
        }
        if let &[a, b] = path {
            return self.protect_edge(mesh, view.edge_between(a, b)?);
        }
        let count = self.batch.layout().meshes()[mesh].vertex_count;
        for &v in path {
            check_id(mesh, ElementKind::Vertex, v, count)?;
        }
        // Scan the mesh only once, with scratch proportional to the path.
        let key = |a: u32, b: u32| [a.min(b), a.max(b)];
        let mut requested = HashMap::new();
        requested
            .try_reserve(path.len() - 1)
            .map_err(|_| AccessError::Allocation)?;
        for &[a, b] in path.array_windows() {
            requested.insert(key(a, b), None);
        }
        for (e, &[a, b]) in view.edges().iter().enumerate() {
            if let Some(slot) = requested.get_mut(&key(a, b)) {
                *slot = Some(e as u32);
            }
        }
        for &[a, b] in path.array_windows() {
            if requested[&key(a, b)].is_none() {
                return Err(AccessError::NoEdge { mesh, a, b });
            }
        }
        for e in requested.into_values().flatten() {
            self.protect_edge(mesh, e)?;
        }
        Ok(())
    }

    /// One for each pin, including endpoints of marked edges. Use as
    /// movement locks for smoothing or as fixed endpoint pins.
    pub fn pinned_vertices(&self) -> &ElementValues<u32> {
        &self.vertices
    }

    /// One for each marked edge, including sides of marked triangles.
    /// Use as the protected edge flags for projected legalization.
    pub fn protected_edges(&self) -> &ElementValues<u32> {
        &self.edges
    }

    /// One for each explicitly marked triangle, for policies that read face flags.
    pub fn protected_faces(&self) -> &ElementValues<u32> {
        &self.faces
    }
}
