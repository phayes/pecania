//! Checked CPU access to live topology and application attribute storage.
use super::{AttributeBinding, Batch, BatchLayout, MeshDesc};
use crate::ElementKind;
use std::fmt;

/// Failure to look up live topology or address a capacity-sized array.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum AccessError {
    MeshOutOfRange {
        mesh: usize,
    },
    /// The limit is a live count for topology and a capacity for attributes.
    ElementOutOfRange {
        mesh: usize,
        kind: ElementKind,
        id: u32,
        limit: u32,
    },
    NoEdge {
        mesh: usize,
        a: u32,
        b: u32,
    },
    PolylineTooShort {
        mesh: usize,
        vertices: usize,
    },
    CornerOutOfRange {
        corner: u32,
    },
    /// Three entries per face, including padding, exceed u32 indexing.
    TooManyCorners {
        rows: u32,
    },
    /// The first mesh whose allocation differs or is absent.
    IncompatibleLayout {
        mesh: usize,
        kind: ElementKind,
    },
    Allocation,
}

impl fmt::Display for AccessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MeshOutOfRange { mesh } => write!(f, "no mesh {mesh} in the batch"),
            Self::ElementOutOfRange {
                mesh,
                kind,
                id,
                limit,
            } => write!(f, "mesh {mesh} {kind:?} {id} is outside 0..{limit}"),
            Self::NoEdge { mesh, a, b } => write!(f, "mesh {mesh} has no edge between {a} and {b}"),
            Self::PolylineTooShort { mesh, vertices } => write!(
                f,
                "mesh {mesh} polyline needs at least two vertices, got {vertices}"
            ),
            Self::CornerOutOfRange { corner } => {
                write!(f, "triangle corner {corner} is outside 0..3")
            }
            Self::TooManyCorners { rows } => {
                write!(f, "corner array for {rows} face rows exceeds u32 indexing")
            }
            Self::IncompatibleLayout { mesh, kind } => {
                write!(f, "different {kind:?} allocation for mesh {mesh}")
            }
            Self::Allocation => f.write_str("cannot allocate attribute storage"),
        }
    }
}

impl std::error::Error for AccessError {}

pub(super) fn check_id(
    mesh: usize,
    kind: ElementKind,
    id: u32,
    limit: u32,
) -> Result<(), AccessError> {
    if id >= limit {
        return Err(AccessError::ElementOutOfRange {
            mesh,
            kind,
            id,
            limit,
        });
    }
    Ok(())
}

/// A live mesh in a validated CPU snapshot. IDs are local to this mesh.
/// After GPU edits, use [Batch::from_words] on the new snapshot for current topology.
#[derive(Clone, Copy)]
pub struct MeshView<'a> {
    mesh: usize,
    desc: &'a MeshDesc,
    words: &'a [u32],
}

impl fmt::Debug for MeshView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MeshView")
            .field("mesh", &self.mesh)
            .field("vertices", &self.desc.vertex_count)
            .field("edges", &self.desc.edge_count)
            .field("faces", &self.desc.face_count)
            .finish()
    }
}

impl Batch {
    /// Borrow one validated CPU mesh by its position in the batch.
    pub fn mesh(&self, mesh: usize) -> Result<MeshView<'_>, AccessError> {
        Ok(MeshView {
            mesh,
            desc: self.layout().descriptor(mesh)?,
            words: self.words(),
        })
    }
}

impl<'a> MeshView<'a> {
    /// Live endpoint pairs indexed by mesh-local edge ID. Excludes spare rows.
    pub fn edges(&self) -> &'a [[u32; 2]] {
        let d = self.desc;
        self.words[d.ev as usize..][..2 * d.edge_count as usize]
            .as_chunks::<2>()
            .0
    }

    /// Look up an undirected edge by local vertex IDs. Scans the live
    /// edges once without allocating. For bulk work use [Self::edges].
    pub fn edge_between(&self, a: u32, b: u32) -> Result<u32, AccessError> {
        for v in [a, b] {
            check_id(self.mesh, ElementKind::Vertex, v, self.desc.vertex_count)?;
        }
        self.edges()
            .iter()
            .position(|&pair| pair == [a, b] || pair == [b, a])
            .map(|edge| edge as u32)
            .ok_or(AccessError::NoEdge {
                mesh: self.mesh,
                a,
                b,
            })
    }

    /// Follow the outgoing boundary edge in the winding direction
    /// of its incident triangle. Interior and isolated vertices have
    /// no successor. This is a constant-time query.
    pub fn boundary_next(&self, vertex: u32) -> Result<Option<u32>, AccessError> {
        let d = self.desc;
        check_id(self.mesh, ElementKind::Vertex, vertex, d.vertex_count)?;
        let seed = self.words[d.ve as usize + vertex as usize];
        if seed == super::INVALID {
            return Ok(None);
        }
        let other = (seed ^ 1) as usize;
        Ok((self.words[d.ef as usize + other] == super::INVALID)
            .then(|| self.words[d.ev as usize + other]))
    }

    /// Collect oriented boundary loops in linear time. Every loop starts
    /// at its lowest local vertex and omits the repeated closing vertex.
    /// Loops are sorted by their starts. A closed surface returns none.
    pub fn boundary_loops(&self) -> Result<Vec<Vec<u32>>, AccessError> {
        let count = self.desc.vertex_count;
        let mut visited = Vec::new();
        visited
            .try_reserve_exact(count as usize)
            .map_err(|_| AccessError::Allocation)?;
        visited.resize(count as usize, false);
        let mut loops = Vec::new();
        for first in 0..count {
            if visited[first as usize] {
                continue;
            }
            let mut v = first;
            let mut cycle = Vec::new();
            while !visited[v as usize] {
                visited[v as usize] = true;
                let Some(next) = self.boundary_next(v)? else {
                    break;
                };
                cycle.try_reserve(1).map_err(|_| AccessError::Allocation)?;
                cycle.push(v);
                v = next;
            }
            if !cycle.is_empty() {
                loops.try_reserve(1).map_err(|_| AccessError::Allocation)?;
                loops.push(cycle);
            }
        }
        Ok(loops)
    }

    /// Label vertices connected by paths of edges. An isolated vertex is
    /// a component of one. Each label is the component's smallest vertex ID.
    pub fn connected_components(&self) -> Result<super::Components, AccessError> {
        super::Components::from_edges(self.desc.vertex_count, self.edges().iter().copied())
    }

    /// Label patches across interior edges. The callback receives a
    /// local edge ID and returns true to block traversal across it.
    pub fn face_regions(
        &self,
        mut blocked: impl FnMut(u32) -> bool,
    ) -> Result<super::Components, AccessError> {
        let d = self.desc;
        let links = self.words[d.ef as usize..][..2 * d.edge_count as usize]
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .filter_map(|(e, &[a, b])| {
                (a < d.face_count && b < d.face_count && !blocked(e as u32)).then_some([a, b])
            });
        super::Components::from_edges(d.face_count, links)
    }

    /// Count connected surfaces, boundary loops and handles on this
    /// validated CPU snapshot. Isolated vertices are reported separately.
    pub fn surface_topology(&self) -> Result<super::SurfaceTopology, AccessError> {
        let d = self.desc;
        let isolated_vertices = self.words[d.ve as usize..][..d.vertex_count as usize]
            .iter()
            .filter(|&&seed| seed == super::INVALID)
            .count() as u32;
        let components = self.connected_components()?.count() - isolated_vertices;
        let loops = self.boundary_loops()?;
        let summary = super::TopologySummary {
            revision: d.revision,
            counts: super::Counts {
                vertices: d.vertex_count,
                edges: d.edge_count,
                faces: d.face_count,
            },
            isolated_vertices,
            boundary_edges: loops.iter().map(|path| path.len() as u32).sum(),
        };
        Ok(
            super::SurfaceTopology::checked(summary, components, loops.len() as u32)
                .expect("validated oriented triangle mesh"),
        )
    }

    fn oriented_edges(&self, face: u32) -> Result<[u32; 3], AccessError> {
        check_id(self.mesh, ElementKind::Face, face, self.desc.face_count)?;
        let first = self.desc.fe as usize + 3 * face as usize;
        Ok(std::array::from_fn(|i| self.words[first + i]))
    }

    /// The three local edge IDs in face winding order. Edge i connects
    /// vertex i of [Self::face_vertices] to the next vertex.
    pub fn face_edges(&self, face: u32) -> Result<[u32; 3], AccessError> {
        Ok(self.oriented_edges(face)?.map(|word| word >> 1))
    }

    /// The three local vertex IDs in face winding order, starting at corner zero.
    pub fn face_vertices(&self, face: u32) -> Result<[u32; 3], AccessError> {
        // An oriented edge word is an index of its starting endpoint in EV.
        Ok(self
            .oriented_edges(face)?
            .map(|word| self.words[self.desc.ev as usize + word as usize]))
    }
}

fn corner_index(corner: u32) -> Result<usize, AccessError> {
    if corner < 3 {
        Ok(corner as usize)
    } else {
        Err(AccessError::CornerOutOfRange { corner })
    }
}

impl BatchLayout {
    pub(super) fn descriptor(&self, mesh: usize) -> Result<&MeshDesc, AccessError> {
        self.meshes()
            .get(mesh)
            .ok_or(AccessError::MeshOutOfRange { mesh })
    }

    fn row(&self, kind: ElementKind, mesh: usize, id: u32) -> Result<usize, AccessError> {
        let d = self.descriptor(mesh)?;
        let (base, capacity) = d.attribute_range(kind);
        check_id(mesh, kind, id, capacity)?;
        Ok((base + id) as usize)
    }

    /// Absolute row of a local vertex, including spare capacity.
    pub fn vertex_row(&self, mesh: usize, vertex: u32) -> Result<usize, AccessError> {
        self.row(ElementKind::Vertex, mesh, vertex)
    }

    /// Absolute row of a local edge, including spare capacity.
    pub fn edge_row(&self, mesh: usize, edge: u32) -> Result<usize, AccessError> {
        self.row(ElementKind::Edge, mesh, edge)
    }

    /// Absolute row of a local face, including spare capacity.
    pub fn face_row(&self, mesh: usize, face: u32) -> Result<usize, AccessError> {
        self.row(ElementKind::Face, mesh, face)
    }

    fn corner_count(&self) -> Result<u32, AccessError> {
        let rows = self.sizes().rows.faces;
        rows.checked_mul(3)
            .ok_or(AccessError::TooManyCorners { rows })
    }

    /// Absolute row for a face corner (0, 1 or 2), including spare faces.
    /// Checks that the full corner array is addressable by a shader.
    pub fn corner_row(&self, mesh: usize, face: u32, corner: u32) -> Result<usize, AccessError> {
        self.corner_count()?;
        Ok(3 * self.face_row(mesh, face)? + corner_index(corner)?)
    }

    /// Allocate one value per vertex, including spare rows and padding.
    pub fn vertex_values<T: Clone>(&self, value: T) -> Result<ElementValues<T>, AccessError> {
        ElementValues::new(self, ElementKind::Vertex, self.sizes().rows.vertices, value)
    }

    /// Allocate one value per edge, including spare rows and padding.
    pub fn edge_values<T: Clone>(&self, value: T) -> Result<ElementValues<T>, AccessError> {
        ElementValues::new(self, ElementKind::Edge, self.sizes().rows.edges, value)
    }

    /// Allocate one value per face, including spare rows and padding.
    pub fn face_values<T: Clone>(&self, value: T) -> Result<ElementValues<T>, AccessError> {
        ElementValues::new(self, ElementKind::Face, self.sizes().rows.faces, value)
    }

    /// Allocate three values per face, including spare rows and padding.
    pub fn corner_values<T: Clone>(&self, value: T) -> Result<CornerValues<T>, AccessError> {
        self.corner_count()?;
        self.face_values(std::array::from_fn(|_| value.clone()))
            .map(CornerValues)
    }
}

/// Application values for the vertex, edge or face capacities of a fixed
/// layout. Mesh IDs select descriptors. Local IDs can address spare rows.
/// Rebuild or relocate the array if the layout changes. An empty array
/// requires a separate dummy element if bound on the GPU. Inspect
/// [BatchLayout::sizes] before allocating for imported layouts with gaps.
#[derive(Debug, Clone)]
pub struct ElementValues<T> {
    layout: BatchLayout,
    kind: ElementKind,
    data: Vec<T>,
}

impl<T> ElementValues<T> {
    fn new(
        layout: &BatchLayout,
        kind: ElementKind,
        count: u32,
        value: T,
    ) -> Result<Self, AccessError>
    where
        T: Clone,
    {
        let mut data = Vec::new();
        data.try_reserve_exact(count as usize)
            .map_err(|_| AccessError::Allocation)?;
        data.resize(count as usize, value);
        Ok(Self {
            layout: layout.clone(),
            kind,
            data,
        })
    }

    /// Capacity-checked lookup by mesh and local element ID.
    pub fn get(&self, mesh: usize, id: u32) -> Result<&T, AccessError> {
        Ok(&self.data[self.layout.row(self.kind, mesh, id)?])
    }

    /// Set one value by mesh and local element ID.
    pub fn set(&mut self, mesh: usize, id: u32, value: T) -> Result<(), AccessError> {
        self.data[self.layout.row(self.kind, mesh, id)?] = value;
        Ok(())
    }

    fn range(&self, mesh: usize) -> Result<std::ops::Range<usize>, AccessError> {
        let (base, capacity) = self.layout.descriptor(mesh)?.attribute_range(self.kind);
        // Imported zero-capacity ranges can have an arbitrary base.
        let start = if capacity == 0 { 0 } else { base as usize };
        Ok(start..start + capacity as usize)
    }

    /// One mesh's values in local ID order, including spare capacity.
    pub fn mesh(&self, mesh: usize) -> Result<&[T], AccessError> {
        Ok(&self.data[self.range(mesh)?])
    }

    /// Bulk access to one mesh, including spare capacity.
    pub fn mesh_mut(&mut self, mesh: usize) -> Result<&mut [T], AccessError> {
        let range = self.range(mesh)?;
        Ok(&mut self.data[range])
    }

    /// Whole array in shader order, including gaps and unused rows.
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Check the target mesh count and each allocation of this kind before
    /// borrowing the values. Ignores bases for empty ranges, live counts,
    /// revisions and other kinds. The caller still owns mesh identity and
    /// the meaning of values after edits.
    pub fn as_slice_for(&self, layout: &BatchLayout) -> Result<&[T], AccessError> {
        if !std::sync::Arc::ptr_eq(&self.layout.meshes, &layout.meshes) {
            let old = self.layout.meshes();
            let new = layout.meshes();
            let kind = self.kind;
            let allocation = |d: &MeshDesc| {
                let (base, capacity) = d.attribute_range(kind);
                (capacity != 0).then_some((base, capacity))
            };
            if let Some(mesh) = old
                .iter()
                .zip(new)
                .position(|(a, b)| allocation(a) != allocation(b))
            {
                return Err(AccessError::IncompatibleLayout { mesh, kind });
            }
            if old.len() != new.len() {
                return Err(AccessError::IncompatibleLayout {
                    mesh: old.len().min(new.len()),
                    kind,
                });
            }
        }
        Ok(self.as_slice())
    }

    /// Consume the array, keeping the same row order.
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Array length and stride in elements, independent of their byte layout.
    /// Use [Self::as_slice_for] to check per-mesh allocations.
    pub fn binding(&self) -> AttributeBinding {
        AttributeBinding {
            kind: self.kind,
            len: self.data.len() as u32,
            stride: 1,
        }
    }
}

/// Per-corner values with independent slots on either side of a seam.
/// Like [ElementValues], indexed up to capacity on the original layout.
#[derive(Debug, Clone)]
pub struct CornerValues<T>(ElementValues<[T; 3]>);

impl<T> CornerValues<T> {
    /// Read one corner of a local face.
    pub fn get(&self, mesh: usize, face: u32, corner: u32) -> Result<&T, AccessError> {
        Ok(&self.0.get(mesh, face)?[corner_index(corner)?])
    }

    /// Set one corner of a local face.
    pub fn set(
        &mut self,
        mesh: usize,
        face: u32,
        corner: u32,
        value: T,
    ) -> Result<(), AccessError> {
        let row = self.0.layout.face_row(mesh, face)?;
        self.0.data[row][corner_index(corner)?] = value;
        Ok(())
    }

    /// Set the three corners of a local face in winding order.
    pub fn set_face(&mut self, mesh: usize, face: u32, values: [T; 3]) -> Result<(), AccessError> {
        self.0.set(mesh, face, values)
    }

    /// One mesh's corners grouped by local face, including spare faces.
    pub fn mesh(&self, mesh: usize) -> Result<&[[T; 3]], AccessError> {
        self.0.mesh(mesh)
    }

    /// Bulk access grouped by local face, including spare faces.
    pub fn mesh_mut(&mut self, mesh: usize) -> Result<&mut [[T; 3]], AccessError> {
        self.0.mesh_mut(mesh)
    }

    /// Flat array in shader order with three consecutive values per face.
    pub fn as_slice(&self) -> &[T] {
        self.0.as_slice().as_flattened()
    }

    /// Check the target face allocations as in [ElementValues::as_slice_for].
    pub fn as_slice_for(&self, layout: &BatchLayout) -> Result<&[T], AccessError> {
        Ok(self.0.as_slice_for(layout)?.as_flattened())
    }

    /// Consume the array, keeping the same flat corner order.
    pub fn into_vec(self) -> Vec<T> {
        self.0.into_vec().into_flattened()
    }

    /// Array length in corner values with stride three per face.
    /// Use [Self::as_slice_for] to check per-mesh allocations.
    pub fn binding(&self) -> AttributeBinding {
        AttributeBinding {
            kind: ElementKind::Face,
            len: self.as_slice().len() as u32,
            stride: 3,
        }
    }
}
