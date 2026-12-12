//! Builds the packed flat mesh layout of `shaders/workgroup/layout.wesl` for a
//! batch of meshes, sizes the scratch the flip functions need, and checks a
//! packed buffer's descriptors.
use std::collections::{BTreeMap, HashMap};

/// A missing face, vertex or edge, `INVALID` in the shaders.
pub const INVALID: u32 = u32::MAX;
/// The first header word; `MESH_MAGIC` in the shaders.
pub const MESH_MAGIC: u32 = 0x4d4f_504d;
/// `MESH_LAYOUT_VERSION` in the shaders.
pub const MESH_LAYOUT_VERSION: u32 = 2;
/// Words in the header; `HEADER_WORDS` in the shaders.
pub const HEADER_WORDS: usize = 8;
/// Words in each descriptor; `DESC_WORDS` in the shaders.
pub const DESC_WORDS: usize = 16;
/// The largest edge capacity a mesh may have, `MAX_EDGE_CAPACITY` in the
/// shaders.
pub const MAX_EDGE_CAPACITY: u32 = 0x7fff_ffff;
/// Words in each mesh's result block in the edit buffer;
/// `FLIP_RESULT_WORDS` in the shaders.
pub const FLIP_RESULT_WORDS: u32 = 16;
/// Words per flip candidate; `FLIP_CANDIDATE_WORDS` in the shaders.
pub const FLIP_CANDIDATE_WORDS: u32 = 5;

/// One mesh's descriptor in the packed topology. Counts are the live
/// rows when this descriptor was read. Each attribute base is in rows
/// of its element kind. Relation offsets and scratch bases are word
/// indices in their respective buffers. All element IDs are mesh-local.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshDesc {
    /// Offset to the two endpoint IDs per edge.
    pub ev: u32,
    /// Offset to the three oriented edge words per face.
    pub fe: u32,
    /// Offset to the two incident face IDs per edge, using INVALID on a missing side.
    pub ef: u32,
    /// Live vertices, including isolated vertices.
    pub vertex_count: u32,
    /// Live undirected edges.
    pub edge_count: u32,
    /// Live triangle faces.
    pub face_count: u32,
    /// Vertex slots, including spare rows.
    pub vertex_capacity: u32,
    /// Edge slots, including spare rows.
    pub edge_capacity: u32,
    /// Face slots, including spare rows.
    pub face_capacity: u32,
    /// First row of this mesh in each per-vertex array.
    pub vertex_base: u32,
    /// First row of this mesh in each per-edge array.
    pub edge_base: u32,
    /// First row of this mesh in each per-face array.
    pub face_base: u32,
    /// Caller-owned revision, initially zero for meshes built here.
    pub revision: u32,
    /// First word in the atomic claim buffer.
    pub claim_base: u32,
    /// First word of the flip result block in the edit buffer.
    pub edit_base: u32,
    /// Where the VE relation starts, one word per vertex of capacity.
    pub ve: u32,
}

impl MeshDesc {
    // Validated layouts guarantee base + capacity fits in u32.
    pub(super) fn attribute_range(&self, kind: crate::ElementKind) -> (u32, u32) {
        use crate::ElementKind;
        match kind {
            ElementKind::Vertex => (self.vertex_base, self.vertex_capacity),
            ElementKind::Edge => (self.edge_base, self.edge_capacity),
            ElementKind::Face => (self.face_base, self.face_capacity),
        }
    }

    /// The descriptor's words, in the shaders' order.
    pub(crate) fn words(&self) -> [u32; DESC_WORDS] {
        [
            self.ev,
            self.fe,
            self.ef,
            self.vertex_count,
            self.edge_count,
            self.face_count,
            self.vertex_capacity,
            self.edge_capacity,
            self.face_capacity,
            self.vertex_base,
            self.edge_base,
            self.face_base,
            self.revision,
            self.claim_base,
            self.edit_base,
            self.ve,
        ]
    }

    /// Decodes a descriptor from its first `DESC_WORDS` words.
    pub(crate) fn from_words(w: &[u32]) -> Self {
        Self {
            ev: w[0],
            fe: w[1],
            ef: w[2],
            vertex_count: w[3],
            edge_count: w[4],
            face_count: w[5],
            vertex_capacity: w[6],
            edge_capacity: w[7],
            face_capacity: w[8],
            vertex_base: w[9],
            edge_base: w[10],
            face_base: w[11],
            revision: w[12],
            claim_base: w[13],
            edit_base: w[14],
            ve: w[15],
        }
    }
}

/// Words a mesh's relations take; `mesh_relation_words` in the shaders.
pub fn mesh_relation_words(vertex_capacity: u32, edge_capacity: u32, face_capacity: u32) -> u64 {
    u64::from(vertex_capacity) + 4 * u64::from(edge_capacity) + 3 * u64::from(face_capacity)
}

/// Claim-buffer words one mesh needs for flips: a claim word per vertex,
/// then a taken bit per vertex in whole words; `flip_claim_words` in the
/// shaders.
pub fn flip_claim_words(vertex_capacity: u32) -> u64 {
    u64::from(vertex_capacity) + u64::from(vertex_capacity).div_ceil(32)
}

/// Edit-buffer words one mesh needs for flips: the result block, a
/// candidate per edge and a status word per edge; `flip_edit_words` in the
/// shaders.
pub fn flip_edit_words(edge_capacity: u32) -> u64 {
    u64::from(FLIP_RESULT_WORDS) + u64::from(FLIP_CANDIDATE_WORDS + 1) * u64::from(edge_capacity)
}

/// Why a batch could not be built or a packed buffer is not valid.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LayoutError {
    /// A triangle of mesh `mesh` names a vertex at or above its vertex count.
    VertexOutOfRange { mesh: usize, face: usize },
    /// Mesh `mesh` is not an oriented manifold surface; `reason` says where.
    NotManifold { mesh: usize, reason: String },
    /// A buffer or index would not fit in `u32`.
    TooLarge,
    /// Growth needs one capacity request per mesh, in mesh order.
    MeshCount { expected: usize, actual: usize },
    /// Growth cannot discard old capacity because the GPU may have filled it.
    Shrink {
        mesh: usize,
        kind: crate::ElementKind,
    },
    /// The packed topology buffer could not be allocated.
    Allocation,
    /// The header is not a valid one for these sizes; `reason` says why.
    BadHeader { reason: String },
    /// Mesh `mesh`'s descriptor has a count above its capacity, or a range
    /// past the end of its buffer; `reason` says which.
    BadDescriptor { mesh: usize, reason: String },
    /// Descriptor rows cannot be addressed in this caller-supplied array.
    AttributeRange { mesh: usize, binding: usize },
    /// The caller supplied a zero stride for this attribute array.
    ZeroStride { binding: usize },
    /// Two ranges of the named buffer overlap: those of meshes `first` and
    /// `second`, which are equal when one mesh's own relations overlap.
    Overlap {
        buffer: &'static str,
        first: usize,
        second: usize,
    },
}

/// Fill the contiguous, INVALID-initialized relation ranges of a planned
/// mesh directly. Only the edge lookup table needs temporary storage.
pub(super) fn write_relations(
    words: &mut [u32],
    d: &MeshDesc,
    triangles: &[[u32; 3]],
) -> Result<(), LayoutError> {
    let (ev, rest) = words[d.ev as usize..].split_at_mut(2 * d.edge_capacity as usize);
    let (fe, rest) = rest.split_at_mut(3 * d.face_capacity as usize);
    let (ef, rest) = rest.split_at_mut(2 * d.edge_capacity as usize);
    let ve = &mut rest[..d.vertex_capacity as usize];
    let mut edges: HashMap<[u32; 2], u32> = HashMap::new();
    edges
        .try_reserve(d.edge_count as usize)
        .map_err(|_| LayoutError::Allocation)?;
    for (f, t) in triangles.iter().enumerate() {
        for i in 0..3 {
            // Reuse the edge if the face next door already ran it the
            // other way; otherwise number a new one.
            let (from, to) = (t[i], t[(i + 1) % 3]);
            let (edge, reversed) = match edges.get(&[to, from]) {
                Some(&edge) => (edge, 1),
                None => {
                    let edge = edges.len() as u32;
                    edges.insert([from, to], edge);
                    ev[2 * edge as usize..][..2].copy_from_slice(&[from, to]);
                    (edge, 0)
                }
            };
            ef[(2 * edge + reversed) as usize] = f as u32;
            fe[3 * f + i] = edge << 1 | reversed;
        }
    }

    // Each vertex's lowest edge, then for a boundary vertex the boundary
    // edge whose one face starts at it: EF slot `end` holds a face that
    // starts the edge at `ev[2 * edge + end]`.
    for edge in 0..d.edge_count {
        for end in 0..2 {
            let v = ev[(2 * edge + end) as usize] as usize;
            if ve[v] == INVALID {
                ve[v] = edge << 1 | end;
            }
        }
    }
    for edge in 0..d.edge_count {
        let end = match (ef[2 * edge as usize], ef[2 * edge as usize + 1]) {
            (f, INVALID) if f != INVALID => 0,
            (INVALID, f) if f != INVALID => 1,
            _ => continue,
        };
        ve[ev[(2 * edge + end) as usize] as usize] = edge << 1 | end;
    }
    debug_assert_eq!(edges.len(), d.edge_count as usize);
    Ok(())
}

/// What [`check_surface`] found.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct Surface {
    pub edges: usize,
    pub boundary_edges: usize,
}

/// Checks that `triangles` form an oriented manifold surface over vertices
/// `0..vertex_count`: no repeated corner, no edge run twice the same way,
/// so at most two faces per edge and never a duplicate edge, and the faces
/// around every used vertex form one fan. Returns the edge counts, or the
/// first fault.
pub fn check_surface(vertex_count: usize, triangles: &[[u32; 3]]) -> Result<Surface, String> {
    // Every directed edge is used once; its face and the corner it starts at.
    let mut directed: HashMap<[u32; 2], (u32, usize)> = HashMap::new();
    for (f, t) in triangles.iter().enumerate() {
        if t.iter().any(|&v| v as usize >= vertex_count) {
            return Err(format!("face {f}: vertex out of range"));
        }
        if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
            return Err(format!("face {f}: repeated corner {t:?}"));
        }
        for i in 0..3 {
            if directed
                .insert([t[i], t[(i + 1) % 3]], (f as u32, i))
                .is_some()
            {
                return Err(format!(
                    "edge {} -> {} run twice the same way",
                    t[i],
                    t[(i + 1) % 3]
                ));
            }
        }
    }
    let boundary_edges = directed
        .keys()
        .filter(|[a, b]| !directed.contains_key(&[*b, *a]))
        .count();
    let edges = (directed.len() + boundary_edges) / 2;

    // Around each vertex, stepping from face to face must visit every face
    // that uses it: start where no face precedes, if the vertex is on the
    // boundary, and follow each face's edge into the vertex to the next face.
    // A sparse map keeps planning proportional to the triangle input,
    // even with many isolated vertices. Iterate in vertex order for errors.
    let mut links = BTreeMap::new();
    for (f, t) in triangles.iter().enumerate() {
        for i in 0..3 {
            let v = t[i];
            let (incident, start) = links.entry(v).or_insert((0usize, (f as u32, i)));
            *incident += 1;
            if !directed.contains_key(&[t[(i + 1) % 3], v]) {
                *start = (f as u32, i);
            }
        }
    }
    for (v, (incident, (first, mut corner))) in links {
        let (mut face, mut visited) = (first, 0);
        loop {
            visited += 1;
            let t = triangles[face as usize];
            let into = [t[(corner + 2) % 3], t[corner]];
            match directed.get(&[into[1], into[0]]) {
                Some(&(next, at)) if next != first => (face, corner) = (next, at),
                _ => break,
            }
            if visited > incident {
                break;
            }
        }
        if visited != incident {
            return Err(format!(
                "vertex {v} has {incident} faces but a fan of {visited}"
            ));
        }
    }
    Ok(Surface {
        edges,
        boundary_edges,
    })
}

/// Checks that `words` is a valid packed buffer whose meshes need at most
/// `claim_words` and `edit_words` of scratch: the header matches this
/// layout and fits within the buffer (trailing padding is allowed),
/// every count is within its capacity,
/// every edge capacity is at most [`MAX_EDGE_CAPACITY`], every range lies
/// inside its buffer, and no two meshes' ranges overlap in
/// the mesh buffer, the claim and edit buffers, or the caller's vertex, edge
/// and face index spaces. This checks that each base plus capacity fits
/// in a shader word. Checking the actual attribute bindings also requires
/// their lengths and strides, supplied to `validate_packed`.
pub fn check_layout(
    words: &[u32],
    claim_words: u32,
    edit_words: u32,
) -> Result<Vec<MeshDesc>, LayoutError> {
    // The header, and where the descriptors end.
    let bad = |reason: &str| LayoutError::BadHeader {
        reason: reason.into(),
    };
    if words.len() < HEADER_WORDS {
        return Err(bad("shorter than a header"));
    }
    let [magic, version, total, count, base, stride, ..] = words[..HEADER_WORDS] else {
        unreachable!()
    };
    if magic != MESH_MAGIC || version != MESH_LAYOUT_VERSION {
        return Err(bad("wrong magic or version"));
    }
    if total as usize > words.len() {
        return Err(bad("total words exceed the buffer's length"));
    }
    if stride as usize != DESC_WORDS || (base as usize) < HEADER_WORDS {
        return Err(bad("descriptor base or stride not this layout's"));
    }
    let prefix = u64::from(base) + u64::from(stride) * u64::from(count);
    if prefix > u64::from(total) {
        return Err(bad("descriptors run past the end"));
    }

    // Each descriptor's own ranges.
    let mut descs = Vec::with_capacity(count as usize);
    let mut ranges: [Vec<(u64, u64, usize)>; 6] = Default::default();
    for m in 0..count as usize {
        let at = base as usize + DESC_WORDS * m;
        let d = MeshDesc::from_words(&words[at..at + DESC_WORDS]);
        let fault = |reason: &str| LayoutError::BadDescriptor {
            mesh: m,
            reason: reason.into(),
        };
        if d.vertex_count > d.vertex_capacity
            || d.edge_count > d.edge_capacity
            || d.face_count > d.face_capacity
        {
            return Err(fault("a count exceeds its capacity"));
        }
        if d.edge_capacity > MAX_EDGE_CAPACITY {
            return Err(fault("the edge capacity exceeds MAX_EDGE_CAPACITY"));
        }
        let ecap = u64::from(d.edge_capacity);
        let fcap = u64::from(d.face_capacity);
        let vcap = u64::from(d.vertex_capacity);
        let relations = [
            (d.ev, 2 * ecap),
            (d.fe, 3 * fcap),
            (d.ef, 2 * ecap),
            (d.ve, vcap),
        ];
        for (start, len) in relations {
            let start = u64::from(start);
            if start < prefix || start + len > u64::from(total) {
                return Err(fault("a relation lies outside the mesh buffer"));
            }
            ranges[0].push((start, start + len, m));
        }
        let scratch = [
            (
                d.claim_base,
                flip_claim_words(d.vertex_capacity),
                claim_words,
                1,
            ),
            (d.edit_base, flip_edit_words(d.edge_capacity), edit_words, 2),
        ];
        for (start, len, limit, buffer) in scratch {
            let start = u64::from(start);
            if start + len > u64::from(limit) {
                return Err(fault("scratch lies outside its buffer"));
            }
            ranges[buffer].push((start, start + len, m));
        }
        let attributes = [
            (d.vertex_base, d.vertex_capacity),
            (d.edge_base, d.edge_capacity),
            (d.face_base, d.face_capacity),
        ];
        for (i, (start, len)) in attributes.into_iter().enumerate() {
            let end = start
                .checked_add(len)
                .ok_or_else(|| fault("attribute range wraps"))?;
            ranges[3 + i].push((u64::from(start), u64::from(end), m));
        }
        descs.push(d);
    }

    // No two ranges share a word or an element anywhere, whether they belong
    // to two meshes or to two relations of one mesh.
    let names = ["mesh", "claim", "edit", "vertex", "edge", "face"];
    for (name, list) in names.into_iter().zip(&mut ranges) {
        list.retain(|(start, end, _)| start < end);
        list.sort_unstable();
        for pair in list.windows(2) {
            let ((_, end, first), (start, _, second)) = (pair[0], pair[1]);
            if start < end {
                return Err(LayoutError::Overlap {
                    buffer: name,
                    first: first.min(second),
                    second: first.max(second),
                });
            }
        }
    }
    Ok(descs)
}
