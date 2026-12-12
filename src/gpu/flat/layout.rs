//! Builds the packed flat mesh layout of `shaders/flat/layout.wesl` for a
//! batch of meshes, sizes the scratch the flip functions need, and checks a
//! packed buffer's descriptors.
use std::collections::HashMap;

/// A missing face, vertex or edge; `INVALID` in the shaders.
pub const INVALID: u32 = u32::MAX;
/// The first header word; `MESH_MAGIC` in the shaders.
pub const MESH_MAGIC: u32 = 0x4d4f_504d;
/// `MESH_LAYOUT_VERSION` in the shaders.
pub const MESH_LAYOUT_VERSION: u32 = 2;
/// Words in the header; `HEADER_WORDS` in the shaders.
pub const HEADER_WORDS: usize = 8;
/// Words in each descriptor; `DESC_WORDS` in the shaders.
pub const DESC_WORDS: usize = 16;
/// The largest edge capacity a mesh may have; `MAX_EDGE_CAPACITY` in the
/// shaders.
pub const MAX_EDGE_CAPACITY: u32 = 0x7fff_ffff;
/// Words in each mesh's result block in the edit buffer;
/// `FLIP_RESULT_WORDS` in the shaders.
pub const FLIP_RESULT_WORDS: u32 = 16;
/// Words per flip candidate; `FLIP_CANDIDATE_WORDS` in the shaders.
pub const FLIP_CANDIDATE_WORDS: u32 = 5;

/// One mesh's descriptor; `MeshDesc` in the shaders, word for word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshDesc {
    pub ev: u32,
    pub fe: u32,
    pub ef: u32,
    pub vertex_count: u32,
    pub edge_count: u32,
    pub face_count: u32,
    pub vertex_capacity: u32,
    pub edge_capacity: u32,
    pub face_capacity: u32,
    pub vertex_base: u32,
    pub edge_base: u32,
    pub face_base: u32,
    pub revision: u32,
    pub claim_base: u32,
    pub edit_base: u32,
    /// Where the VE relation starts, one word per vertex of capacity.
    pub ve: u32,
}

impl MeshDesc {
    /// The descriptor's words, in the shaders' order.
    pub fn words(&self) -> [u32; DESC_WORDS] {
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
    pub fn from_words(w: &[u32]) -> Self {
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
pub enum LayoutError {
    /// A triangle of mesh `mesh` names a vertex at or above its vertex count.
    VertexOutOfRange { mesh: usize, face: usize },
    /// Mesh `mesh` is not an oriented manifold surface; `reason` says where.
    NotManifold { mesh: usize, reason: String },
    /// A buffer or index would not fit in `u32`.
    TooLarge,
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

/// One mesh's relations with mesh-local IDs, before packing or after
/// reading a packed buffer back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshRelations {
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
    /// Builds the relations of consistently wound `triangles` over vertices
    /// `0..vertex_count`. Edges are numbered in the order the faces first
    /// use them, and an interior vertex names its lowest-numbered edge. The
    /// triangles must already have passed [`check_surface`].
    pub fn build(vertex_count: usize, triangles: &[[u32; 3]]) -> Self {
        let mut edges: HashMap<[u32; 2], u32> = HashMap::new();
        let mut out = Self {
            ev: Vec::new(),
            fe: Vec::new(),
            ef: Vec::new(),
            ve: vec![INVALID; vertex_count],
        };
        for (f, t) in triangles.iter().enumerate() {
            for i in 0..3 {
                // Reuse the edge if the face next door already ran it the
                // other way; otherwise number a new one.
                let (from, to) = (t[i], t[(i + 1) % 3]);
                let (edge, reversed) = match edges.get(&[to, from]) {
                    Some(&edge) => (edge, 1),
                    None => {
                        let edge = (out.ev.len() / 2) as u32;
                        edges.insert([from, to], edge);
                        out.ev.extend([from, to]);
                        out.ef.extend([INVALID; 2]);
                        (edge, 0)
                    }
                };
                out.ef[(2 * edge + reversed) as usize] = f as u32;
                out.fe.push(edge << 1 | reversed);
            }
        }

        // Each vertex's lowest edge, then for a boundary vertex the boundary
        // edge whose one face starts at it: EF slot `end` holds a face that
        // starts the edge at `ev[2 * edge + end]`.
        for edge in 0..out.edge_count() as u32 {
            for end in 0..2 {
                let v = out.ev[(2 * edge + end) as usize] as usize;
                if out.ve[v] == INVALID {
                    out.ve[v] = edge << 1 | end;
                }
            }
        }
        for edge in 0..out.edge_count() as u32 {
            let end = match (out.ef[2 * edge as usize], out.ef[2 * edge as usize + 1]) {
                (f, INVALID) if f != INVALID => 0,
                (INVALID, f) if f != INVALID => 1,
                _ => continue,
            };
            out.ve[out.ev[(2 * edge + end) as usize] as usize] = edge << 1 | end;
        }
        out
    }

    pub fn edge_count(&self) -> usize {
        self.ev.len() / 2
    }

    pub fn face_count(&self) -> usize {
        self.fe.len() / 3
    }

    /// Each face's three corners in winding order, read through FE and EV.
    pub fn triangles(&self) -> Vec<[u32; 3]> {
        self.fe
            .as_chunks::<3>()
            .0
            .iter()
            .map(|face| face.map(|w| self.ev[(2 * (w >> 1) + (w & 1)) as usize]))
            .collect()
    }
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
    let mut incident = vec![0u32; vertex_count];
    let mut start: Vec<Option<(u32, usize)>> = vec![None; vertex_count];
    for (f, t) in triangles.iter().enumerate() {
        for i in 0..3 {
            let v = t[i] as usize;
            incident[v] += 1;
            let preceded = directed.contains_key(&[t[(i + 1) % 3], t[i]]);
            if start[v].is_none() || !preceded {
                start[v] = Some((f as u32, i));
            }
        }
    }
    for v in 0..vertex_count {
        let Some((first, mut corner)) = start[v] else {
            continue;
        };
        let (mut face, mut visited) = (first, 0);
        loop {
            visited += 1;
            let t = triangles[face as usize];
            let into = [t[(corner + 2) % 3], t[corner]];
            match directed.get(&[into[1], into[0]]) {
                Some(&(next, at)) if next != first => (face, corner) = (next, at),
                _ => break,
            }
            if visited > incident[v] {
                break;
            }
        }
        if visited != incident[v] {
            return Err(format!(
                "vertex {v}: {} faces but a fan of {visited}",
                incident[v]
            ));
        }
    }
    Ok(Surface {
        edges,
        boundary_edges,
    })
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
        // Check each mesh and number its edges.
        let mut relations = Vec::with_capacity(meshes.len());
        for (m, mesh) in meshes.iter().enumerate() {
            let vertex_count = mesh.positions.len();
            if let Some(face) = mesh
                .triangles
                .iter()
                .position(|t| t.iter().any(|&v| v as usize >= vertex_count))
            {
                return Err(LayoutError::VertexOutOfRange { mesh: m, face });
            }
            check_surface(vertex_count, mesh.triangles)
                .map_err(|reason| LayoutError::NotManifold { mesh: m, reason })?;
            relations.push(MeshRelations::build(vertex_count, mesh.triangles));
        }

        // Place every mesh's relations and scratch after the descriptors.
        let fit = |x: u64| u32::try_from(x).map_err(|_| LayoutError::TooLarge);
        let prefix = (HEADER_WORDS + DESC_WORDS * meshes.len()) as u64;
        let (mut next, mut claims, mut edits) = (prefix, 0u64, 0u64);
        let [mut vertex_base, mut edge_base, mut face_base] = [0u64; 3];
        let mut descs = Vec::with_capacity(meshes.len());
        for (mesh, r) in meshes.iter().zip(&relations) {
            let counts = [mesh.positions.len(), r.edge_count(), r.face_count()].map(|c| c as u64);
            let [vc, ec, fc] = [0, 1, 2].map(|i| counts[i] + u64::from(mesh.spare[i]));
            let (vcap, ecap, fcap) = (fit(vc)?, fit(ec)?, fit(fc)?);
            let desc = MeshDesc {
                ev: fit(next)?,
                fe: fit(next + 2 * ec)?,
                ef: fit(next + 2 * ec + 3 * fc)?,
                vertex_count: fit(counts[0])?,
                edge_count: fit(counts[1])?,
                face_count: fit(counts[2])?,
                vertex_capacity: vcap,
                edge_capacity: ecap,
                face_capacity: fcap,
                vertex_base: fit(vertex_base)?,
                edge_base: fit(edge_base)?,
                face_base: fit(face_base)?,
                revision: 0,
                claim_base: fit(claims)?,
                edit_base: fit(edits)?,
                ve: fit(next + 4 * ec + 3 * fc)?,
            };
            next += mesh_relation_words(vcap, ecap, fcap);
            claims += flip_claim_words(vcap);
            edits += flip_edit_words(ecap);
            vertex_base += vc;
            edge_base += ec;
            face_base += fc;
            descs.push(desc);
        }

        // Write the header, the descriptors and the relations, spare rows
        // left INVALID.
        let total = fit(next)?;
        let mut words = vec![INVALID; total as usize];
        words[..HEADER_WORDS].copy_from_slice(&[
            MESH_MAGIC,
            MESH_LAYOUT_VERSION,
            total,
            fit(meshes.len() as u64)?,
            HEADER_WORDS as u32,
            DESC_WORDS as u32,
            0,
            0,
        ]);
        for (m, (d, r)) in descs.iter().zip(&relations).enumerate() {
            let at = HEADER_WORDS + DESC_WORDS * m;
            words[at..at + DESC_WORDS].copy_from_slice(&d.words());
            words[d.ev as usize..][..r.ev.len()].copy_from_slice(&r.ev);
            words[d.fe as usize..][..r.fe.len()].copy_from_slice(&r.fe);
            words[d.ef as usize..][..r.ef.len()].copy_from_slice(&r.ef);
            words[d.ve as usize..][..r.ve.len()].copy_from_slice(&r.ve);
        }

        // Positions at each vertex base, spare rows NaN.
        let mut positions = vec![[f32::NAN; 4]; vertex_base as usize];
        for (mesh, d) in meshes.iter().zip(&descs) {
            for (i, &[x, y, z]) in mesh.positions.iter().enumerate() {
                positions[d.vertex_base as usize + i] = [x, y, z, 1.];
            }
        }
        let batch = Self {
            words,
            descs,
            positions,
            claim_words: fit(claims)?,
            edit_words: fit(edits)?,
        };
        check_layout(&batch.words, batch.claim_words, batch.edit_words)?;
        Ok(batch)
    }

    /// Reads mesh `m`'s relations out of `words`, a packed buffer with this
    /// batch's descriptors, such as one read back from the GPU.
    pub fn relations(&self, words: &[u32], m: usize) -> MeshRelations {
        let d = &self.descs[m];
        let range = |start: u32, len: u32| words[start as usize..][..len as usize].to_vec();
        MeshRelations {
            ev: range(d.ev, 2 * d.edge_count),
            fe: range(d.fe, 3 * d.face_count),
            ef: range(d.ef, 2 * d.edge_count),
            ve: range(d.ve, d.vertex_count),
        }
    }
}

/// Checks that `words` is a valid packed buffer whose meshes need at most
/// `claim_words` and `edit_words` of scratch: the header matches this
/// layout and fits within the buffer (trailing padding is allowed), every count is within its capacity,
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
