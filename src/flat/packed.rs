//! Validation of a packed batch supplied by a caller. Decode the buffer
//! afresh, even when the caller built an earlier version of it here.
use super::layout::{INVALID, LayoutError, MeshDesc, check_layout};
use crate::ElementKind;
use std::collections::HashSet;

/// One shader array indexed as `stride * (base + id) + slot`. Length and
/// stride count array entries, e.g. three vec2 values per face for corner UVs.
#[derive(Clone, Copy, Debug)]
pub struct AttributeBinding {
    /// Which base and capacity address this array.
    pub kind: ElementKind,
    /// Number of entries in the bound array, measured in shader elements.
    pub len: u32,
    /// Nonzero entries per mesh element. Use three for face corners.
    pub stride: u32,
}

/// Precedence within a mesh, also the GPU diagnostic order. The element ID
/// identifies a row in the relation that failed the check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
#[repr(u32)]
pub enum FaultKind {
    /// An edge endpoint is outside the live vertex range.
    EdgeVertex = 0,
    /// An oriented edge of a face is outside the live edge range.
    FaceEdge,
    /// An edge references a missing face ID other than INVALID.
    EdgeFace,
    /// A face fails to form a directed cycle through three distinct vertices.
    FaceCycle,
    /// An oriented FE entry lacks the matching EF slot.
    FaceBacklink,
    /// An edge has no incident face or an EF slot has no matching FE entry.
    EdgeBacklink,
    /// An incident edge seed violates the endpoint, boundary or isolation rule.
    VertexEdge,
    /// A vertex has more than one fan.
    VertexFan,
    /// The higher numbered edge of a repeated unordered pair.
    DuplicateEdge,
    /// Lower face ID of a pair on the same three vertices in opposite
    /// winding. Only checked when [ValidationRules::pillow_allowed] is false.
    Pillow,
}

/// Invalid packed layout, binding, or topology.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ValidationError {
    Layout(LayoutError),
    Topology {
        mesh: usize,
        kind: FaultKind,
        element: u32,
    },
}

/// Optional restrictions on otherwise valid topology. The default
/// permits two triangles on the same three vertices in opposite winding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ValidationRules {
    /// Whether a two-face closed component is allowed.
    pub pillow_allowed: bool,
}

impl Default for ValidationRules {
    fn default() -> Self {
        Self {
            pillow_allowed: true,
        }
    }
}

/// Validate all packed ranges, including scratch for flips and capacity
/// in every supplied array, before reading any topology. Pass all bindings
/// the kernel will use. Omit attributes for topology-only checks.
///
/// Geometry and application-specific constraints are outside this check.
/// The first topology error is chosen by mesh, then fault kind, then row.
/// On success the returned descriptors describe this version of the words.
pub fn validate_packed(
    words: &[u32],
    claim_words: u32,
    edit_words: u32,
    attributes: &[AttributeBinding],
) -> Result<Vec<MeshDesc>, ValidationError> {
    ValidationRules::default().validate_packed(words, claim_words, edit_words, attributes)
}

impl ValidationRules {
    /// Require a simplicial complex. Isolated vertices are allowed.
    pub const fn simplicial() -> Self {
        Self {
            pillow_allowed: false,
        }
    }

    /// Apply these rules after all mandatory [validate_packed] checks
    /// on each mesh. Faults are ordered by mesh, kind and row.
    pub fn validate_packed(
        self,
        words: &[u32],
        claim_words: u32,
        edit_words: u32,
        attributes: &[AttributeBinding],
    ) -> Result<Vec<MeshDesc>, ValidationError> {
        let descs =
            check_layout(words, claim_words, edit_words).map_err(ValidationError::Layout)?;
        check_attributes(&descs, attributes).map_err(ValidationError::Layout)?;
        for (mesh, d) in descs.iter().enumerate() {
            if let Err((kind, element)) = check_topology(words, d, self) {
                return Err(ValidationError::Topology {
                    mesh,
                    kind,
                    element: element as u32,
                });
            }
        }
        Ok(descs)
    }
}

pub(super) fn check_attributes(
    descs: &[MeshDesc],
    attributes: &[AttributeBinding],
) -> Result<(), LayoutError> {
    if let Some(binding) = attributes.iter().position(|a| a.stride == 0) {
        return Err(LayoutError::ZeroStride { binding });
    }
    for (mesh, d) in descs.iter().enumerate() {
        for (binding, a) in attributes.iter().enumerate() {
            let (base, capacity) = match a.kind {
                ElementKind::Vertex => (d.vertex_base, d.vertex_capacity),
                ElementKind::Edge => (d.edge_base, d.edge_capacity),
                ElementKind::Face => (d.face_base, d.face_capacity),
            };
            // check_layout already proved base + capacity fits in u32.
            if capacity != 0 && base + capacity > a.len / a.stride {
                return Err(LayoutError::AttributeRange { mesh, binding });
            }
        }
    }
    Ok(())
}

/// Only called after validating all ranges. In particular the live rows
/// are inside the packed buffer, even when their contents are arbitrary.
fn check_topology(
    words: &[u32],
    d: &MeshDesc,
    rules: ValidationRules,
) -> Result<(), (FaultKind, usize)> {
    use FaultKind::*;
    let live = |base: u32, count: u32| &words[base as usize..][..count as usize];
    let ev = live(d.ev, 2 * d.edge_count);
    let ef = live(d.ef, 2 * d.edge_count);
    let faces = live(d.fe, 3 * d.face_count).as_chunks::<3>().0;
    let ve = live(d.ve, d.vertex_count);

    // Packed words are also indices into the flattened EV and EF arrays.
    if let Some(i) = ev.iter().position(|&v| v >= d.vertex_count) {
        return Err((EdgeVertex, i / 2));
    }
    if let Some(f) = faces
        .iter()
        .position(|face| face.iter().any(|&w| w >> 1 >= d.edge_count))
    {
        return Err((FaceEdge, f));
    }
    if let Some(i) = ef.iter().position(|&f| f != INVALID && f >= d.face_count) {
        return Err((EdgeFace, i / 2));
    }

    for (f, face) in faces.iter().enumerate() {
        for i in 0..3 {
            let start = ev[face[i] as usize];
            let end = ev[(face[i] ^ 1) as usize];
            if start == end || end != ev[face[(i + 1) % 3] as usize] {
                return Err((FaceCycle, f));
            }
        }
    }
    for (f, face) in faces.iter().enumerate() {
        if face.iter().any(|&w| ef[w as usize] != f as u32) {
            return Err((FaceBacklink, f));
        }
    }
    for (e, pair) in ef.as_chunks::<2>().0.iter().enumerate() {
        if *pair == [INVALID; 2]
            || pair.iter().enumerate().any(|(end, &f)| {
                f != INVALID && !faces[f as usize].contains(&((2 * e + end) as u32))
            })
        {
            return Err((EdgeBacklink, e));
        }
    }

    let mut degree = vec![0usize; ve.len()];
    let mut boundary = vec![false; ve.len()];
    for (i, &v) in ev.iter().enumerate() {
        degree[v as usize] += 1;
        boundary[v as usize] |= ef[i] == INVALID || ef[i ^ 1] == INVALID;
    }
    for (v, &seed) in ve.iter().enumerate() {
        let i = seed as usize;
        let valid = if degree[v] == 0 {
            seed == INVALID
        } else {
            ev.get(i) == Some(&(v as u32))
                && (!boundary[v] || (ef[i] != INVALID && ef[i ^ 1] == INVALID))
        };
        if !valid {
            return Err((VertexEdge, v));
        }
    }

    // Build the link at each vertex directly from face corners. Each end
    // has at most one successor and predecessor by the incidence checks.
    // From a boundary seed we must see the entire open path. Otherwise the
    // cycle through the seed must exhaust the incident edges.
    let mut next = vec![INVALID; ev.len()];
    for &[a, b, c] in faces {
        next[a as usize] = c ^ 1;
        next[b as usize] = a ^ 1;
        next[c as usize] = b ^ 1;
    }
    for (v, &seed) in ve.iter().enumerate() {
        let mut word = seed;
        for step in 0..degree[v] {
            if word == INVALID || (step != 0 && word == seed) {
                return Err((VertexFan, v));
            }
            word = next[word as usize];
        }
        let expected_end = if boundary[v] { INVALID } else { seed };
        if word != expected_end {
            return Err((VertexFan, v));
        }
    }

    let mut edges = HashSet::with_capacity(ev.len() / 2);
    for (e, &[a, b]) in ev.as_chunks::<2>().0.iter().enumerate() {
        if !edges.insert((a.min(b), a.max(b))) {
            return Err((DuplicateEdge, e));
        }
    }
    if !rules.pillow_allowed {
        // In a validated mesh an oppositely wound duplicate uses all
        // three reverse incidences. Count only the smaller face ID.
        for (f, face) in faces.iter().enumerate() {
            let [a, b, c] = face.map(|edge| ef[(edge ^ 1) as usize]);
            if a != INVALID && a > f as u32 && a == b && a == c {
                return Err((Pillow, f));
            }
        }
    }
    Ok(())
}
