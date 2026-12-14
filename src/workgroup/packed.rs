//! Attribute bounds and GPU validation options.
use super::layout::{LayoutError, MeshDesc};
use crate::ElementKind;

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

impl ValidationRules {
    /// Require a simplicial complex. Isolated vertices are allowed.
    pub const fn simplicial() -> Self {
        Self {
            pillow_allowed: false,
        }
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
            let (base, capacity) = d.attribute_range(a.kind);
            if capacity != 0 && base + capacity > a.len / a.stride {
                return Err(LayoutError::AttributeRange { mesh, binding });
            }
        }
    }
    Ok(())
}
