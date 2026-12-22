//! Sizes of the parts of an encoded meshlet, which the encoder and decoder share.
//!
//! The bytes hold the vertex steps, the corners that cannot be predicted, a gap, two
//! control bits per vertex and four bits per triangle. The gap makes the part after
//! the corners at least 16 bytes long. The last two parts have a fixed size, so a
//! decoder finds them from the end.

/// Returns the size of the gap, the control bits and the triangle codes, in bytes.
public fn tail_bytes(vertices: u32, triangles: u32) -> u32 {
    return max(control_bytes(vertices) + code_bytes(triangles), 16u);
}

/// Returns the size of the control bits, in bytes.
public fn control_bytes(vertices: u32) -> u32 {
    return (vertices + 3u) / 4u;
}

/// Returns the size of the triangle codes, in bytes.
public fn code_bytes(triangles: u32) -> u32 {
    return (triangles + 1u) / 2u;
}
