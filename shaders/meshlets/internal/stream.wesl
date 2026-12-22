//! Byte layout shared by the meshlet encoder and decoder.
//!
//! Vertex steps come first, followed by any triangle corners the decoder cannot
//! predict. Padding brings the remaining data to at least 16 bytes. The decoder works
//! back from the end using two control bits per vertex and four code bits per triangle,
//! rounding each section up to a whole byte.

/// Returns the combined size of the padding, vertex controls and triangle codes in
/// bytes.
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
