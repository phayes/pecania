// After zip the match workspace can hold one 128-byte proposal per
// source row. Only unchanged triangulations are eligible for merging.
import mopmesh::workgroup::split_face::Corner;
public struct SavedFace {
    corners: array<Corner,3>,
    pieces: array<vec4u,1>,
    vertices: u32,
    count: u32,
    status: u32,
    reserved: u32,
}

// Round this job's original 672-byte row offset up to a SavedFace.
// The gap is less than one record, even for odd, padded capacities.
public fn saved_start(first_row:u32)->u32 {
    let offset=first_row*672u;
    return offset/128u+u32(offset%128u!=0u);
}
