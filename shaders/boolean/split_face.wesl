//! Cut one triangle into pieces and compute the source weights of their
//! corners.
import package::boolean::arrangement::{VERTICES,PIECES};
import package::geom::source::SourceTriangle;
import package::spatial::prepared::FaceFeatures;
import package::boolean::pair::{PairReport,Candidates};
import package::boolean::cuts::Cuts;
import package::boolean::internal::splitter::split_blocks;
@if(compact_first)
import package::boolean::arrangement::{WIDE_VERTICES,WIDE_PIECES};

public const SPLIT_OK = 1u;
public const TOO_DENSE = 2u;
public const BAD_CONSTRAINT = 3u;
public const PRECISION = 4u;
public const WEIGHTS = 5u;

public struct Corner {
    position: vec3f,
    a: u32,
    weights: vec3f,
    b: u32,
}

/// Source face and operand are implicit in the slot. Piece w holds
/// one barrier bit per directed edge, starting at its first corner.
public struct FaceSplit {
    // Adaptive jobs first run the compact arithmetic in wide storage.
    // A retry can keep each lane's successful prefix in place.
    @if(compact_first) corners: array<Corner,WIDE_VERTICES>,
    @if(compact_first) pieces: array<vec4u,WIDE_PIECES>,
    @if(!compact_first)
    corners: array<Corner,VERTICES>,
    @if(!compact_first)
    pieces: array<vec4u,PIECES>,
    vertices: u32,
    count: u32,
    status: u32,
    reserved: u32,
}

@if(!fused_boolean)
public alias Splits = ptr<storage,array<FaceSplit>,read>;
@if(fused_boolean)
public alias Splits = ptr<storage,array<FaceSplit>,read_write>;

public fn corner_key(c: Corner) -> vec2u {
    return vec2u(c.a,c.b);
}

public fn split_face(side: u32, face: u32, t: SourceTriangle, f: FaceFeatures,
                     r: PairReport, ids: Candidates, cuts: Cuts) -> FaceSplit {
    return split_blocks(side,face,t,f,r,ids,cuts,0xffffffffu);
}
