//! Split piece addresses, connectivity and geometry shared by Boolean stages.
import nibe_gpu::geom::box::Box_3d_f32;
import package::boolean::arrangement::PIECES;
import package::geom::source::{SourceTriangle, source_triangle, HIT};
import package::boolean::split_face::{Splits, corner_key};
@if(deferred_quality)
import package::boolean::internal::splitter::predicate_triangle;

/// xyz identify the unique neighbor across each directed edge on
/// this operand. w names the coincident piece on the other operand
/// or INVALID. The top bit of a coincident ID marks opposite winding.
public struct Neighbors {
    links: array<vec4u,PIECES>,
}

@if(!fused_boolean)
public alias Links = ptr<storage,array<Neighbors>,read>;
@if(fused_boolean)
public alias Links = ptr<storage,array<Neighbors>,read_write>;
public const REVERSED = 0x80000000u;

public fn piece_id(face: u32, piece: u32) -> u32 { return (face << 6u) | piece; }
/// The maximum of 65,536 faces per operand fits 17 bits. Direct
/// boundaries use bits 23..30 to locate sparse donor pages.
public fn piece_face(id: u32) -> u32 { return (id >> 6u) & 0x1ffffu; }
public fn piece_local(id: u32) -> u32 { return id & 63u; }

public struct Fragment {
    t: SourceTriangle,
    keys: array<vec2u,3>,
    flags: u32,
}

public fn fragment(faces: Splits, row: u32, part: u32) -> Fragment {
    let v = (*faces)[row].pieces[part];
    let a = (*faces)[row].corners[v.x];
    let b = (*faces)[row].corners[v.y];
    let c = (*faces)[row].corners[v.z];
    var t = source_triangle(a.position,b.position,c.position);
    @if(deferred_quality)
    if t.kind != HIT { t = predicate_triangle(a.position,b.position,c.position); }
    return Fragment(t,
        array(corner_key(a),corner_key(b),corner_key(c)),v.w);
}

public fn bounds(faces: Splits, row: u32, indices: vec3u) -> Box_3d_f32 {
    let a = (*faces)[row].corners[indices.x].position;
    let b = (*faces)[row].corners[indices.y].position;
    let c = (*faces)[row].corners[indices.z].position;
    return Box_3d_f32(min(a,min(b,c)),max(a,max(b,c)));
}
