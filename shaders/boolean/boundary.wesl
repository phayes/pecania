//! Decide which triangle pieces to keep and which to reverse for a Boolean result.
//! All outputs refer to the exact same pair allocation.
import package::boolean::construction::{UNION, INTERSECTION, DIFFERENCE, REVERSE_DIFFERENCE};
import package::boolean::classification::{INSIDE,ALIGNED,OPPOSED};
import package::boolean::fragment::{piece_face,piece_local,REVERSED};
import package::mesh::layout::INVALID;
import package::boolean::split_face::{Corner,Splits};
import package::boolean::internal::boundary_pages::page_row;

fn member(op: u32, a: bool, b: bool) -> bool {
    switch op {
        case UNION: { return a || b; }
        case INTERSECTION: { return a && b; }
        case DIFFERENCE: { return a && !b; }
        case REVERSE_DIFFERENCE: { return b && !a; }
        default: { return a != b; }
    }
}

/// A coincident pair has exactly one donor. Evaluate occupancy behind
/// and ahead of the oriented fragment, and point away from material.
public fn orientation(op: u32, from_b: bool, side: u32) -> u32 {
    if from_b != (op == REVERSE_DIFFERENCE) && (side == ALIGNED || side == OPPOSED) { return INVALID; }
    let inner = side == INSIDE || side == ALIGNED;
    let outer = side == INSIDE || side == OPPOSED;
    let back = member(op,!from_b || inner,from_b || inner);
    let front = member(op,from_b && outer,!from_b && outer);
    if back == front { return INVALID; }
    return select(0u,REVERSED,front);
}

/// An origin packs the job-relative piece ID and an optional winding flip.
/// The caller takes the source triangle from A or B according to faces_a.
public fn corner(faces: Splits, source_base: u32, origin: u32, k: u32) -> Corner {
    let row = page_row(faces,source_base+piece_face(origin),origin);
    let t = (*faces)[row].pieces[piece_local(origin)];
    let j = select(k,3u-k,k != 0u && (origin & REVERSED) != 0u);
    return (*faces)[row].corners[t[j]];
}
