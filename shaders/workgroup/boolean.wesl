// Boolean boundary selection is local once the pair has been classified.
// All outputs refer to the exact same pair allocation.
import super::pair::PairJob;
import super::classification::{INSIDE,ALIGNED,OPPOSED};
import super::verify_split::{piece_face,piece_local,REVERSED};
import super::layout::INVALID;
import super::split_face::{Corner,Splits};

public const UNION = 1u;
public const INTERSECTION = 2u;
public const DIFFERENCE = 3u;
public const REVERSE_DIFFERENCE = 4u;
public const XOR = 5u;

public const SELECTED = 1u;
public const INDEXED = 2u;
public const VALID = 3u;
public const NO_PAIR = 4u;
public const STALE = 5u;
public const CAPACITY = 6u;
public const RESOURCE = 7u;
public const WORK_LIMIT = 8u;
public const NON_MANIFOLD = 9u;
public const NOT_SOLID = 10u;
public const PEER_FAILED = 11u;
public const STITCH_MISMATCH = 12u;

public struct BooleanReport {
    job: PairJob,
    operation: u32,
    status: u32,
    capacity: u32,
    faces: u32,
    vertices: u32,
    source_base: u32,
    faces_a: u32,
    faces_b: u32,
    build: u32,
    solid: u32,
    epoch: u32,
    form: u32,
}

public alias Reports = ptr<storage,array<BooleanReport>,read>;
public alias Origins = ptr<storage,array<u32>,read>;

fn member(op: u32, a: bool, b: bool) -> bool {
    switch op {
        case UNION: { return a || b; }
        case INTERSECTION: { return a && b; }
        case DIFFERENCE: { return a && !b; }
        case REVERSE_DIFFERENCE: { return b && !a; }
        default: { return a != b; }
    }
}

// A coincident pair has exactly one donor. Evaluate occupancy behind
// and ahead of the oriented fragment, and point away from material.
public fn orientation(op: u32, from_b: bool, side: u32) -> u32 {
    if from_b != (op == REVERSE_DIFFERENCE) && (side == ALIGNED || side == OPPOSED) { return INVALID; }
    let inner = side == INSIDE || side == ALIGNED;
    let outer = side == INSIDE || side == OPPOSED;
    let back = member(op,!from_b || inner,from_b || inner);
    let front = member(op,from_b && outer,!from_b && outer);
    if back == front { return INVALID; }
    return select(0u,REVERSED,front);
}

// An origin packs the job-relative piece ID and an optional winding flip.
// The caller takes the source triangle from A or B according to faces_a.
public fn corner(faces: Splits, source_base: u32, origin: u32, k: u32) -> Corner {
    let row = source_base+piece_face(origin);
    let t = (*faces)[row].pieces[piece_local(origin)];
    let j = select(k,3u-k,k != 0u && (origin & REVERSED) != 0u);
    return (*faces)[row].corners[t[j]];
}
