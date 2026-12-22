import pecania::geom::rational::{RationalPoint, projected_turn};
import nibe_gpu::math::integer::wide::I128;
import workgroup::context::WORKGROUP_SIZE;

// Each case has 49 words: three points of four 128-bit numbers, then the expected turns.
@group(1) @binding(0) var<storage, read> triples: array<u32>;

fn number(i: u32) -> I128 {
    return I128(vec4u(triples[i],triples[i+1u],triples[i+2u],triples[i+3u]));
}

fn point(i: u32) -> RationalPoint {
    return RationalPoint(array(number(i),number(i+4u),number(i+8u)),number(i+12u));
}

// Exact answers for coordinates of up to 126 bits, points on one line, and points that are
// off the line by the smallest possible step.
@buffer(triples, fixture(turns.triples))
@dispatch(8,1,1)
@expects(0u)
fn test_projected_turn_matches_exact_integers(@builtin(global_invocation_id) id: vec3u) -> u32 {
    let cases = arrayLength(&triples)/49u;
    if cases != 524u { return 0xffffffffu; }
    for (var i = id.x; i < cases; i += 8u*WORKGROUP_SIZE) {
        let j = i*49u;
        let a = point(j);
        let b = point(j+16u);
        let c = point(j+32u);
        for (var axis = 0u; axis < 3u; axis++) {
            let expected = i32((triples[j+48u] >> (2u*axis)) & 3u) - 1i;
            if projected_turn(a,b,c,axis) != expected { return i+1u; }
        }
    }
    return 0u;
}
