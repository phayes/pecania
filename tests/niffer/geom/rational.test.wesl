import pecania::geom::rational::{RationalPoint, projected_turn};
import nibe_gpu::math::integer::wide::I128;
import workgroup::context::WORKGROUP_SIZE;

// Each 49-word case starts with three points of 16 words each. Each point stores
// x, y, z and a shared denominator as 128-bit integers, lowest word first.
// The last word packs each expected turn plus 1 into two bits per axis.
@group(1) @binding(0) var<storage, read> triples: array<u32>;

fn number(i: u32) -> I128 {
    return I128(vec4u(triples[i],triples[i+1u],triples[i+2u],triples[i+3u]));
}

fn point(i: u32) -> RationalPoint {
    return RationalPoint(array(number(i),number(i+4u),number(i+8u)),number(i+12u));
}

// Check all three projections against exact integer results. Cases include 126-bit
// numerators and triples on a line. Changing one number by 1 can produce a
// left or right turn. A mismatch returns the case number, starting at 1.
@buffer(triples, fixture(turns.triples))
@dispatch(8,1,1)
@expects(0u)
fn test_projected_turn_matches_exact_integers(@builtin(global_invocation_id) id: vec3u) -> u32 {
    let cases = arrayLength(&triples)/49u;
    if cases != 529u { return 0xffffffffu; }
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
