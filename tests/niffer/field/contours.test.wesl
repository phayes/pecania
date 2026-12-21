import pecania::field::contours::{Cell, contours, CUBES, SINGULAR, compare_products};
import package::geom::integer_oracles::{advance, draw};
import workgroup::context::WORKGROUP_SIZE;

@group(1) @binding(0) var<storage, read> answers: array<u32>;

// Replay every sign mask, its inverse, the binary masks, and monotone
// cells containing zeros and ties. The final rows stress product ordering.
fn cell_case(i: u32) -> Cell {
    var v: array<f32,8>;
    if i < 768u {
        let mask = select(i/2u, i-512u, i >= 512u);
        for (var j = 0u; j < 8u; j++) {
            let inside = (mask & (1u<<j)) != 0u;
            let x = select(1.0+f32(j)*0.25, -1.25-f32(j)*0.125, inside);
            v[j] = select(select(x,-x,i%2u == 1u), select(1.0,-1.0,inside), i >= 512u);
        }
    } else if i < 1280u {
        let k = i-768u;
        var state = advance(13579u,k*7u);
        let axis = 1u << (k%3u);
        for (var j = 0u; j < 8u; j++) {
            if (j&axis) != 0u { continue; }
            let a = f32((draw(&state)>>8u)%5u)-2.0;
            var b = a;
            if j != 0u { b = f32((draw(&state)>>8u)%5u)-2.0; }
            v[j] = min(a,b);
            v[j|axis] = max(a,b);
        }
    } else if i < 3328u {
        var state = advance(13579u,(i-1280u)*8u);
        for (var j = 0u; j < 4u; j++) {
            v[j] = bitcast<f32>(0x00800000u + draw(&state)%0x4e000000u);
        }
    } else {
        let k = i-3328u;
        let exponent = array(1u,27u,107u,127u,147u,156u)[k/3u];
        let x = exponent << 23u;
        v[0] = bitcast<f32>(x);
        v[1] = bitcast<f32>(x+k%3u);
        v[2] = bitcast<f32>(x+1u);
        v[3] = v[2];
    }
    return Cell(v);
}

@buffer(answers, fixture(cells.expected))
@dispatch(16,1,1)
@expects(0u)
fn test_contour_graph_and_exact_product_order(@builtin(global_invocation_id) id: vec3u) -> u32 {
    if arrayLength(&answers) != 3346u { return 0xffffffffu; }
    for (var i = id.x; i < 3346u; i += 16u*WORKGROUP_SIZE) {
        let f = cell_case(i);
        let v = f.values;
        let word = answers[i];
        if u32(compare_products(v[0],v[1],v[2],v[3])+1i) != (word&3u) { return i+1u; }
        if i < 1280u {
            let c = contours(f,CUBES);
            if c.status != ((word>>2u)&7u) { return i+1u; }
            if c.status != SINGULAR && (countOneBits(c.edges) != ((word>>5u)&15u)
                || c.loops != word>>9u) { return i+1u; }
        }
    }
    return 0u;
}
