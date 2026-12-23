//! Place a Surface Nets vertex from the eight corner bits of a cell. Useful
//! for a render proxy where a single vertex per mixed cell is intentional.
//! Ambiguous cells can join components. Use contours for topology-checked
//! solid extraction.
public struct BinaryNet {
    position: vec3f,
    crossings: u32,
}

/// Corner i has coordinates (i & 1, i >> 1 & 1, i >> 2 & 1).
/// Average the midpoints of all sign-changing edges in the unit cube.
/// An unmixed cell returns its centre and a zero count. No barriers,
/// bindings, dynamic loops, gradient samples or threshold parameter.
public fn binary_net(bits: u32) -> BinaryNet {
    let m = bits & 255u;
    // One bit per low endpoint for each of the three edge directions.
    let x = (m ^ (m >> 1u)) & 0x55u;
    let y = (m ^ (m >> 2u)) & 0x33u;
    let z = (m ^ (m >> 4u)) & 0x0fu;
    let parallel = countOneBits(vec3u(x,y,z));
    let n = parallel.x + parallel.y + parallel.z;
    // Coordinates along an edge contribute 1/2. The other coordinates
    // contribute 1 iff their corresponding corner bit is set.
    let a = countOneBits(vec3u(y,z,x) & vec3u(0xaa,0xcc,0xf0));
    let b = countOneBits(vec3u(z,x,y) & vec3u(0xaa,0xcc,0xf0));
    let twice = parallel + 2u * (a + b);
    let p = vec3f(twice) * (0.5 / f32(max(n,1u)));
    return BinaryNet(select(vec3f(0.5), p, n != 0u), n);
}
