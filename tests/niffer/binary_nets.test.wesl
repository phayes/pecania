import pecania::workgroup::binary_nets::binary_net;

@expects(0u)
fn test_all_binary_cells() -> u32 {
    for (var m = 0u; m < 256u; m++) {
        var sum = vec3f();
        var count = 0u;
        for (var a = 0u; a < 8u; a++) {
            for (var k = 0u; k < 3u; k++) {
                let b = a | (1u << k);
                if (((m >> a) ^ (m >> b)) & 1u) == 0u { continue; }
                var pos = vec3f(vec3u(a,a >> 1u,a >> 2u) & vec3u(1u));
                pos[k] = 0.5;
                sum += pos;
                count++;
            }
        }
        let net = binary_net(m | 0xff00u);
        let expected = select(vec3f(0.5),sum / f32(max(count,1u)),count != 0u);
        if count != net.crossings || distance(net.position,expected) > 0.000001 { return m + 1u; }
    }
    return 0u;
}
