import pecania::simplification::qem::{
    GridQuadric, vertex_quadric, plane_quadric, add_quadrics, quadric_cost, quadric_fits,
};

struct Trial {
    a: vec4u,
    b: vec4u,
    c: vec4u,
    d: vec4u,
    sample: vec4u,
    counts: vec4u,
}
@group(0) @binding(0) var<storage, read> tests: array<Trial>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4u>;

fn repeat_sum(q: GridQuadric, count: u32) -> GridQuadric {
    var out: GridQuadric;
    var power = q;
    for (var n = count; n != 0u; n >>= 1u) {
        if (n & 1u) != 0u { out = add_quadrics(out, power); }
        if n > 1u { power = add_quadrics(power, power); }
    }
    return out;
}

@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&tests) { return; }
    let t = tests[id.x];
    let planes = t.counts.x;
    let vertices = t.counts.y;
    let p = repeat_sum(plane_quadric(t.a.xyz,t.b.xyz,t.c.xyz), planes / 3u);
    let q = repeat_sum(plane_quadric(t.d.xyz,t.c.xyz,t.b.xyz), planes - planes / 3u);
    let a = repeat_sum(vertex_quadric(t.a), vertices / 2u);
    let d = repeat_sum(vertex_quadric(t.d), vertices - vertices / 2u);
    let first = add_quadrics(add_quadrics(p, a), add_quadrics(q, d));
    let second = add_quadrics(add_quadrics(a, d), add_quadrics(q, p));
    let cost = quadric_cost(first, t.sample, t.counts.z);
    let other = quadric_cost(second, t.sample, t.counts.z);
    let fits = quadric_fits(cost, t.counts.w);
    output[id.x] = vec4u(cost.words, u32(fits), u32(all(other.words == cost.words)));
}
