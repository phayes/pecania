import pecania::workgroup::grid::delaunay_grid;

struct Case {
    a: vec2i,
    b: vec2i,
    c: vec2i,
    d: vec2i,
}
@group(0) @binding(0) var<storage, read> cases: array<Case>;
@group(0) @binding(1) var<storage, read_write> decisions: array<vec2u>;

@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&cases) { return; }
    let p = cases[id.x];
    let result = delaunay_grid(p.a, p.b, p.c, p.d);
    decisions[id.x] = vec2(result.status, select(0u, 1u, result.wanted));
}
