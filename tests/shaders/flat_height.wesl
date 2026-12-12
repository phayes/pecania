import mopmesh::workgroup::height::{height_error_grid, height_located, height_error_cmp, height_error_over};

struct Case { first: array<vec4i,4>, second: array<vec4i,4> }
struct Answer {
    site: u32,
    slot: u32,
    numerator: array<u32,4>,
    denominator: array<u32,2>,
    comparison: i32,
    over: u32,
}
@group(0) @binding(0) var<storage, read> cases: array<Case>;
@group(0) @binding(1) var<storage, read_write> answers: array<Answer>;

@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&cases) { return; }
    let a = cases[i].first;
    let b = cases[i].second;
    let x = height_error_grid(a[0].xyz,a[1].xyz,a[2].xyz,a[3].xyz);
    let y = height_error_grid(b[0].xyz,b[1].xyz,b[2].xyz,b[3].xyz);
    var order = 2;
    if height_located(x) && height_located(y) { order = height_error_cmp(x,y); }
    let n = x.numerator.words;
    let d = x.denominator.words;
    answers[i] = Answer(x.site,x.slot,array(n.x,n.y,n.z,n.w),array(d.x,d.y),order,
        select(0u,1u,height_error_over(x,bitcast<u32>(a[3].w))));
}
