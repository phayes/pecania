import mopmesh::workgroup::edit_guards::within_travel;

@group(0) @binding(0) var<storage,read> pairs: array<vec4f>;
@group(0) @binding(1) var<storage,read_write> accept: array<u32>;

@compute @workgroup_size(1)
fn test_travel(@builtin(workgroup_id) group:vec3u) {
    let i=group.x;
    let a=pairs[2u*i];
    let b=pairs[2u*i+1u].xyz;
    let delta=a.xyz-b;
    accept[i]=u32(within_travel(a.xyz,b,dot(delta,delta),a.w));
}
