// Diagnostic on the tiny, independently checked cavity fixture only.
// Each slot reserves 16 vertices and 24 triangles. Translate before
// taking the signed determinant, then sum on a balanced tree.
@group(0) @binding(0) var<storage,read> positions: array<vec4f>;
@group(0) @binding(1) var<storage,read> indices: array<u32>;
@group(0) @binding(2) var<storage,read> counts: array<vec2u>;
@group(0) @binding(3) var<storage,read_write> volumes: array<f32>;
var<workgroup> terms: array<f32,32>;

@compute @workgroup_size(32)
fn volumes_of_shells(@builtin(local_invocation_index) i:u32,
                     @builtin(workgroup_id) group:vec3u) {
    let m=group.x;
    let base=16u*m;
    var term=0.;
    if i<counts[m].y {
        let first=3u*(24u*m+i);
        let o=positions[base].xyz;
        let a=positions[base+indices[first]].xyz-o;
        let b=positions[base+indices[first+1u]].xyz-o;
        let c=positions[base+indices[first+2u]].xyz-o;
        term=dot(a,cross(b,c));
    }
    terms[i]=term;
    workgroupBarrier();
    for(var step=16u;step>0u;step/=2u){
        if i<step { terms[i]+=terms[i+step]; }
        workgroupBarrier();
    }
    if i==0u { volumes[m]=terms[0]/6.; }
}
