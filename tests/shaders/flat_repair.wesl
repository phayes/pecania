// Standalone access tests for the private experimental repair index.
import mopmesh::workgroup::arrangement::{Pieces,VERTICES,PIECES};
import mopmesh::workgroup::repair_index::{Index,insert,erase,lookup};

@group(0) @binding(0) var<storage,read_write> status: array<u32>;

fn trial(id: u32) -> u32 {
    var index: Index;
    var pieces: Pieces;
    pieces.count = PIECES;
    let other = (id+1u)%PIECES;
    let third = (id+2u)%PIECES;
    for (var d = 0u; d < 4u; d++) {
        let v = vec3u(0u,VERTICES-4u+d,1u);
        let u = vec3u(v.y,0u,2u);
        pieces.triangles[id] = vec4u(v,0u);
        pieces.triangles[other] = vec4u(u,0u);
        insert(&index,id,v);
        let a = ((id+1u) << 5u) | v.z;
        let b = ((other+1u) << 5u) | u.z;
        if any(lookup(&index,&pieces,v.x,v.y) != vec3u(a,0u,0u)) { return 1u; }
        let hi = ((id+1u) << 5u) | v.y;
        if any(lookup(&index,&pieces,v.z,v.x) != vec3u(hi,0u,0u)) { return 2u; }
        insert(&index,other,u);
        if any(lookup(&index,&pieces,v.x,v.y) != vec3u(a,b,0u)) { return 3u; }
        @if(bench_membership) {
            let extra = vec3u(v.x,v.y,3u);
            pieces.triangles[third] = vec4u(extra,0u);
            insert(&index,third,extra);
            if lookup(&index,&pieces,v.y,v.x).z == 0u { return 4u; }
            erase(&index,third,extra);
        }
        erase(&index,id,v);
        if any(lookup(&index,&pieces,v.x,v.y) != vec3u(0u,b,0u)) { return 5u; }
        erase(&index,other,u);
        if any(lookup(&index,&pieces,v.x,v.y) != vec3u()) { return 6u; }
    }
    // Four adjacent columns can occupy one packed word. Change only one.
    for (var round_id = 0u; round_id < 2u; round_id++) {
        for (var j = 0u; j < 4u; j++) {
            let k = (id+j)%PIECES;
            let v = vec3u(0u,j+4u,8u+j+4u*round_id);
            if round_id != 0u { erase(&index,k,pieces.triangles[k].xyz); }
            pieces.triangles[k] = vec4u(v,0u);
            insert(&index,k,v);
        }
        for (var j = 0u; j < 4u; j++) {
            let k = (id+j)%PIECES;
            let want = ((k+1u) << 5u) | (8u+j+4u*round_id);
            if any(lookup(&index,&pieces,0u,j+4u) != vec3u(want,0u,0u)) { return 7u+round_id; }
        }
    }
    return 0u;
}

@compute @workgroup_size(64)
fn check(@builtin(local_invocation_index) i: u32) {
    if i < PIECES { status[i] = trial(i); }
}

// Synthetic access sequence on the actual pieces of the dense face.
// Each invocation owns a table. Measure the first construction, an
// additional construction, a pass over every directed side, or updates
// replacing one triangle at a time with its cyclic rotation.
@group(0) @binding(1) var<storage,read> input_rows: array<vec4u>;

@compute @workgroup_size(32)
fn replay(@builtin(local_invocation_index) lane: u32) {
    var index: Index;
    var pieces: Pieces;
    let params = input_rows[0];
    let count = params.x;
    pieces.count = count;
    for (var k=0u; k<count; k++) {
        let v = input_rows[k+1u];
        pieces.triangles[k] = v;
        insert(&index,k,v.xyz);
    }
    var hash = vec3u();
    for (var round_id=0u; round_id<params.z; round_id++) {
        if params.y == 1u { index = Index(); }
        for (var n=0u; n<count; n++) {
            let id = (n+lane+round_id)%count;
            let v = pieces.triangles[id].xyz;
            if params.y == 1u {
                // Rebuild from a cleared index.
                insert(&index,id,v);
            } else if params.y == 2u {
                hash += lookup(&index,&pieces,v.x,v.y);
                hash += lookup(&index,&pieces,v.y,v.z);
                hash += lookup(&index,&pieces,v.z,v.x);
            } else if params.y == 3u {
                erase(&index,id,v);
                pieces.triangles[id] = vec4u(v.yzx,0u);
                insert(&index,id,v.yzx);
            }
        }
        let v = pieces.triangles[(lane+round_id)%count].xyz;
        hash ^= lookup(&index,&pieces,v.x,v.y);
    }
    status[lane] = hash.x ^ (hash.y << 1u) ^ (hash.z << 31u);
}
