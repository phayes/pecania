//! Compact surviving triangles and update vertex indices after cleanup.
//! Compact only after all edits have been agreed. The scratch rows
//! capture the original inputs, so direct output writes cannot race.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import package::boolean::construction::{BooleanReport,INDEXED};
import package::boolean::cleanup::{Row,Donor,CHANGED,NEW};

@group(0) @binding(0) var<storage,read> prior: array<BooleanReport>;
@group(0) @binding(1) var<storage,read_write> work: array<Row>;
@group(0) @binding(2) var<storage,read_write> origins: array<u32>;
@group(0) @binding(3) var<storage,read_write> points: array<vec4f>;
@group(0) @binding(4) var<storage,read_write> indices: array<u32>;
@group(0) @binding(5) var<storage,read_write> counts: array<vec2u>;
@group(0) @binding(6) var<storage,read_write> donors: array<Donor>;
@group(0) @binding(7) var<storage,read_write> reports: array<BooleanReport>;

fn targets(base: u32, f: u32) -> vec3u {
    var result: vec3u;
    for (var k=0u; k<3u; k++) {
        result[k]=work[base+work[base+3u*f+k].vertex].survivor;
    }
    return result;
}
fn survives(t: vec3u) -> bool {return t.x!=t.y && t.y!=t.z && t.z!=t.x;}

fn repack(m: u32, ctx: WorkgroupContext) {
    var r=prior[m];
    let base=3u*m*r.capacity;
    let live=r.status==INDEXED;
    let nv=select(0u,r.vertices,live);
    let nf=select(0u,r.faces,live);
    // Contiguous lane ranges keep the original vertex and face order.
    let v0=ctx.index*nv/WORKGROUP_SIZE;
    let v1=(ctx.index+1u)*nv/WORKGROUP_SIZE;
    let f0=ctx.index*nf/WORKGROUP_SIZE;
    let f1=(ctx.index+1u)*nf/WORKGROUP_SIZE;
    var kept=0u;
    var count=0u;
    for (var v=v0; v<v1; v++) { kept+=u32(work[base+v].survivor==v); }
    for (var f=f0; f<f1; f++) { count+=u32(survives(targets(base,f))); }
    let verts=inclusive_scan_sum_total(kept,ctx);
    let tris=inclusive_scan_sum_total(count,ctx);
    var dst=verts.through-kept;
    for (var v=v0; v<v1; v++) {
        if work[base+v].survivor!=v { continue; }
        work[base+v].mapped=dst;
        points[base+dst]=vec4f(work[base+v].position,1.);
        dst++;
    }
    storageBarrier();
    dst=base/3u+tris.through-count;
    for (var f=f0; f<f1; f++) {
        let t=targets(base,f);
        if !survives(t) {continue;}
        origins[dst]=work[base+3u*f].origin;
        for (var k=0u; k<3u; k++) {
            let c=base+3u*f+k;
            let old=work[c].vertex;
            let kind=work[base+old].kind;
            let neighbor=work[base+3u*f+(k+1u)%3u].vertex;
            let changed=kind!=0u || work[base+neighbor].kind!=0u;
            let bits=work[c].flags | (kind<<4u) | select(0u,NEW|CHANGED,changed);
            indices[3u*dst+k]=work[base+t[k]].mapped;
            donors[3u*dst+k]=Donor(work[c].weights,work[c].source,bits,old,t[k],3u*f+k);
        }
        dst++;
    }
    if ctx.index==0u {
        if live {
            r.faces=tris.total;
            r.vertices=verts.total;
            counts[m]=vec2u(r.vertices,r.faces);
        }
        reports[m]=r;
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_repack(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                   @builtin(num_workgroups) groups: vec3u) {
    let slots=arrayLength(&prior)/max(1u,groups.x);
    for (var j=0u; j<slots; j++) { repack(group.x*slots+j,ctx); }
}
