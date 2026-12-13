// A private topology trial. The same attributes are bound read-only
// for selection and writable for editing in separate compute passes.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import mopmesh::workgroup::layout::set_mesh_revision;
import mopmesh::workgroup::remesh_trial::{
    Trial, topology_trial, prepare_trial, select_trial, apply_trial,
};

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> trials: array<Trial>;
@group(0) @binding(2) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> positions: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> ids: array<u32>;
@group(0) @binding(5) var<storage, read_write> pins: array<u32>;
@group(0) @binding(6) var<storage, read_write> segments: array<u32>;
@group(0) @binding(7) var<storage, read_write> charts: array<u32>;
@group(0) @binding(8) var<storage, read> source: array<vec4f>;
@group(0) @binding(9) var<storage, read> labels: array<u32>;
@group(0) @binding(10) var<storage, read> locks: array<u32>;
@group(0) @binding(11) var<storage, read> marks: array<u32>;
@group(0) @binding(12) var<storage, read> patches: array<u32>;
@group(0) @binding(13) var<storage, read> requests: array<vec4u>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn initialize(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&trials) { return; }
    if m >= arrayLength(&requests) {
        if ctx.index == 0u { trials[m] = Trial(); }
        return;
    }
    if ctx.index == 0u {
        let r = requests[m];
        trials[m] = topology_trial(bitcast<f32>(r.x),r.y,r.z);
    }
    storageBarrier();
    prepare_trial(&mesh,m,&labels,&pins,&segments,&patches,&trials,ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn choose(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    select_trial(&mesh,group.x,&source,&labels,&locks,&marks,&trials,ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn edit(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    apply_trial(&mesh,group.x,&claims,&positions,&ids,&pins,&segments,&charts,&trials,ctx);
}

// Test only. Simulate a stale topology between selection and application.
@compute @workgroup_size(WORKGROUP_SIZE)
fn invalidate(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if ctx.index == 0u && m < arrayLength(&requests) && requests[m].w != 0u {
        set_mesh_revision(&mesh,m,requests[m].w);
    }
}
