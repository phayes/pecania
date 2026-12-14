// Publish the result of building connectivity for a fresh indexed
// input. Failed builds leave an empty descriptor. Never let it pass for
// a successful empty result, even if the producer also wrote zero counts.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::boolean::{BooleanReport,mesh_ready};
import super::super::workgroup::layout::{mesh_desc_checked_rows,attribute_rows_fit};
import super::super::workgroup::build::{BuildReport,BUILD_OK};
import super::super::workgroup::checks::{MeshCheckReport,passed};
import super::super::workgroup::smooth::{VertexReport,position_result,POSITIONS_READY,VERTEX_REFUSED};

struct Source {
    constructed: u32,
    capacity: u32,
    required: u32,
    generation: u32,
}

@group(0) @binding(0) var<storage,read> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> builds: array<BuildReport>;
@group(0) @binding(2) var<storage,read> points: array<vec4f>;
@group(0) @binding(3) var<storage,read> prior: array<BooleanReport>;
@group(0) @binding(4) var<storage,read> checks: array<MeshCheckReport>;
@group(0) @binding(5) var<storage,read> options: Source;
@group(0) @binding(6) var<storage,read_write> reports: array<VertexReport>;

fn accepted(i:u32, vertices:u32, faces:u32, revision:u32) -> bool {
    if i>=arrayLength(&builds) { return false; }
    let b = builds[i];
    if b.status!=BUILD_OK || b.vertices!=vertices || b.faces!=faces ||
       b.revision!=revision { return false; }
    if options.constructed!=0u {
        if !mesh_ready(&prior,i) { return false; }
        let r=prior[i];
        if r.vertices!=vertices || r.faces!=faces || r.capacity!=options.capacity { return false; }
    }
    if options.required!=0u {
        if i>=arrayLength(&checks) { return false; }
        let c=checks[i];
        if !passed(c,options.required) || c.slot!=i || c.generation!=options.generation ||
            c.faces!=faces || c.vertices!=vertices { return false; }
    }
    return true;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_publish_indexed(ctx:WorkgroupContext, @builtin(workgroup_id) group:vec3u) {
    let i=group.x;
    if ctx.index!=0u || i>=arrayLength(&reports) { return; }
    let checked=mesh_desc_checked_rows(&mesh,i);
    let d=checked.desc;
    let ok=checked.ok && attribute_rows_fit(d.vertex_base,d.vertex_count,arrayLength(&points)) &&
        accepted(i,d.vertex_count,d.face_count,d.revision);
    reports[i]=position_result(reports[i],d,select(VERTEX_REFUSED,POSITIONS_READY,ok),0u);
}
