//! Start a new surface snapshot and advance its version.
//! One workgroup per mesh. See [prepared geometry](../../../docs/prepared_geometry.md).
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::spatial::prepared::PreparedDesc;
import package::spatial::prepare::begin_snapshot;

@group(0) @binding(0) var<storage,read_write> descs: array<PreparedDesc>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_begin(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    begin_snapshot(group.x,&descs,ctx);
}
