// One workgroup per mesh. See docs/prepared_geometry.md.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::prepared::PreparedDesc;
import super::super::workgroup::prepare::{Reservation, gather_surface};
import super::super::workgroup::prepared::FaceFeatures;
import super::super::workgroup::projection::SourceTriangle;
import super::super::workgroup::surface::SurfaceReport;
import nibe_gpu::spatial::bvh_build::BvhItem;

@group(0) @binding(0) var<storage,read> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> reports: array<SurfaceReport>;
@group(0) @binding(2) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(3) var<storage,read> ranges: array<Reservation>;
@group(0) @binding(4) var<storage,read_write> features: array<FaceFeatures>;
@group(0) @binding(5) var<storage,read_write> items: array<BvhItem>;
@group(0) @binding(6) var<storage,read_write> descs: array<PreparedDesc>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_gather(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    gather_surface(&mesh,group.x,&reports,&triangles,&ranges,&features,&items,&descs,ctx);
}
