//! Label faces connected by shared edges. Bind the completed edge ring and its report for the
//! same triangles. Bind one `PieceStep` per dispatch. See
//! `topology::face_components::face_components_step` for sizes, order and lane counts.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::topology::edge_ring::EdgeReport;
import package::topology::face_components::{PieceReport, PieceStep, face_components_step};

@group(0) @binding(0) var<uniform> step: PieceStep;
@group(0) @binding(1) var<storage, read> triangles: array<u32>;
@group(0) @binding(2) var<storage, read> ring: array<u32>;
@group(0) @binding(3) var<storage, read> edges: array<EdgeReport>;
@group(0) @binding(4) var<storage, read_write> parents: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> labels: array<u32>;
@group(0) @binding(6) var<storage, read_write> lowest: array<u32>;
@group(0) @binding(7) var<storage, read_write> workspace: array<u32>;
@group(0) @binding(8) var<storage, read_write> reports: array<PieceReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn face_components(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                   @builtin(num_workgroups) groups: vec3u) {
    face_components_step(step, &triangles, &ring, edges[0].status, &parents, &labels, &lowest,
                         &workspace, &reports, group, groups, ctx);
}
