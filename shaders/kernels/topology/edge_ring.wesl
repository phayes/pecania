//! Build a ring of triangle corners for each shared or border edge. Bind one `EdgeStep` per
//! dispatch. See `topology::edge_ring::edge_ring_step` for sizes, order and lane counts.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::topology::edge_ring::{EdgeStep, edge_ring_step};

@group(0) @binding(0) var<uniform> step: EdgeStep;
@group(0) @binding(1) var<storage, read> triangles: array<u32>;
@group(0) @binding(2) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> tails: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> ring: array<u32>;
@group(0) @binding(5) var<storage, read_write> report: array<atomic<u32>, 8>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn edge_ring(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
             @builtin(num_workgroups) groups: vec3u) {
    edge_ring_step(step, &triangles, &table, &tails, &ring, &report, group, groups, ctx);
}
