//! Write a copy of the triangle list with consistent vertex order across paired edges.
//!
//! Bind the completed edge ring and its report for the unchanged input. Supply one
//! `OrientStep` per dispatch. See `topology::orient_triangles::orient_triangles_step`
//! for buffer sizes, lane counts and the order of the eight dispatches.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::topology::edge_ring::EdgeReport;
import package::topology::orient_triangles::{OrientStep, orient_triangles_step};

@group(0) @binding(0) var<uniform> step: OrientStep;
@group(0) @binding(1) var<storage, read> triangles: array<u32>;
@group(0) @binding(2) var<storage, read> ring: array<u32>;
@group(0) @binding(3) var<storage, read> edges: array<EdgeReport>;
@group(0) @binding(4) var<storage, read_write> parents: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> votes: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> oriented: array<u32>;
@group(0) @binding(7) var<storage, read_write> flips: array<u32>;
@group(0) @binding(8) var<storage, read_write> report: array<atomic<u32>>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn orient_triangles(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                    @builtin(num_workgroups) groups: vec3u) {
    orient_triangles_step(step, &triangles, &ring, edges[0], &parents, &votes, &oriented, &flips,
                          &report, group, groups, ctx);
}
