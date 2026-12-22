//! Group meshlets within one level. Dispatch one workgroup per window of up to 512
//! meshlets. Members of a group receive the same representative meshlet index. A failed
//! window leaves its output unchanged.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::meshlets::bounds::MeshletBounds;
import package::meshlets::layout::Meshlet;
import package::meshlets::partition::{WindowJob, WINDOW_MESHLETS, group_meshlets, window_words};

struct Step {
    meshlets: u32,
    // Target number of meshlets per group. A merge can exceed this target.
    goal: u32,
    // First window size, from 1 to `WINDOW_MESHLETS`. Vary it between levels so window
    // boundaries move.
    lead: u32,
    padding: u32,
}

@group(0) @binding(0) var<uniform> step: Step;
@group(0) @binding(1) var<storage,read> meshlets: array<Meshlet>;
@group(0) @binding(2) var<storage,read> bounds: array<MeshletBounds>;
@group(0) @binding(3) var<storage,read> links: array<u32>;
@group(0) @binding(4) var<storage,read_write> words: array<u32>;
@group(0) @binding(5) var<storage,read_write> shared_counts: array<atomic<u32>>;
@group(0) @binding(6) var<storage,read_write> groups: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn meshlets_group(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let w = group.x;
    let first = select(step.lead + (max(w, 1u) - 1u) * WINDOW_MESHLETS, 0u, w == 0u);
    let end = min(step.lead + w * WINDOW_MESHLETS, step.meshlets);
    if first >= end { return; }
    let job = WindowJob(first, end - first, step.goal, window_words(first), first);
    _ = group_meshlets(job, &meshlets, &bounds, &links, &words, &shared_counts, &groups, ctx);
}
