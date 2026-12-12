public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import mopmesh::workgroup::layout::INVALID;
import mopmesh::workgroup::compact::{
    begin_deletions, mark_deleted, finish_deletions, move_source, move_destination,
};
import mopmesh::workgroup::retire::{handle_table, can_move_handles, move_handles};

@group(0) @binding(0) var<storage, read_write> cases: array<u32>;
@group(0) @binding(1) var<storage, read_write> result: array<u32>;

// Each input has four header words, a complete handle table and a mark
// per row. Each output has a header, guards, two row maps and the table.
@compute @workgroup_size(WORKGROUP_SIZE)
fn classify(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u) {
    let at = (arrayLength(&cases) / groups.x) * group.x;
    let out = (arrayLength(&result) / groups.x) * group.x;
    let n = cases[at];
    let cap = cases[at + 1u];
    let fault = cases[at + 2u];
    let ids = at + 4u;
    let flags = ids + 3u * cap;
    let base = select(out + 5u, arrayLength(&result) - 2u * n + 1u, fault == 1u);
    let t = handle_table(&cases, ids, cap);
    // Exercise exact storage reuse. Start with the complementary deletion
    // set and discard its plan. The next plan must ignore all old marks.
    let trial = begin_deletions(&result, base, n, ctx);
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        if cases[flags + i] == 0u { mark_deleted(&result, trial, i); }
    }
    let discarded = finish_deletions(&result, trial, ctx);
    storageBarrier();
    let marks = begin_deletions(&result, base, n, ctx);
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        if cases[flags + i] != 0u { mark_deleted(&result, marks, i); }
    }
    let p = finish_deletions(&result, marks, ctx);
    let ready = can_move_handles(&cases, t, p, ctx);
    if broadcast_u32(u32(ready), 0u, ctx) == 1u {
        move_handles(&cases, t, &result, p, ctx);
    }
    if ctx.index == 0u {
        result[out] = u32(marks.ok);
        if discarded.ok { result[out + 4u] = discarded.after; }
        result[out + 1u] = u32(p.ok);
        result[out + 2u] = u32(ready);
        result[out + 3u] = p.after;
    }
    // Return the documented map lookups, not the borrowed inverse tail.
    if p.ok {
        for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
            let dest = move_destination(&result, p, i);
            let source = move_source(&result, p, i);
            result[base + i] = dest;
            result[base + n + i] = source;
        }
    }
    for (var i = ctx.index; i < 3u * cap; i += WORKGROUP_SIZE) {
        result[out + 6u + 2u * cap + i] = cases[ids + i];
    }
}
