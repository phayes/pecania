// One workgroup, two mutating calls with a refused call in between.
// Every lane reads the resulting live revision in the same dispatch.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import pecania::workgroup::legalize::{GridState, LegalizationReport, legalize_mesh};
import pecania::workgroup::summary::{SummaryReport, summarize_mesh};

struct Snapshot {
    edit: LegalizationReport,
    live: SummaryReport,
}

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> edits: array<u32>;
@group(0) @binding(3) var<storage, read> xy: array<vec2i>;
@group(0) @binding(4) var<storage, read> flags: array<u32>;
@group(0) @binding(5) var<storage, read_write> results: array<Snapshot>;
var<workgroup> state: GridState;

@compute @workgroup_size(WORKGROUP_SIZE)
fn record(ctx: WorkgroupContext) {
    for (var step = 0u; step < 3u; step++) {
        let m = select(0u, 1u, step == 1u);
        let r = legalize_mesh(&mesh, &claims, &edits, &xy, &flags, m, 1u, &state, ctx);
        let live = summarize_mesh(&mesh, 0u, ctx);
        results[step * WORKGROUP_SIZE + ctx.index] = Snapshot(r, live);
        storageBarrier();
    }
}
