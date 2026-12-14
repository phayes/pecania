// Measure demand, spend a per-mesh budget and read back the live revision.
// Both calls validate the mesh. Omit the first if you don't need the
// initial request count. Choose a budget that fits the adapter's time limit.
// Supply a checked layout, planar projections and 2 * WORKGROUP_SIZE
// ordinary scratch words for the summary. Dispatch one group per mesh.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import pecania::workgroup::legalize::{
    GridState, LegalizationReport, REFUSED_BINDINGS, legalize_mesh, legalization_committed,
};
import pecania::workgroup::summary::{SummaryReport, summarize_mesh};

struct TileResult {
    before: LegalizationReport,
    edit: LegalizationReport,
    after: SummaryReport, // zero if the edit refused
}

@group(0) @binding(0) var<storage, read_write> tiles: array<TileResult>;
@group(0) @binding(1) var<storage, read_write> meshes: array<u32>;
@group(0) @binding(2) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> edits: array<u32>;
@group(0) @binding(4) var<storage, read> xy: array<vec2i>;
@group(0) @binding(5) var<storage, read> protected_edges: array<u32>;
@group(0) @binding(6) var<storage, read> budgets: array<u32>;
var<workgroup> state: GridState;

@compute @workgroup_size(WORKGROUP_SIZE)
fn update(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&tiles) { return; }
    if m >= arrayLength(&budgets) {
        if ctx.index == 0u {
            let refused = LegalizationReport(REFUSED_BINDINGS, 0u, 0u, 0u, 0u, 0u);
            tiles[m] = TileResult(refused, refused, SummaryReport());
        }
        return;
    }
    let before = legalize_mesh(&meshes, &claims, &edits, &xy, &protected_edges,
                               m, 0u, &state, ctx);
    let edit = legalize_mesh(&meshes, &claims, &edits, &xy, &protected_edges,
                             m, budgets[m], &state, ctx);
    var after: SummaryReport;
    let status = broadcast_u32(edit.status, 0u, ctx);
    if legalization_committed(status) {
        after = summarize_mesh(&meshes, m, ctx);
    }
    if ctx.index == WORKGROUP_SIZE - 1u {
        tiles[m] = TileResult(before, edit, after);
    }
}
