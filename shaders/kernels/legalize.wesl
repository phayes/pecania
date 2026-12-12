// Topology-only constrained Delaunay legalization in an integer projection.
// The caller supplies a planar embedding and checks disjoint layout ranges.
// One group per mesh. A nonzero edge flag preserves that edge. This pass
// has no corner attributes. Use the lower-level functions for chart transfer.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::legalize::{GridState, legalize_mesh};
public import super::super::workgroup::legalize::{
    LegalizationReport, GRID_CONVERGED, GRID_BUDGET, GRID_BLOCKED, REFUSED_LAYOUT,
    REFUSED_BINDINGS, REFUSED_TOPOLOGY, REFUSED_SPAN, REFUSED_DEGENERATE, REFUSED_WINDING,
};

// Zero inspects only. A final scan is included even at the budget.
@id(1000) override PASS_LIMIT: u32 = 16u;

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> edits: array<u32>;
@group(0) @binding(3) var<storage, read> points: array<vec2i>;
@group(0) @binding(4) var<storage, read> protected_edges: array<u32>;
@group(0) @binding(5) var<storage, read_write> reports: array<LegalizationReport>;

var<workgroup> state: GridState;

@compute @workgroup_size(WORKGROUP_SIZE)
fn legalize(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&reports) { return; }
    let report = legalize_mesh(&mesh, &claims, &edits, &points, &protected_edges,
        group.x, PASS_LIMIT, &state, ctx);
    if ctx.index == 0u { reports[group.x] = report; }
}
