// One linear workgroup per validated mesh. Labels and temporary words
// must be distinct arrays indexed by vertex row. Only live labels with
// a current report are defined. Isolated vertices label themselves.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import super::layout::{MeshWords, MeshDesc, INVALID, mesh_desc_checked_rows, attribute_rows_fit, edge_vertices};

public const COMPONENTS_READY = 1u;
public const COMPONENTS_REFUSED = 2u;
public const COMPONENTS_NO_SCRATCH = 3u;

public struct ComponentReport {
    status: u32,
    missing: u32,
    revision: u32,
    vertices: u32,
    components: u32,
    rounds: u32,
}

public alias Labels = ptr<storage, array<u32>, read_write>;
public alias Temporary = ptr<storage, array<atomic<u32>>, read_write>;

// Compare with the same mesh and allocation. Edits must publish a new revision.
public fn components_current(d: MeshDesc, r: ComponentReport) -> bool {
    return r.status == COMPONENTS_READY && r.revision == d.revision && r.vertices == d.vertex_count;
}

fn clear_choices(d: MeshDesc, temp: Temporary, ctx: WorkgroupContext) {
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        atomicStore(&(*temp)[d.vertex_base + v], INVALID);
    }
    storageBarrier();
}

// Each set chooses its lowest neighboring representative, even if
// that neighbor has a larger ID. Both directions see the same snapshot.
fn join_sets(mesh: MeshWords, d: MeshDesc, labels: Labels, temp: Temporary,
             ctx: WorkgroupContext) -> u32 {
    let base = d.vertex_base;
    clear_choices(d, temp, ctx);
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let ends = edge_vertices(mesh, d, e);
        if any(ends >= vec2u(d.vertex_count)) { continue; }
        let x = (*labels)[base + ends.x];
        let y = (*labels)[base + ends.y];
        if x != y {
            atomicMin(&(*temp)[base + x], y);
            atomicMin(&(*temp)[base + y], x);
        }
    }
    storageBarrier();

    // In any directed cycle the predecessor of its largest member
    // would prefer its own predecessor, unless the two are the same.
    // Break each mutual choice by keeping its smaller root.
    var joined = 0u;
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        let old = (*labels)[base + v];
        let other = atomicLoad(&(*temp)[base + old]);
        if other != INVALID && (other < old || atomicLoad(&(*temp)[base + other]) != old) {
            (*labels)[base + v] = other;
            joined += u32(v == old);
        }
    }
    storageBarrier();
    return reduce_sum_u32(joined, ctx);
}

// Each link in the longest chain costs one joined representative.
// Two pointer jumps per iteration cover four times the distance and
// leave the result in labels. Never read a snapshot while rewriting it.
fn compress(d: MeshDesc, labels: Labels, temp: Temporary, joined: u32,
            ctx: WorkgroupContext) {
    let base = d.vertex_base;
    for (var left = joined - 1u; left > 0u; left >>= 2u) {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let parent = (*labels)[base + v];
            atomicStore(&(*temp)[base + v], (*labels)[base + parent]);
        }
        storageBarrier();
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let parent = atomicLoad(&(*temp)[base + v]);
            (*labels)[base + v] = atomicLoad(&(*temp)[base + parent]);
        }
        storageBarrier();
    }
}

// All lanes call in uniform flow with the same bindings, mesh ID
// and unchanged entry-point context. Needs WORKGROUP_SIZE free ordinary
// scratch words. The same group may immediately consume successful labels.
public fn connected_components(mesh: MeshWords, m: u32, labels: Labels,
                               temp: Temporary, ctx: WorkgroupContext) -> ComponentReport {
    let checked = mesh_desc_checked_rows(mesh, m);
    let d = checked.desc;
    let fits = checked.ok
        && attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(labels))
        && attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(temp));
    if broadcast_u32(u32(fits), 0u, ctx) == 0u {
        return ComponentReport(COMPONENTS_REFUSED, 0u, 0u, 0u, 0u, 0u);
    }
    var assigned = 0u;
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        (*labels)[d.vertex_base + v] = v;
        assigned++;
    }
    storageBarrier();

    // For each unfinished connected region every representative
    // joins at least one other, leaving at most half as many sets.
    // The smallest representative in a region always survives. Its
    // choice must choose it back, and it wins that mutual tie. Each
    // joined root removes one set, so neither labels nor the component
    // count require a separate pass at the end.
    var count = reduce_sum_u32(assigned, ctx);
    var rounds = 0u;
    for (var bound = count; bound > 1u; bound >>= 1u) {
        let joined = join_sets(mesh, d, labels, temp, ctx);
        if joined == 0u { break; }
        compress(d, labels, temp, joined, ctx);
        count -= joined;
        rounds++;
    }
    let missing = scratch_max_missing(ctx);
    if missing != 0u {
        return ComponentReport(COMPONENTS_NO_SCRATCH, missing, 0u, 0u, 0u, 0u);
    }
    return ComponentReport(COMPONENTS_READY, 0u, d.revision, d.vertex_count, count, rounds);
}
