//! Merge connected rows into groups and update their labels.
//! Contraction of a graph with mesh-local row IDs. All lanes initialize
//! labels to row IDs, then clear, offer, join and compress in uniform rounds.
//! Only offer edges between live rows. Unused rows stay isolated.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import package::mesh::layout::INVALID;

public alias Labels = ptr<storage, array<u32>, read_write>;
public alias Temporary = ptr<storage, array<atomic<u32>>, read_write>;

public fn clear_choices(base: u32, size: u32, temp: Temporary, ctx: WorkgroupContext) {
    for (var v = ctx.index; v < size; v += WORKGROUP_SIZE) {
        atomicStore(&(*temp)[base + v], INVALID);
    }
    storageBarrier();
}

/// Each set chooses its lowest neighboring representative, even if
/// that neighbor has a larger ID. Both directions see the same snapshot.
public fn offer(base: u32, ends: vec2u, labels: Labels, temp: Temporary) {
    let x = (*labels)[base + ends.x];
    let y = (*labels)[base + ends.y];
    if x != y {
        atomicMin(&(*temp)[base + x], y);
        atomicMin(&(*temp)[base + y], x);
    }
}

public fn join_row(base: u32, v: u32, labels: Labels, temp: Temporary) -> u32 {
    // In any directed cycle the predecessor of its largest member
    // would prefer its own predecessor, unless the two are the same.
    // Break each mutual choice by keeping its smaller root.
    let old = (*labels)[base + v];
    let other = atomicLoad(&(*temp)[base + old]);
    if other != INVALID && (other < old || atomicLoad(&(*temp)[base + other]) != old) {
        (*labels)[base + v] = other;
        return u32(v == old);
    }
    return 0u;
}

public fn join(base: u32, size: u32, labels: Labels, temp: Temporary, ctx: WorkgroupContext) -> u32 {
    storageBarrier();
    var joined = 0u;
    for (var v = ctx.index; v < size; v += WORKGROUP_SIZE) {
        joined += join_row(base,v,labels,temp);
    }
    storageBarrier();
    return reduce_sum_u32(joined, ctx);
}

// Each link in the longest chain costs one joined representative.
// Two pointer jumps per iteration cover four times the distance and
// leave the result in labels. Never read a snapshot while rewriting it.
public fn compress(base: u32, size: u32, labels: Labels, temp: Temporary, joined: u32,
            ctx: WorkgroupContext) {
    for (var left = joined - 1u; left > 0u; left >>= 2u) {
        for (var v = ctx.index; v < size; v += WORKGROUP_SIZE) {
            let parent = (*labels)[base + v];
            atomicStore(&(*temp)[base + v], (*labels)[base + parent]);
        }
        storageBarrier();
        for (var v = ctx.index; v < size; v += WORKGROUP_SIZE) {
            let parent = atomicLoad(&(*temp)[base + v]);
            (*labels)[base + v] = atomicLoad(&(*temp)[base + parent]);
        }
        storageBarrier();
    }
}
