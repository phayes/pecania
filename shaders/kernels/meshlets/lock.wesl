//! Lock every position that more than one group uses, so that simplifying each
//! group on its own opens no gaps. Then add the locks that the caller asked for.
//! Dispatch one workgroup per 1,024 positions, entries or vertices. Run phases 0 to 3
//! in order for each new set of groups.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::meshlets::partition::{link_owner, link_starts};
import package::simplification::simplify::{VERTEX_LOCKED, VERTEX_PROTECTED};

struct Step {
    phase: u32,
    // Number of positions, entries or vertices to visit.
    count: u32,
    padding: vec2u,
}

@group(0) @binding(0) var<uniform> step: Step;
@group(0) @binding(1) var<storage,read> links: array<u32>;
// The number of the position of each vertex in the mesh.
@group(0) @binding(2) var<storage,read> positions: array<u32>;
// Per slot of the sorted list, one vertex list entry.
@group(0) @binding(3) var<storage,read> order: array<u32>;
// Per vertex list entry, the number of its position.
@group(0) @binding(4) var<storage,read> keys: array<u32>;
// Per meshlet, a number that its whole group shares.
@group(0) @binding(5) var<storage,read> groups: array<u32>;
@group(0) @binding(6) var<storage,read_write> locks: array<atomic<u32>>;
// Per vertex, the number of its position and its locks.
@group(0) @binding(7) var<storage,read_write> tags: array<vec2u>;
// Per vertex, the locks that hold at every level. Vertices past the end have none.
@group(0) @binding(8) var<storage,read> kept: array<u32>;

const TILE = 1024u;
const CLEAR = 0u;
const SHARED = 1u;
const KEPT = 2u;

@compute @workgroup_size(WORKGROUP_SIZE)
fn meshlets_lock(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let first = group.x * TILE;
    for (var i = first + ctx.index; i < min(first + TILE, step.count); i += WORKGROUP_SIZE) {
        if step.phase == CLEAR {
            atomicStore(&locks[i], 0u);
        } else if step.phase == SHARED {
            // Neighbors in a run cover every pair of groups that meet there.
            if link_starts(&links, i) { continue; }
            if groups[link_owner(&links, i)] != groups[link_owner(&links, i - 1u)] {
                atomicStore(&locks[keys[order[i]]], VERTEX_LOCKED);
            }
        } else if step.phase == KEPT {
            // Share the lock with the whole position, because the triangles that use
            // this vertex may be gone at a later level.
            if i >= arrayLength(&kept) { return; }
            atomicOr(&locks[positions[i]], kept[i] & (VERTEX_LOCKED | VERTEX_PROTECTED));
        } else {
            tags[i] = vec2u(positions[i], atomicLoad(&locks[positions[i]]));
        }
    }
}
