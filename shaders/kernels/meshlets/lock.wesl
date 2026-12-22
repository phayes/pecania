//! Lock positions shared by groups so the simplified surfaces still meet. For each new
//! grouping, clear locks (phase 0), mark shared positions (1), apply caller locks (2)
//! and write vertex tags (3). Dispatch one workgroup per 1,024 positions in phase 0,
//! entries in phase 1 and vertices in phases 2 and 3.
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
// Position ID for each mesh vertex.
@group(0) @binding(2) var<storage,read> positions: array<u32>;
// Vertex list entries sorted by position ID.
@group(0) @binding(3) var<storage,read> order: array<u32>;
// Position ID for each vertex list entry.
@group(0) @binding(4) var<storage,read> keys: array<u32>;
// Representative meshlet index for each meshlet's group.
@group(0) @binding(5) var<storage,read> groups: array<u32>;
@group(0) @binding(6) var<storage,read_write> locks: array<atomic<u32>>;
// Position ID and combined lock flags for each vertex.
@group(0) @binding(7) var<storage,read_write> tags: array<vec2u>;
// Locks requested at every level. Vertices beyond this buffer have no caller locks.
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
            // A change of group anywhere in this run is enough to lock the position.
            if link_starts(&links, i) { continue; }
            if groups[link_owner(&links, i)] != groups[link_owner(&links, i - 1u)] {
                atomicStore(&locks[keys[order[i]]], VERTEX_LOCKED);
            }
        } else if step.phase == KEPT {
            // Apply the lock to every vertex at this position. Later levels may lose
            // the triangles that used the originally locked vertex.
            if i >= arrayLength(&kept) { return; }
            atomicOr(&locks[positions[i]], kept[i] & (VERTEX_LOCKED | VERTEX_PROTECTED));
        } else {
            tags[i] = vec2u(positions[i], atomicLoad(&locks[positions[i]]));
        }
    }
}
