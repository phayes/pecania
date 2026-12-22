//! Find meshlets that share positions. In phase 0 dispatch one workgroup per 64
//! meshlets to assign a position ID to each vertex list entry. Stably sort the entry
//! indices by that ID. In phase 1 dispatch one workgroup per 1,024 entries to record
//! the links used for grouping.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::meshlets::layout::Meshlet;
import package::meshlets::partition::write_link;

struct Step {
    phase: u32,
    meshlets: u32,
    // The total length of the vertex lists.
    entries: u32,
    padding: u32,
}

@group(0) @binding(0) var<uniform> step: Step;
@group(0) @binding(1) var<storage,read> meshlets: array<Meshlet>;
@group(0) @binding(2) var<storage,read> vertices: array<u32>;
// Position ID for each vertex in the mesh.
@group(0) @binding(3) var<storage,read> positions: array<u32>;
// Position ID and owning meshlet for each vertex list entry.
@group(0) @binding(4) var<storage,read_write> keys: array<u32>;
@group(0) @binding(5) var<storage,read_write> owners: array<u32>;
@group(0) @binding(6) var<storage,read> order: array<u32>;
@group(0) @binding(7) var<storage,read_write> links: array<u32>;

const MESHLETS_PER_TILE = 64u;
const ENTRIES_PER_TILE = 1024u;
const NAME = 0u;

@compute @workgroup_size(WORKGROUP_SIZE)
fn meshlets_link(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if step.phase == NAME {
        let first = group.x * MESHLETS_PER_TILE;
        for (var m = first + ctx.index; m < min(first + MESHLETS_PER_TILE, step.meshlets); m += WORKGROUP_SIZE) {
            let meshlet = meshlets[m];
            for (var i = 0u; i < meshlet.vertex_count; i++) {
                let entry = meshlet.first_vertex + i;
                keys[entry] = positions[vertices[entry]];
                owners[entry] = m;
            }
        }
        return;
    }
    let first = group.x * ENTRIES_PER_TILE;
    for (var s = first + ctx.index; s < min(first + ENTRIES_PER_TILE, step.entries); s += WORKGROUP_SIZE) {
        let entry = order[s];
        let starts = s == 0u || keys[order[max(s, 1u) - 1u]] != keys[entry];
        write_link(&links, step.entries, s, entry, owners[entry], starts);
    }
}
