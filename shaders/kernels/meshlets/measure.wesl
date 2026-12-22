//! Measure each compressed meshlet and assign a word-aligned offset. Dispatch phase 0
//! once per 256 meshlets, phase 1 with a single workgroup, then phase 2 with one
//! workgroup per 256 meshlets.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::meshlets::decode::EncodedMeshlet;
import package::meshlets::encode::encoded_bytes;
import package::meshlets::layout::{MESHLET_MAX_TRIANGLES, MESHLET_MAX_VERTICES, Meshlet};

struct Step {
    phase: u32,
    meshlets: u32,
    padding: vec2u,
}

@group(0) @binding(0) var<uniform> step: Step;
@group(0) @binding(1) var<storage,read> meshlets: array<Meshlet>;
@group(0) @binding(2) var<storage,read> vertices: array<u32>;
@group(0) @binding(3) var<storage,read> triangles: array<u32>;
@group(0) @binding(4) var<storage,read_write> table: array<EncodedMeshlet>;
// One word per tile of 256 meshlets. Phase 1 replaces each tile's size with its
// starting word offset. The last two words hold the total word count and status.
@group(0) @binding(5) var<storage,read_write> sums: array<u32>;

const TILE = 256u;
const MEASURE = 0u;
const ADD = 1u;
const REFUSED = 4294967295u;
// Byte positions must fit in 32 bits.
const MOST_WORDS = 1u << 30u;

const MEASURED = 1u;
const BAD_INPUT = 2u;
const TOO_LARGE = 3u;

@compute @workgroup_size(WORKGROUP_SIZE)
fn meshlets_measure(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let first = group.x * TILE;
    let end = min(first + TILE, step.meshlets);
    if step.phase == MEASURE {
        for (var m = first + ctx.index; m < end; m += WORKGROUP_SIZE) {
            let meshlet = meshlets[m];
            var bytes = REFUSED;
            if readable(meshlet) { bytes = encoded_bytes(meshlet, &vertices, &triangles); }
            table[m] = EncodedMeshlet(0u, bytes, meshlet.vertex_count, meshlet.triangle_count);
        }
        storageBarrier();
    }
    // Lane zero sums the tile sizes and computes offsets.
    if ctx.index != 0u { return; }
    if step.phase == MEASURE {
        var words = 0u;
        for (var m = first; m < end; m++) {
            if table[m].bytes == REFUSED { words = REFUSED; break; }
            words += whole_words(table[m].bytes);
        }
        sums[group.x] = words;
    } else if step.phase == ADD {
        let tiles = (step.meshlets + TILE - 1u) / TILE;
        var before = 0u;
        var status = MEASURED;
        for (var t = 0u; t < tiles && status == MEASURED; t++) {
            let words = sums[t];
            sums[t] = before;
            if words == REFUSED {
                status = BAD_INPUT;
            } else if words > MOST_WORDS - before {
                status = TOO_LARGE;
            } else {
                before += words;
            }
        }
        sums[tiles] = before;
        sums[tiles + 1u] = status;
    } else {
        var at = sums[group.x];
        for (var m = first; m < end; m++) {
            table[m].first_word = at;
            at += whole_words(table[m].bytes);
        }
    }
}

fn whole_words(bytes: u32) -> u32 {
    return (bytes + 3u) / 4u;
}

fn readable(meshlet: Meshlet) -> bool {
    return meshlet.vertex_count <= MESHLET_MAX_VERTICES && meshlet.triangle_count <= MESHLET_MAX_TRIANGLES
        && meshlet.first_vertex <= arrayLength(&vertices)
        && meshlet.vertex_count <= arrayLength(&vertices) - meshlet.first_vertex
        && meshlet.first_triangle <= arrayLength(&triangles)
        && meshlet.triangle_count <= arrayLength(&triangles) - meshlet.first_triangle;
}
