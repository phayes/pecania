//! Order the triangles of a mesh so that ones close in space are close in the
//! list. Phases 0 to 2 compute a sort key per triangle. After a sort by key, phase
//! 3 writes the triangles in the new order. Dispatch one workgroup for phase 1,
//! and one per 1,024 triangles for the others.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::reduce::reduce_min_max_vec3f;
import nibe_gpu::spatial::morton::morton_code_3d;
import package::geom::triangle_frame::point_supported;

struct Step {
    phase: u32,
    triangles: u32,
    padding: vec2u,
}

struct Extent {
    low: vec3f,
    high: vec3f,
}

@group(0) @binding(0) var<uniform> step: Step;
@group(0) @binding(1) var<storage,read> points: array<vec4f>;
@group(0) @binding(2) var<storage,read> indices: array<u32>;
// The box around the triangle centers of each tile, then the box around all.
@group(0) @binding(3) var<storage,read_write> extents: array<Extent>;
@group(0) @binding(4) var<storage,read_write> keys: array<u32>;
@group(0) @binding(5) var<storage,read> order: array<u32>;
@group(0) @binding(6) var<storage,read_write> arranged: array<u32>;

const TILE = 1024u;
const MEASURE = 0u;
const MERGE = 1u;
const KEYS = 2u;
const GATHER = 3u;
const LARGEST = 3.4028234e38;

// Invalid corners count as the origin. The build reports them later.
fn corner(c: u32) -> vec3f {
    let v = indices[c];
    if v >= arrayLength(&points) { return vec3f(); }
    let p = points[v].xyz;
    return select(vec3f(), p, point_supported(p));
}

fn center(f: u32) -> vec3f {
    return (corner(3u * f) + corner(3u * f + 1u) + corner(3u * f + 2u)) / 3.0;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn meshlets_arrange(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let tiles = (step.triangles + TILE - 1u) / TILE;
    let first = group.x * TILE;
    let end = min(first + TILE, step.triangles);

    if step.phase == MEASURE || step.phase == MERGE {
        let merging = step.phase == MERGE;
        var low = vec3f(LARGEST);
        var high = vec3f(-LARGEST);
        for (var i = select(first, 0u, merging) + ctx.index; i < select(end, tiles, merging); i += WORKGROUP_SIZE) {
            if merging {
                low = min(low, extents[i].low);
                high = max(high, extents[i].high);
            } else {
                let p = center(i);
                low = min(low, p);
                high = max(high, p);
            }
        }
        let box = reduce_min_max_vec3f(low, high, ctx);
        if ctx.index == 0u { extents[select(group.x, tiles, merging)] = Extent(box.min, box.max); }
        return;
    }
    for (var f = first + ctx.index; f < end; f += WORKGROUP_SIZE) {
        if step.phase == KEYS {
            keys[f] = morton_code_3d(center(f), extents[tiles].low, extents[tiles].high);
        } else {
            for (var k = 0u; k < 3u; k++) { arranged[3u * f + k] = indices[3u * order[f] + k]; }
        }
    }
}
