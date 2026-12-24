// Check how a job's mesh and position determine its sort key.
import workgroup::context::WorkgroupContext;
import nibe_gpu::spatial::bvh::{Bvh, BvhNode};
import pecania::spatial::prepared::{PreparedDesc, PointJob, nearest_key};

@group(1) @binding(0) var<storage,read_write> descriptors: array<PreparedDesc>;
@group(1) @binding(1) var<storage,read> snapshot: array<PreparedDesc>;
@group(1) @binding(2) var<storage,read_write> tree: array<BvhNode>;
@group(1) @binding(3) var<storage,read> nodes: array<BvhNode>;

// Divide the box from (0, 0, 0) to (1, 1, 4) into 1024 cells per axis.
// This point falls in cell (3, 5, 6). Taking one bit each from x, y and z
// in turn, starting with the lowest bits, gives 0x1AB.
const INSIDE = vec3f(3.5/1024.0, 5.5/1024.0, 26.0/1024.0);

// The last mesh starts at node 1. Reading node 0 or using only one child
// gives the wrong bounds for the point.
fn init(ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    let last = arrayLength(&descriptors) - 1u;
    descriptors[last].epoch = 7u;
    descriptors[last].tree = Bvh(1u,2u);
    tree[1].left_low = vec3f(0.5,0,1);
    tree[1].left_high = vec3f(1,1,4);
    tree[1].right_low = vec3f();
    tree[1].right_high = vec3f(0.5,0.5,1);
    if last < 3u { return; }
    descriptors[2].epoch = 7u;
    descriptors[2].tree = Bvh(0u,1u);
    descriptors[3].epoch = 7u;
}

fn key(mesh: u32, epoch: u32, p: vec3f) -> u32 {
    return nearest_key(&snapshot,&nodes,PointJob(p,mesh,1.0,epoch));
}

@buffer(descriptors,16u,0u)
@buffer_view(snapshot,descriptors)
@buffer(tree,32u,0u)
@buffer_view(nodes,tree)
@setup(init)
@expects(0u)
fn test_nearest_key_places_a_point_in_the_whole_tree_box(ctx: WorkgroupContext) -> u32 {
    if ctx.index != 0u { return 0u; }
    if key(0u,7u,INSIDE) != 0x1ABu { return 1u; }
    // These points clamp to opposite corners of the box.
    if key(0u,7u,vec3f(-9)) != 0u || key(0u,7u,vec3f(9)) != 0x3fffffffu { return 2u; }
    // A missing mesh, stale epoch or out-of-range coordinate gives the maximum key.
    if key(1u,7u,INSIDE) != 0xffffffffu || key(0u,6u,INSIDE) != 0xffffffffu
        || key(0u,7u,vec3f(0,3e9,0)) != 0xffffffffu { return 3u; }
    return 0u;
}

// Six meshes need three ID bits, so the key drops the lowest position bit.
@buffer(descriptors,96u,0u)
@buffer_view(snapshot,descriptors)
@buffer(tree,32u,0u)
@buffer_view(nodes,tree)
@setup(init)
@expects(0u)
fn test_nearest_key_puts_the_mesh_above_the_position(ctx: WorkgroupContext) -> u32 {
    if ctx.index != 0u { return 0u; }
    if key(5u,7u,INSIDE) != 0xA00000D5u { return 1u; }
    // A single triangle gets a zero position code. An empty tree gets the maximum key.
    if key(2u,7u,INSIDE) != 0x40000000u || key(3u,7u,INSIDE) != 0xffffffffu { return 2u; }
    return 0u;
}
