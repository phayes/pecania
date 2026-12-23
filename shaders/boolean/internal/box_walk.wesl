// Find boxes that overlap a region. Following parent links lets each lane
// search without keeping a stack of branches to visit.
import nibe_gpu::geom::box::{Box_3d_f32,box_overlaps_3d_f32};
import nibe_gpu::spatial::bvh::{BvhCursor,BvhNode,bvh_step};

// Start with bvh_cursor. While c.done is false, pass the node at c.index.
// Each call advances the search. On true, c.id identifies an overlapping leaf.
public fn box_step(c:ptr<function,BvhCursor>,node:BvhNode,region:Box_3d_f32)->bool {
    let left=box_overlaps_3d_f32(Box_3d_f32(node.left_low,node.left_high),region);
    let right=box_overlaps_3d_f32(Box_3d_f32(node.right_low,node.right_high),region);
    return bvh_step(c,node,left,right,false);
}
