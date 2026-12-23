//! Find contacts between triangles of the same surface.
//! Inspect the current immutable snapshot, one linear workgroup per
//! mesh. Requires FEATURES and INDEX and one free scratch word per lane.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_sum_u32, reduce_min_u32};
import nibe_gpu::spatial::bvh::{bvh_node_count,bvh_overlap,bvh_overlap_step};
import nibe_gpu::geom::box::box_overlaps_3d_f32;
import package::mesh::layout::{INVALID,attribute_rows_fit};
import package::spatial::prepared::{FaceFeatures,Prepared,PreparedDesc,Nodes,SNAPSHOT,FEATURES,INDEX,prepared_status,triangle_bounds};
import package::geom::source::{HIT,EMPTY,Surface};
import package::geom::contact::{triangle_contact,CONTACT,COPLANAR_CONTACT,UNRESOLVED};

public const CHECKED = 1u;
public const UNAVAILABLE = 2u;
public const TOO_MANY = 3u;
public const BUDGET = 4u;

/// Per lane across all faces. No partial counts on exhaustion.
public struct ContactBudget { tests: u32, visits: u32 }

private alias Features = ptr<storage, array<FaceFeatures>, read>;

/// CHECKED publishes counts, including unresolved pairs. Each pair
/// witness is the smallest (i << 16) | j with i < j, or INVALID.
public struct ContactReport {
    status: u32,
    epoch: u32,
    faces: u32,
    tested: u32,
    contacts: u32,
    unresolved: u32,
    skipped: u32,
    first_contact: u32,
    first_unresolved: u32,
    first_skipped: u32,
}

/// A prerequisite for solid checks. Topology and orientation are separate.
public fn contact_free(r: ContactReport, d: PreparedDesc) -> bool {
    let required = SNAPSHOT | FEATURES | INDEX;
    return r.status == CHECKED && d.epoch != 0u && r.epoch == d.epoch && r.faces != 0u
        && d.status == HIT && (d.ready & required) == required
        && d.capture.faces == r.faces && d.capture.usable == r.faces
        && r.contacts == 0u && r.unresolved == 0u && r.skipped == 0u;
}

fn blank(epoch: u32, status: u32) -> ContactReport {
    return ContactReport(status,epoch,0u,0u,0u,0u,0u,INVALID,INVALID,INVALID);
}

public fn self_contacts(mesh: u32, surfaces: Prepared, triangles: Surface, features: Features,
                        nodes: Nodes, budget: ContactBudget, ctx: WorkgroupContext) -> ContactReport {
    if mesh >= arrayLength(surfaces) { return blank(0u,UNAVAILABLE); }
    let d = (*surfaces)[mesh];
    let r = d.capture;
    let status = prepared_status(d,d.epoch,INDEX|FEATURES,arrayLength(triangles),arrayLength(nodes));
    var failed = u32((status != HIT && status != EMPTY)
        || !attribute_rows_fit(r.base,r.faces,arrayLength(features)));
    let n = bvh_node_count(d.tree.count);
    var limited = 0u;
    var walked = 0u;
    var lane = blank(d.epoch,UNAVAILABLE);
    // At most 65536 choose 2 tests. Counts and ordered witnesses fit u32.
    if failed == 0u && r.faces <= 65536u {
        for (var i = ctx.index; i < r.faces && failed == 0u && limited == 0u; i += WORKGROUP_SIZE) {
            let a = (*triangles)[r.base+i];
            if a.kind == EMPTY {
                lane.skipped++;
                lane.first_skipped = min(lane.first_skipped,i);
                continue;
            }
            if a.kind != HIT { failed = 1u; break; }
            let bounds = triangle_bounds(a);
            var q = bvh_overlap(d.tree,bounds);
            var visits = 0u;
            while !q.cursor.done {
                if visits >= 3u*n || q.cursor.index - d.tree.offset >= n {
                    failed = 1u;
                    break;
                }
                if walked >= budget.visits { limited = 1u; break; }
                walked++;
                visits++;
                if !bvh_overlap_step(&q,(*nodes)[q.cursor.index]) { continue; }
                let j = q.id;
                if j >= r.faces { failed = 1u; break; }
                if j <= i { continue; }
                let b = (*triangles)[r.base+j];
                if b.kind != HIT { failed = 1u; break; }
                if !box_overlaps_3d_f32(bounds,triangle_bounds(b)) { continue; }
                if lane.tested >= budget.tests { limited = 1u; break; }
                let result = triangle_contact(a,b,(*features)[r.base+i].vertices,
                                               (*features)[r.base+j].vertices,true);
                lane.tested++;
                let pair = (i << 16u) | j;
                if result == CONTACT || result == COPLANAR_CONTACT {
                    lane.contacts++;
                    lane.first_contact = min(lane.first_contact,pair);
                } else if result == UNRESOLVED {
                    lane.unresolved++;
                    lane.first_unresolved = min(lane.first_unresolved,pair);
                }
            }
        }
    }
    var out = blank(d.epoch,CHECKED);
    out.faces = r.faces;
    out.tested = reduce_sum_u32(lane.tested,ctx);
    out.contacts = reduce_sum_u32(lane.contacts,ctx);
    out.unresolved = reduce_sum_u32(lane.unresolved,ctx);
    out.skipped = reduce_sum_u32(lane.skipped,ctx);
    out.first_contact = reduce_min_u32(lane.first_contact,ctx);
    out.first_unresolved = reduce_min_u32(lane.first_unresolved,ctx);
    out.first_skipped = reduce_min_u32(lane.first_skipped,ctx);
    let failures = reduce_sum_u32(failed,ctx);
    let exhausted = reduce_sum_u32(limited,ctx);
    let missing = scratch_max_missing(ctx);
    if failures != 0u || missing != 0u { return blank(d.epoch,UNAVAILABLE); }
    if r.faces > 65536u { return blank(d.epoch,TOO_MANY); }
    if exhausted != 0u { return blank(d.epoch,BUDGET); }
    if out.skipped != r.faces - r.usable { return blank(d.epoch,UNAVAILABLE); }
    return out;
}
