//! Check whether a prepared surface encloses a consistently oriented solid.
//! Merge checks for one validated mesh, then test every face against
//! the complete shell arrangement. One linear group per mesh and one
//! free scratch word per lane. Read only reports from the same capture.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_sum_u32, reduce_min_u32};
import package::mesh::layout::INVALID;
import package::topology::inspection::{InspectionReport, INSPECTION_READY};
import package::spatial::self_contact::{ContactReport,ContactBudget,contact_free,CHECKED,BUDGET,TOO_MANY};
import package::geom::source::{Surface,HIT,EMPTY};
import package::spatial::prepared::{Prepared,PreparedDesc,Nodes,prepared_status,FEATURES,INDEX,SNAPSHOT};
import package::spatial::internal::orientation::{check_normal,REVERSED,AMBIGUOUS,LIMIT,FAULT};

public const SOLID = 1u;
public const NO_TOPOLOGY = 2u;
public const OPEN = 3u;
public const NO_CAPTURE = 4u;
public const NO_FACES = 5u;
public const NO_CONTACT_CHECK = 6u;
public const DEFECTS = 7u;
public const WRONG_WINDING = 8u;
public const UNKNOWN_WINDING = 9u;
public const OVER_BUDGET = 10u;
public const UNAVAILABLE = 11u;

public struct SolidReport {
    status: u32,
    epoch: u32,
    faces: u32,
    components: u32,
    reversed: u32,
    ambiguous: u32,
    first_reversed: u32,
    first_ambiguous: u32,
}

public alias Solids = ptr<storage,array<SolidReport>,read>;

public fn solid_matches(check: SolidReport,d: PreparedDesc) -> bool {
    let bits = SNAPSHOT | FEATURES | INDEX;
    return check.status == SOLID && d.status == HIT && d.epoch == check.epoch
        && d.epoch != 0u && (d.ready & bits) == bits
        && check.faces == d.capture.faces && check.faces == d.capture.usable
        && check.faces != 0u && check.components != 0u;
}

fn initial(d: PreparedDesc, inspection: InspectionReport, contacts: ContactReport,
           triangle_rows: u32, node_rows: u32) -> u32 {
    if inspection.status != INSPECTION_READY { return NO_TOPOLOGY; }
    let prepared = prepared_status(d,d.epoch,FEATURES|INDEX,triangle_rows,node_rows);
    if prepared != HIT && prepared != EMPTY { return NO_CAPTURE; }
    let counts = inspection.counts;
    if inspection.revision != d.capture.source.revision || counts.faces != d.capture.faces
        || counts.vertices + counts.isolated != d.capture.source.vertices { return NO_TOPOLOGY; }
    if counts.faces == 0u { return NO_FACES; }
    if counts.boundary_edges != 0u || inspection.boundary_loops != 0u { return OPEN; }
    if inspection.components == 0u { return NO_TOPOLOGY; }
    if contacts.epoch != d.epoch { return NO_CONTACT_CHECK; }
    if contacts.status == BUDGET { return OVER_BUDGET; }
    if contacts.status == TOO_MANY { return UNAVAILABLE; }
    if contacts.status != CHECKED || contacts.faces != counts.faces { return NO_CONTACT_CHECK; }
    if !contact_free(contacts,d) { return DEFECTS; }
    return SOLID;
}

/// Check simplicial topology on live connectivity and capture the same
/// source before this dispatch. Do not rebind a report from another
/// mesh, batch or allocation even if its counts and revision match.
public fn check_solid(m: u32, surfaces: Prepared, triangles: Surface, nodes: Nodes,
    inspections: ptr<storage,array<InspectionReport>,read>,
    contacts: ptr<storage,array<ContactReport>,read>,
    limit: ContactBudget, ctx: WorkgroupContext) -> SolidReport {
    var out = SolidReport(UNAVAILABLE,0u,0u,0u,0u,0u,INVALID,INVALID);
    if m >= arrayLength(surfaces) || m >= arrayLength(inspections) || m >= arrayLength(contacts) {
        return out;
    }
    let d = (*surfaces)[m];
    let inspection = (*inspections)[m];
    out.epoch = d.epoch;
    out.status = initial(d,inspection,(*contacts)[m],arrayLength(triangles),arrayLength(nodes));
    var budget = limit;
    var failure = 0u;
    var exhausted = 0u;
    if out.status == SOLID {
        for (var id = ctx.index; id < d.capture.faces; id += WORKGROUP_SIZE) {
            let result = check_normal(d,triangles,nodes,id,&budget);
            if result == LIMIT { exhausted = 1u; break; }
            if result == FAULT { failure = 1u; break; }
            if result == REVERSED {
                out.reversed++;
                out.first_reversed = min(id,out.first_reversed);
            }
            if result == AMBIGUOUS {
                out.ambiguous++;
                out.first_ambiguous = min(id,out.first_ambiguous);
            }
        }
    }
    let reversed = reduce_sum_u32(out.reversed,ctx);
    let ambiguous = reduce_sum_u32(out.ambiguous,ctx);
    let first_reversed = reduce_min_u32(out.first_reversed,ctx);
    let first_ambiguous = reduce_min_u32(out.first_ambiguous,ctx);
    let refused = reduce_sum_u32(failure,ctx);
    let too_much = reduce_sum_u32(exhausted,ctx);
    let missing = scratch_max_missing(ctx);
    if out.status != SOLID { return out; }
    if refused != 0u || missing != 0u || too_much != 0u {
        let state = select(UNAVAILABLE,OVER_BUDGET,too_much != 0u && missing == 0u && refused == 0u);
        return SolidReport(state,d.epoch,0u,0u,0u,0u,INVALID,INVALID);
    }
    if reversed != 0u { out.status = WRONG_WINDING; }
    if ambiguous != 0u { out.status = UNKNOWN_WINDING; }
    return SolidReport(out.status,d.epoch,d.capture.faces,inspection.components,
                       reversed,ambiguous,first_reversed,first_ambiguous);
}
