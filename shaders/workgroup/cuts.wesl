// Resolve every reported box candidate. A refusal invalidates this
// pair's full range. No crossing or contact result is truncated.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_sum_u32,reduce_min_u32};
import super::layout::{INVALID,attribute_rows_fit};
import super::prepared::{Prepared,FaceFeatures};
import super::layout::packed_edge;
import super::projection::Surface;
import super::intersection::{CutVertex,TriangleCut,triangle_cut,CUT_POINT,CUT_SEGMENT,CUT_AREA,CUT_UNRESOLVED};
import super::pair::{PairReport,Reports,Candidates,pair_current,CANDIDATES,INTERSECTIONS,STALE,RANGE,RESOURCE};

@if(!fused_boolean)
public alias Cuts = ptr<storage,array<TriangleCut>,read>;
@if(fused_boolean)
public alias Cuts = ptr<storage,array<TriangleCut>,read_write>;

// Two bits of kind and 30 bits of original mesh-local ID. A missing
// side will identify a vertex off the intersection in corefinement.
public const EDGE_ID = 0x40000000u;
public const FACE_ID = 0x80000000u;

public fn feature_id(f: FaceFeatures, face: u32, mask: u32) -> u32 {
    var id = face;
    var kind = FACE_ID;
    if mask == 0u || mask > 7u { return INVALID; }
    if countOneBits(mask) == 1u {
        id = f.vertices[firstTrailingBit(mask)];
        kind = 0u;
    } else if mask != 7u {
        let opposite = firstTrailingBit(7u ^ mask);
        id = packed_edge(f.edges[(opposite+1u)%3u]);
        kind = EDGE_ID;
    }
    return select(kind | id,INVALID,id >= EDGE_ID);
}

// For a segment this links the two endpoints. For a convex area
// the neighbors share an edge of at least one original triangle.
// Emit each undirected link once per record by taking j > i.
public fn linked(a: CutVertex, b: CutVertex, kind: u32) -> bool {
    return kind == CUT_SEGMENT || (kind == CUT_AREA &&
        ((a.on_a | b.on_a) != 7u || (a.on_b | b.on_b) != 7u));
}

public fn construct_cuts(index: u32, surfaces: Prepared, triangles: Surface,
        prior: Reports, pairs: Candidates, capacity: u32,
        features: ptr<storage,array<FaceFeatures>,read>,
        cuts: ptr<storage,array<TriangleCut>,read_write>, ctx: WorkgroupContext) -> PairReport {
    var r: PairReport;
    r.status = RESOURCE;
    r.first_unresolved = INVALID;
    if index < arrayLength(prior) { r = (*prior)[index]; }
    return construct_candidates(index,surfaces,triangles,r,pairs,capacity,features,cuts,ctx);
}

public fn construct_candidates(index: u32, surfaces: Prepared, triangles: Surface,
        candidates: PairReport, pairs: Candidates, capacity: u32,
        features: ptr<storage,array<FaceFeatures>,read>,
        cuts: ptr<storage,array<TriangleCut>,read_write>, ctx: WorkgroupContext) -> PairReport {
    var r = candidates;
    var fault = 0u;
    // A final report cannot authorize this pass. Preserve only the
    // known refusals from candidate generation.
    if r.status != CANDIDATES && (r.status < STALE || r.status > RESOURCE) {
        r.status = RESOURCE;
    }
    if r.status == CANDIDATES {
        if !pair_current(r.job,surfaces) { r.status = STALE; }
        else if r.capacity != capacity || index > INVALID/max(1u,capacity) || r.base != index*capacity
              || r.count > capacity || !attribute_rows_fit(r.base,r.count,min(arrayLength(pairs),arrayLength(cuts))) {
            r.status = RESOURCE;
        } else {
            let a = (*surfaces)[r.job.a].capture;
            let b = (*surfaces)[r.job.b].capture;
            let rows = min(arrayLength(triangles),arrayLength(features));
            if !attribute_rows_fit(a.base,a.faces,rows)
                || !attribute_rows_fit(b.base,b.faces,rows) { r.status = RESOURCE; }
            else {
                for (var i = ctx.index; i < r.count; i += WORKGROUP_SIZE) {
                    let ids = (*pairs)[r.base+i];
                    if ids.x >= a.faces || ids.y >= b.faces { fault = 1u; break; }
                    let u = (*triangles)[a.base+ids.x];
                    let v = (*triangles)[b.base+ids.y];
                    var c = triangle_cut(u,v,r.units);
                    for (var j = 0u; j < c.count; j++) {
                        let x = feature_id((*features)[a.base+ids.x],ids.x,c.vertices[j].on_a);
                        let y = feature_id((*features)[b.base+ids.y],ids.y,c.vertices[j].on_b);
                        if x == INVALID || y == INVALID { fault = 1u; break; }
                        c.vertices[j].key = vec2u(x,y);
                    }
                    if fault != 0u { break; }
                    (*cuts)[r.base+i] = c;
                    if c.kind == CUT_UNRESOLVED { r.first_unresolved = i; break; }
                    r.points += u32(c.kind == CUT_POINT);
                    r.segments += u32(c.kind == CUT_SEGMENT);
                    r.areas += u32(c.kind == CUT_AREA);
                }
            }
        }
    }
    let points = reduce_sum_u32(r.points,ctx);
    let segments = reduce_sum_u32(r.segments,ctx);
    let areas = reduce_sum_u32(r.areas,ctx);
    let first = reduce_min_u32(r.first_unresolved,ctx);
    let bad = reduce_sum_u32(fault,ctx);
    let missing = scratch_max_missing(ctx);
    r.points = 0u;
    r.segments = 0u;
    r.areas = 0u;
    r.first_unresolved = INVALID;
    if missing != 0u || bad != 0u { r.status = RESOURCE; }
    else if r.status == CANDIDATES {
        if first != INVALID { r.status = RANGE; r.first_unresolved = first; }
        else {
            r.status = INTERSECTIONS;
            r.points = points;
            r.segments = segments;
            r.areas = areas;
        }
    }
    return r;
}
