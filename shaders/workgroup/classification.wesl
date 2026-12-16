// Cache the position of each verified piece relative to the other
// operand. No operation-specific coincidence decisions in this pass.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import nibe_gpu::collectives::reduce::{reduce_min_u32,reduce_sum_u32};
import nibe_gpu::geom::box::box_overlaps_3d_f32;
import super::layout::{INVALID,attribute_rows_fit};
import super::groups::{Labels,Temporary,offer,join_row};
@if(bench_full_ray)
import super::groups::{clear_choices,join,compress};
import super::prepared::{Prepared,triangle_bounds};
import super::pair_job::PairJob;
import super::pair::pair_current;
import super::contact::{grid_face,face_axis,face_units};
import super::orientation::{axis_box,crosses_probe};
import super::arrangement::PIECES;
import super::seam::SEAM_TAG;
import super::corefine::{RefinementReport,Refinements};
import super::split_face::Splits;
import super::fragment::{Links, REVERSED, fragment, piece_face, piece_local, bounds};
import super::verify_split::READY;

@if(bench_seeds)
import super::fragment::piece_id;
@if(bench_seeds)
import super::verify_split::{seed_task, seed_count};

@if((bench_seed_counts || bench_seed_audit || bench_seed_conflict || bench_seed_touch) && !bench_seeds)
const_assert false;

@if(bench_seeds && (!fused_boolean || !local_links || !deferred_quality || bench_corner_scan || bench_dense_labels))
const_assert false;

public const CLASSIFIED = 1u;
public const NO_SPLIT = 2u;
public const STALE = 3u;
public const RESOURCE = 4u;
public const UNCERTAIN = 5u;

public const INSIDE = 1u;
public const OUTSIDE = 2u;
public const ALIGNED = 3u;
public const OPPOSED = 4u;

public struct ClassificationReport {
    job: PairJob,
    status: u32,
    base: u32,
    faces_a: u32,
    faces_b: u32,
    pieces: u32,
    queries: u32,
    inside: u32,
    coincident: u32,
    tests: u32,
    first: u32,
    rounds: u32,
    capacity: u32,
}

public alias Classifications = ptr<storage,array<ClassificationReport>,read>;
@if(!fused_boolean)
public alias Sides = ptr<storage,array<u32>,read>;
@if(fused_boolean)
public alias Sides = ptr<storage,array<u32>,read_write>;

public fn offset(id: u32) -> u32 {
    return piece_face(id)*PIECES+piece_local(id);
}

fn membership(r: RefinementReport, faces: Splits, i: u32, k: u32, lane: u32, lanes: u32,
              tests: ptr<function,u32>) -> u32 {
    let a = fragment(faces,r.base+i,k).t;
    let g = grid_face(a,face_units(a));
    if !g.ok { return 0u; }
    let axis = face_axis(g.p[0],g.p[1],g.p[2]);
    let ray = axis_box(a.a,axis);
    var parity = 0u;
    let start = select(0u,r.faces_a,i < r.faces_a);
    let end = select(r.faces_a,r.faces_a+r.faces_b,i < r.faces_a);
    // The root queue preflights this lane's opposite-piece visits.
    for (var j = start+lane; j < end; j += lanes) {
        let row = r.base+j;
        for (var l = 0u; l < (*faces)[row].count; l++) {
            // READY checked each owner. Cull on the same stored positions
            // before constructing a predicate frame for an opposite piece.
            @if(!bench_full_ray)
            if !box_overlaps_3d_f32(ray,bounds(faces,row,(*faces)[row].pieces[l].xyz)) { continue; }
            let b = fragment(faces,row,l).t;
            @if(bench_full_ray)
            if !box_overlaps_3d_f32(ray,triangle_bounds(b)) { continue; }
            *tests += 1u;
            let crossing = crosses_probe(a,b,axis);
            if crossing < 0i { return 0u; }
            parity ^= u32(crossing);
        }
    }
    return select(OUTSIDE,INSIDE,parity != 0u);
}

fn contract(faces: Splits, links: Links, r: RefinementReport, owned: u32, pieces: u32,
            labels: Labels, temp: Temporary, work: Labels, ctx: WorkgroupContext) -> u32 {
    let n = r.faces_a+r.faces_b;
    let base = r.base*PIECES;
    @if(bench_dense_labels)
    let size = n*PIECES;
    @if(bench_dense_labels)
    for (var i = ctx.index; i < size; i += WORKGROUP_SIZE) { (*labels)[base+i] = i; }
    // The packed list schedules only live work. Atomic choices still
    // use sparse IDs, independent of the order in which lanes visit them.
    @if(!bench_dense_labels) {
        let range = inclusive_scan_sum_total(owned,ctx);
        if scratch_max_missing(ctx) != 0u { return INVALID; }
        var cursor = range.through-owned;
        for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
            for (var k = 0u; k < (*faces)[r.base+i].count; k++) {
                let p = i*PIECES+k;
                (*labels)[base+p] = p;
                (*work)[base+cursor] = p;
                cursor++;
            }
        }
    }
    storageBarrier();
    var rounds = 0u;
    for (var bound = pieces; bound > 1u; bound >>= 1u) {
        @if(bench_dense_labels) { clear_choices(base,size,temp,ctx); }
        @if(!bench_dense_labels) {
            for (var v = ctx.index; v < pieces; v += WORKGROUP_SIZE) {
                atomicStore(&(*temp)[base+(*work)[base+v]],INVALID);
            }
            storageBarrier();
        }
        for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
            let row = r.base+i;
            for (var k = 0u; k < (*faces)[row].count; k++) {
                let edge = (*links)[row].links[k];
                if edge.w != INVALID { continue; }
                let flags = (*faces)[row].pieces[k].w;
                let p = i*PIECES+k;
                for (var l = 0u; l < 3u; l++) {
                    if (flags & (1u << l)) != 0u || p >= offset(edge[l]) { continue; }
                    let b = r.base+piece_face(edge[l]);
                    if (*links)[b].links[piece_local(edge[l])].w == INVALID {
                        offer(base,vec2u(p,offset(edge[l])),labels,temp);
                    }
                }
            }
        }
        @if(bench_dense_labels) {
            let joined = join(base,size,labels,temp,ctx);
            if joined == 0u { break; }
            compress(base,size,labels,temp,joined,ctx);
        }
        @if(!bench_dense_labels) {
            storageBarrier();
            var changed = 0u;
            for (var v = ctx.index; v < pieces; v += WORKGROUP_SIZE) {
                changed += join_row(base,(*work)[base+v],labels,temp);
            }
            storageBarrier();
            let joined = reduce_sum_u32(changed,ctx);
            if joined == 0u { break; }
            // As in groups::compress, jump twice using disjoint snapshots.
            for (var left = joined-1u; left > 0u; left >>= 2u) {
                for (var v = ctx.index; v < pieces; v += WORKGROUP_SIZE) {
                    let p = (*work)[base+v];
                    let parent = (*labels)[base+p];
                    atomicStore(&(*temp)[base+p],(*labels)[base+parent]);
                }
                storageBarrier();
                for (var v = ctx.index; v < pieces; v += WORKGROUP_SIZE) {
                    let p = (*work)[base+v];
                    let parent = atomicLoad(&(*temp)[base+p]);
                    (*labels)[base+p] = atomicLoad(&(*temp)[base+parent]);
                }
                storageBarrier();
            }
        }
        rounds++;
    }

    return rounds;
}

// Evidence left by verification in the spare link slots. Only the
// fused caller can rely on the immediately preceding verification.
@if(bench_seeds)
fn gather_seeds(r: RefinementReport, links: Links, roots: Labels, temp: Temporary,
                work: Labels, pieces: u32, ctx: WorkgroupContext) {
    let base = r.base*PIECES;
    for (var i = ctx.index; i < pieces; i += WORKGROUP_SIZE) {
        let p = (*work)[base+i];
        atomicStore(&(*temp)[base+p],0u);
    }
    storageBarrier();
    // Uniqueness of the same-surface reverse in pair_edge bounds
    // each two-bit counter by two. A twin contributes no vote.
    for (var i = ctx.index; i < seed_count(); i += WORKGROUP_SIZE) {
        let t = seed_task(r,links,pieces+i);
        if t.w == 0u { continue; }
        atomicAdd(&(*temp)[base+offset(t.x)],t.w & 4095u);
        atomicAdd(&(*temp)[base+offset(t.y)],t.w >> 12u);
    }
    storageBarrier();
    for (var i = ctx.index; i < pieces; i += WORKGROUP_SIZE) {
        let p = (*work)[base+i];
        let votes = atomicLoad(&(*temp)[base+p]) & 4095u;
        if votes == 0u { continue; }
        let f = p/PIECES;
        let k = p%PIECES;
        let edges = (*links)[r.base+f].links[k];
        if edges.w != INVALID { continue; }
        for (var x = 0u; x < 3u; x++) {
            let v = (votes >> (4u*x)) & 15u;
            if v != 2u && v != 8u { continue; }
            let other = edges[x];
            let back = (*links)[r.base+piece_face(other)].links[piece_local(other)];
            if back.w != INVALID { continue; }
            let id = piece_id(f,k);
            let y = select(select(2u,1u,back.y == id),0u,back.x == id);
            if back[y] != id { continue; }
            @if(!bench_seed_touch)
            let opposite = (atomicLoad(&(*temp)[base+offset(other)]) >> (4u*y)) & 15u;
            @if(bench_seed_touch) let opposite = v;
            if v+opposite != 10u { continue; }
            let root = (*roots)[base+p];
            let side = select(OUTSIDE,INSIDE,v == 2u);
            atomicOr(&(*temp)[base+root],side << 12u);
            @if(bench_seed_conflict) { atomicOr(&(*temp)[base+root],(3u-side) << 12u); }
        }
    }
    storageBarrier();
}

public fn classify(index: u32, surfaces: Prepared, prior: Refinements, faces: Splits, links: Links,
                   labels: Labels, temp: Temporary, sides: Labels, ctx: WorkgroupContext) -> ClassificationReport {
    var r: RefinementReport;
    if index < arrayLength(prior) { r = (*prior)[index]; }
    return classify_faces(index,arrayLength(prior),surfaces,r,faces,links,labels,temp,sides,ctx);
}

public fn classify_faces(index: u32, jobs: u32, surfaces: Prepared, r: RefinementReport,
                   faces: Splits, links: Links, labels: Labels, temp: Temporary, sides: Labels,
                   ctx: WorkgroupContext) -> ClassificationReport {
    var out: ClassificationReport;
    out.first = INVALID;
    out.status = RESOURCE;
    if index < jobs {
        out.job = r.job;
        out.base = r.base;
        out.capacity = r.capacity;
        let cap = arrayLength(faces)/jobs;
        let rows = min(arrayLength(links),min(arrayLength(labels),min(arrayLength(temp),arrayLength(sides)))/PIECES);
        if r.status != READY { out.status = NO_SPLIT; }
        else if !pair_current(r.job,surfaces) { out.status = STALE; }
        else if cap == r.capacity && r.base == index*cap &&
                r.faces_a <= 65536u && r.faces_b <= 65536u && r.faces_a+r.faces_b <= cap &&
                r.faces_a == (*surfaces)[r.job.a].capture.faces &&
                r.faces_b == (*surfaces)[r.job.b].capture.faces &&
                attribute_rows_fit(r.base,r.faces_a+r.faces_b,rows) {
            out.status = CLASSIFIED;
        }
    }
    if broadcast_u32(u32(out.status == CLASSIFIED),0u,ctx) == 0u {
        if out.status == CLASSIFIED { out.status = RESOURCE; }
        return out;
    }

    let n = r.faces_a+r.faces_b;
    let size = n*PIECES;
    let base = r.base*PIECES;
    // Keep even a custom classifier with fewer lanes bounded. Check the
    // slot count before touching labels, including reserved inactive slots.
    if broadcast_u32(u32((size+WORKGROUP_SIZE-1u)/WORKGROUP_SIZE > 262144u),0u,ctx) != 0u {
        out.status = RESOURCE;
        return out;
    }
    var na = 0u;
    var nb = 0u;
    var invalid = 0u;
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        let count = (*faces)[r.base+i].count;
        if (count == 0u && r.reserved != SEAM_TAG) || count > PIECES { invalid = 1u; break; }
        if i < r.faces_a { na += count; } else { nb += count; }
    }
    let pieces_a = reduce_sum_u32(na,ctx);
    let pieces_b = reduce_sum_u32(nb,ctx);
    let bad = reduce_sum_u32(invalid | u32(pieces_a != r.pieces_a || pieces_b != r.pieces_b),ctx);
    let short = scratch_max_missing(ctx);
    if short != 0u || bad != 0u {
        out.status = RESOURCE;
        return out;
    }
    let pieces = pieces_a+pieces_b;
    // Borrow the label buffer for the packed list. The live entries of
    // sides temporarily hold the representatives. Inactive side entries
    // must remain untouched, including in custom consumers.
    @if(!bench_dense_labels)
    let rounds = contract(faces,links,r,na+nb,pieces,sides,temp,labels,ctx);
    @if(bench_dense_labels)
    let rounds = contract(faces,links,r,na+nb,pieces,labels,temp,sides,ctx);
    if rounds == INVALID { out.status = RESOURCE; return out; }

    @if(bench_seeds) {
        gather_seeds(r,links,sides,temp,labels,pieces,ctx);
    }

    // Label contraction is finished. Reuse its temporary rows to balance
    // just the noncoincident representatives. One writer per query slot.
    var first = INVALID;
    @if(bench_seeds) var seeded_roots = 0u;
    var queries = 0u;
    var twins = 0u;
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        let row = r.base+i;
        for (var k = 0u; k < (*faces)[row].count; k++) {
            let p = i*PIECES+k;
            @if(!bench_dense_labels) { (*labels)[base+p] = (*sides)[base+p]; }
            if (*labels)[base+p] != p { continue; }
            let twin = (*links)[row].links[k].w;
            if twin == INVALID {
                @if(bench_seeds) {
                    let seed = atomicLoad(&(*temp)[base+p]) >> 12u;
                    // Both vote bits mean conflict. Never expose them as ALIGNED.
                    (*sides)[base+p] = select(seed,INVALID,seed == 3u);
                    @if(!bench_seed_audit) if seed != 0u {
                        seeded_roots++;
                        if seed == 3u { first = min(first,p); }
                        continue;
                    }
                }
                queries++;
            }
            else {
                (*sides)[base+p] = select(ALIGNED,OPPOSED,(twin & REVERSED) != 0u);
                twins++;
            }
        }
    }
    @if(bench_seeds) { storageBarrier(); }
    let plan = inclusive_scan_sum_total(queries,ctx);
    let missing_scan = scratch_max_missing(ctx);
    if missing_scan != 0u { out.status = RESOURCE; return out; }
    var next = plan.through-queries;
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        let row = r.base+i;
        for (var k = 0u; k < (*faces)[row].count; k++) {
            let p = i*PIECES+k;
            if (*labels)[base+p] == p && (*links)[row].links[k].w == INVALID {
                @if(bench_seeds && !bench_seed_audit) if (*sides)[base+p] != 0u { continue; }
                atomicStore(&(*temp)[base+next],p);
                next++;
            }
        }
    }
    storageBarrier();
    // Each ray visits every opposite fragment. Subtract before the next
    // query rather than multiplying potentially large counts.
    var budget = 262144u;
    var exceeds = 0u;
    for (var q = ctx.index; q < plan.total; q += WORKGROUP_SIZE) {
        let p = atomicLoad(&(*temp)[base+q]);
        let cost = select(pieces_a,pieces_b,p/PIECES < r.faces_a);
        if cost > budget { exceeds = 1u; break; }
        budget -= cost;
    }
    let over = reduce_sum_u32(exceeds,ctx);
    if over != 0u { out.status = RESOURCE; return out; }
    var tests = 0u;
    // Usually only a few components need a query. Assign spare lanes
    // to disjoint source rows along the same ray. The queue contains
    // relative slots (< 2^17 * 59), so its high bit can accumulate XOR.
    @if(!bench_serial_rays)
    // Allow one full replay on uncertainty without exceeding the
    // 262144 visits per lane. Each lane can help only one ray.
    let team = select(1u,clamp(WORKGROUP_SIZE/max(1u,plan.total),1u,32u),
                      max(pieces_a,pieces_b) <= 131072u);
    @if(!bench_serial_rays)
    var uncertain = 0u;
    @if(!bench_serial_rays) {
        storageBarrier(); // Finish preflight reads before writing parity.
        let q = ctx.index/team;
        if team > 1u && q < plan.total {
            let p = atomicLoad(&(*temp)[base+q]) & 0x7fffffffu;
            let partial = membership(r,faces,p/PIECES,p%PIECES,ctx.index%team,team,&tests);
            if partial == 0u { uncertain = 1u; }
            if partial == INSIDE { atomicXor(&(*temp)[base+q],0x80000000u); }
        }
        storageBarrier();
    }
    @if(!bench_serial_rays)
    let errors = reduce_sum_u32(uncertain,ctx);
    @if(!bench_serial_rays)
    let cooperative = team > 1u && errors == 0u;
    @if(bench_serial_rays)
    let cooperative = false;
    // Recover the original first uncertain crossing and test counts
    // in source order. No extra contact can be classified as a miss.
    if !cooperative { tests = 0u; }
    for (var q = ctx.index; q < plan.total; q += WORKGROUP_SIZE) {
        let slot = atomicLoad(&(*temp)[base+q]);
        let p = slot & 0x7fffffffu;
        var side = select(OUTSIDE,INSIDE,(slot >> 31u) != 0u);
        if !cooperative { side = membership(r,faces,p/PIECES,p%PIECES,0u,1u,&tests); }
        @if(bench_seed_audit) {
            let seed = (*sides)[base+p];
            if seed != 0u && side != seed { side = 0u; }
        }
        if side == 0u { first = min(first,p); }
        (*sides)[base+p] = side;
    }
    storageBarrier();
    var inside = 0u;
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        for (var k = 0u; k < (*faces)[r.base+i].count; k++) {
            let p = i*PIECES+k;
            let root = (*labels)[base+p];
            let side = (*sides)[base+root];
            if root != p { (*sides)[base+p] = side; }
            inside += u32(side == INSIDE);
        }
    }
    storageBarrier();
    // Retired source slots retain face numbering. Mark the one mode
    // where a valid classification may have fewer pieces than rows.
    out.rounds = rounds | select(0u,0x80000000u,r.reserved==SEAM_TAG && pieces<n);
    out.pieces = pieces;
    out.faces_a = r.faces_a;
    out.faces_b = r.faces_b;
    out.queries = plan.total;
    @if(bench_seeds) { out.queries += reduce_sum_u32(seeded_roots,ctx); }
    out.coincident = reduce_sum_u32(twins,ctx);
    out.inside = reduce_sum_u32(inside,ctx);
    out.first = reduce_min_u32(first,ctx);
    out.tests = reduce_sum_u32(tests,ctx);
    @if(bench_seed_counts) { out.tests = out.queries-plan.total; }
    let missing = scratch_max_missing(ctx);
    if missing != 0u || pieces != r.pieces_a+r.pieces_b {
        var failed: ClassificationReport;
        failed.job = r.job;
        failed.base = r.base;
        failed.capacity = r.capacity;
        failed.first = INVALID;
        failed.status = RESOURCE;
        return failed;
    }
    else if out.first != INVALID { out.status = UNCERTAIN; }
    return out;
}
