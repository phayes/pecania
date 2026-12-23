//! Capture mesh features and build or refit a hierarchy of bounding boxes.
//! One linear workgroup per mesh, all lanes. Order these dispatches
//! around capture_surface. All bound arrays are disjoint. The matching
//! validated topology must stay fixed through gather_surface.
//! REFIT callers retain the same descriptors, items and branch plan
//! across captures without external writes. Shaders can check ranges
//! and revisions but cannot detect a substituted buffer.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::{broadcast_u32, broadcast_vec2u};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import nibe_gpu::collectives::reduce::{reduce_sum_u32, reduce_or_u32, reduce_min_max_vec3f};
import nibe_gpu::geom::box::Box_3d_f32;
import nibe_gpu::spatial::bvh::{BvhNode, bvh_view, bvh_node_count};
import nibe_gpu::spatial::bvh_build::{BvhItem, BvhBranch, bvh_item, bvh_build_plan, bvh_refit};
import package::edit::order::{edit_keys, set_edit_key, sort_edits, edit_slot};
import package::mesh::layout::{
    EditWords, INVALID, MeshWords, mesh_desc_checked_rows, attribute_rows_fit, face_edges,
};
import package::mesh::query::face_corners;
import package::geom::source::{Surface, SourceTriangle, HIT, EMPTY, RESOURCE};
import package::surface::capture::{SurfaceReport, SurfaceReports, surface_status};
import package::mesh::positions::positions_ready;
import package::spatial::prepared::{
    PreparedDesc, FaceFeatures, SNAPSHOT, FEATURES, INDEX, REFIT, EXHAUSTED, projection_bounds,
};

private alias DescriptorsOut = ptr<storage, array<PreparedDesc>, read_write>;
private alias Items = ptr<storage, array<BvhItem>, read>;
private alias Branches = ptr<storage, array<BvhBranch>, read>;

/// Reserve disjoint intervals across meshes. Items and nodes use the
/// same offset in different arrays. Features use the original face base.
public struct Reservation {
    offset: u32,
    capacity: u32,
    requested: u32,
}

const CAPTURING = 0x80000000u;
const SORTING = 0x80000001u;
const PLANNING = 0x80000002u;
const FITTING = 0x80000003u;
// Each BvhNode occupies 16 u32 words in the sort buffer.
const NODE_WORDS = 16u;

/// First dispatch, including retries. Descriptors initially zero.
public fn begin_snapshot(m: u32, out: DescriptorsOut, ctx: WorkgroupContext) {
    if ctx.index != 0u || m >= arrayLength(out) { return; }
    var d: PreparedDesc;
    let previous = (*out)[m];
    d.epoch = previous.epoch;
    if d.epoch == INVALID {
        d.status = EXHAUSTED;
    } else {
        d.epoch++;
        d.status = CAPTURING;
        // Keep only a completed index as a refit candidate. No ready
        // bits survive. Queries cannot observe the old capture as live.
        if previous.status == HIT && (previous.ready & INDEX) != 0u {
            d.capture = previous.capture;
            d.tree = previous.tree;
        }
    }
    (*out)[m] = d;
}

/// After capture_surface. Needs one free scratch word per lane for
/// counting and optional compaction. Never compact face IDs.
public fn gather_surface(mesh: MeshWords, m: u32, reports: SurfaceReports, triangles: Surface,
    reservations: ptr<storage, array<Reservation>, read>,
    features: ptr<storage, array<FaceFeatures>, read_write>,
    items: ptr<storage, array<BvhItem>, read_write>, out: DescriptorsOut, ctx: WorkgroupContext) {
    var d: PreparedDesc;
    if m < arrayLength(out) { d = (*out)[m]; }
    var reserve: Reservation;
    if m < arrayLength(reservations) { reserve = (*reservations)[m]; }
    let indexed = (reserve.requested & INDEX) != 0u;
    let ids = (reserve.requested & FEATURES) != 0u;
    let checked = mesh_desc_checked_rows(mesh,m);
    let desc = checked.desc;
    let previous = d;
    d.capture = SurfaceReport();
    d.tree = bvh_view(0u,0u);
    var refit = false;
    var count = 0u;
    if d.status == CAPTURING && m < arrayLength(reports) {
        d.capture = (*reports)[m];
        let r = d.capture;
        d.status = surface_status(r,arrayLength(triangles));
        if m >= arrayLength(reservations) { d.status = RESOURCE; }
        if d.status == HIT || d.status == EMPTY {
            if !checked.ok || !positions_ready(desc,r.source) || desc.face_base != r.base
                || desc.face_count != r.faces || (reserve.requested & ~(SNAPSHOT|FEATURES|INDEX|REFIT)) != 0u
                || (!indexed && (reserve.requested & REFIT) != 0u)
                || (ids && !attribute_rows_fit(r.base,r.faces,arrayLength(features)))
                || (indexed && (r.usable > reserve.capacity
                    || !attribute_rows_fit(reserve.offset,r.usable,arrayLength(items)))) {
                d.status = RESOURCE;
            } else {
                count = r.faces;
                let old = previous.capture;
                refit = (reserve.requested & REFIT) != 0u && d.status == HIT
                    && old.status == HIT && positions_ready(desc,old.source)
                    && old.source.id == r.source.id && old.base == r.base && old.faces == r.faces
                    && previous.tree.offset == reserve.offset && previous.tree.count == r.usable;
            }
        }
    } else if d.status != EXHAUSTED {
        d.status = RESOURCE;
    }
    d.ready = 0u;
    let faces = broadcast_u32(count,0u,ctx);
    let compact = broadcast_u32(u32(indexed && faces != d.capture.usable),0u,ctx) != 0u;
    var emitted = 0u;
    var usable = 0u;
    var changed = 0u;
    for (var first = 0u; first < faces; first += WORKGROUP_SIZE) {
        let f = first + ctx.index;
        var t: SourceTriangle;
        if f < faces {
            let row = d.capture.base + f;
            t = (*triangles)[row];
            if ids {
                (*features)[row] = FaceFeatures(face_corners(mesh,desc,f),0u,face_edges(mesh,desc,f),0u);
            }
        }
        let live = u32(t.kind == HIT);
        usable += live;
        var dst = f;
        if compact {
            let rank = inclusive_scan_sum_total(live,ctx);
            dst = emitted + rank.through - live;
            emitted += rank.total;
        }
        if indexed && live != 0u && dst < d.capture.usable {
            let b = projection_bounds(t);
            // Compact ranks are unique. Each writer checks its own
            // previous slot before replacing it. With all faces live
            // and equal counts the ordering is necessarily unchanged.
            let row = reserve.offset + dst;
            if compact && refit && (*items)[row].id != f { changed = 1u; }
            // Keep the sorted slot in key so a refit can reuse it.
            (*items)[row].low = b.low;
            (*items)[row].id = f;
            (*items)[row].high = b.high;
        }
    }
    let total = reduce_sum_u32(usable,ctx);
    if compact { changed = reduce_sum_u32(changed,ctx); }
    let missing = scratch_max_missing(ctx);
    storageBarrier();
    if ctx.index == 0u && m < arrayLength(out) {
        if d.status == HIT || d.status == EMPTY {
            if missing != 0u || total != d.capture.usable || (compact && emitted != total) {
                d.status = RESOURCE;
            } else {
                d.ready = SNAPSHOT | (reserve.requested & FEATURES);
                if indexed {
                    d.tree = bvh_view(reserve.offset,d.capture.usable);
                    if d.tree.count == 0u {
                        d.ready |= INDEX;
                    } else {
                        if refit && changed == 0u { d.ready |= REFIT; }
                        d.status = SORTING;
                    }
                }
            }
        }
        (*out)[m] = d;
    }
}

fn fits(d: PreparedDesc, items: u32, plan: u32) -> bool {
    return d.tree.count != 0u && d.tree.count == d.capture.usable
        && attribute_rows_fit(d.tree.offset,d.tree.count,items)
        && attribute_rows_fit(d.tree.offset,bvh_node_count(d.tree.count),plan);
}

/// Writes triangle boxes to `sorted` in Morton order, which groups nearby
/// boxes by position. Ties keep face order. A refit reuses the previous order.
///
/// Reserve one row per usable triangle in both `items` and `sorted` at the
/// mesh's reserved offset. Bind the node buffer as `words` for temporary
/// storage. Sorting overwrites it. For `REFIT`, keep `items`, the descriptors
/// and the branch plan unchanged between captures.
///
/// Dispatch separately after [`gather_surface`]. All lanes must call in uniform
/// control flow with four free scratch words per lane. Storage barriers
/// separate sorting steps and follow the descriptor update.
public fn sort_surface(m: u32, items: ptr<storage, array<BvhItem>, read_write>, words: EditWords,
    sorted: ptr<storage, array<BvhItem>, read_write>, out: DescriptorsOut, ctx: WorkgroupContext) {
    var d: PreparedDesc;
    if m < arrayLength(out) { d = (*out)[m]; }
    if d.status == SORTING && (!fits(d,arrayLength(items),arrayLength(words)/NODE_WORDS)
            || !attribute_rows_fit(d.tree.offset,d.tree.count,arrayLength(sorted))) {
        d.ready = 0u;
        d.status = RESOURCE;
    }
    let live = d.status == SORTING;
    let first = d.tree.offset;
    let count = broadcast_u32(select(0u,d.tree.count,live),0u,ctx);
    let ranked = broadcast_u32(u32(live &&(d.ready & REFIT) == 0u),0u,ctx) != 0u;
    let keys = edit_keys(words,NODE_WORDS*first,count,true);

    if ranked {
        // Use the same coordinate range for every box center in this mesh.
        var low = vec3f(3.4028234e38);
        var high = -low;
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            low = min(low,(*items)[first + i].low);
            high = max(high,(*items)[first + i].high);
        }
        let bounds = reduce_min_max_vec3f(low,high,ctx);
        let scene = Box_3d_f32(bounds.min,bounds.max);

        // sort_edits sorts largest first. Invert both values to sort by
        // increasing Morton code, then by original face order.
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            let item = (*items)[first + i];
            let key = bvh_item(Box_3d_f32(item.low,item.high),item.id,scene).key;
            set_edit_key(words,keys,i,vec2u(~key,~i));
        }
        storageBarrier();
        let order = sort_edits(words,keys,ctx);
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            (*items)[first + i].key = edit_slot(words,order,i);
        }
    }

    // Only a new plan needs Morton codes. A refit just needs each saved slot.
    for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
        let item = (*items)[first + i];
        var key = 0u;
        if ranked { key = ~(*words)[NODE_WORDS*first + 2u*i]; }
        (*sorted)[first + item.key] = BvhItem(item.low,item.id,item.high,key);
    }
    let missing = scratch_max_missing(ctx);
    storageBarrier();
    if ctx.index == 0u && m < arrayLength(out) {
        if live && missing != 0u {
            d.ready = 0u;
            d.status = RESOURCE;
        } else if live {
            d.status = select(FITTING,PLANNING,ranked);
        }
        (*out)[m] = d;
    }
    storageBarrier();
}

/// Builds the tree structure from the `sorted` output of [`sort_surface`].
/// A refit keeps the existing plan. Dispatch separately between sorting and
/// [`fit_surface`]. All lanes must call in uniform control flow. No scratch
/// is needed. A storage barrier precedes the descriptor update.
// A branch and its parent may write different fields of the same row in parallel.
public fn plan_surface(m: u32, items: Items,
    plan: ptr<storage, array<BvhBranch>, read_write>, out: DescriptorsOut, ctx: WorkgroupContext) {
    var d: PreparedDesc;
    if m < arrayLength(out) { d = (*out)[m]; }
    if d.status == PLANNING {
        let ready = d.ready;
        d.ready = 0u;
        d.status = RESOURCE;
        if fits(d,arrayLength(items),arrayLength(plan)) {
            for (var i = ctx.index; i < bvh_node_count(d.tree.count); i += WORKGROUP_SIZE) {
                bvh_build_plan(d.tree,i,d.tree.offset,items,plan);
            }
            d.ready = ready;
            d.status = FITTING;
        }
    }
    storageBarrier();
    if ctx.index == 0u && m < arrayLength(out) { (*out)[m] = d; }
}

/// Updates the tree's bounding boxes and marks the index ready for queries.
/// Dispatch once after [`plan_surface`]. Bind the `sorted` output of
/// [`sort_surface`] as `items`, including on a refit.
///
/// All lanes must call in uniform control flow with one free scratch word
/// per lane. The function uses a storage barrier after each occupied level
/// and another after updating the descriptor.
public fn fit_surface(m: u32, items: Items, plan: Branches,
    nodes: ptr<storage, array<BvhNode>, read_write>, out: DescriptorsOut, ctx: WorkgroupContext) {
    var d: PreparedDesc;
    if m < arrayLength(out) { d = (*out)[m]; }
    let unready = d.status >= CAPTURING;
    var n = 0u;
    if d.status == FITTING && fits(d,arrayLength(items),arrayLength(plan))
            && attribute_rows_fit(d.tree.offset,bvh_node_count(d.tree.count),arrayLength(nodes)) {
        n = bvh_node_count(d.tree.count);
    }

    // Mark occupied levels so we can skip empty ones. Fit children first
    // because each parent combines its children's boxes.
    var used = vec2u();
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        let level = (*plan)[d.tree.offset + i].level;
        used |= select(vec2u(1u << (level & 31u),0u),vec2u(0u,1u << (level & 31u)),level >= 32u);
    }
    let levels = broadcast_vec2u(vec2u(reduce_or_u32(used.x,ctx),reduce_or_u32(used.y,ctx)),0u,ctx);
    let missing = scratch_max_missing(ctx);
    for (var level = 0u; level < 64u; level++) {
        if ((levels[level / 32u] >> (level & 31u)) & 1u) == 0u { continue; }
        for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
            bvh_refit(d.tree,i,level,d.tree.offset,items,plan,nodes);
        }
        storageBarrier();
    }

    if ctx.index == 0u && m < arrayLength(out) {
        if n != 0u && missing == 0u {
            d.status = HIT;
            d.ready |= INDEX;
        } else if unready {
            d.ready = 0u;
            d.status = RESOURCE;
        }
        (*out)[m] = d;
    }
    storageBarrier();
}
