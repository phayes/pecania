//! Keep a classified pair for later operations without copying unchanged triangles.
//! Unchanged originals refer to the immutable captured geometry. Only
//! replacement rows need a payload.
//! See [Boolean dispatch](../../docs/boolean_dispatch.md) for the arena and lifetime contract.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import nibe_gpu::hash::integer::hash_combine;
import package::mesh::layout::{INVALID,attribute_rows_fit};
import package::geom::source::{SourceTriangle,Surface};
import package::spatial::prepared::{FaceFeatures,Prepared,FEATURES};
import package::boolean::pair::pair_current;
import package::boolean::internal::stripe::stripe;
import package::boolean::classification::{ClassificationReport,CLASSIFIED,Sides,INSIDE,OPPOSED};
import package::boolean::arrangement::{VERTICES,PIECES};
import package::boolean::split_face::{Corner,Splits,SPLIT_OK,corner_key};
import package::boolean::fragment::{piece_id,piece_face,piece_local,REVERSED};
import package::boolean::selection::{Selection,JOINED};
import package::boolean::construction::{
    BooleanReport, UNION, XOR, INDEXED, NO_PAIR, STALE, RESOURCE, CAPACITY, WORK_LIMIT,
    STITCH_MISMATCH,
};
import package::boolean::boundary::orientation;

alias Words = ptr<storage,array<u32>,read_write>;
alias Features = ptr<storage,array<FaceFeatures>,read>;
alias Scratch = ptr<storage,array<atomic<u32>>,read_write>;
alias Positions = ptr<storage,array<vec4f>,read_write>;
alias Counts = ptr<storage,array<vec2u>,read_write>;

public const RETAINED = 1u;
const ORIGINAL = 0x80000000u;
const CORNER_WORDS = 9u;

public struct RetainedPair {
    classification: ClassificationReport,
    status: u32,
    stride: u32,
    words: u32,
    changed: u32,
}

fn current(c: ClassificationReport, surfaces: Prepared, triangles: Surface, features: Features) -> bool {
    if !pair_current(c.job,surfaces) { return false; }
    let a = (*surfaces)[c.job.a];
    let b = (*surfaces)[c.job.b];
    let rows = min(arrayLength(triangles),arrayLength(features));
    return c.faces_a <= 65536u && c.faces_b <= 65536u &&
        a.capture.faces == c.faces_a && b.capture.faces == c.faces_b &&
        (c.faces_a == 0u || ((a.ready & FEATURES) != 0u && attribute_rows_fit(a.capture.base,c.faces_a,rows))) &&
        (c.faces_b == 0u || ((b.ready & FEATURES) != 0u && attribute_rows_fit(b.capture.base,c.faces_b,rows)));
}

fn source_row(c: ClassificationReport, surfaces: Prepared, i: u32) -> u32 {
    if i < c.faces_a { return (*surfaces)[c.job.a].capture.base+i; }
    return (*surfaces)[c.job.b].capture.base+(i-c.faces_a);
}

fn original(t: SourceTriangle, f: FaceFeatures, b: bool, j: u32) -> Corner {
    var w = vec3f();
    w[j] = 1.0;
    let p = array(t.a,t.b,t.c);
    let id = f.vertices[j];
    return Corner(p[j],select(id,INVALID,b),w,select(INVALID,id,b));
}

// Reserve disjoint dense ranges for the common off-seam keys.
// Unusual sparse source IDs still work through the general table.
fn direct(c: ClassificationReport, key: vec2u) -> u32 {
    if key.y == INVALID && key.x < 3u*c.faces_a { return key.x; }
    if key.x == INVALID && key.y < 3u*c.faces_b { return 3u*c.faces_a+key.y; }
    return INVALID;
}

fn unchanged(c: ClassificationReport, i: u32, surfaces: Prepared, triangles: Surface,
             features: Features, faces: Splits) -> bool {
    let row = c.base+i;
    if (*faces)[row].count != 1u || (*faces)[row].vertices != 3u ||
       any((*faces)[row].pieces[0] != vec4u(0u,1u,2u,0u)) { return false; }
    let src = source_row(c,surfaces,i);
    for (var k = 0u; k < 3u; k++) {
        let a = original((*triangles)[src],(*features)[src],i >= c.faces_a,k);
        let b = (*faces)[row].corners[k];
        if direct(c,corner_key(a)) == INVALID || any(corner_key(a) != corner_key(b)) ||
            any(bitcast<vec3u>(a.position) != bitcast<vec3u>(b.position)) ||
            any(bitcast<vec3u>(a.weights) != bitcast<vec3u>(b.weights)) { return false; }
    }
    return true;
}

fn stored(data: Words, at: u32) -> Corner {
    return Corner(bitcast<vec3f>(vec3u((*data)[at],(*data)[at+1u],(*data)[at+2u])),(*data)[at+3u],
                  bitcast<vec3f>(vec3u((*data)[at+4u],(*data)[at+5u],(*data)[at+6u])),(*data)[at+7u]);
}

fn save(data: Words, at: u32, a: Corner) {
    for (var j = 0u; j < 3u; j++) {
        (*data)[at+j] = bitcast<u32>(a.position[j]);
        (*data)[at+4u+j] = bitcast<u32>(a.weights[j]);
    }
    (*data)[at+3u] = a.a;
    (*data)[at+7u] = a.b;
}

/// The directory has one word per source face. High bit set means
/// original, with its classification in the low bits. Otherwise the
/// word points to a header, packed pieces, then the full corner rows.
/// All stored offsets are relative to this job, including hash links.
public fn retain_pair(index: u32, jobs: u32, c: ClassificationReport, surfaces: Prepared,
        triangles: Surface, features: Features, faces: Splits, sides: Sides,
        data: Words, temp: Scratch, ctx: WorkgroupContext) -> RetainedPair {
    var out: RetainedPair;
    out.classification = c;
    out.stride = arrayLength(data)/max(1u,jobs);
    out.status = RESOURCE;
    let base = index*out.stride;
    let slots = arrayLength(temp)/max(1u,jobs);
    let scratch = index*slots;
    var n = 0u;
    if index < jobs {
        if c.status != CLASSIFIED { out.status = NO_PAIR; }
        else if !current(c,surfaces,triangles,features) { out.status = STALE; }
        else if c.capacity == arrayLength(faces)/jobs && c.base == index*c.capacity &&
                c.faces_a+c.faces_b <= c.capacity &&
                attribute_rows_fit(c.base,c.faces_a+c.faces_b,arrayLength(sides)/PIECES) {
            n = c.faces_a+c.faces_b;
            out.status = RETAINED;
        }
    }
    var words = 0u;
    var changed = 0u;
    var pieces = 0u;
    var bad = 0u;
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        let f = c.base+i;
        let count = (*faces)[f].count;
        let corners = (*faces)[f].vertices;
        if (*faces)[f].status != SPLIT_OK || count == 0u || count > PIECES ||
           corners < 3u || corners > VERTICES { bad = 1u; break; }
        pieces += count;
        let same = unchanged(c,i,surfaces,triangles,features,faces);
        if !same {
            changed++;
            words += 1u+count+CORNER_WORDS*corners;
        }
        if out.stride >= n { (*data)[base+i] = select(0u,ORIGINAL,same); }
    }
    // Even 131,072 wide rows of 348 words each fit in 26 bits.
    let plan = inclusive_scan_sum_total(words,ctx);
    out.words = n+plan.total;
    out.changed = reduce_sum_u32(changed,ctx);
    let total = reduce_sum_u32(pieces,ctx);
    let invalid = reduce_sum_u32(bad,ctx);
    let missing = scratch_max_missing(ctx);
    if out.status == RETAINED {
        if invalid != 0u || total != c.pieces || missing != 0u { out.status = RESOURCE; }
        else if out.words > out.stride || n+out.words > slots { out.status = CAPACITY; }
    }
    if out.status != RETAINED { n = 0u; }
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        atomicStore(&(*temp)[scratch+i],INVALID);
    }
    storageBarrier();

    var cursor = n+plan.through-words;
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        let f = c.base+i;
        let count = (*faces)[f].count;
        let corners = (*faces)[f].vertices;
        if (*data)[base+i] == ORIGINAL {
            let side = (*sides)[f*PIECES];
            if side < INSIDE || side > OPPOSED { bad = 1u; }
            (*data)[base+i] = ORIGINAL | side;
            continue;
        }
        (*data)[base+i] = cursor;
        (*data)[base+cursor] = count | (corners << 6u);
        cursor++;
        for (var k = 0u; k < count; k++) {
            let v = (*faces)[f].pieces[k];
            let side = (*sides)[f*PIECES+k];
            if any(v.xyz >= vec3u(corners)) || v.w > 7u ||
               side < INSIDE || side > OPPOSED { bad = 1u; }
            (*data)[base+cursor] = v.x | (v.y << 5u) | (v.z << 10u) | (side << 15u) | (v.w << 18u);
            cursor++;
        }
        for (var j = 0u; j < corners; j++) {
            let a = (*faces)[f].corners[j];
            let key = corner_key(a);
            save(data,base+cursor,a);
            let id = direct(c,key);
            (*data)[base+cursor+8u] = id;
            if id == INVALID {
                let bucket = hash_combine(a.a,a.b)%n;
                let next = atomicExchange(&(*temp)[scratch+bucket],cursor);
                atomicStore(&(*temp)[scratch+n+cursor],next);
            }
            cursor += CORNER_WORDS;
        }
    }
    storageBarrier();
    // Canonicalize generated and sparse IDs once. Subsequent selections
    // still compare each live position with its indexed representative.
    var cracked = 0u;
    var work = 262144u;
    var over = 0u;
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        let head = (*data)[base+i];
        if (head & ORIGINAL) != 0u { continue; }
        let range = (*data)[base+head];
        let first = head+1u+(range & 63u);
        for (var j = 0u; j < (range >> 6u); j++) {
            let x = first+CORNER_WORDS*j;
            if (*data)[base+x+8u] != INVALID { continue; }
            let a = stored(data,base+x);
            let bucket = hash_combine(a.a,a.b)%n;
            var y = atomicLoad(&(*temp)[scratch+bucket]);
            var origin = x;
            while y != INVALID {
                if work == 0u { over = 1u; break; }
                work--;
                let b = stored(data,base+y);
                if all(corner_key(a) == corner_key(b)) {
                    if any(a.position != b.position) { cracked = 1u; }
                    origin = min(origin,y);
                }
                y = atomicLoad(&(*temp)[scratch+n+y]);
            }
            (*data)[base+x+8u] = 3u*n+origin;
        }
    }
    let exhausted = reduce_sum_u32(over,ctx);
    let malformed = reduce_sum_u32(bad,ctx);
    let mismatch = reduce_sum_u32(cracked,ctx);
    let short = scratch_max_missing(ctx);
    if out.status == RETAINED {
        if short != 0u || malformed != 0u { out.status = RESOURCE; }
        else if mismatch != 0u { out.status = STITCH_MISMATCH; }
        else if exhausted != 0u { out.status = WORK_LIMIT; }
    }
    storageBarrier();
    return out;
}

fn count_at(data: Words, base: u32, head: u32) -> u32 {
    if (head & ORIGINAL) != 0u { return 1u; }
    return (*data)[base+head] & 63u;
}

// Returns the archive address of an explicit corner. On an original
// row return the implicit flag and the source corner number.
fn address(data: Words, base: u32, origin: u32, k: u32) -> u32 {
    let j = select(k,3u-k,k != 0u && (origin & REVERSED) != 0u);
    let head = (*data)[base+piece_face(origin)];
    if (head & ORIGINAL) != 0u { return ORIGINAL | j; }
    let first = base+head+1u;
    let tri = (*data)[first+piece_local(origin)];
    return head+1u+count_at(data,base,head)+CORNER_WORDS*((tri >> (5u*j)) & 31u);
}

fn vertex_key(data: Words, base: u32, c: ClassificationReport, surfaces: Prepared,
              features: Features, origin: u32, k: u32) -> u32 {
    let at = address(data,base,origin,k);
    if (at & ORIGINAL) == 0u { return (*data)[base+at+8u]; }
    let i = piece_face(origin);
    let row = source_row(c,surfaces,i);
    return (*features)[row].vertices[at & 3u]+select(0u,3u*c.faces_a,i >= c.faces_a);
}

/// Returns the exact source of corner `k` for attribute transfer.
/// As with `boundary::corner`, use only an origin emitted by a successful
/// operation on this pair. The pair must remain unchanged.
public fn retained_corner(index: u32, pair: RetainedPair, surfaces: Prepared, triangles: Surface,
                          features: Features, data: Words, origin: u32, k: u32) -> Corner {
    let base = index*pair.stride;
    let at = address(data,base,origin,k);
    if (at & ORIGINAL) == 0u { return stored(data,base+at); }
    let c = pair.classification;
    let i = piece_face(origin);
    let row = source_row(c,surfaces,i);
    return original((*triangles)[row],(*features)[row],i >= c.faces_a,at & 3u);
}

fn choose(data: Words, base: u32, count: u32, na: u32, op: u32, lane: u32,
          origins: Words, emit: bool, offset: u32) -> u32 {
    let rows = stripe(lane,count);
    var n = 0u;
    for (var i = rows.first; i < rows.end; i += rows.step) {
        let head = (*data)[base+i];
        let pieces = count_at(data,base,head);
        for (var k = 0u; k < pieces; k++) {
            var side = head & 7u;
            if (head & ORIGINAL) == 0u { side = ((*data)[base+head+1u+k] >> 15u) & 7u; }
            let flip = orientation(op,i >= na,side);
            if flip == INVALID { continue; }
            if emit { (*origins)[offset+n] = piece_id(i,k) | flip; }
            n++;
        }
    }
    return n;
}

// For each selected identity, atomicMin gives the same earliest
// corner as index_faces. Preserve the stripe order of both scans.
public fn select_retained(index: u32, jobs: u32, pair: RetainedPair, surfaces: Prepared,
        triangles: Surface, features: Features, data: Words, params: Selection, origins: Words,
        temp: Scratch, positions: Positions, indices: Words, counts: Counts,
        ctx: WorkgroupContext) -> BooleanReport {
    let c = pair.classification;
    var r: BooleanReport;
    r.status = RESOURCE;
    r.operation = params.operation;
    r.capacity = params.capacity;
    let cap = r.capacity;
    let first = index*cap;
    let base = index*pair.stride;
    let slots = arrayLength(temp)/max(1u,jobs);
    let scratch = index*slots;
    let n = c.faces_a+c.faces_b;
    let keys = 3u*n+pair.words;
    var rows = 0u;
    if index < jobs && index < arrayLength(counts) && params.operation >= UNION &&
       params.operation < XOR && cap > 0u && cap <= 65536u &&
       cap == arrayLength(origins)/jobs && attribute_rows_fit(first,cap,arrayLength(indices)/3u) &&
       attribute_rows_fit(first,cap,arrayLength(positions)/3u) {
        r.job = c.job;
        if pair.status != RETAINED || c.status != CLASSIFIED { r.status = NO_PAIR; }
        else if !current(c,surfaces,triangles,features) { r.status = STALE; }
        else if c.capacity <= INVALID/jobs && c.base == index*c.capacity && n <= c.capacity &&
                pair.stride == arrayLength(data)/jobs && pair.words >= n &&
                pair.words <= pair.stride && pair.words <= 349u*n && keys <= slots {
            rows = n;
            r.source_base = c.base;
            r.faces_a = c.faces_a;
            r.faces_b = c.faces_b;
            r.form = JOINED;
            r.status = INDEXED;
        }
    }
    let lane = ctx.index;
    let selected = choose(data,base,rows,c.faces_a,r.operation,lane,origins,false,0u);
    let plan = inclusive_scan_sum_total(selected,ctx);
    let missing = scratch_max_missing(ctx);
    var size = 0u;
    if missing != 0u { r.status = RESOURCE; }
    if r.status == INDEXED {
        r.faces = plan.total;
        if plan.total > cap { r.status = CAPACITY; }
        else {
            _ = choose(data,base,rows,c.faces_a,r.operation,lane,origins,true,first+plan.through-selected);
            size = 3u*plan.total;
            for (var i = lane; i < keys; i += WORKGROUP_SIZE) {
                atomicStore(&(*temp)[scratch+i],INVALID);
            }
        }
    }
    storageBarrier();
    var bad = 0u;
    for (var i = lane; i < size; i += WORKGROUP_SIZE) {
        let origin = (*origins)[first+i/3u];
        let id = vertex_key(data,base,c,surfaces,features,origin,i%3u);
        if id >= keys { bad = 1u; continue; }
        atomicMin(&(*temp)[scratch+id],i);
        (*indices)[3u*first+i] = id;
    }
    storageBarrier();
    let failed = reduce_sum_u32(bad,ctx);
    if failed != 0u { r.status = RESOURCE; size = 0u; }
    let stripe_rows = stripe(lane,size);
    var own = 0u;
    for (var i = stripe_rows.first; i < stripe_rows.end; i += stripe_rows.step) {
        let id = (*indices)[3u*first+i];
        let root = atomicLoad(&(*temp)[scratch+id]) == i;
        if root { (*indices)[3u*first+i] = id | ORIGINAL; own++; }
    }
    storageBarrier();
    let verts = inclusive_scan_sum_total(own,ctx);
    if scratch_max_missing(ctx) != 0u { r.status = RESOURCE; }
    var vertex = verts.through-own;
    for (var i = stripe_rows.first; i < stripe_rows.end && r.status == INDEXED; i += stripe_rows.step) {
        let id = (*indices)[3u*first+i];
        if (id & ORIGINAL) != 0u {
            let origin = (*origins)[first+i/3u];
            let a = retained_corner(index,pair,surfaces,triangles,features,data,origin,i%3u);
            (*positions)[3u*first+vertex] = vec4f(a.position,1.0);
            atomicStore(&(*temp)[scratch+(id & ~ORIGINAL)],vertex);
            vertex++;
        }
    }
    storageBarrier();
    var mismatch = 0u;
    if r.status == INDEXED {
        for (var i = lane; i < size; i += WORKGROUP_SIZE) {
            let id = (*indices)[3u*first+i] & ~ORIGINAL;
            let v = atomicLoad(&(*temp)[scratch+id]);
            let origin = (*origins)[first+i/3u];
            let a = retained_corner(index,pair,surfaces,triangles,features,data,origin,i%3u);
            if v >= verts.total || any((*positions)[3u*first+v].xyz != a.position) { mismatch = 1u; }
            (*indices)[3u*first+i] = v;
        }
    }
    let cracked = reduce_sum_u32(mismatch,ctx);
    if cracked != 0u { r.status = STITCH_MISMATCH; }
    var sizes = vec2u();
    if r.status == INDEXED {
        r.vertices = verts.total;
        sizes = vec2u(r.vertices,r.faces);
    }
    if lane == 0u && index < jobs && index < arrayLength(counts) { (*counts)[index] = sizes; }
    storageBarrier();
    return r;
}
