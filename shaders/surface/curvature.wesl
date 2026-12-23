//! Compute cotangent weights, vertex areas and curvature. Use validated
//! topology and one group per mesh. Supply finite positions with finite edge
//! differences and use only rows covered by a matching report.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::geom::triangle_frame::triangle_frame;
import nibe_gpu::collectives::reduce::reduce_sum_count_u32;
import nibe_gpu::math::integer::wide::{U64, add_u64, u64_from_u32, sub_u64};
import package::mesh::layout::{MeshWords, MeshDesc, INVALID, attribute_rows_fit, edge_faces, face_edges};
import package::mesh::fan::face_slot;
import package::mesh::query::{
    face_corners, vertex_fan_begin, vertex_fan_next, VERTEX_FAN_DONE, VERTEX_FAN_WALKING,
};
import package::mesh::positions::{
    Positions, Reports, VertexReport, positions_ready, POSITIONS_READY, VERTEX_REFUSED,
};
import package::mesh::positions::{begin_vertices, vertex_result};

public const WEIGHT_BOUNDARY = 1u;
public const WEIGHT_INTERIOR = 2u;
public const WEIGHT_UNDEFINED = 3u;
public const CURVATURE_INTERIOR = 1u;
public const CURVATURE_BOUNDARY = 2u;
public const CURVATURE_ISOLATED = 3u;
public const CURVATURE_UNDEFINED = 4u;

public struct CotangentWeight {
    weight: f32,
    kind: u32,
}

/// Zero is reserved for a failed walk or a broken relation. At the
/// boundary only area, integrated turn (defect) and valence apply.
public struct VertexCurvature {
    mean_normal: vec3f,
    area: f32,
    defect: f32,
    gaussian: f32,
    kind: u32,
    valence: u32,
}

public struct CurvatureReport {
    source: VertexReport,
    edges: u32,
    faces: u32,
    undefined_edges: u32,
    undefined_vertices: u32,
}

private alias Corners = ptr<storage, array<vec4f>, read_write>;
private alias Weights = ptr<storage, array<CotangentWeight>, read_write>;
private alias Values = ptr<storage, array<VertexCurvature>, read_write>;

public fn curvature_matches(d: MeshDesc, p: VertexReport, r: CurvatureReport) -> bool {
    return positions_ready(d, p) && positions_ready(d, r.source)
        && p.id == r.source.id && p.generation == r.source.generation
        && d.edge_count == r.edges && d.face_count == r.faces;
}

// One local measurement in face order. The first three components
// are cotangents, the fourth is triangle area. Zero area means all
// three corners are unusable. A valid right angle has zero cotangent.
private fn triangle_cotangents(a: vec3f, b: vec3f, c: vec3f) -> vec4f {
    let t = triangle_frame(a, b, c);
    if t.unit == 0.0 { return vec4f(); }
    let twice = sqrt(dot(t.area, t.area));
    let dots = vec3f(dot(t.ab, t.ac), -dot(t.ab, t.bc), dot(t.ac, t.bc));
    return vec4f(dots / twice, 0.5 * twice * t.unit * t.unit);
}

// After measuring all faces, read the cotangent at the corner
// opposite this edge in each incident triangle. Preserve the sign.
// A zero kind indicates a bad relation. No barrier in this function.
private fn cotangent_weight(mesh: MeshWords, d: MeshDesc, faces: Corners, e: u32) -> CotangentWeight {
    if e >= d.edge_count { return CotangentWeight(); }
    let pair = edge_faces(mesh, d, e);
    var sum = 0.0;
    var sides = 0u;
    var unusable = false;
    for (var side = 0u; side < 2u; side++) {
        let f = pair[side];
        if f == INVALID { continue; }
        if f >= d.face_count { return CotangentWeight(); }
        let slot = face_slot(face_edges(mesh, d, f), 2u * e + side);
        if slot == 3u { return CotangentWeight(); }
        let row = (*faces)[d.face_base + f];
        unusable = unusable || row.w == 0.0;
        sum += row[(slot + 2u) % 3u];
        sides++;
    }
    if unusable { return CotangentWeight(0.0, WEIGHT_UNDEFINED); }
    return CotangentWeight(0.5 * sum, sides);
}

// Add rounded radians in units of 2^-28. Even 2^31 corners of π each
// fit in 64 bits. Subtract before converting back to f32 to retain
// small defects. atan2 and the cotangents still incur rounding error.
const TICKS = 268435456.0f;
// Round once so a flat fan of four right angles has exactly zero defect.
const QUARTER_TURN = 421657428u;
fn angle_ticks(cotangent: f32) -> U64 {
    // WGSL bounds atan2's f32 accuracy only for a normal second
    // argument in this range. Handle right angles directly.
    if (bitcast<u32>(cotangent) & 0x7fffffffu) < 0x00800000u {
        return u64_from_u32(QUARTER_TURN);
    }
    return u64_from_u32(u32(round(atan2(1.0, cotangent) * TICKS)));
}

fn defect(angles: U64, border: bool) -> f32 {
    let target_ticks = select(4u, 2u, border) * QUARTER_TURN;
    if angles.words.y == 0u && angles.words.x <= target_ticks {
        return f32(target_ticks - angles.words.x) / TICKS;
    }
    let delta = sub_u64(angles, u64_from_u32(target_ticks)).words;
    return -(f32(delta.y) * 4294967296.0 + f32(delta.x)) / TICKS;
}

// One lane visits a vertex using completed face measurements and
// weights. Use one third of each incident area. The outward mean
// curvature normal is half the negative cotangent Laplacian.
private fn curvature_vertex(mesh: MeshWords, d: MeshDesc, source: Positions,
                           faces: Corners, weights: Weights, v: u32, limit: u32) -> VertexCurvature {
    if v >= d.vertex_count { return VertexCurvature(); }
    let p = (*source)[d.vertex_base + v].xyz;
    var fan = vertex_fan_begin(mesh, d, v, limit);
    var angles = u64_from_u32(0u);
    var sum = vec3f();
    var area = 0.0;
    var border = false;
    var usable = true;
    loop {
        let word = fan.next;
        fan = vertex_fan_next(mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING { break; }
        let w = (*weights)[d.edge_base + fan.edge];
        if w.kind == 0u { return VertexCurvature(); }
        usable = usable && w.kind != WEIGHT_UNDEFINED;
        let q = (*source)[d.vertex_base + fan.far].xyz;
        sum += w.weight * (p - q);
        if fan.face == INVALID {
            border = true;
            continue;
        }
        let row = (*faces)[d.face_base + fan.face];
        if row.w == 0.0 {
            usable = false;
            continue;
        }
        // The crossed face runs this packed edge away from the center.
        let slot = face_slot(face_edges(mesh, d, fan.face), word);
        if slot == 3u { return VertexCurvature(); }
        angles = add_u64(angles, angle_ticks(row[slot]));
        area += row.w / 3.0;
    }
    if fan.state != VERTEX_FAN_DONE { return VertexCurvature(); }
    var value: VertexCurvature;
    value.valence = fan.steps;
    if fan.steps == 0u {
        value.kind = CURVATURE_ISOLATED;
    } else if !usable {
        value.kind = CURVATURE_UNDEFINED;
    } else {
        value.area = area;
        value.defect = defect(angles, border);
        if border {
            value.kind = CURVATURE_BOUNDARY;
        } else {
            value.kind = CURVATURE_INTERIOR;
            value.mean_normal = sum / (2.0 * area);
            value.gaussian = value.defect / area;
        }
    }
    return value;
}

/// All lanes of one group per mesh, with two ordinary scratch words
/// per lane. Supply disjoint arrays for the three domains. The rows
/// are visible on return. Only successful reports permit reads.
public fn measure_curvature(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                           limit: u32, faces: Corners, weights: Weights, values: Values,
                           ctx: WorkgroupContext) -> CurvatureReport {
    var step = begin_vertices(mesh, m, source, reports, arrayLength(values), arrayLength(reports));
    let d = step.desc;
    if !attribute_rows_fit(d.face_base, d.face_count, arrayLength(faces))
        || !attribute_rows_fit(d.edge_base, d.edge_count, arrayLength(weights)) {
        step.status = VERTEX_REFUSED;
    }

    var failed = 0u;
    if step.status == POSITIONS_READY {
        for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
            let ids = face_corners(mesh, d, f);
            var row = vec4f();
            if ids.x == INVALID {
                failed++;
            } else {
                let rows = d.vertex_base + ids;
                row = triangle_cotangents((*source)[rows.x].xyz, (*source)[rows.y].xyz, (*source)[rows.z].xyz);
            }
            (*faces)[d.face_base + f] = row;
        }
    }
    storageBarrier();
    var bad_edges = 0u;
    if step.status == POSITIONS_READY {
        for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
            let w = cotangent_weight(mesh, d, faces, e);
            failed += u32(w.kind == 0u);
            bad_edges += u32(w.kind == WEIGHT_UNDEFINED);
            (*weights)[d.edge_base + e] = w;
        }
    }
    storageBarrier();
    var bad_vertices = 0u;
    if step.status == POSITIONS_READY {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let value = curvature_vertex(mesh, d, source, faces, weights, v, limit);
            failed += u32(value.kind == 0u);
            bad_vertices += u32(value.kind == CURVATURE_UNDEFINED);
            (*values)[d.vertex_base + v] = value;
        }
    }
    let counts = reduce_sum_count_u32(bad_edges, bad_vertices, ctx);
    let stamp = vertex_result(step, failed, ctx);
    if stamp.status != POSITIONS_READY {
        return CurvatureReport(stamp, 0u, 0u, 0u, 0u);
    }
    return CurvatureReport(stamp, d.edge_count, d.face_count, counts.sum, counts.count);
}
