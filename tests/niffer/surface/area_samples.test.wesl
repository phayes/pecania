// Check point selection against a hand-built table with known face assignments. Check table
// construction separately using triangles of known area.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::{SCRATCH_SIZE, scratch_acquire, scratch_max_missing, scratch_release};
import nibe_gpu::device::scan::ScanStep;
import pecania::mesh::layout::INVALID;
import pecania::surface::area_samples::{
    AREAS_BEGIN, AREAS_EMPTY, AREAS_FINISH, AREAS_INPUT, AREAS_MEASURE, AREAS_READY, AREAS_SCAN,
    AREAS_SCRATCH, AreasStep, DrawStep, SurfaceSample, draw_samples_step, surface_areas_step,
};

@group(1) @binding(0) var<storage, read> triangles: array<u32>;
@group(1) @binding(1) var<storage, read> positions: array<vec4f>;
@group(1) @binding(2) var<storage, read> table: array<vec2u>;
@group(1) @binding(3) var<storage, read_write> samples: array<SurfaceSample>;
@group(1) @binding(4) var<storage, read_write> written: array<vec4f>;

// Set each triangle's z coordinate to its face index so the height identifies the face. Collapse
// faces 0 and 2 to points.
fn place_corners(ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    for (var f = 0u; f < 4u; f++) {
        let side = f32(f & 1u);
        written[3u * f] = vec4f(0.0, 0.0, f32(f), 0.0);
        written[3u * f + 1u] = vec4f(side, 0.0, f32(f), 0.0);
        written[3u * f + 2u] = vec4f(0.0, side, f32(f), 0.0);
    }
}

// Draw one point from each half of the total area.
fn draw(status: u32, vertices: u32, group: vec3u, ctx: WorkgroupContext) {
    let step = DrawStep(vec2u(0xffffffffu, 0x7fffffffu), 5u, 2u, 4u, vertices, 0u, 0u);
    draw_samples_step(step, &triangles, &positions, &table, status, &samples,
                      group, vec3u(2u, 1u, 1u), ctx);
}

fn draw_ready(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    draw(AREAS_READY, 12u, group, ctx);
}

fn draw_empty(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    draw(AREAS_EMPTY, 12u, group, ctx);
}

// Faces 1 and 3 each occupy one step. At a repeated running total, the search must skip the
// zero-area face (0 or 2) and choose the next one.
@buffer(triangles, array(0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u))
@buffer(written, 48u, 0u)
@buffer_view(positions, written)
@buffer(table, array(0u, 0u, 1u, 0u, 1u, 0u, 2u, 0u))
@buffer(samples, 16u, 0u)
@setup(place_corners)
@setup(draw_ready, 2, 1, 1)
@expects(0u)
fn test_points_skip_faces_without_area() -> u32 {
    let a = samples[0];
    let b = samples[1];
    if a.face != 1u || b.face != 3u { return 1u; }
    if a.point.z != 1.0 || b.point.z != 3.0 { return 2u; }

    // The second and third corners lie one unit along x and y respectively, so their weights give
    // the point's x and y coordinates.
    if any(a.point.xy != a.barycentric.yz) || any(b.point.xy != b.barycentric.yz) { return 3u; }

    // Even a one-step triangle should yield distinct interior points for this seed.
    if any(a.barycentric <= vec3f()) || any(b.barycentric <= vec3f()) { return 4u; }
    if abs(dot(a.barycentric, vec3f(1.0)) - 1.0) > 1e-6 { return 5u; }
    if all(a.barycentric == b.barycentric) { return 6u; }

    // Reusing a random value for both coordinates would make the first two weights equal.
    if abs(a.barycentric.x - a.barycentric.y) < 1e-3 { return 7u; }
    return 0u;
}

@buffer(triangles, 12u, 0u)
@buffer(written, 48u, 0u)
@buffer_view(positions, written)
@buffer(table, array(0u, 0u, 1u, 0u, 1u, 0u, 2u, 0u))
@buffer(samples, 16u, 7u)
@setup(draw_empty, 2, 1, 1)
@expects(vec2u(0xffffffffu, 0xffffffffu))
fn test_points_need_a_ready_table() -> vec2u {
    return vec2u(samples[0].face, samples[1].face);
}

// Leave out the twelfth position to check that the draw rejects a short input buffer.
@buffer(triangles, 12u, 0u)
@buffer(written, 44u, 0u)
@buffer_view(positions, written)
@buffer(table, array(0u, 0u, 1u, 0u, 1u, 0u, 2u, 0u))
@buffer(samples, 16u, 7u)
@setup(draw_ready, 2, 1, 1)
@expects(vec2u(0xffffffffu, 0xffffffffu))
fn test_points_need_every_position() -> vec2u {
    return vec2u(samples[0].face, samples[1].face);
}

@group(1) @binding(5) var<storage, read_write> areas: array<vec2u>;
@group(1) @binding(6) var<storage, read_write> workspace: array<vec2u>;
@group(1) @binding(7) var<storage, read_write> tallies: array<atomic<u32>>;
@group(1) @binding(8) var<storage, read_write> report: array<atomic<u32>>;

// Simulate every dispatch in order, covering all rows even with one lane. Hold all scratch memory
// during the stage selected by `starved`.
fn measure(faces: u32, vertices: u32, starved: u32, ctx: WorkgroupContext) {
    let items = array(256u, faces, 1u, faces, 1u, 1u);
    for (var action = AREAS_BEGIN; action <= AREAS_FINISH; action++) {
        let held = scratch_acquire(select(0u, SCRATCH_SIZE, action == starved), ctx);
        let groups = vec3u((items[action] + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE, 1u, 1u);
        let step = AreasStep(ScanStep(faces, 0u, 0u, 1u), action, faces, vertices, 0u);
        for (var g = 0u; g < groups.x; g++) {
            surface_areas_step(step, &triangles, &positions, &areas, &workspace, &tallies, &report,
                               vec3u(g, 0u, 0u), groups, ctx);
        }
        scratch_release(held, ctx);
        storageBarrier();
    }
}

// For five faces, each high word counts units of 2^24. Add the low word to recover the running
// total.
fn running_total(face: u32) -> f32 {
    return f32(areas[face].y) * 16777216.0 + f32(areas[face].x);
}

// Choose corners so triangle (0, 1, 2) covers two square units and (0, 3, 2) covers one.
fn place_square(ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    written[0] = vec4f(0.0, 0.0, 0.0, 0.0);
    written[1] = vec4f(2.0, 0.0, 0.0, 0.0);
    written[2] = vec4f(2.0, 2.0, 0.0, 0.0);
    written[3] = vec4f(1.0, 0.0, 0.0, 0.0);
}

// The unused second row and the repeated vertex in the fourth row should leave the running total
// unchanged.
@buffer(triangles, array(0u, 1u, 2u, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0u, 3u, 2u,
                         1u, 1u, 2u, 0u, 1u, 2u))
@buffer(written, 16u, 0u)
@buffer_view(positions, written)
@buffer(areas, 10u, 77u)
@buffer(workspace, 2u, 77u)
@buffer(tallies, 256u, 77u)
@buffer(report, 4u, 77u)
@setup(place_square)
@expects(0u)
fn test_areas_add_up_in_face_order(ctx: WorkgroupContext) -> u32 {
    measure(5u, 4u, INVALID, ctx);

    // Claim the entire scratch allocation to check that the sampler released it.
    let rest = scratch_acquire(SCRATCH_SIZE, ctx);
    scratch_release(rest, ctx);
    if scratch_max_missing(ctx) != 0u { return 1u; }

    if atomicLoad(&report[0]) != AREAS_READY || atomicLoad(&report[1]) != INVALID { return 2u; }
    if bitcast<f32>(atomicLoad(&report[2])) != 5.0 { return 3u; }
    let total = running_total(4u);
    let expected = array(2.0, 2.0, 3.0, 3.0, 5.0);
    for (var f = 0u; f < 5u; f++) {
        if running_total(f) * 5.0 != total * expected[f] { return 4u + f; }
    }
    return 0u;
}

// Test measurement and scanning separately. A scratch shortage stays recorded for the rest of the
// dispatch and could hide a failure in the other stage.
@buffer(triangles, array(0u, 1u, 2u))
@buffer(written, 16u, 0u)
@buffer_view(positions, written)
@buffer(areas, 2u, 77u)
@buffer(workspace, 2u, 77u)
@buffer(tallies, 256u, 77u)
@buffer(report, 4u, 77u)
@setup(place_square)
@expects(vec3u(6u, 0xffffffffu, 0u))
fn test_measuring_reports_missing_scratch(ctx: WorkgroupContext) -> vec3u {
    measure(1u, 4u, AREAS_MEASURE, ctx);
    return vec3u(atomicLoad(&report[0]), atomicLoad(&report[1]), atomicLoad(&report[2]));
}

@buffer(triangles, array(0u, 1u, 2u))
@buffer(written, 16u, 0u)
@buffer_view(positions, written)
@buffer(areas, 2u, 77u)
@buffer(workspace, 2u, 77u)
@buffer(tallies, 256u, 77u)
@buffer(report, 4u, 77u)
@setup(place_square)
@expects(vec3u(6u, 0xffffffffu, 0u))
fn test_adding_up_reports_missing_scratch(ctx: WorkgroupContext) -> vec3u {
    measure(1u, 4u, AREAS_SCAN, ctx);
    return vec3u(atomicLoad(&report[0]), atomicLoad(&report[1]), atomicLoad(&report[2]));
}

// Exceed the triangle buffer by one row, then the position buffer by one vertex.
@buffer(triangles, array(0u, 1u, 2u))
@buffer(written, 16u, 0u)
@buffer_view(positions, written)
@buffer(areas, 2u, 77u)
@buffer(workspace, 2u, 77u)
@buffer(tallies, 256u, 77u)
@buffer(report, 4u, 77u)
@setup(place_square)
@expects(vec2<bool>(true, true))
fn test_areas_need_room_for_every_row(ctx: WorkgroupContext) -> vec2<bool> {
    measure(2u, 4u, INVALID, ctx);
    let faces = atomicLoad(&report[0]);
    measure(1u, 5u, INVALID, ctx);
    return vec2(faces == AREAS_INPUT, atomicLoad(&report[0]) == AREAS_INPUT);
}
