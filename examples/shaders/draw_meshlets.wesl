// Draw and shade multiple instances of a mesh at different levels of detail. Each entry
// point runs one pass. See `../support/meshlets.rs` for buffers and pass order.
//
// The first round defers meshlets that appeared hidden in the previous frame. The
// second checks them against the depth just drawn. A bad prediction costs time but
// changes the image only where surfaces tie for depth.
//
// Each round writes an index buffer for its meshlets and draws it. Meshlets that don't
// fit go on a second list, which is drawn without an index buffer.
//
// The WESL feature `primitive_index` includes the fragment shader for indexed draws. It
// needs a device with the feature of the same name.
import nibe_gpu::dispatch::{dispatch_size_1d, linear_invocation_index};
import nibe_gpu::geom::barycentric::barycentric_interpolate_vec3f;
import nibe_gpu::geom::screen_barycentric::screen_barycentric;
import nibe_gpu::sampling::depth_pyramid::depth_pyramid_reduce_texture_reversed;
import nibe_gpu::sampling::texel::texel_centre_uv_2d;
import pecania::meshlets::bounds::MeshletBounds;
import pecania::meshlets::cull::{
    MeshletView, hides_meshlet_reversed, meshlet_view, picks_meshlet, sees_meshlet, visits_node,
};
import pecania::meshlets::draw::{
    NO_POSITION, NO_VERTEX, corner_vertex, pack_triangle_id, triangle_vertices, unpack_triangle_id,
};
import pecania::meshlets::indices::{IndexedDraw, NO_ROOM, reserve_triangles, triangle_indices, unpack_index};
import pecania::meshlets::layout::{Meshlet, MeshletGroup, MeshletNode};

@if(primitive_index) enable primitive_index;

struct Camera {
    // The projection must preserve winding or `project` will draw back faces.
    clip_from_view: mat4x4f,
    // Image width and height in pixels.
    image: vec2f,
    near: f32,
    // Pixel error budget for choosing the level of detail.
    threshold: f32,
    instances: u32,
    meshlets: u32,
    nodes: u32,
    // Set to 1 to skip meshlets that cannot contribute to the image.
    skip_unseen: u32,
}

// Camera data and drawing matrix for one instance in this frame.
struct Placed {
    clip_from_mesh: mat4x4f,
    view: MeshletView,
    // 1 if the instance is mirrored, which reverses the winding of its triangles.
    mirrored: u32,
}

// One draw list entry identifies a meshlet and the instance it belongs to.
struct Drawn {
    instance: u32,
    meshlet: u32,
}

// Arguments the GPU reads to issue one indirect draw.
struct DrawArguments {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
}

// Number of meshlets drawn in each round and number to retest.
struct Rounds {
    first: atomic<u32>,
    second: atomic<u32>,
    retested: atomic<u32>,
}

// The part of the draw list that belongs to one round.
struct Range {
    start: u32,
    count: u32,
}

// How to draw each round. Meshlets that don't fit in the index buffer use `unindexed`.
struct Draws {
    indexed: array<IndexedDraw, 2>,
    unindexed: array<DrawArguments, 2>,
    ranges: array<Range, 2>,
}

// Surface data for one pixel.
struct Surface {
    // Position in mesh space.
    position: vec3f,
    // RGBA packed with `pack4x8unorm`. Zero marks an empty pixel.
    color: u32,
    // Rates of change in mesh position per pixel to the right and down.
    ddx: vec3f,
    ddy: vec3f,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> view_from_mesh: array<mat4x4f>;
@group(0) @binding(2) var<storage, read_write> placed_out: array<Placed>;
@group(0) @binding(3) var<storage, read> placed: array<Placed>;
@group(0) @binding(4) var<storage, read> meshlets: array<Meshlet>;
@group(0) @binding(5) var<storage, read> bounds: array<MeshletBounds>;
@group(0) @binding(6) var<storage, read> groups: array<MeshletGroup>;
@group(0) @binding(7) var<storage, read> nodes: array<MeshletNode>;
@group(0) @binding(8) var<storage, read_write> drawn_out: array<Drawn>;
@group(0) @binding(9) var<storage, read_write> rounds: Rounds;
@group(0) @binding(10) var<storage, read> drawn: array<Drawn>;
@group(0) @binding(11) var<storage, read> vertices: array<u32>;
@group(0) @binding(12) var<storage, read> triangles: array<u32>;
@group(0) @binding(13) var<storage, read> positions: array<vec4f>;
@group(0) @binding(14) var<storage, read_write> visited: array<u32>;
@group(0) @binding(15) var<storage, read_write> later_out: array<Drawn>;
@group(0) @binding(16) var<storage, read> later: array<Drawn>;
// 0 for the first round and 1 for the second.
@group(0) @binding(17) var<uniform> round: u32;
@group(0) @binding(18) var<storage, read> placed_before: array<Placed>;
@group(0) @binding(19) var pyramid: texture_2d<f32>;
@group(0) @binding(20) var depth: texture_depth_2d;
@group(0) @binding(21) var level_out: texture_storage_2d<r32float, write>;
@group(0) @binding(22) var names: texture_2d<u32>;
@group(0) @binding(23) var<storage, read_write> surfaces: array<Surface>;
@group(0) @binding(24) var<storage, read_write> draws_out: Draws;
// The same buffer as words, because a read-only binding can't hold atomics. Each round's
// range starts at word `RANGES + 2 * round`.
@group(0) @binding(25) var<storage, read> draws: array<u32, 26>;
const RANGES = 22u;
@group(0) @binding(26) var<storage, read_write> workgroups: vec3u;
@group(0) @binding(27) var<storage, read_write> indices_out: array<u32>;
// For each entry of the draw list, the number of triangles before it in its indexed draw.
@group(0) @binding(28) var<storage, read_write> places_out: array<u32>;
@group(0) @binding(29) var<storage, read> places: array<u32>;
// Entries of the draw list that didn't fit in the index buffer.
@group(0) @binding(30) var<storage, read_write> unindexed_out: array<u32>;
@group(0) @binding(31) var<storage, read> unindexed: array<u32>;

// Prepare the drawing matrix and visibility tests once per instance.
@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= camera.instances { return; }
    let place = view_from_mesh[id.x];
    placed_out[id.x] = Placed(
        camera.clip_from_view * place,
        meshlet_view(place, camera.clip_from_view, camera.image, camera.near, camera.threshold),
        u32(determinant(mat3x3f(place[0].xyz, place[1].xyz, place[2].xyz)) < 0.0),
    );
}

// Check every meshlet of every instance. After selecting detail and checking
// visibility, defer meshlets hidden by the previous frame's depth. List the rest for
// the first draw.
@compute @workgroup_size(64)
fn cull_first(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= camera.instances * camera.meshlets { return; }
    let instance = id.x / camera.meshlets;
    let m = id.x % camera.meshlets;
    if !picks_meshlet(placed[instance].view, &groups, meshlets[m]) { return; }

    if camera.skip_unseen == 1u {
        if !sees_meshlet(placed[instance].view, bounds[m]) { return; }
        if hides_meshlet_reversed(pyramid, placed_before[instance].clip_from_mesh, bounds[m], 0.0) {
            later_out[atomicAdd(&rounds.retested, 1u)] = Drawn(instance, m);
            return;
        }
    }
    drawn_out[atomicAdd(&rounds.first, 1u)] = Drawn(instance, m);
}

// Retest deferred meshlets against the first draw's depth. Append survivors to the draw
// list. A renderer can limit this dispatch to the deferred count.
@compute @workgroup_size(64)
fn cull_second(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= atomicLoad(&rounds.retested) { return; }
    let item = later[id.x];
    let clip_from_mesh = placed[item.instance].clip_from_mesh;
    if hides_meshlet_reversed(pyramid, clip_from_mesh, bounds[item.meshlet], 0.0) { return; }
    let slot = atomicLoad(&rounds.first) + atomicAdd(&rounds.second, 1u);
    drawn_out[slot] = item;
}

// Start one workgroup of `write_indices` for each meshlet in this round.
@compute @workgroup_size(1)
fn plan_indices() {
    let first = atomicLoad(&rounds.first);
    var range = Range(0u, first);
    if round == 1u { range = Range(first, atomicLoad(&rounds.second)); }
    draws_out.ranges[round] = range;
    workgroups = dispatch_size_1d(range.count, 1u, 65535u);
}

var<workgroup> reserved: u32;

// Write the indices of one meshlet, or list it if they don't fit.
@compute @workgroup_size(64)
fn write_indices(
    @builtin(workgroup_id) group: vec3u,
    @builtin(num_workgroups) group_counts: vec3u,
    @builtin(local_invocation_index) thread: u32,
) {
    let i = linear_invocation_index(group, group_counts, 0u, 1u);
    let slot = draws_out.ranges[round].start + i;
    let item = drawn[slot];
    let meshlet = meshlets[item.meshlet];

    // Large dispatches can have a few workgroups too many. They must not return yet, because
    // all threads have to reach `workgroupUniformLoad`.
    if thread == 0u { reserved = NO_ROOM; }
    if thread == 0u && i < draws_out.ranges[round].count {
        reserved = reserve_triangles(&draws_out.indexed[round], meshlet.triangle_count);
        places_out[slot] = reserved;
        if reserved == NO_ROOM {
            let n = atomicAdd(&draws_out.unindexed[round].instance_count, 1u);
            unindexed_out[draws_out.ranges[round].start + n] = slot;
        }
    }
    let start = workgroupUniformLoad(&reserved);
    if start == NO_ROOM { return; }

    for (var t = thread; t < meshlet.triangle_count; t += 64u) {
        var corners = triangle_indices(&triangles, meshlet, t, slot);
        if placed[item.instance].mirrored == 1u { corners = corners.xzy; }
        let first = draws_out.indexed[round].first_index + 3u * (start + t);
        for (var k = 0u; k < 3u; k++) { indices_out[first + k] = corners[k]; }
    }
}

// Record every node's result for each instance. A tree traversal can skip all children
// of a node that fails.
@compute @workgroup_size(64)
fn visit(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= camera.instances * camera.nodes { return; }
    visited[id.x] = u32(visits_node(placed[id.x / camera.nodes].view, nodes[id.x % camera.nodes]));
}

// Copy the depth buffer into the full-resolution level of the pyramid.
@compute @workgroup_size(8, 8)
fn copy_depth(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(level_out)) { return; }
    textureStore(level_out, id.xy, vec4f(textureLoad(depth, id.xy, 0)));
}

// Keep the farthest depth in each region to build the next smaller level.
@compute @workgroup_size(8, 8)
fn reduce_depth(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(level_out)) { return; }
    textureStore(level_out, id.xy, vec4f(depth_pyramid_reduce_texture_reversed(pyramid, id.xy, 0u)));
}

struct Corner {
    @builtin(position) @invariant position: vec4f,
    @location(0) @interpolate(flat, either) id: u32,
}

// Draw a meshlet that didn't fit in the index buffer.
@vertex
fn project(@builtin(instance_index) n: u32, @builtin(vertex_index) corner: u32) -> Corner {
    let slot = unindexed[draws[RANGES + 2u * round] + n];

    // Mirroring reverses the winding. Swap two corners to keep front faces visible.
    let instance = drawn[slot].instance;
    let mirrored = placed[instance].mirrored == 1u;
    let turned = select(corner, corner + (3u - corner % 3u) % 3u - corner % 3u, mirrored);

    let vertex = corner_vertex(&vertices, &triangles, meshlets[drawn[slot].meshlet], turned);
    let id = pack_triangle_id(slot, corner / 3u % 256u);
    if vertex == NO_VERTEX { return Corner(NO_POSITION, id); }
    return Corner(placed[instance].clip_from_mesh * vec4f(positions[vertex].xyz, 1.0), id);
}

// Write the triangle ID at each pixel. The depth test keeps the nearest triangle.
@fragment
fn name_triangle(corner: Corner) -> @location(0) u32 {
    return corner.id;
}

struct SharedCorner {
    @builtin(position) @invariant position: vec4f,
    @location(0) @interpolate(flat, either) slot: u32,
    // Number of triangles before this meshlet in the draw.
    @location(1) @interpolate(flat, either) start: u32,
}

// Draw from the index buffer. The triangles of a meshlet share the result for each vertex.
@vertex
fn project_indexed(@builtin(vertex_index) index: u32) -> SharedCorner {
    let corner = unpack_index(index);
    let item = drawn[corner.slot];
    let vertex = vertices[meshlets[item.meshlet].first_vertex + corner.vertex];
    let position = placed[item.instance].clip_from_mesh * vec4f(positions[vertex].xyz, 1.0);
    return SharedCorner(position, corner.slot, places[corner.slot]);
}

// Several triangles share each vertex, so the vertex shader can't pass on which triangle
// it is for. Count from the meshlet's first triangle instead.
@if(primitive_index)
@fragment
fn name_indexed_triangle(corner: SharedCorner, @builtin(primitive_index) triangle: u32) -> @location(0) u32 {
    return pack_triangle_id(corner.slot, triangle - corner.start);
}

// Shade each pixel once after both draws.
@compute @workgroup_size(8, 8)
fn shade(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(names);
    if any(id.xy >= size) { return; }
    let pixel = id.y * size.x + id.x;
    let name = textureLoad(names, id.xy, 0).r;
    if name == 0u {
        surfaces[pixel] = Surface(vec3f(0.0), 0u, vec3f(0.0), vec3f(0.0));
        return;
    }

    // Interpolate the mesh position and its horizontal and vertical rates of change.
    let found = unpack_triangle_id(name);
    let item = drawn[found.slot];
    let corners = triangle_vertices(&vertices, &triangles, meshlets[item.meshlet], found.triangle);
    let a = positions[corners.x].xyz;
    let b = positions[corners.y].xyz;
    let c = positions[corners.z].xyz;
    let clip_from_mesh = placed[item.instance].clip_from_mesh;
    let at = screen_barycentric(
        texel_centre_uv_2d(id.xy, size),
        clip_from_mesh * vec4f(a, 1.0), clip_from_mesh * vec4f(b, 1.0), clip_from_mesh * vec4f(c, 1.0),
        vec2f(size),
    );
    let position = barycentric_interpolate_vec3f(at.weights, a, b, c);
    let ddx = barycentric_interpolate_vec3f(at.ddx, a, b, c);
    let ddy = barycentric_interpolate_vec3f(at.ddy, a, b, c);

    // Light the surface from the camera and fade stripes as they become too narrow to
    // resolve.
    let place = view_from_mesh[item.instance];
    let normal = cross((place * vec4f(b - a, 0.0)).xyz, (place * vec4f(c - a, 0.0)).xyz);
    let light = 0.15 + 0.85 * abs(normalize(normal).z);
    let phase = 40.0 * position.z;
    let step = 40.0 * (abs(ddx.z) + abs(ddy.z));
    let stripe = 0.8 + 0.2 * sin(phase) * saturate(1.0 - step);
    let tint = 0.6 + 0.4 * cos(vec3f(0.0, 2.0, 4.0) + 2.4 * f32(item.meshlet));
    surfaces[pixel] = Surface(position, pack4x8unorm(vec4f(light * stripe * tint, 1.0)), ddx, ddy);
}
