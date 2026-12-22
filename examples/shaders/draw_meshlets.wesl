// Draw and shade multiple instances of a mesh at different levels of detail. Each entry
// point runs one pass. See `../support/meshlets.rs` for buffers and pass order.
//
// The first round defers meshlets that appeared hidden in the previous frame. The
// second checks them against the depth just drawn. A bad prediction costs time but
// changes the image only where surfaces tie for depth.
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
import pecania::meshlets::layout::{Meshlet, MeshletGroup, MeshletNode};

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

// Draw arguments for both rounds and the number of meshlets to retest.
struct Rounds {
    first: DrawArguments,
    second: DrawArguments,
    retested: atomic<u32>,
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
// The vertex shader reads the same draw arguments without modifying them.
@group(0) @binding(17) var<storage, read> draws: array<vec4u>;
@group(0) @binding(18) var<storage, read> placed_before: array<Placed>;
@group(0) @binding(19) var pyramid: texture_2d<f32>;
@group(0) @binding(20) var depth: texture_depth_2d;
@group(0) @binding(21) var level_out: texture_storage_2d<r32float, write>;
@group(0) @binding(22) var names: texture_2d<u32>;
@group(0) @binding(23) var<storage, read_write> surfaces: array<Surface>;

// Prepare the drawing matrix and visibility tests once per instance.
@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= camera.instances { return; }
    placed_out[id.x] = Placed(
        camera.clip_from_view * view_from_mesh[id.x],
        meshlet_view(view_from_mesh[id.x], camera.clip_from_view, camera.image, camera.near, camera.threshold),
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
    let view = placed[instance].view;
    if !picks_meshlet(view, &groups, meshlets[m]) { return; }

    if camera.skip_unseen == 1u {
        if !sees_meshlet(view, bounds[m]) { return; }
        if hides_meshlet_reversed(pyramid, placed_before[instance].clip_from_mesh, bounds[m], 0.0) {
            later_out[atomicAdd(&rounds.retested, 1u)] = Drawn(instance, m);
            return;
        }
    }
    drawn_out[atomicAdd(&rounds.first.instance_count, 1u)] = Drawn(instance, m);
}

// Retest deferred meshlets against the first draw's depth. Append survivors to the draw
// list. A renderer can limit this dispatch to the deferred count.
@compute @workgroup_size(64)
fn cull_second(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= atomicLoad(&rounds.retested) { return; }
    let item = later[id.x];
    let clip_from_mesh = placed[item.instance].clip_from_mesh;
    if hides_meshlet_reversed(pyramid, clip_from_mesh, bounds[item.meshlet], 0.0) { return; }
    let slot = atomicLoad(&rounds.first.instance_count) + atomicAdd(&rounds.second.instance_count, 1u);
    drawn_out[slot] = item;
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

@vertex
fn project_first(@builtin(instance_index) place: u32, @builtin(vertex_index) corner: u32) -> Corner {
    return project(place, corner);
}

@vertex
fn project_second(@builtin(instance_index) place: u32, @builtin(vertex_index) corner: u32) -> Corner {
    return project(draws[0].y + place, corner);
}

fn project(slot: u32, corner: u32) -> Corner {
    // Mirroring reverses the winding. Swap two corners to keep front faces visible.
    let instance = drawn[slot].instance;
    let place = view_from_mesh[instance];
    let mirrored = determinant(mat3x3f(place[0].xyz, place[1].xyz, place[2].xyz)) < 0.0;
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
