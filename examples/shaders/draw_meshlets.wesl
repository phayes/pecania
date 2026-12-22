// Draw instances of a meshlet hierarchy. Each entry point is one pass. See
// ../support/meshlets.rs for the buffers and the order of the passes.
import pecania::meshlets::bounds::MeshletBounds;
import pecania::meshlets::cull::{MeshletView, meshlet_view, picks_meshlet, sees_meshlet, visits_node};
import pecania::meshlets::draw::{NO_POSITION, NO_VERTEX, corner_vertex, pack_triangle_id};
import pecania::meshlets::layout::{Meshlet, MeshletGroup, MeshletNode};

struct Camera {
    // Must not mirror the image, because `project` would then draw the back faces.
    clip_from_view: mat4x4f,
    // Size in pixels.
    image: vec2f,
    near: f32,
    // Accepted error in pixels.
    threshold: f32,
    instances: u32,
    meshlets: u32,
    nodes: u32,
    // 1 to skip meshlets that cannot appear in the image.
    skip_unseen: u32,
}

// One meshlet of one instance.
struct Drawn {
    instance: u32,
    meshlet: u32,
}

// Arguments of an indirect draw.
struct DrawArguments {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> view_from_mesh: array<mat4x4f>;
@group(0) @binding(2) var<storage, read_write> views_out: array<MeshletView>;
@group(0) @binding(3) var<storage, read> views: array<MeshletView>;
@group(0) @binding(4) var<storage, read> meshlets: array<Meshlet>;
@group(0) @binding(5) var<storage, read> bounds: array<MeshletBounds>;
@group(0) @binding(6) var<storage, read> groups: array<MeshletGroup>;
@group(0) @binding(7) var<storage, read> nodes: array<MeshletNode>;
@group(0) @binding(8) var<storage, read_write> drawn_out: array<Drawn>;
@group(0) @binding(9) var<storage, read_write> arguments: DrawArguments;
@group(0) @binding(10) var<storage, read> drawn: array<Drawn>;
@group(0) @binding(11) var<storage, read> vertices: array<u32>;
@group(0) @binding(12) var<storage, read> triangles: array<u32>;
@group(0) @binding(13) var<storage, read> positions: array<vec4f>;
@group(0) @binding(14) var<storage, read_write> visited: array<u32>;

// Works out the camera for each instance.
@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= camera.instances { return; }
    views_out[id.x] = meshlet_view(
        view_from_mesh[id.x], camera.clip_from_view, camera.image, camera.near, camera.threshold,
    );
}

// Tests every meshlet of every instance and lists the ones to draw.
@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= camera.instances * camera.meshlets { return; }
    let instance = id.x / camera.meshlets;
    let m = id.x % camera.meshlets;
    let view = views[instance];
    if !picks_meshlet(view, &groups, meshlets[m]) { return; }
    if camera.skip_unseen == 1u && !sees_meshlet(view, bounds[m]) { return; }
    let slot = atomicAdd(&arguments.instance_count, 1u);
    drawn_out[slot] = Drawn(instance, m);
}

// Tests every tree node of every instance. A renderer would follow the tree instead and
// test only the children of nodes that pass.
@compute @workgroup_size(64)
fn visit(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= camera.instances * camera.nodes { return; }
    visited[id.x] = u32(visits_node(views[id.x / camera.nodes], nodes[id.x % camera.nodes]));
}

struct Corner {
    @builtin(position) @invariant position: vec4f,
    @location(0) @interpolate(flat, either) id: u32,
}

@vertex
fn project(@builtin(instance_index) slot: u32, @builtin(vertex_index) corner: u32) -> Corner {
    let place = view_from_mesh[drawn[slot].instance];
    // A mirrored instance turns its triangles inside out. Exchange two corners to turn
    // them back.
    let mirrored = determinant(mat3x3f(place[0].xyz, place[1].xyz, place[2].xyz)) < 0.0;
    let turned = select(corner, corner + (3u - corner % 3u) % 3u - corner % 3u, mirrored);

    let vertex = corner_vertex(&vertices, &triangles, meshlets[drawn[slot].meshlet], turned);
    let id = pack_triangle_id(slot, corner / 3u % 256u);
    if vertex == NO_VERTEX { return Corner(NO_POSITION, id); }
    return Corner(camera.clip_from_view * (place * vec4f(positions[vertex].xyz, 1.0)), id);
}

// Stores which triangle covers each pixel. The depth test picks the nearest one.
@fragment
fn name_triangle(corner: Corner) -> @location(0) u32 {
    return corner.id;
}
