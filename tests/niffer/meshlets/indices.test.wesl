// Check the space each meshlet gets in an index buffer and the indices stored there.
import pecania::meshlets::indices::{
    IndexedDraw, MAX_INDEX_SLOT, reserve_triangles, triangle_indices, unpack_index,
};
import pecania::meshlets::layout::Meshlet;

@group(1) @binding(0) var<storage,read_write> draws: array<IndexedDraw>;
@group(1) @binding(1) var<storage,read_write> triangles_out: array<u32>;
@group(1) @binding(2) var<storage,read> triangles: array<u32>;
@group(1) @binding(3) var<storage,read_write> places: array<vec2u>;

// The draws hold 10, 256 and 100 triangles.
fn prepare(@builtin(local_invocation_index) lane: u32) {
    if lane != 0u { return; }
    draws[0].capacity = 10u;
    draws[1].capacity = 256u;
    draws[2].capacity = 100u;
    triangles_out[0] = 0x00020100u;
    triangles_out[1] = 0x00ff0709u;
}

// Requests for 4 and 5 triangles fit in 10. A request for 2 doesn't, and neither does a
// later request for 1, although one place is still free. Draw the first 9 triangles.
@buffer(draws, 21u, 0u)
@buffer(triangles_out, 2u, 0u)
@setup(prepare)
@expects(array<u32, 5>(0u, 4u, 0xffffffffu, 0xffffffffu, 27u))
fn test_meshlets_stop_at_the_first_that_does_not_fit() -> array<u32, 5> {
    let a = reserve_triangles(&draws[0], 4u);
    let b = reserve_triangles(&draws[0], 5u);
    let c = reserve_triangles(&draws[0], 2u);
    let d = reserve_triangles(&draws[0], 1u);
    return array<u32, 5>(a, b, c, d, atomicLoad(&draws[0].index_count));
}

// A draw can be filled exactly. Filling one leaves the other alone.
@buffer(draws, 21u, 0u)
@buffer(triangles_out, 2u, 0u)
@setup(prepare)
@expects(array<u32, 6>(0u, 0xffffffffu, 768u, 0u, 9u, 30u))
fn test_each_draw_has_its_own_space() -> array<u32, 6> {
    let a = reserve_triangles(&draws[1], 256u);
    let b = reserve_triangles(&draws[1], 1u);
    let untouched = atomicLoad(&draws[0].index_count);
    let c = reserve_triangles(&draws[0], 9u);
    let d = reserve_triangles(&draws[0], 1u);
    return array<u32, 6>(a, b, atomicLoad(&draws[1].index_count), untouched, d, atomicLoad(&draws[0].index_count));
}

// Every lane asks for 1 to 3 triangles at the same time. From 64 lanes, not all fit in 100.
fn request(@builtin(local_invocation_index) lane: u32) {
    let count = lane % 3u + 1u;
    places[lane] = vec2u(reserve_triangles(&draws[2], count), count);
}

// Each lane checks its own place. It must not overlap another, and must start at 0 or where
// another ends, so that there are no holes. The draw must end where the last place does.
// Lanes are only refused once fewer than 3 triangles are free.
@buffer(draws, 21u, 0u)
@buffer(triangles_out, 2u, 0u)
@buffer(places, 512u, 0u)
@setup(prepare)
@setup(request)
@expects(vec4u(0u, 1u, 1u, 1u))
fn test_lanes_that_ask_together_leave_no_holes(lane: u32) -> vec4u {
    let own = places[lane];
    let fits = own.x != 0xffffffffu;
    var overlaps = 0u;
    var follows = !fits || own.x == 0u;
    var end = 0u;
    for (var i = 0u; i < 256u; i++) {
        let other = places[i];
        if other.y == 0u || other.x == 0xffffffffu { continue; }
        end = max(end, other.x + other.y);
        if !fits || i == lane { continue; }
        overlaps += u32(other.x < own.x + own.y && own.x < other.x + other.y);
        follows = follows || other.x + other.y == own.x;
    }
    let full = end <= 100u && (fits || end > 97u);
    return vec4u(overlaps, u32(follows), u32(full), u32(atomicLoad(&draws[2].index_count) == 3u * end));
}

// The meshlet's first triangle is entry 1, with local vertices 9, 7 and 255. Slot 5 fills
// the bits above the lowest eight.
@buffer(draws, 21u, 0u)
@buffer(triangles_out, 2u, 0u)
@buffer_view(triangles, triangles_out)
@setup(prepare)
@expects(vec3u(0x509u, 0x507u, 0x5ffu))
fn test_indices_hold_the_slot_and_the_vertex() -> vec3u {
    return triangle_indices(&triangles, Meshlet(80u, 256u, 1u, 1u, 0u, 0u), 0u, 5u);
}

// The largest index stays below 0xffffffff, which some GPUs treat as a break in the list.
@buffer(draws, 21u, 0u)
@buffer(triangles_out, 2u, 0u)
@buffer_view(triangles, triangles_out)
@setup(prepare)
@expects(0xfffffeffu)
fn test_the_largest_index_is_safe() -> u32 {
    return triangle_indices(&triangles, Meshlet(80u, 256u, 1u, 1u, 0u, 0u), 0u, MAX_INDEX_SLOT).z;
}

@expects(vec4u(5u, 255u, 0xfffffeu, 0u))
fn test_an_index_gives_back_its_numbers() -> vec4u {
    let a = unpack_index(0x5ffu);
    let b = unpack_index(0xfffffe00u);
    return vec4u(a.slot, a.vertex, b.slot, b.vertex);
}
