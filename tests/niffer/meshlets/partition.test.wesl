// The target is four meshlets per group. Among the first eight in the window,
// the even meshlets share ten positions and the odd ones share another ten.
// Only one position connects the two sets. Grouping by distance would mix them
// because the first four lie close together, as do the next four. The two
// isolated meshlets, including one with zero radius, should join nearby groups
// with room. The three meshlets before the window share positions with one set
// but must keep their original group assignments.
import workgroup::context::WorkgroupContext;
import pecania::meshlets::bounds::MeshletBounds;
import pecania::meshlets::layout::Meshlet;
import pecania::meshlets::partition::{
    WindowJob, WINDOW_MESHLETS, group_meshlets, window_words, write_link, link_owner, link_starts,
};

@group(1) @binding(0) var<storage,read_write> meshlets_out: array<Meshlet>;
@group(1) @binding(1) var<storage,read> meshlets: array<Meshlet>;
@group(1) @binding(2) var<storage,read_write> bounds_out: array<MeshletBounds>;
@group(1) @binding(3) var<storage,read> bounds: array<MeshletBounds>;
@group(1) @binding(4) var<storage,read_write> links_out: array<u32>;
@group(1) @binding(5) var<storage,read> links: array<u32>;
@group(1) @binding(6) var<storage,read_write> words: array<u32>;
@group(1) @binding(7) var<storage,read_write> tally: array<atomic<u32>>;
@group(1) @binding(8) var<storage,read_write> groups: array<u32>;

const BEFORE = 3u;
const COUNT = 13u;
// Each meshlet's last two vertex entries share a position.
const LIST = 16u;
const ENTRIES = 208u;
const POSITIONS = 300u;

// Returns the position index for entry `i` of meshlet `m`.
fn place(m: u32, i: u32) -> u32 {
    let own = 40u + 16u * m + min(i, LIST - 2u);
    if m < BEFORE { return select(own, 10u + i, i < 10u); }
    let k = m - BEFORE;
    if k >= 8u { return own; }
    if i < 10u { return 10u * (k % 2u) + i; }
    // Position 39 is the only link between window meshlets 0 and 1.
    if i == 10u && k < 2u { return 39u; }
    return own;
}

fn prepare(ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    for (var m = 0u; m < COUNT; m++) {
        meshlets_out[m] = Meshlet(LIST * m, LIST, 0u, 0u, 0u, 0u);
        // Including the radii, the even meshlets span x = -3 to 23 and the odd
        // ones span x = 3 to 29.
        let k = max(m, BEFORE) - BEFORE;
        var sphere = vec4f(20.0 * f32(k / 4u) + 6.0 * f32(k % 2u), 0.0, 0.0, 3.0);
        if k == 8u { sphere = vec4f(29.0, 0.0, 0.0, 1.0); }
        if k == 9u { sphere = vec4f(60.0, 0.0, 0.0, 0.0); }
        bounds_out[m] = MeshletBounds(sphere, vec4f(), vec3f(), 0.0, vec3f());
    }
    var slot = 0u;
    for (var p = 0u; p < POSITIONS; p++) {
        var first = true;
        for (var e = 0u; e < ENTRIES; e++) {
            if place(e / LIST, e % LIST) != p { continue; }
            write_link(&links_out, ENTRIES, slot, e, e / LIST, first);
            first = false;
            slot++;
        }
    }
}

// Set one bit per meshlet in the window that shares a group with `m`.
fn together(m: u32) -> u32 {
    var mask = 0u;
    for (var k = 0u; k < COUNT - BEFORE; k++) {
        mask |= u32(groups[BEFORE + k] == groups[BEFORE + m]) << k;
    }
    return mask;
}

@buffer(meshlets_out, 78u, 0u)
@buffer_view(meshlets, meshlets_out)
@buffer(bounds_out, 208u, 0u)
@buffer_view(bounds, bounds_out)
@buffer(links_out, 416u, 0u)
@buffer_view(links, links_out)
@buffer(words, 80u, 0xdeadbeefu)
@buffer(tally,10u, 0xdeadbeefu)
@buffer(groups, 13u, 77u)
@setup(prepare)
@expects(vec4u(1u, 0x255u, 0x1aau, 77u))
fn test_meshlets_with_long_common_edges_are_grouped(ctx: WorkgroupContext) -> vec4u {
    let job = WindowJob(BEFORE, COUNT - BEFORE, 4u, 0u, 0u);
    let done = group_meshlets(job, &meshlets, &bounds, &links, &words, &tally,&groups, ctx);
    return vec4u(u32(done), together(0u), together(1u), groups[ctx.index % BEFORE]);
}

// The buffers fit an extra meshlet so only the window length exceeds its limit.
@buffer(meshlets_out, 3078u, 0u)
@buffer_view(meshlets, meshlets_out)
@buffer(bounds_out, 8208u, 0u)
@buffer_view(bounds, bounds_out)
@buffer(links_out, 416u, 0u)
@buffer_view(links, links_out)
@buffer(words, 4104u, 7u)
@buffer(tally, 513u, 7u)
@buffer(groups, 513u, 77u)
@expects(vec2u(0u, 77u))
fn test_a_window_that_is_too_long_is_refused(ctx: WorkgroupContext) -> vec2u {
    let job = WindowJob(0u, WINDOW_MESHLETS + 1u, 4u, 0u, 0u);
    let done = group_meshlets(job, &meshlets, &bounds, &links, &words, &tally, &groups, ctx);
    return vec2u(u32(done), groups[ctx.index]);
}

// The first two jobs request invalid group sizes. The others overrun the
// meshlet, scratch or tally buffer by one entry.
@buffer(meshlets_out, 78u, 0u)
@buffer_view(meshlets, meshlets_out)
@buffer(bounds_out, 208u, 0u)
@buffer_view(bounds, bounds_out)
@buffer(links_out, 416u, 0u)
@buffer_view(links, links_out)
@buffer(words, 80u, 7u)
@buffer(tally,10u, 7u)
@buffer(groups, 13u, 77u)
@setup(prepare)
@dispatch(5, 1, 1)
@expects(vec2u(0u, 77u))
fn test_a_bad_window_is_refused(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) -> vec2u {
    let jobs = array(
        WindowJob(0u, 10u, 0u, 0u, 0u),
        WindowJob(0u, 10u, WINDOW_MESHLETS + 1u, 0u, 0u),
        WindowJob(4u, 10u, 4u, 0u, 0u),
        WindowJob(0u, 10u, 4u, 81u - window_words(10u), 0u),
        WindowJob(0u, 10u, 4u, 0u, 1u),
    );
    let done = group_meshlets(jobs[group.x], &meshlets, &bounds, &links, &words, &tally,&groups, ctx);
    return vec2u(u32(done), groups[ctx.index % 13u]);
}

@buffer(meshlets_out, 78u, 0u)
@buffer(bounds_out, 208u, 0u)
@buffer(links_out, 416u, 0u)
@buffer_view(links, links_out)
@setup(prepare)
@expects(vec4u(1u, 1u, 0u, 11u))
fn test_a_link_names_the_meshlet_of_its_slot() -> vec4u {
    // Meshlets 3, 5, 7 and 9 all start at position 0. Their links occupy slots
    // 0 through 3 in that order.
    let first = links[16u * 3u];
    let second = links[16u * 5u];
    return vec4u(
        second, u32(link_starts(&links, first)), u32(link_starts(&links, second)),
        link_owner(&links, links[16u * 11u]),
    );
}
