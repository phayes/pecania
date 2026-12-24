// Lane 0 builds and searches a long chain in a fixed order so the link distances are predictable.
import workgroup::context::WorkgroupContext;
import pecania::topology::internal::groups_by_link::{climb, join, shorten};

@group(1) @binding(0) var<storage, read_write> chain: array<atomic<u32>>;

// Point items 1 through `depth` toward item 0. Keep item `depth + 1` in a separate group.
fn build(depth: u32) {
    for (var i = 1u; i <= depth; i++) { atomicStore(&chain[i], i - 1u); }
    atomicStore(&chain[0], 0u);
    atomicStore(&chain[depth + 1u], depth + 1u);
}

// Joining at the far end of a 200,000-link chain should connect the separate item to root 0.
@buffer(chain, 200002u, 77u)
@expects(vec2u(1u, 0u))
fn test_a_long_chain_can_join(ctx: WorkgroupContext) -> vec2u {
    if ctx.index != 0u { return vec2u(1u, 0u); }
    build(200000u);
    let joined = join(&chain, 200000u, 200001u);
    return vec2u(u32(joined), climb(&chain, 200001u));
}

// Work backward so each shortcut uses only links from the previous round. A climb follows
// up to 256 links. After one round the 70,000-link chain still takes 274 links to traverse,
// so the second climb stops at item 4,464. After two rounds it reaches item 0.
@buffer(chain, 70002u, 77u)
@expects(vec3u(69744u, 4464u, 0u))
fn test_each_round_shortens_the_chain(ctx: WorkgroupContext) -> vec3u {
    if ctx.index != 0u { return vec3u(69744u, 4464u, 0u); }
    build(70000u);
    var reached: vec3u;
    for (var round = 0u; round < 3u; round++) {
        reached[round] = climb(&chain, 70000u);
        for (var i = 70001u; i > 0u; i--) { shorten(&chain, i - 1u); }
    }
    return reached;
}
