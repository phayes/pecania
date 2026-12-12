// The same stable edit keys are admitted at every workgroup size.
// Ranks use a subrange of caller storage with canaries on either side.
import mopmesh::workgroup::layout::{MeshDesc, INVALID, empty_mesh_desc};
import mopmesh::workgroup::growth::{GrowthRows, GrowthRoom, growth_limit, reserve_growth, growth_rows};
import workgroup::scratch::{SCRATCH_SIZE, scratch_acquire, scratch_release};
import workgroup::context::{WorkgroupContext, WORKGROUP_SIZE};

@group(1) @binding(0) var<storage, read_write> slots: array<u32>;
const COST = GrowthRows(1u, 3u, 2u);
const ROOM = GrowthRoom(GrowthRows(INVALID, INVALID, INVALID), INVALID);

fn sample() -> MeshDesc {
    var d = empty_mesh_desc();
    d.vertex_count = 11u;
    d.edge_count = 22u;
    d.face_count = 12u;
    d.vertex_capacity = 1011u;
    d.edge_capacity = 3022u;
    d.face_capacity = 2012u;
    return d;
}

@expects(array<u32, 9>(1000u, 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u))
fn test_each_resource_limits_the_whole_edit() -> array<u32, 9> {
    let d = sample();
    var v = d;
    v.vertex_capacity = d.vertex_count;
    var e = d;
    e.edge_capacity = d.edge_count + 5u;
    var f = d;
    f.face_capacity = d.face_count + 5u;
    return array(
        growth_limit(d, COST, ROOM),
        growth_limit(v, COST, ROOM),
        growth_limit(e, COST, ROOM),
        growth_limit(f, COST, ROOM),
        growth_limit(d, COST, GrowthRoom(GrowthRows(3u, 100u, 100u), INVALID)),
        growth_limit(d, COST, GrowthRoom(GrowthRows(100u, 14u, 100u), INVALID)),
        growth_limit(d, COST, GrowthRoom(GrowthRows(100u, 100u, 11u), INVALID)),
        growth_limit(d, COST, GrowthRoom(ROOM.rows, 6u)),
        growth_limit(d, GrowthRows(0u, 0u, 1u), GrowthRoom(GrowthRows(0u, 0u, 7u), INVALID)),
    );
}

@expects(array<u32, 3>(0u, 0u, 1u))
fn test_huge_costs_do_not_wrap() -> array<u32, 3> {
    let d = sample();
    return array(
        growth_limit(d, GrowthRows(0u, INVALID, 0u), ROOM),
        growth_limit(d, GrowthRows(INVALID, 0u, 0u), ROOM),
        growth_limit(d, GrowthRows(1000u, 3000u, 2000u), ROOM),
    );
}

@buffer(slots, 530u, 0xdeadbeefu)
@expects(1u)
fn test_sparse_prefix_crosses_many_tiles(ctx: WorkgroupContext) -> u32 {
    let n = 527u;
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        slots[1u + i] = select(0u, 1u, i % 3u != 0u);
    }
    let plan = reserve_growth(&slots, 1u, n, sample(), COST, GrowthRoom(ROOM.rows, 273u), ctx);
    if !plan.ok || plan.eligible != 351u || plan.admitted != 273u || plan.missing != 0u { return 0u; }
    if slots[0] != 0xdeadbeefu || slots[528] != 0xdeadbeefu { return 0u; }
    var rank = 0u;
    for (var i = 0u; i < n; i++) {
        let wanted = i % 3u != 0u;
        if slots[1u + i] != select(INVALID, rank, wanted && rank < 273u) { return 0u; }
        if wanted { rank++; }
    }
    let end = growth_rows(plan, plan.admitted);
    return select(0u, 1u, end.vertices == 284u && end.edges == 841u && end.faces == 558u);
}

@buffer(slots, 4u, 1u)
@expects(1u)
fn test_refuses_wrapping_and_short_ranges_without_touching_slots(ctx: WorkgroupContext) -> u32 {
    let a = reserve_growth(&slots, 2u, 3u, sample(), COST, ROOM, ctx);
    let b = reserve_growth(&slots, INVALID, 2u, sample(), COST, ROOM, ctx);
    let c = reserve_growth(&slots, 2u, INVALID, sample(), COST, ROOM, ctx);
    let empty = reserve_growth(&slots, 4u, 0u, sample(), COST, ROOM, ctx);
    if a.ok || b.ok || c.ok || !empty.ok || empty.admitted != 0u { return 0u; }
    return select(0u, 1u, all(vec4(slots[0], slots[1], slots[2], slots[3]) == vec4u(1)));
}

@buffer(slots, 4u, 1u)
@expects(1u)
fn test_zero_admission_writes_no_valid_rank(ctx: WorkgroupContext) -> u32 {
    let plan = reserve_growth(&slots, 0u, 4u, sample(), COST, GrowthRoom(ROOM.rows, 0u), ctx);
    if !plan.ok || plan.eligible != 4u || plan.admitted != 0u { return 0u; }
    return select(0u, 1u, all(vec4(slots[0], slots[1], slots[2], slots[3]) == vec4u(INVALID)));
}

@buffer(slots, 5u, 1u)
@expects(1u)
fn test_failed_scan_clears_ranks_and_reserves_no_ids(ctx: WorkgroupContext) -> u32 {
    let held = scratch_acquire(SCRATCH_SIZE, ctx);
    let plan = reserve_growth(&slots, 0u, 5u, sample(), COST, ROOM, ctx);
    scratch_release(held, ctx);
    if plan.ok || plan.missing == 0u || plan.admitted != 0u { return 0u; }
    for (var i = 0u; i < 5u; i++) {
        if slots[i] != INVALID { return 0u; }
    }
    return 1u;
}

@buffer(slots, 7u, 1u)
@expects(1u)
fn test_descriptor_cuts_the_prefix_and_skips_non_flags(ctx: WorkgroupContext) -> u32 {
    if ctx.index == 0u {
        slots[1] = 2u;
        slots[3] = INVALID;
    }
    var d = sample();
    d.edge_capacity = d.edge_count + 11u;
    let plan = reserve_growth(&slots, 0u, 7u, d, COST, ROOM, ctx);
    if !plan.ok || plan.eligible != 5u || plan.admitted != 3u { return 0u; }
    let expected = array(0u, INVALID, 1u, INVALID, 2u, INVALID, INVALID);
    for (var i = 0u; i < 7u; i++) {
        if slots[i] != expected[i] { return 0u; }
    }
    return 1u;
}
