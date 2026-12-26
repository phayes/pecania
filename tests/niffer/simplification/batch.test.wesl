// Check the shader's storage requirements against the same word counts used by the Rust
// allocation tests in `src/workgroup/gpu/simplify/tests.rs`.
import pecania::simplification::internal::batch_tables::{
    BatchStep, tables, batch_corner_words, batch_vertex_words, batch_counts, value_word,
    tally_add, tally_total, tally_find, tally_next, BINS, FAN_WORDS,
};
import pecania::simplification::internal::batch_rounds::{bin_of, part_of};
import workgroup::context::WorkgroupContext;
import nibe_gpu::device::raw::scan::RawScanStep;

@expects(vec4u(72u,428u,246u,3248u))
fn test_the_host_reserves_enough_words() -> vec4u {
    return vec4u(batch_corner_words(12u),batch_vertex_words(7u,3u),batch_vertex_words(7u,0u),batch_counts(7u,2u));
}

// The last fan entry, attribute and position slot should each end at the reserved boundary.
@expects(vec3u(71u,427u,3247u))
fn test_the_last_table_ends_at_the_limit() -> vec3u {
    let step = BatchStep(RawScanStep(),0u,0u,12u,7u,2u,3u,3248u,3256u,array<vec4f,4>());
    let t = tables(step);
    return vec3u(t.fan+FAN_WORDS*11u+4u,value_word(step,t,6u,2u),t.place_slots+2u*7u-1u);
}

// Higher costs must never get lower ranks, even outside the covered interval. The cost
// 1.0625 is halfway through the range starting at 1. The last range starts at 3.75.
@expects(array<u32,9>(0u,0u,0u,253952u,254208u,261632u,262143u,262143u,262143u))
fn test_rank_costs_in_and_beyond_the_ranges() -> array<u32,9> {
    var ranks: array<u32,9>;
    for (var i = 0u; i < 9u; i++) {
        let cost = array(0.0,1e-30,1e-19,1.0,1.0625,3.75,4.0,4.49,8.0)[i];
        ranks[i] = BINS*bin_of(cost)+part_of(cost);
    }
    return ranks;
}

@group(1) @binding(0) var<storage,read_write> counts: array<atomic<u32>>;

// Split the five entries in range 3 across two additions. The cumulative counts at ranges 3, 31,
// 32 and 200 should be 5, 6, 8 and 12.
fn fill(ctx: WorkgroupContext) {
    if ctx.index == 0u { fill_alone(); }
    storageBarrier();
}

fn fill_alone() {
    tally_add(&counts,7u,3u,2u);
    tally_add(&counts,7u,200u,4u);
    tally_add(&counts,7u,3u,3u);
    tally_add(&counts,7u,31u,1u);
    tally_add(&counts,7u,32u,2u);
}

@buffer(counts,540u,0u)
@expects(array<u32,14>(3u,0u, 3u,0u, 31u,5u, 32u,6u, 200u,8u, 200u,8u, 512u,12u))
fn test_find_where_a_running_total_passes_a_bound(ctx: WorkgroupContext) -> array<u32,14> {
    fill(ctx);
    var found: array<u32,14>;
    for (var i = 0u; i < 7u; i++) {
        let hit = tally_find(&counts,7u,array(0u,4u,5u,6u,8u,11u,12u)[i]);
        found[2u*i] = hit.x;
        found[2u*i+1u] = hit.y;
    }
    return found;
}

@buffer(counts,540u,0u)
@expects(array<u32,8>(12u,3u,3u,31u,32u,200u,200u,512u))
fn test_find_the_next_used_range(ctx: WorkgroupContext) -> array<u32,8> {
    fill(ctx);
    return array<u32,8>(
        tally_total(&counts,7u),tally_next(&counts,7u,0u),tally_next(&counts,7u,3u),tally_next(&counts,7u,4u),
        tally_next(&counts,7u,32u),tally_next(&counts,7u,33u),tally_next(&counts,7u,200u),tally_next(&counts,7u,201u),
    );
}
