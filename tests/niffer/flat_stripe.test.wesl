// Prefix allocation must preserve the same row order for all supported
// Boolean widths, even when most lanes own no rows.
import pecania::workgroup::internal::stripe::stripe;
import workgroup::context::{WorkgroupContext,WORKGROUP_SIZE};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import nibe_gpu::collectives::reduce::reduce_sum_u32;

@expects(0u)
fn test_stripes_are_adjacent_in_emission_order(ctx: WorkgroupContext) -> u32 {
    let sizes = array(0u,1u,2u,3u,31u,63u,64u,65u,127u,129u,255u,256u,257u,989u,3042u,65536u);
    let width = select(WORKGROUP_SIZE,64u,WORKGROUP_SIZE%64u == 0u);
    var bad = 0u;
    for (var k = 0u; k < 16u; k++) {
        let n = sizes[k];
        let rows = stripe(ctx.index,n);
        var count = 0u;
        if rows.first < rows.end {
            count = 1u+(rows.end-1u-rows.first)/rows.step;
        }
        let plan = inclusive_scan_sum_total(count,ctx);
        var pos = plan.through-count;
        bad += u32(plan.total != n || rows.step != width);
        for (var i = rows.first; i < rows.end; i += rows.step) {
            let lane = i%width;
            let expected = lane*(n/width)+min(lane,n%width)+i/width;
            bad += u32(i >= n || pos != expected);
            pos++;
        }
        bad += u32(pos != plan.through);
    }
    let total = reduce_sum_u32(bad,ctx);
    return total+scratch_max_missing(ctx);
}
