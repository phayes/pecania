// Exhaust one axis with all 15-bit values. Exercise both orientations
// of the boxes and differences of one, two and 2,047 coarse cells.
import pecania::workgroup::arrangement::{TurnGrid,pack_preview,preview};
import pecania::workgroup::cut_paths::{coarse_gap,gap_stats};
@group(0) @binding(0) var<storage,read_write> result: array<u32>;

fn run(i: i32) -> u32 {
    var grid: TurnGrid;
    let a = vec2i(i,32767i-i);
    grid.packed_xy[0] = pack_preview(a);
    if any(preview(&grid,0u) != a) { return 1u; }
    let lo = vec2i();
    let hi = vec2i(32767);
    if coarse_gap(a,hi,a,lo) || coarse_gap(lo,a,hi,a) { return 2u; }
    if !coarse_gap(lo,lo,hi,hi) { return 3u; }
    let s = (i/16i)*16i;
    let b = vec2i(min(s+16i,32767i),a.y);
    let c = vec2i(min(s+32i,32767i),a.y);
    if coarse_gap(a,a,b,b) || coarse_gap(b.yx,b.yx,a.yx,a.yx) { return 4u; }
    let expect = s <= 32735i;
    if coarse_gap(lo,a,c,hi) != expect || coarse_gap(hi,c.yx,a.yx,lo) != expect { return 5u; }
    // Inject a false rejection at the inclusive two-unit boundary.
    if any(gap_stats(true,a-vec2i(2),a+vec2i(2),a+vec2i(2),a+vec2i(3)) != vec3u(1,1,1)) { return 6u; }
    if any(gap_stats(true,a-vec2i(2),a+vec2i(2),a+vec2i(3),a+vec2i(4)) != vec3u(1,1,0)) { return 7u; }
    return 0u;
}

@compute @workgroup_size(64)
fn limits(@builtin(global_invocation_id) lane: vec3u) {
    result[lane.x] = run(i32(lane.x));
}
