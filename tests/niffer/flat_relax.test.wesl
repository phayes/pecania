// Goals can come from raw application storage as well as constructors.
import mopmesh::workgroup::smooth::{Rule, laplacian, tangential};
import mopmesh::workgroup::relax::{valid_goal, taubin, fixed_steps, until};

@expects(1u)
fn test_taubin_requires_complete_representable_pairs() -> u32 {
    var g = taubin(0x7fffffffu);
    if !valid_goal(g) || g.max_steps != 0xfffffffeu { return 0u; }
    if valid_goal(taubin(0x80000000u)) || valid_goal(taubin(0xffffffffu)) { return 0u; }
    g.max_steps = 3u;
    if valid_goal(g) { return 0u; }
    g.max_steps = 2u;
    g.rule = tangential(0.5);
    if valid_goal(g) { return 0u; }
    g.rule = laplacian(1.0);
    if valid_goal(g) { return 0u; }
    g.rule = laplacian(0.5);
    g.tolerance = 0.5;
    return u32(!valid_goal(g) && valid_goal(taubin(0u)));
}

@expects(1u)
fn test_reject_malformed_motion_and_stopping_rules() -> u32 {
    if valid_goal(fixed_steps(laplacian(-0.53), 1u)) { return 0u; }
    if valid_goal(until(tangential(1.1), 0.0, 3u)) { return 0u; }
    if valid_goal(until(Rule(), 0.0, 3u)) { return 0u; }
    if valid_goal(until(laplacian(0.5), -0.1, 3u)) { return 0u; }
    for (var bits = 0x7f800000u; bits <= 0x7fc00000u; bits += 0x00400000u) {
        if valid_goal(until(laplacian(0.5), bitcast<f32>(bits), 3u)) { return 0u; }
        if valid_goal(fixed_steps(tangential(bitcast<f32>(bits)), 1u)) { return 0u; }
    }
    var g = fixed_steps(tangential(1.0), 4u);
    if !valid_goal(g) { return 0u; }
    g.tolerance = 1.0;
    if valid_goal(g) { return 0u; }
    g.tolerance = 0.0;
    g.mode = 99u;
    return u32(!valid_goal(g));
}
