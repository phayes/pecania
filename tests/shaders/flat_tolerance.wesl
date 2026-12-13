// Experiment only. Rows describe already certified local edits.
// Neither permission is a geometric predicate or welding epsilon.
struct Trial {
    max_deviation: f32,
    feature_tolerance: f32,
    drift_bound: f32,
    feature_width: f32, // zero for a topology-preserving proposal
}

fn supported(x: f32) -> bool {
    let bits = bitcast<u32>(x);
    return (bits & 0x7fffffffu) == 0u || (bits >= 0x00800000u && bits <= 0x4e800000u);
}

fn authorize(t: Trial) -> u32 {
    if !supported(t.max_deviation) || !supported(t.feature_tolerance) ||
       !supported(t.drift_bound) || !supported(t.feature_width) { return 2u; }
    if t.max_deviation == 0.0 { return 0u; }
    return u32(t.drift_bound <= t.max_deviation && t.feature_width <= t.feature_tolerance);
}

@group(0) @binding(0) var<storage,read> jobs: array<Trial>;
@group(0) @binding(1) var<storage,read_write> results: array<u32>;

@compute @workgroup_size(64)
fn decide(@builtin(global_invocation_id) id: vec3u) {
    if id.x < min(arrayLength(&jobs),arrayLength(&results)) { results[id.x] = authorize(jobs[id.x]); }
}
