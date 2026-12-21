import pecania::mesh::layout::{MeshDesc, INVALID};
import pecania::mesh::positions::{VertexReport, POSITIONS_READY};
import pecania::simplification::simplify::{
    SimplificationReport, simplification_matches,
    simplification, concurrent, simplified, simplification_words,
    ACTIVE, REACHED, CONSTRAINED, BUDGET, BAD_INPUT, RESOURCE, STALE,
};
import pecania::simplification::endpoint::{
    Cluster, endpoint, add_incident_face, merge_endpoints, endpoint_cost, valid_cluster,
    preserves_orientation, MAX_WEIGHT, MAX_SAMPLES,
};

@expects(1u)
fn test_normal_rejects_flat_reversed_and_perpendicular() -> u32 {
    let origin = vec3f();
    let b = vec3f(0, 1, 0);
    let c = vec3f(-1, 1, 0);
    if preserves_orientation(origin, vec3f(1, 1, 0), b, c) { return 0u; }
    if preserves_orientation(origin, vec3f(1, 1, 1), b, c) { return 0u; }
    if preserves_orientation(origin, vec3f(1.0, 1.001, 1.0), b, c) { return 0u; }
    if !preserves_orientation(origin, vec3f(1.0, 0.999, 1.0), b, c) { return 0u; }
    return u32(!preserves_orientation(b, origin, b, c));
}

@expects(1u)
fn test_reject_thin_placement_even_with_unchanged_normal_direction() -> u32 {
    let b = vec3f();
    let c = vec3f(1, 0, 0);
    let a = vec3f(0.5, 1, 0);
    if preserves_orientation(a, vec3f(0.5, 1.0/8192.0, 0), b, c) { return 0u; }
    if preserves_orientation(a, vec3f(0.5, 1.0/4096.0, 0), b, c) { return 0u; }
    return u32(preserves_orientation(a, vec3f(0.5, 1.0/2048.0, 0), b, c));
}

@expects(1u)
fn test_scalar_only_and_plane_count_limits() -> u32 {
    var q = endpoint(vec3f(), 1.0);
    let x = endpoint(vec3f(), 2.0);
    if endpoint_cost(q, x, MAX_WEIGHT).value != MAX_WEIGHT { return 0u; }
    let refused = endpoint_cost(q, x, MAX_WEIGHT + 1.0);
    if refused.valid || bitcast<u32>(refused.value) != 0x7f7fffffu { return 0u; }
    if endpoint_cost(q, x, -1.0).valid || endpoint_cost(q, Cluster(), 0.0).valid { return 0u; }
    if !endpoint_cost(q, x, -0.0).valid { return 0u; }
    q = add_incident_face(q, vec3f(1,0,0), vec3f(0,1,0));
    for (var i = 1u; i < MAX_SAMPLES; i *= 2u) { q = merge_endpoints(q, q); }
    if !valid_cluster(q) || q.vertices != MAX_SAMPLES || q.planes != MAX_SAMPLES { return 0u; }
    if endpoint_cost(q, x, 1.0).valid || valid_cluster(merge_endpoints(q, x)) { return 0u; }
    var p = add_incident_face(x, vec3f(1,0,0), vec3f(0,1,0));
    p = add_incident_face(p, vec3f(0,1,0), vec3f(0,0,1));
    for (var i = 2u; i < MAX_SAMPLES; i *= 2u) { p = merge_endpoints(p, p); }
    if !endpoint_cost(p, x, 0.0).valid { return 0u; }
    return u32(!valid_cluster(merge_endpoints(p, p)));
}

@expects(1u)
fn test_refuse_bad_samples_and_unreliable_faces() -> u32 {
    let p = endpoint(vec3f(), 1.0);
    let b = vec3f(1, 0, 0);
    let c = vec3f(0, 1, 0);
    if valid_cluster(add_incident_face(p, b, 2.0 * b)) { return 2u; }
    if valid_cluster(add_incident_face(p, b, c / 8192.0)) { return 3u; }
    if valid_cluster(add_incident_face(merge_endpoints(p, p), b, c)) { return 4u; }
    for (var bits = 0x7f800000u; bits <= 0x7fc00000u; bits += 0x00400000u) {
        let bad = bitcast<f32>(bits);
        if valid_cluster(endpoint(vec3f(bad), 0.0)) || valid_cluster(endpoint(c, bad)) { return 5u; }
        if valid_cluster(add_incident_face(p, b, vec3f(bad))) { return 6u; }
        if endpoint_cost(p, p, bad).valid { return 7u; }
        if preserves_orientation(vec3f(bad), vec3f(), b, c) { return 8u; }
    }
    let limit = 1073741824.0f;
    let a = endpoint(vec3f(limit), -limit);
    if !valid_cluster(a) { return 9u; }
    if valid_cluster(endpoint(vec3f(-2.0 * limit), limit)) { return 10u; }
    return 1u;
}

@expects(1u)
fn test_large_offsets_with_balanced_clusters_at_both_caps() -> u32 {
    let limit = 1073741824.0f;
    let a = vec3f(0.5 * limit, 0, 0);
    let b = vec3f(0, 1, 0);
    let c = vec3f(0, 0, 1);
    var left = add_incident_face(endpoint(a, limit), a + b, a + c);
    var right = add_incident_face(endpoint(-a, -limit), b - a, c - a);
    for (var i = 1u; i < MAX_SAMPLES / 2u; i *= 2u) {
        left = merge_endpoints(left, left);
        right = merge_endpoints(right, right);
    }
    let unweighted = endpoint_cost(left, right, 0.0);
    let weighted = endpoint_cost(left, right, MAX_WEIGHT);
    let expected = f32(MAX_SAMPLES / 2u) * limit * limit;
    if !unweighted.valid || !weighted.valid { return 0u; }
    let geometry_ok = abs(unweighted.value / expected - 1.0) < 0.0001;
    let scalar_ok = abs(weighted.value / (expected * (1.0 + 4.0 * MAX_WEIGHT)) - 1.0) < 0.0001;
    return u32(geometry_ok && scalar_ok && valid_cluster(merge_endpoints(left, right)));
}

@expects(1u)
fn test_singleton_updates_of_a_long_flat_fan() -> u32 {
    var q = endpoint(vec3f(), 0.0);
    let x = vec3f(1, 0, 0);
    let y = vec3f(0, 1, 0);
    for (var i = 0u; i < 4096u; i++) {
        q = add_incident_face(q, x, y);
    }
    let cost = endpoint_cost(endpoint(vec3f(0, 0, 1), 0.0), q, 0.0);
    return u32(cost.valid && abs(cost.value / 4096.0 - 1.0) < 0.0001);
}

@expects(1u)
fn test_simplification_request() -> u32 {
    let job = simplification(32u, 3u, 0.5, 9u);
    if job.status != 0u || job.cap != INVALID || simplified(job) { return 0u; }
    var d: MeshDesc;
    d.vertex_count = MAX_SAMPLES;
    d.face_count = MAX_SAMPLES / 3u;
    d.edge_count = 3u * d.face_count;
    let words = simplification_words(d);
    if words != 3u * MAX_SAMPLES + 26u * d.face_count { return 0u; }
    d.face_count++;
    if simplification_words(d) != INVALID { return 0u; }
    var q = concurrent(job, 7u, words, 2u);
    if q.cap != 2u || q.words != words || q.base != 7u || q.goal != 32u
        || q.limit != 3u || q.weight != 0.5 || q.revision != 9u { return 0u; }
    for (var s = ACTIVE; s <= STALE; s++) {
        q.status = s;
        if simplified(q) != (s == REACHED || s == CONSTRAINED || s == BUDGET) { return 0u; }
    }
    return 1u;
}

@expects(1u)
fn test_rust_simplification_output_freshness() -> u32 {
    var d: MeshDesc;
    d.vertex_count = 5u;
    d.face_count = 6u;
    d.revision = 8u;
    var p = VertexReport(POSITIONS_READY, 8u, 5u, 4u, 2u, 0u);
    var r = SimplificationReport(CONSTRAINED, 6u, 2u, p);
    if !simplification_matches(d, p, r) { return 0u; }
    r.edits = INVALID;
    if simplification_matches(d, p, r) { return 0u; }
    r.edits = 2u;
    r.stop = RESOURCE;
    if simplification_matches(d, p, r) { return 0u; }
    r.stop = REACHED;
    p.generation++;
    if simplification_matches(d, p, r) { return 0u; }
    p = r.positions;
    p.id++;
    if simplification_matches(d, p, r) { return 0u; }
    d.revision++;
    return u32(!simplification_matches(d, r.positions, r));
}
