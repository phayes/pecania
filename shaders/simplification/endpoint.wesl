//! Fixed-endpoint quadrics for general surfaces. No bindings or barriers.
//! Build one cluster per vertex with endpoint and add_incident_face.
//! Score both directed edits, then merge only accepted edits. Use only
//! values produced here. The zero-initialized cluster means refusal.
import package::geom::triangle_frame::{triangle_frame, orientation_agrees};

public const MAX_SAMPLES = 65536u;
public const MAX_WEIGHT = 1048576.0f;

/// Upper triangle of a square-root factor in the retained point's local
/// coordinates. Each row represents one linear residual in (dx,dy,dz,1).
/// The fourth residual contributes only a constant, stored squared.
/// The scalar mean is an offset from sample.w. Storage stride 80 bytes.
public struct Cluster {
    sample: vec4f,
    x: vec4f,
    y: vec3f,
    constant: f32,
    z: vec2f,
    mean: f32,
    scatter: f32,
    vertices: u32,
    planes: u32,
}

public struct Cost {
    value: f32,
    valid: bool,
}

fn bounded(p: vec4f) -> bool {
    // Includes both signs of zero. Check bits before arithmetic.
    return all((bitcast<vec4u>(p) & vec4u(0x7fffffffu)) <= vec4u(0x4e800000u));
}

public fn endpoint(position: vec3f, scalar: f32) -> Cluster {
    let sample = vec4f(position, scalar);
    if !bounded(sample) { return Cluster(); }
    var q: Cluster;
    q.sample = sample;
    q.vertices = 1u;
    return q;
}

public fn valid_cluster(q: Cluster) -> bool {
    return q.vertices > 0u && q.vertices <= MAX_SAMPLES && q.planes <= MAX_SAMPLES;
}

// Givens coefficients (cosine, sine). Scale before squaring. Correct
// the length once to reduce cumulative drift in long sequences.
fn rotation(a: f32, b: f32) -> vec2f {
    let scale = max(abs(a), abs(b));
    // Below 2^-100 the entry contributes less than 2^-69 even
    // across the largest permitted coordinate difference.
    if b == 0.0 || bitcast<u32>(scale) < 0x0d800000u { return vec2f(1.0, 0.0); }
    let pair = vec2f(a, b) / scale;
    let cs = pair * inverseSqrt(dot(pair, pair));
    return cs * (1.5 - 0.5 * dot(cs, cs));
}

// Append one residual. Each rotation eliminates the first remaining
// entry while preserving the sum of squares for every query point.
// Store only the upper triangle and the squared fourth residual.
fn append_row(q: Cluster, row: vec4f) -> Cluster {
    var out = q;
    let x = rotation(q.x.x, row.x);
    out.x = x.x * q.x + x.y * row;
    let second = x.x * row.yzw - x.y * q.x.yzw;
    let y = rotation(q.y.x, second.x);
    out.y = y.x * q.y + y.y * second;
    let third = y.x * second.yz - y.y * q.y.yz;
    let z = rotation(q.z.x, third.x);
    out.z = z.x * q.z + z.y * third;
    let fourth = z.x * third.y - z.y * q.z.y;
    out.constant += fourth * fourth;
    return out;
}

/// Call once per original incident face, on a singleton cluster. Its
/// sample is the first corner, so the plane offset is exactly zero.
public fn add_incident_face(q: Cluster, b: vec3f, c: vec3f) -> Cluster {
    if q.vertices != 1u || q.planes >= MAX_SAMPLES
        || !bounded(vec4f(b, 0.0)) || !bounded(vec4f(c, 0.0)) { return Cluster(); }
    let t = triangle_frame(q.sample.xyz, b, c);
    if t.unit == 0.0 { return Cluster(); }
    let n = t.area * inverseSqrt(dot(t.area, t.area));
    var out = append_row(q, vec4f(n, 0.0));
    out.planes++;
    return out;
}

/// Both triangles use the same two unchanged corners, in the same order.
public fn preserves_orientation(old: vec3f, proposed: vec3f, b: vec3f, c: vec3f) -> bool {
    if !bounded(vec4f(old, 0.0)) || !bounded(vec4f(proposed, 0.0))
        || !bounded(vec4f(b, 0.0)) || !bounded(vec4f(c, 0.0)) { return false; }
    let a = triangle_frame(old, b, c);
    let d = triangle_frame(proposed, b, c);
    return orientation_agrees(a,d);
}

fn fits(keep: Cluster, remove: Cluster) -> bool {
    return valid_cluster(keep) && valid_cluster(remove)
        && keep.vertices + remove.vertices <= MAX_SAMPLES
        && keep.planes + remove.planes <= MAX_SAMPLES;
}

// Materialize the local displacement before applying residual offsets.
// Without this representation check Metal may reassociate (a-b)-mean
// as a-(b+mean) and discard small means on translated inputs. Flush
// subnormal differences explicitly for the same semantics across GPUs.
fn displacement(keep: Cluster, remove: Cluster) -> vec4f {
    let bits = bitcast<vec4u>(keep.sample - remove.sample);
    let normal = (bits & vec4u(0x7f800000u)) != vec4u();
    return bitcast<vec4f>(select(vec4u(), bits, normal));
}

fn evaluate(q: Cluster, offset: vec4f, weight: f32) -> f32 {
    let d = vec4f(offset.xyz, 1.0);
    let r = vec3f(dot(q.x, d), dot(q.y, d.yzw), dot(q.z, d.zw));
    let diff = offset.w - q.mean;
    let scalar = q.scatter + f32(q.vertices) * diff * diff;
    return q.constant + dot(r, r) + weight * scalar;
}

/// Evaluate both clusters at the retained endpoint before any merge.
/// Only compare valid results. The scalar weight may change per query.
public fn endpoint_cost(keep: Cluster, remove: Cluster, weight: f32) -> Cost {
    let bits = bitcast<u32>(weight);
    if !fits(keep, remove) || (bits > bitcast<u32>(MAX_WEIGHT) && bits != 0x80000000u) {
        return Cost(bitcast<f32>(0x7f7fffffu), false);
    }
    let value = evaluate(keep, vec4f(), weight)
              + evaluate(remove, displacement(keep, remove), weight);
    return Cost(value, true);
}

// Change the origin of the removed rows before adding them. Merge the
// scalar moments about their means to avoid subtracting large squares.
public fn merge_endpoints(keep: Cluster, remove: Cluster) -> Cluster {
    if !fits(keep, remove) { return Cluster(); }
    let offset = displacement(keep, remove);
    let d = vec4f(offset.xyz, 1.0);
    var out = append_row(keep, vec4f(remove.x.xyz, dot(remove.x, d)));
    out = append_row(out, vec4f(0.0, remove.y.xy, dot(remove.y, d.yzw)));
    out = append_row(out, vec4f(0.0, 0.0, remove.z.x, dot(remove.z, d.zw)));
    out.constant += remove.constant;
    out.vertices += remove.vertices;
    out.planes += remove.planes;
    let diff = (remove.mean - offset.w) - keep.mean;
    let ratio = f32(remove.vertices) / f32(out.vertices);
    out.mean += diff * ratio;
    out.scatter += remove.scatter + f32(keep.vertices) * ratio * diff * diff;
    return out;
}
