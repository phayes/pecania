//! Independent audit of *stored* candidate coordinates. The exact tests
//! operate on the corpus grid, never silently quantize a preview to it.
use super::{Shape, Tri, Vec3, boxes_overlap, dot, edges, legal, normal, sub};
use mopmesh::workgroup::BooleanOp as Op;
use std::collections::HashMap;

#[derive(Debug, Default)]
pub struct Audit {
    pub topology: bool,
    pub components: usize,
    pub genus: usize,
    pub flat: usize,
    pub thin: usize,
    pub thin_faces: Vec<usize>,
    pub shortest: f64,
    pub altitude_ratio: f64,
    pub contact: Option<(usize, usize)>,
    pub winding: Option<bool>,
    pub sampled_faces: usize,
    pub total_faces: usize,
    pub probes: usize,
    pub missed: usize,
    pub near_probes: usize,
    pub near_missed: usize,
    pub ambiguous: usize,
}

impl Audit {
    pub fn embedded(&self) -> bool {
        self.topology && self.flat == 0 && self.contact.is_none() && self.winding == Some(true)
    }

    pub fn agrees_at_far_samples(&self) -> bool {
        self.embedded() && self.probes > 0 && self.missed == 0
    }
}

#[derive(Debug, PartialEq)]
pub enum AuditError {
    InvalidCandidate,
    OffGridCandidate,
    UnsupportedOperand,
    UnsupportedTolerance,
}

const SCALE: f64 = 2097152.;

pub fn grid(s: &Shape) -> Option<Vec<Tri>> {
    let points: Vec<Vec3> = s
        .xyz
        .iter()
        .map(|p| {
            let q = [0, 1, 2].map(|k| f64::from(p[k]) * SCALE);
            q.iter()
                .all(|x| x.abs() < (1u32 << 27) as f64 && x.fract() == 0.)
                .then(|| q.map(|x| x as i128))
        })
        .collect::<Option<_>>()?;
    s.faces
        .iter()
        .map(|&[a, b, c]| {
            Some([
                *points.get(a as usize)?,
                *points.get(b as usize)?,
                *points.get(c as usize)?,
            ])
        })
        .collect()
}

// The indexed-output contract requires all live vertex rows to be used.
// Every directed edge has exactly one reverse. Each vertex has one
// cycle of incident faces, including vertices shared by touching shells.
fn topology(s: &Shape) -> Option<Vec<Vec<usize>>> {
    let mut next = HashMap::new();
    let mut incident = vec![Vec::new(); s.xyz.len()];
    for (f, t) in s.faces.iter().enumerate() {
        for i in 0..3 {
            let (a, b) = (t[i], t[(i + 1) % 3]);
            if a == b || next.insert((a, b), (f, t[(i + 2) % 3])).is_some() {
                return None;
            }
            incident.get_mut(a as usize)?.push(b);
        }
    }
    for (a, ring) in incident.iter().enumerate() {
        // A two-edge link is a doubled triangle, not a simplicial fan.
        if ring.len() < 3 {
            return None;
        }
        let mut b = *ring.first()?;
        for i in 1..=ring.len() {
            b = next.get(&(a as u32, b))?.1;
            if (b == ring[0]) != (i == ring.len()) {
                return None;
            }
        }
    }
    let mut seen = vec![false; s.faces.len()];
    let mut shells = vec![];
    for seed in 0..seen.len() {
        if seen[seed] {
            continue;
        }
        let mut stack = vec![seed];
        let mut shell = vec![];
        while let Some(f) = stack.pop() {
            if std::mem::replace(&mut seen[f], true) {
                continue;
            }
            shell.push(f);
            let t = s.faces[f];
            for i in 0..3 {
                stack.push(next.get(&(t[(i + 1) % 3], t[i]))?.0);
            }
        }
        shells.push(shell);
    }
    Some(shells)
}

fn major(n: Vec3) -> usize {
    (0..3).max_by_key(|&k| n[k].abs()).unwrap()
}

// Positive coordinate ray from p / d. Skip a known incident triangle
// only for the shell orientation test. Discard all edge and plane ties.
// d <= 31. Degree-three determinants fit i128 on the 28-bit grid.
fn inside(ts: &[Tri], p: Vec3, d: i128, k: usize, skip: Option<usize>) -> Option<bool> {
    let mut odd = false;
    let x = (k + 1) % 3;
    let y = (k + 2) % 3;
    for (i, t) in ts.iter().enumerate() {
        if Some(i) == skip
            || t.iter().all(|v| v[k] * d < p[k])
            || [x, y]
                .into_iter()
                .any(|j| t.iter().all(|v| v[j] * d < p[j]) || t.iter().all(|v| v[j] * d > p[j]))
        {
            continue;
        }
        let n = normal(*t);
        let h = dot(n, sub(t[0].map(|a| a * d), p));
        if n[k] == 0 {
            if h == 0 {
                return None;
            }
            continue;
        }
        if h.signum() == -n[k].signum() {
            continue;
        }
        let sides = [0, 1, 2].map(|j| {
            let v = sub(t[(j + 1) % 3], t[j]);
            let w = sub(p, t[j].map(|a| a * d));
            (v[x] * w[y] - v[y] * w[x]).signum() * n[k].signum()
        });
        if sides.contains(&-1) {
            continue;
        }
        if h == 0 || sides.contains(&0) {
            return None;
        }
        odd = !odd;
    }
    Some(odd)
}

fn orientation(ts: &[Tri], shells: &[Vec<usize>]) -> Option<bool> {
    // One interior point on each consistently oriented, embedded shell.
    // The side in the positive ray direction is material iff the outward
    // normal points back towards the origin. This also checks cavities.
    let mut answer = Some(true);
    for shell in shells {
        let mut result = None;
        'faces: for &i in shell {
            let t = ts[i];
            let n = normal(t);
            let k = major(n);
            for d in [3, 7, 13, 31] {
                let p = [0, 1, 2].map(|j| (d - 2) * t[0][j] + t[1][j] + t[2][j]);
                if let Some(odd) = inside(ts, p, d, k, Some(i)) {
                    result = Some(odd == (n[k] < 0));
                    break 'faces;
                }
            }
        }
        match result {
            Some(false) => return Some(false),
            None => answer = None,
            Some(true) => {}
        }
    }
    answer
}

pub fn geometry(s: &Shape) -> Option<Audit> {
    let ts = grid(s)?;
    let mut a = Audit {
        shortest: f64::INFINITY,
        altitude_ratio: f64::INFINITY,
        ..Audit::default()
    };
    let shells = topology(s);
    if let Some(ref groups) = shells {
        a.topology = true;
        a.components = groups.len();
        a.genus = (2 * a.components + s.faces.len() / 2 - s.xyz.len()) / 2;
    }
    for (face, &t) in ts.iter().enumerate() {
        let n = normal(t);
        let squared = dot(n, n);
        let lengths = edges(t).map(|x| dot(x, x));
        let longest = *lengths.iter().max().unwrap();
        a.shortest = a
            .shortest
            .min((*lengths.iter().min().unwrap() as f64).sqrt() / SCALE);
        if squared == 0 {
            a.flat += 1;
            a.altitude_ratio = 0.;
            continue;
        }
        a.altitude_ratio = a
            .altitude_ratio
            .min((squared as f64).sqrt() / longest as f64);
        // Divide instead of shifting the squared area past i128.
        if squared <= longest * longest / (4096 * 4096) {
            a.thin += 1;
            a.thin_faces.push(face);
        }
    }
    if a.flat != 0 {
        return Some(a);
    }
    // Sweep X, then use exact SAT and shared-feature tests, including
    // adjacent triangles. Equal positions with distinct IDs are not shared.
    let mut order: Vec<_> = ts
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let x = t.map(|v| v[0]);
            (*x.iter().min().unwrap(), *x.iter().max().unwrap(), i)
        })
        .collect();
    order.sort_unstable();
    for (r, &(_, high, i)) in order.iter().enumerate() {
        for &(low, _, j) in &order[r + 1..] {
            if low > high {
                break;
            }
            if !boxes_overlap(ts[i], ts[j]) {
                continue;
            }
            let common: Vec<_> = s.faces[i]
                .iter()
                .zip(ts[i])
                .filter_map(|(v, p)| s.faces[j].contains(v).then_some(p))
                .collect();
            if !legal(ts[i], ts[j], &common) {
                a.contact = Some((i, j));
                return Some(a);
            }
        }
    }
    if let Some(groups) = shells {
        a.winding = orientation(&ts, &groups);
    }
    Some(a)
}

// A sample of the intended region, not a surface-error certificate.
// One result mesh only. XOR means Joined. Check Split slots individually
// as Difference and ReverseDifference so cross-slot contact is legal.
// Include points near all three surfaces so an absent component can
// still be detected. A tie on all three axes is explicitly inconclusive.
// Inputs must already be prepared solids. An independent offset near
// the surface is a stress metric only, even at zero deliberate drift.
pub fn audit(a: &Shape, b: &Shape, out: &Shape, op: Op) -> Result<Audit, AuditError> {
    audit_with_tolerance(a, b, out, op, 0.)
}

pub fn audit_with_tolerance(
    a: &Shape,
    b: &Shape,
    out: &Shape,
    op: Op,
    budget: f64,
) -> Result<Audit, AuditError> {
    sample(a, b, out, op, budget, 32)
}

// Check both sides of every face of both inputs and the result for
// selections where there is no successful complete reference mesh.
#[cfg(feature = "workgroup-bench")]
pub fn audit_every_face(a: &Shape, b: &Shape, out: &Shape, op: Op) -> Result<Audit, AuditError> {
    sample(a, b, out, op, 0., usize::MAX)
}

fn sample(
    a: &Shape,
    b: &Shape,
    out: &Shape,
    op: Op,
    budget: f64,
    limit: usize,
) -> Result<Audit, AuditError> {
    use AuditError::*;
    if !budget.is_finite() || !(0.0..=64.).contains(&budget) {
        return Err(UnsupportedTolerance);
    }
    let far = 48 + 6 * (budget * SCALE).ceil() as i128;
    if out
        .xyz
        .iter()
        .any(|p| p[..3].iter().any(|x| !x.is_finite()))
        || out
            .faces
            .iter()
            .flatten()
            .any(|&i| i as usize >= out.xyz.len())
    {
        return Err(InvalidCandidate);
    }
    let mut report = geometry(out).ok_or(OffGridCandidate)?;
    if !report.embedded() {
        return Ok(report);
    }
    let meshes = [
        grid(a).ok_or(UnsupportedOperand)?,
        grid(b).ok_or(UnsupportedOperand)?,
        grid(out).ok_or(OffGridCandidate)?,
    ];
    for (ts, shape) in meshes.iter().zip([a, b, out]) {
        let mut samples = std::collections::BTreeSet::new();
        samples.extend((0..ts.len()).step_by(ts.len().div_ceil(limit).max(1)));
        for shell in topology(shape).ok_or(UnsupportedOperand)? {
            samples.insert(shell[0]);
        }
        report.total_faces += ts.len();
        report.sampled_faces += samples.len();
        for i in samples {
            let t = &ts[i];
            let k = major(normal(*t));
            // Third-grid offsets can detect missing thin shells. Keep
            // that stress statistic separate from ordinary rounding.
            for delta in [-far, -1, 1, far] {
                let mut p = [0, 1, 2].map(|j| t[0][j] + t[1][j] + t[2][j]);
                p[k] += delta;
                let hits = meshes
                    .each_ref()
                    .map(|s| (0..3).find_map(|axis| inside(s, p, 3, axis, None)));
                if let [Some(x), Some(y), Some(z)] = hits {
                    let expected = match op {
                        Op::Union => x || y,
                        Op::Intersection => x && y,
                        Op::Difference => x && !y,
                        Op::ReverseDifference => y && !x,
                        Op::Xor => x != y,
                    };
                    if delta.abs() == 1 {
                        report.near_probes += 1;
                        report.near_missed += usize::from(z != expected);
                    } else {
                        report.probes += 1;
                        report.missed += usize::from(z != expected);
                    }
                } else {
                    report.ambiguous += 1;
                }
            }
        }
    }
    Ok(report)
}

#[test]
fn separates_defects() {
    let a = Shape::default().block([0.; 3], [3.; 3], false);
    let doubled = Shape {
        xyz: a.xyz[..3].to_vec(),
        faces: vec![[0, 1, 2], [0, 2, 1]],
    };
    let duplicate = geometry(&doubled).unwrap();
    assert!(!duplicate.topology && duplicate.contact.is_some());
    let b = Shape::default().block([1.; 3], [2.; 3], false);
    let mut cavity = a.clone().block([1.; 3], [2.; 3], false);
    assert_eq!(geometry(&cavity).unwrap().winding, Some(false));
    for f in &mut cavity.faces[12..] {
        f.swap(1, 2);
    }
    let good = audit(&a, &b, &cavity, Op::Difference).unwrap();
    assert_eq!(
        (good.components, good.genus, good.winding, good.missed),
        (2, 0, Some(true), 0)
    );
    assert!(good.agrees_at_far_samples());
    assert!(
        audit(&a, &b, &cavity, Op::Xor)
            .unwrap()
            .agrees_at_far_samples()
    );
    assert!(!Audit::default().agrees_at_far_samples());
    let c = Shape::default().block([2.; 3], [4.; 3], false);
    let intersection = Shape::default().block([2.; 3], [3.; 3], false);
    assert!(
        audit(&a, &c, &intersection, Op::Intersection)
            .unwrap()
            .agrees_at_far_samples()
    );
    let mut inverted = a.clone();
    for f in &mut inverted.faces {
        f.swap(0, 2);
    }
    assert_eq!(geometry(&inverted).unwrap().winding, Some(false));
    inverted.faces[0].swap(0, 2);
    assert!(!geometry(&inverted).unwrap().topology);
    assert!(inside(&grid(&a).unwrap(), [0; 3], 1, 0, None).is_none());
    let mut threshold = Shape {
        xyz: vec![
            [0., 0., 0., 1.],
            [1., 0., 0., 1.],
            [0.5, 1. / 4096., 0., 1.],
        ],
        faces: vec![[0, 1, 2]],
    };
    assert_eq!(geometry(&threshold).unwrap().thin, 1);
    threshold.xyz[2][1] += 1. / 2097152.;
    assert_eq!(geometry(&threshold).unwrap().thin, 0);
    let tiny = Shape::default().block([0.; 3], [1. / 262144.; 3], false);
    let lost = audit(&tiny, &b, &Shape::default(), Op::Difference).unwrap();
    assert!(lost.near_missed > 0 && lost.missed == 0);
    let wrong = audit(&a, &b, &a, Op::Difference).unwrap();
    assert!(wrong.topology && wrong.winding == Some(true) && wrong.missed > 0);
    assert!(
        audit(&a, &b, &b, Op::Intersection)
            .unwrap()
            .agrees_at_far_samples()
    );
    assert_eq!(
        audit(&a, &b, &Shape::default(), Op::ReverseDifference)
            .unwrap()
            .missed,
        0
    );
    assert!(
        audit(&a, &b, &a, Op::Union)
            .unwrap()
            .agrees_at_far_samples()
    );
    let thin = Shape::default().block([0.; 3], [1., 1., 1. / 8192.], false);
    let stats = geometry(&thin).unwrap();
    assert!(stats.topology && stats.thin > 0 && stats.winding == Some(true));
    let mut touching = a.clone().block([3.; 3], [4.; 3], false);
    assert!(geometry(&touching).unwrap().contact.is_some());
    for f in &mut touching.faces[12..] {
        for v in f {
            if *v == 8 {
                *v = 7;
            }
        }
    }
    // Remove the unused last vertex after moving its references.
    touching.xyz.swap_remove(8);
    for v in touching.faces.iter_mut().flatten() {
        if *v == 15 {
            *v = 8;
        }
    }
    assert!(!geometry(&touching).unwrap().topology);
    let crossing = a.clone().block([2.; 3], [4.; 3], false);
    assert!(geometry(&crossing).unwrap().contact.is_some());
    let mut bad = a.clone();
    bad.xyz[0][1] = 0.1;
    assert!(geometry(&bad).is_none());
    assert_eq!(
        audit(&a, &b, &bad, Op::Union).unwrap_err(),
        AuditError::OffGridCandidate
    );
    bad.xyz[0][1] = f32::NAN;
    assert_eq!(
        audit(&a, &b, &bad, Op::Union).unwrap_err(),
        AuditError::InvalidCandidate
    );
    bad.xyz[0] = bad.xyz[1];
    assert!(geometry(&bad).unwrap().flat > 0);
    bad.faces.pop();
    assert!(!geometry(&bad).unwrap().topology);
    bad.faces[0][1] = u32::MAX;
    assert!(geometry(&bad).is_none());
}
