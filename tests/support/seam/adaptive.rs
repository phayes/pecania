//! Only for the generated concentric pocket. The caller supplies the two
//! support surfaces. Discover candidate rows and correspondence from the
//! vertices. Work on copies so any failed test can return the originals.
use super::{INVALID, Shape, edit};
use std::collections::{BTreeMap, BTreeSet};

type Ring = BTreeMap<i32, u32>;
const SIDE: i32 = 4096;

#[derive(Debug, Clone, Copy)]
pub(super) struct Policy {
    pub travel: f64,
    pub drift: f64,
    pub short: f64,
    pub split: bool,
    pub simplify: bool,
}

pub(super) const AUTO: Policy = Policy {
    travel: 0.1,
    drift: 0.,
    short: 0.,
    split: false,
    simplify: false,
};

pub(super) struct Proposal {
    pub shapes: [Shape; 2],
    pub mapping: Vec<u32>,
    pub splits: usize,
    pub collapses: usize,
    pub radius: f32,
}

fn radius(p: &[f32; 4]) -> f32 {
    p[0].abs().max(p[1].abs())
}

// Monotone parameter around the square, anchored at the lower left.
// Reject any point that would require rounding on this test lattice.
fn parameter(p: &[f32; 4], r: f32) -> Option<i32> {
    let [x, y, _, _] = *p;
    let d = if y == -r {
        x + r
    } else if x == r {
        3. * r + y
    } else if y == r {
        5. * r - x
    } else if x == -r {
        7. * r - y
    } else {
        return None;
    };
    let t = f64::from(d) * f64::from(SIDE) / (2. * f64::from(r));
    (t.fract() == 0. && (0..4 * SIDE).contains(&(t as i32))).then_some(t as i32)
}

fn position(t: i32, r: f32, z: f32) -> [f32; 4] {
    let v = (2 * (t % SIDE) - SIDE) as f32 * r / SIDE as f32;
    let [x, y] = match t / SIDE {
        0 => [v, -r],
        1 => [r, v],
        2 => [-v, r],
        3 => [-r, -v],
        _ => unreachable!(),
    };
    [x + 0., y + 0., z, 1.]
}

fn ring(s: &Shape, r: f32, z: f32) -> Option<Ring> {
    let mut row = Ring::new();
    for (i, p) in s.xyz.iter().enumerate() {
        if p[2] == z && radius(p) == r {
            let t = parameter(p, r)?;
            if position(t, r, z) != *p || row.insert(t, i as u32).is_some() {
                return None;
            }
        }
    }
    for c in 0..4 {
        row.get(&(c * SIDE))?;
    }
    let mut edges = BTreeSet::new();
    for (&a, &b) in row.values().zip(row.values().cycle().skip(1)) {
        edges.insert((a, b));
        edges.insert((b, a));
    }
    for f in &s.faces {
        for i in 0..3 {
            edges.remove(&(f[i], f[(i + 1) % 3]));
        }
    }
    edges.is_empty().then_some(row)
}

fn distance2(a: [f32; 4], b: [f32; 4]) -> f64 {
    (0..3)
        .map(|i| (f64::from(a[i]) - f64::from(b[i])).powi(2))
        .sum()
}

// Never remove a corner. Only coalesce a straight interval with a
// surviving endpoint, and never chain two moves past the travel bound.
fn remove(
    s: &mut Shape,
    original: &Shape,
    row: &mut Ring,
    t: i32,
    keep: i32,
    policy: Policy,
) -> Option<()> {
    if keep >= t || t % SIDE == 0 || t / SIDE != keep / SIDE || row.range(keep..t).count() != 1 {
        return None;
    }
    let (a, b) = (row[&keep], row[&t]);
    if distance2(s.xyz[a as usize], s.xyz[b as usize]) > policy.short.powi(2)
        || distance2(s.xyz[a as usize], *original.xyz.get(b as usize)?) > policy.travel.powi(2)
    {
        return None;
    }
    edit::collapse(s, a, b)?;
    row.remove(&t);
    Some(())
}

fn serialize(shapes: &[Shape; 2], a: &Ring, b: &Ring) -> Option<Vec<u32>> {
    if !a.keys().eq(b.keys()) {
        return None;
    }
    let [na, nb] = shapes.each_ref().map(|s| s.xyz.len());
    let mut data = vec![0, 1, 1, 1, na as u32, nb as u32, a.len() as u32];
    data.resize(7 + na + nb, INVALID);
    for (rank, (&i, &j)) in a.values().zip(b.values()).enumerate() {
        data[7 + i as usize] = rank as u32;
        data[7 + na + j as usize] = rank as u32;
        data.extend([i, j]);
        data.extend(shapes[0].xyz[i as usize][..3].iter().map(|x| x.to_bits()));
    }
    Some(data)
}

pub(super) fn propose(input: &[Shape; 2], policy: Policy) -> Option<Proposal> {
    if [policy.drift, policy.travel, policy.short]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.)
    {
        return None;
    }
    let ra = input[0]
        .xyz
        .iter()
        .filter(|p| p[2] == 0.)
        .map(radius)
        .min_by(|x, y| {
            (x - 1.)
                .abs()
                .total_cmp(&(y - 1.).abs())
                .then(x.total_cmp(y))
        })?;
    let zb = input[1]
        .xyz
        .iter()
        .filter(|p| radius(p) == 1.)
        .map(|p| p[2])
        .min_by(|x, y| x.abs().total_cmp(&y.abs()))?;
    if ra != 15. / 16. || zb != -1. / 32. {
        return None;
    }
    let mut rows = [ring(&input[0], ra, 0.)?, ring(&input[1], 1., zb)?];
    // First use the actual crossing. If authorized, try a smaller,
    // local square waist on B. For both proposals we bound every move.
    let r = [1.0f32, 31. / 32.].into_iter().find(|&r| {
        2. * (1. - f64::from(r)).powi(2) <= policy.drift.powi(2)
            && rows.iter().enumerate().all(|(side, row)| {
                row.iter().all(|(&t, &v)| {
                    distance2(input[side].xyz[v as usize], position(t, r, 0.))
                        <= policy.travel.powi(2)
                })
            })
    })?;
    if r != 1. {
        // A nonzero drift bound depends on the two untouched layers
        // bracketing the relocated row. Reject a different profile.
        let below = -5. / 32.;
        let above = 3. / 32.;
        if input[1]
            .xyz
            .iter()
            .any(|p| p[2] > below && p[2] < above && (p[2] != zb || radius(p) != 1.))
        {
            return None;
        }
        for z in [below, above] {
            if !ring(&input[1], 1., z)?.keys().eq(rows[1].keys()) {
                return None;
            }
        }
    }
    let mut shapes = input.clone();
    for (side, row) in rows.iter().enumerate() {
        for (&t, &v) in row {
            shapes[side].xyz[v as usize] = position(t, r, 0.);
        }
    }
    let mut splits = 0;
    let mut collapses = 0;
    let all: BTreeSet<_> = rows.iter().flat_map(|row| row.keys().copied()).collect();
    for t in all {
        if rows[0].contains_key(&t) && rows[1].contains_key(&t) {
            continue;
        }
        let more = usize::from(rows[1].contains_key(&t));
        let less = 1 - more;
        let (&prev, _) = rows[more].range(..t).next_back()?;
        if remove(
            &mut shapes[more],
            &input[more],
            &mut rows[more],
            t,
            prev,
            policy,
        )
        .is_some()
        {
            collapses += 1;
        } else if policy.split {
            let (_, &a) = rows[less].range(..t).next_back()?;
            let b = rows[less]
                .range(t..)
                .next()
                .map_or(rows[less][&0], |(_, v)| *v);
            let id = edit::split(&mut shapes[less], a, b, position(t, r, 0.))?;
            rows[less].insert(t, id);
            splits += 1;
        } else {
            return None;
        }
    }
    // Paired simplification of an already matching uniform seam. Keep
    // alternating vertices on each straight side and all four corners.
    if policy.simplify {
        if splits + collapses != 0 {
            return None;
        }
        let ordered = rows[0].keys().copied().collect::<Vec<_>>();
        let (pairs, []) = ordered.as_chunks::<2>() else {
            return None;
        };
        for pair in pairs {
            for side in [0, 1] {
                remove(
                    &mut shapes[side],
                    &input[side],
                    &mut rows[side],
                    pair[1],
                    pair[0],
                    policy,
                )?;
                collapses += 1;
            }
        }
    }
    if collapses > 0 {
        for s in &mut shapes {
            edit::compact(s);
        }
    }
    let mapping = serialize(
        &shapes,
        &ring(&shapes[0], r, 0.)?,
        &ring(&shapes[1], r, 0.)?,
    )?;
    Some(Proposal {
        shapes,
        mapping,
        splits,
        collapses,
        radius: r,
    })
}

// Inject one additional sample near the start of each top ring edge,
// on A only. Both inputs still describe the same closed solids.
pub(super) fn uneven(mut shapes: [Shape; 2]) -> [Shape; 2] {
    let r = 15. / 16.;
    let row = ring(&shapes[0], r, 0.).unwrap();
    for ((&t, &a), (&u, &b)) in row.iter().zip(row.iter().cycle().skip(1)) {
        let step = (u - t).rem_euclid(4 * SIDE);
        edit::split(&mut shapes[0], a, b, position(t + step / 16, r, 0.)).unwrap();
    }
    shapes
}

// Start with an actual Boolean boundary. Consume a short segment only
// toward the previous survivor on this straight side. Keep every turn.
pub(super) fn cleanup(s: &mut Shape, max_len: f64) -> Option<usize> {
    let row = ring(s, 1., 0.)?;
    let mut prev = row[&0];
    let mut count = 0;
    for (t, v) in row {
        if t % SIDE != 0
            && distance2(s.xyz[prev as usize], s.xyz[v as usize]) <= max_len.powi(2)
            && edit::collapse(s, prev, v).is_some()
        {
            count += 1;
        } else {
            prev = v;
        }
    }
    edit::compact(s);
    ring(s, 1., 0.)?;
    Some(count)
}

// Put 2..7 extra samples in every fourth interval on A. The surface
// stays planar, so the analytic difference volume is unchanged.
pub(super) fn chains(mut shapes: [Shape; 2], extra: i32) -> [Shape; 2] {
    let r = 15. / 16.;
    let row = ring(&shapes[0], r, 0.).unwrap();
    for ((&t, &a), (&u, &b)) in row.iter().zip(row.iter().cycle().skip(1)).step_by(4) {
        let step = (u - t).rem_euclid(4 * SIDE);
        let mut prev = a;
        for j in 1..=extra {
            prev = edit::split(
                &mut shapes[0],
                prev,
                b,
                position(t + step * j / (extra + 1), r, 0.),
            )
            .unwrap();
        }
    }
    shapes
}
