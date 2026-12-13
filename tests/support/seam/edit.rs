//! Topology edits for the controlled square-loop experiment. Recompute the
//! affected stars after every collapse. Compact only once the loop is final.
use super::Shape;
use std::collections::BTreeSet;

pub(super) fn split(s: &mut Shape, a: u32, b: u32, point: [f32; 4]) -> Option<u32> {
    let id = u32::try_from(s.xyz.len()).ok()?;
    if a == b {
        return None;
    }
    let mut edits = Vec::new();
    for (row, f) in s.faces.iter().enumerate() {
        if !f.contains(&a) || !f.contains(&b) {
            continue;
        }
        let i = (0..3).find(|&i| f[i] != a && f[i] != b)?;
        let [x, y, z] = [f[(i + 1) % 3], f[(i + 2) % 3], f[i]];
        edits.push((row, [x, id, z], [id, y, z]));
    }
    if edits.len() != 2 {
        return None;
    }
    for (row, left, right) in edits {
        s.faces[row] = left;
        s.faces.push(right);
    }
    s.xyz.push(point);
    Some(id)
}

// All coordinates in the generator are multiples of 2^-15 and have
// magnitude below two. Even the product of two areas fits in i128.
fn normal(s: &Shape, f: [u32; 3]) -> Option<[i128; 3]> {
    let mut coords = [[0i128; 3]; 3];
    for (p, v) in coords.iter_mut().zip(f) {
        for (q, x) in p.iter_mut().zip(*s.xyz.get(v as usize)?) {
            let scaled = x * 32768.;
            if scaled.abs() >= 65536. || scaled.fract() != 0. {
                return None;
            }
            *q = scaled as i128;
        }
    }
    let [a, b, c] = coords;
    Some([0, 1, 2].map(|i| {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        (b[j] - a[j]) * (c[k] - a[k]) - (b[k] - a[k]) * (c[j] - a[j])
    }))
}

pub(super) fn collapse(s: &mut Shape, keep: u32, drop: u32) -> Option<()> {
    let mut neighbors = [BTreeSet::new(), BTreeSet::new()];
    let mut links = [BTreeSet::new(), BTreeSet::new()];
    let mut opposite = BTreeSet::new();
    let mut incident = 0;
    for &f in &s.faces {
        for (side, v) in [keep, drop].into_iter().enumerate() {
            if let Some(i) = f.iter().position(|&x| x == v) {
                let mut edge = [f[(i + 1) % 3], f[(i + 2) % 3]];
                edge.sort_unstable();
                neighbors[side].extend(edge);
                links[side].insert(edge);
            }
        }
        if !f.contains(&drop) {
            continue;
        }
        if f.contains(&keep) {
            incident += 1;
            opposite.insert(*f.iter().find(|&&v| v != keep && v != drop)?);
        } else {
            // The new triangle must lie in the same plane and preserve
            // orientation. It shares the edge opposite drop with the old one.
            let a = normal(s, f)?;
            let b = normal(s, f.map(|v| if v == drop { keep } else { v }))?;
            let i = a.iter().position(|&n| n != 0)?;
            if a[i] * b[i] <= 0 || (0..3).any(|j| a[i] * b[j] != a[j] * b[i]) {
                return None;
            }
        }
    }
    if incident != 2
        || opposite.len() != 2
        || !links[0].is_disjoint(&links[1])
        || !neighbors[0].intersection(&neighbors[1]).eq(opposite.iter())
    {
        return None;
    }
    s.faces.retain_mut(|f| {
        if f.contains(&drop) {
            if f.contains(&keep) {
                return false;
            }
            *f = f.map(|v| if v == drop { keep } else { v });
        }
        true
    });
    Some(())
}

pub(super) fn compact(s: &mut Shape) {
    let mut ids = vec![None; s.xyz.len()];
    for &v in s.faces.as_flattened() {
        ids[v as usize] = Some(0);
    }
    let mut xyz = Vec::new();
    for (i, id) in ids.iter_mut().enumerate() {
        if id.is_some() {
            *id = Some(xyz.len() as u32);
            xyz.push(s.xyz[i]);
        }
    }
    for v in s.faces.as_flattened_mut() {
        *v = ids[*v as usize].unwrap();
    }
    s.xyz = xyz;
}

#[test]
fn refuse_without_partial_edits() {
    let mut s = Shape {
        faces: vec![[0, 1, 2]],
        xyz: vec![[0., 0., 0., 1.], [0., 1., 0., 1.], [1., 0., 0., 1.]],
    };
    let old = s.clone();
    assert!(split(&mut s, 0, 1, [0., 0.5, 0., 1.]).is_none());
    assert_eq!(s.faces, old.faces);
    assert_eq!(s.xyz, old.xyz);
    s.xyz[0][0] = 1. / 65536.;
    assert!(normal(&s, [0, 1, 2]).is_none());
}
