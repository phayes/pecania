// Dyadic tessellations of a square slab and a column cutting a blind pocket.
use super::Shape;

type P = [i32; 3];
#[derive(Default)]
struct Build {
    mesh: Shape,
    idx: std::collections::BTreeMap<P, u32>,
}
impl Build {
    fn at(&mut self, p: P) -> u32 {
        let next = self.mesh.xyz.len() as u32;
        *self.idx.entry(p).or_insert_with(|| {
            self.mesh.xyz.push([
                p[0] as f32 / 1024.,
                p[1] as f32 / 1024.,
                p[2] as f32 / 1024.,
                1.,
            ]);
            next
        })
    }
    fn quad(&mut self, a: P, b: P, c: P, d: P) {
        let [x, y, z, w] = [a, b, c, d].map(|q| self.at(q));
        self.mesh.faces.extend([[x, y, z], [x, z, w]])
    }
    fn cap(&mut self, n: i32, r: i32, z: i32, up: bool) {
        let q = |i: i32, j: i32| [-r + (2 * r * i / n), -r + (2 * r * j / n), z];
        for i in 0..n {
            for j in 0..n {
                let [a, b, c, d] = [q(i, j), q(i + 1, j), q(i + 1, j + 1), q(i, j + 1)];
                if up {
                    self.quad(a, b, c, d)
                } else {
                    self.quad(a, d, c, b)
                }
            }
        }
    }
    fn walls(&mut self, n: i32, r: i32, lo: i32, hi: i32) {
        for i in 0..4 * n {
            self.quad(
                ring(n, r, i, lo),
                ring(n, r, i + 1, lo),
                ring(n, r, i + 1, hi),
                ring(n, r, i, hi),
            )
        }
    }
}
fn ring(n: i32, r: i32, i: i32, z: i32) -> P {
    let v = 2 * r * (i % n) / n - r;
    match (i / n) % 4 {
        0 => [v, -r, z],
        1 => [r, v, z],
        2 => [-v, r, z],
        _ => [-r, -v, z],
    }
}
pub(crate) fn make(n: i32, w: i32, align: bool) -> [Shape; 2] {
    assert!(matches!(n, 2 | 4 | 8 | 16 | 32) && (1..=11).contains(&w));
    let mut a = Build::default();
    let mut b = Build::default();
    let rad = |j| if align && j == 5 { 1024 } else { 320 + j * 128 };
    a.cap(n, rad(0), 0, true);
    for j in 0..11 {
        for i in 0..4 * n {
            let r = rad(j);
            let s = rad(j + 1);
            a.quad(
                ring(n, r, i, 0),
                ring(n, s, i, 0),
                ring(n, s, i + 1, 0),
                ring(n, r, i + 1, 0),
            );
        }
    }
    let za = |j| -1408 + (11 * j / w) * 128;
    for j in 0..w {
        a.walls(n, rad(11), za(j), za(j + 1))
    }
    a.cap(n, rad(11), za(0), false);
    let zb = |j| {
        if align && j == 8 {
            0
        } else {
            -1056
                + 128
                    * if j <= 9 {
                        j
                    } else {
                        9 + (j - 9) * 13 / (w + 2)
                    }
        }
    };
    for j in 0..(11 + w) {
        b.walls(n, 1024, zb(j), zb(j + 1))
    }
    b.cap(n, 1024, zb(0), false);
    b.cap(n, 1024, zb(11 + w), true);
    assert_eq!(a.mesh.faces.len(), (4 * n * n + 8 * n * (11 + w)) as usize);
    assert_eq!(b.mesh.faces.len(), a.mesh.faces.len());
    [a.mesh, b.mesh]
}

pub(super) fn known(shapes: &[Shape; 2], n: i32) -> Vec<u32> {
    let [a, b] = shapes.each_ref().map(|s| s.xyz.len() as u32);
    let mut out = vec![0, 1, 1, 1, a, b, 4 * n as u32];
    out.resize((7 + a + b) as usize, super::INVALID);
    for rank in 0..4 * n {
        let p = ring(n, 1024, rank, 0).map(|v| v as f32 / 1024.);
        let [i, j] = shapes
            .each_ref()
            .map(|s| s.xyz.iter().position(|q| q[..3] == p).unwrap() as u32);
        out[7 + i as usize] = rank as u32;
        out[(7 + a + j) as usize] = rank as u32;
        out.extend([i, j]);
        out.extend(p.map(f32::to_bits));
    }
    out
}
