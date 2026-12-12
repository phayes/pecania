//! Compare exact sample errors to a plane equation and division with remainder.
#[path = "support/classify.rs"]
mod classify;
#[path = "support/device.rs"]
mod device;

use mopmesh::workgroup::INVALID;
use std::cmp::Ordering;

type Point = [i32; 4]; // xyz, threshold in the sample's last word
type Case = [Point; 4];

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct Error {
    site: u32,
    slot: u32,
    num: i128,
    den: i128,
}

fn error(case @ [a, b, c, p]: Case) -> Error {
    let refused = |site| Error {
        site,
        slot: INVALID,
        num: 0,
        den: 0,
    };
    for axis in 0..2 {
        let xs = case.map(|v| i64::from(v[axis]));
        if xs.iter().max().unwrap() - xs.iter().min().unwrap() > i64::from(i32::MAX) {
            return refused(1);
        }
    }
    let delta = |x: Point, y: Point| [0, 1, 2].map(|i| i128::from(x[i]) - i128::from(y[i]));
    let cross = |u: [i128; 3], v: [i128; 3]| u[0] * v[1] - u[1] * v[0];
    let [ab, ac, ap] = [b, c, p].map(|x| delta(x, a));
    let area = cross(ab, ac);
    if area == 0 {
        return refused(2);
    }
    let vertices = [a, b, c];
    let mut site = 5;
    let mut slot = INVALID;
    for (i, x) in vertices.iter().copied().enumerate() {
        let side = cross(delta(vertices[(i + 1) % 3], x), delta(p, x));
        if side.signum() == -area.signum() {
            return refused(0);
        }
        if side == 0 {
            site = 4;
            slot = i as u32;
        }
    }
    if let Some(i) = vertices.iter().position(|v| v[..2] == p[..2]) {
        site = 3;
        slot = i as u32;
    }
    // z(x,y) solves the plane through a,b,c. Evaluate its normal at p.
    let nx = ab[1] * ac[2] - ab[2] * ac[1];
    let ny = ab[2] * ac[0] - ab[0] * ac[2];
    let num = (nx * ap[0] + ny * ap[1] + area * ap[2]).abs();
    Error {
        site,
        slot,
        num,
        den: area.abs(),
    }
}

fn compare(x: Error, y: Error) -> i32 {
    if x.den == 0 || y.den == 0 {
        return 2;
    }
    // The shader uses 192 bits. Dividing out the integer part ensures
    // that both remaining cross products fit a signed 128-bit word.
    match (x.num / x.den)
        .cmp(&(y.num / y.den))
        .then_with(|| ((x.num % x.den) * y.den).cmp(&((y.num % y.den) * x.den)))
    {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

fn almost_max(side: i32) -> Case {
    let lo = i32::MIN;
    [
        [0, 0, lo, 0],
        [side, 0, lo + 1, 0],
        [1, side, lo, 0],
        [1, side - 1, i32::MAX, -2],
    ]
}

fn cases() -> Vec<[Case; 2]> {
    let mut input = Vec::new();
    let lo = i32::MIN;
    let hi = i32::MAX;
    let huge = almost_max(hi);
    input.push([huge, almost_max(hi - 1)]);
    input.push([almost_max(hi - 1), huge]);
    let base = [[0, 0, 0, 0], [8, 0, 16, 0], [0, 8, 24, 0]];
    let mut other = [base[1], base[0], [6, -3, -1, 0], [3, 0, 4, 2]];
    for p in [
        [3, 0, 4, 2],
        [3, 0, 4, 1],
        [0, 0, 0, 0],
        [4, 4, 5, 0],
        [0, 3, -3, 11],
        [1, 1, 5, 0],
        [1, 1, -10, 15],
        [1, 1, lo, -1],
        [4, 5, 7, 0],
        [-1, 0, 4, 1],
    ] {
        let [a, b, c] = base;
        let mut first = [a, b, c, p];
        other[3] = p;
        for _ in 0..3 {
            input.push([first, other]);
            input.push([[first[0], first[2], first[1], p], other]);
            first[..3].rotate_left(1);
        }
    }
    for case in [
        [
            [lo, lo, hi, 0],
            [-1, lo, lo, 0],
            [lo, -1, 0, 0],
            [-1, lo, hi, -1],
        ],
        [[lo, 0, 0, 0], [0, 0, 1, 0], [0, 1, 2, 0], [-1, 0, 3, 0]],
        [[0, 0, 0, 0], [1, 1, 1, 0], [2, 2, 2, 0], [0, 1, 1, 0]],
        [
            [0, 0, 0, 0],
            [hi, hi - 1, 1, 0],
            [hi - 1, hi - 2, 2, 0],
            [hi, hi - 1, lo, 0],
        ],
    ] {
        input.push([case, huge]);
    }
    // The sample alone brings one axis to or just above the span limit.
    for axis in 0..2 {
        for extent in [hi, lo] {
            let mut p = [0, 0, 0, 0];
            p[axis] = extent;
            input.push([[base[0], base[1], base[2], p], huge]);
        }
    }
    // Same edge, unequal areas, opposite winding and a height one unit
    // above a threshold *after* multiplication by the area.
    let edge = [[0, 0, 0, 0], [7, 0, 1, 0], [0, 1, hi, 0], [1, 0, -3, 3]];
    let mut opposite = edge;
    opposite[2] = [7, -hi, lo, 0];
    input.push([edge, opposite]);
    input.push([opposite, edge]);
    let mut equal = edge;
    equal[1][2] = 0;
    input.push([equal, edge]);
    let mut above = almost_max(hi);
    above[0][2] = hi;
    above[1][2] = hi - 1;
    above[2][2] = hi;
    above[3][2] = lo;
    above[3][3] = -1;
    input.push([above, huge]);
    let mut state = 123u32;
    let mut draw = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state as i32
    };
    let mut random = || {
        let x = draw().unsigned_abs() % (hi as u32);
        let y = draw().unsigned_abs() % (hi as u32 - x);
        [
            [0, 0, draw(), 0],
            [hi, 0, draw(), 0],
            [0, hi, draw(), 0],
            [x as i32, y as i32, draw(), draw()],
        ]
    };
    for _ in 0..1024 {
        input.push([random(), random()]);
    }
    input
}

#[test]
fn comparison_retains_the_last_bit_after_large_integer_parts() {
    let x = error(almost_max(i32::MAX));
    let y = error(almost_max(i32::MAX - 1));
    assert_eq!(x.num, x.den * i128::from(u32::MAX) - 1);
    assert_eq!(y.num, y.den * i128::from(u32::MAX) - 1);
    assert!(x.num.checked_mul(y.den).is_none());
    assert_eq!(compare(x, y), 1);
    assert_eq!(compare(y, x), -1);
    let mut seen = [false; 6];
    for [a, _] in cases() {
        seen[error(a).site as usize] = true;
    }
    assert_eq!(seen, [true; 6]);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn gpu_errors_locations_and_order_match_the_plane_oracle() {
    let input = cases();
    let out = classify::run::<10>("flat_height", &input);
    for ([a, b], words) in input.into_iter().zip(out) {
        let x = error(a);
        let y = error(b);
        let wide = |words: &[u32]| {
            words
                .iter()
                .rev()
                .fold(0i128, |n, &w| n << 32 | i128::from(w))
        };
        let actual = Error {
            site: words[0],
            slot: words[1],
            num: wide(&words[2..6]),
            den: wide(&words[6..8]),
        };
        assert_eq!(actual, x, "{a:?}");
        assert_eq!(words[8] as i32, compare(x, y), "{a:?} vs {b:?}");
        assert_eq!(
            words[9],
            u32::from(x.num > i128::from(a[3][3] as u32) * x.den),
            "{a:?}"
        );
    }
}
