//! Compare exact cut geometry, source features and rounding with an
//! independent CPU enumeration of halfspace intersections.
#[path = "../examples/support/workgroup.rs"]
#[allow(dead_code, unused_imports)]
mod app;
#[path = "support/booleans.rs"]
mod booleans;
#[path = "support/chain.rs"]
mod chain;
#[path = "support/classification.rs"]
mod classification;
#[path = "support/corefinement.rs"]
mod corefine;
#[path = "support/mesh_checks.rs"]
mod mesh_checks;
#[path = "support/cut_reference.rs"]
mod oracle;
#[path = "support/prepared_pairs.rs"]
mod pairs;
#[path = "support/sat.rs"]
mod sat;
#[path = "support/tolerance.rs"]
mod tolerance;
#[path = "support/trials.rs"]
mod trials;
use mopmesh::wgpu;
use oracle::{P, Point, Tri, reference, valid};
const GRID: [u32; 3] = [150; 3];
const PERM: [[usize; 3]; 6] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
    [1, 0, 2],
    [0, 2, 1],
];

fn run(shader: &str, data: &[u32], rows: usize, width: usize) -> Vec<u32> {
    run_with(shader, data, rows, width, &[])
}

fn run_with(shader: &str, data: &[u32], rows: usize, width: usize, features: &[&str]) -> Vec<u32> {
    let (device, queue) = app::device();
    assert!(mopmesh::geometry_pipeline_options(&[]).metal_strict_math);
    let code = app::shader_features(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
        "flat_cuts",
        features,
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("exact intersections"),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    let kernel = app::Kernel::new(&device, &module, shader, None);
    let args = app::storage(&device, "exact input", data);
    let result = app::storage(&device, "exact output", &vec![0xdeadbeefu32; rows * width]);
    let base = match shader {
        "check" => 0,
        "order" => 2,
        "turn" | "filter_turn" | "filter_short" => 4,
        "probe" => 6,
        "span_sign" => 8,
        _ => unreachable!(),
    };
    let pass = kernel.bind(&[(base, &args), (base + 1, &result)]);
    let mut e = device.create_command_encoder(&Default::default());
    pass.encode(&mut e, (rows as u32).div_ceil(64));
    app::finish(&device, &queue, e, &[&result])
}

#[derive(Clone, Copy, Debug)]
struct Case {
    a: Tri,
    b: Tri,
    units: [u32; 3],
}
impl Case {
    fn pack(self, out: &mut Vec<u32>) {
        for p in self.a.into_iter().chain(self.b) {
            out.extend(Point { xyz: p, d: 1 }.rounded(self.units));
            out.push(0);
        }
        out.extend(self.units);
        out.push(0);
    }
}
fn suite() -> Vec<Case> {
    let a = [[0, 0, 0], [6, 0, 0], [0, 6, 0]];
    let mut cases = Vec::new();
    for (x, y) in [
        (a, a),
        (a, [[1, 1, 0], [2, 1, 0], [1, 2, 0]]),
        (a, [[3, 0, 0], [7, 0, 0], [4, -1, 0]]),
        (a, [[6, 0, 0], [5, -4, 0], [6, -3, 0]]),
        (a, [[0, 0, 0], [6, 0, 0], [4, 3, 2]]),
        (a, [[1, -1, 0], [1, 3, 0], [2, 2, 4]]),
        (a, [[2, 2, 0], [7, 1, 1], [0, 4, 2]]),
        (a, [[1, 2, -2], [2, 3, 1], [0, 3, 3]]),
        (a, [[2, 2, -3], [8, 8, 6], [5, 11, 3]]),
        (a, [[6, 1, 0], [3, 8, -2], [5, 10, 7]]),
        (
            [[0, 4, 0], [-4, -3, 0], [4, -3, 0]],
            [[0, -5, 0], [-4, 2, 0], [4, 2, 0]],
        ),
        (
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            [[0, 0, -1], [1, 0, 1], [0, 1, -1]],
        ),
    ] {
        for (s, t) in [(x, y), (y, x)] {
            for u in PERM {
                for v in PERM {
                    cases.push(Case {
                        a: u.map(|i| s[i]),
                        b: v.map(|i| t[i]),
                        units: GRID,
                    });
                }
            }
        }
    }
    let mut seed = 1942751u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        i128::from((seed >> 16) % 17) - 8
    };
    for i in 0..1200 {
        let mut face = || loop {
            let t = std::array::from_fn(|_| {
                let (x, y, z) = (next(), next(), next());
                match i % 5 {
                    0 => [x, y, 3 * x - 2 * y + 1],
                    1 => [2, y, z],
                    2 => [x, -5, z],
                    _ => [x, y, z],
                }
            });
            if valid(t) {
                break t;
            }
        };
        let a = face();
        let b = face();
        cases.push(Case {
            a,
            b,
            units: if i % 5 == 4 && i % 2 == 0 {
                [151, 149, 148]
            } else {
                GRID
            },
        });
    }
    for shift in 1..=22 {
        cases.push(Case {
            a,
            b: [[0, 0, -1], [6, 0, 1], [0, 6, -1]],
            units: [150, 150, 150 - shift],
        });
    }
    let fixture = |y| Case {
        a: [[1, 0, 0], [2, 0, 0], [1, 0, 1]],
        b: [[1, -4194304, -1], [1, -4194304, 1], [2, y, 0]],
        units: [150, 128, 150],
    };
    cases.push(fixture(3 * 4194304));
    cases.push(fixture(3 * 4194304 + 1));
    cases
}

fn integer(row: &[u32]) -> i128 {
    let bytes: [u8; 16] = bytemuck::cast_slice(&row[..4]).try_into().unwrap();
    i128::from_le_bytes(bytes)
}
fn decode_point(row: &[u32]) -> Point {
    let xyz: P = std::array::from_fn(|i| integer(&row[4 * i..]));
    let d = integer(&row[12..]);
    assert!(d > 0);
    Point { xyz, d }
}
#[test]
#[ignore = "requires a GPU adapter"]
fn triangles_match_halfspace_reference() {
    let cases = suite();
    let mut rows = Vec::new();
    for c in &cases {
        c.pack(&mut rows);
    }
    let got = run("check", &rows, cases.len(), 148);
    let mut counts = [0; 7];
    let mut regression = Vec::new();
    for (index, (row, c)) in got.as_chunks::<148>().0.iter().zip(&cases).enumerate() {
        let (flat, hits) = reference(c.a, c.b);
        counts[hits.len()] += 1;
        let header = [
            1 + hits.len().min(3) as u32,
            hits.len() as u32,
            u32::from(flat),
        ];
        assert_eq!(row[..3], header, "pair {index} {c:?}");
        for (v, (p, m)) in row[4..].as_chunks::<24>().0.iter().zip(hits) {
            let raw = decode_point(v);
            assert_eq!(raw.reduced(), p, "{c:?}");
            assert_eq!(v[16..18], m, "{c:?}");
            assert_eq!(v[23], 1);
            assert_eq!(v[20..23], p.rounded(c.units), "{c:?}");
            if index >= cases.len() - 2 && p.xyz[2] == 0 {
                regression.push(raw);
            }
        }
    }
    eprintln!(
        "{} triangle pairs by intersection size {counts:?}",
        cases.len()
    );
    assert!(counts.iter().all(|&n| n > 0));
    assert_eq!(regression.len(), 2);
    assert_eq!(
        regression[0].reduced(),
        Point {
            xyz: [5, 0, 0],
            d: 4
        }
    );
    assert_eq!(
        regression[1].reduced(),
        Point {
            xyz: [20971521, 0, 0],
            d: 16777217
        }
    );
    let a = regression[0];
    let b = regression[1];
    let frame = [150, 128, 150];
    let result = orders(&[(a, b, frame), (b, a, frame), (a, a.reduced(), frame)]);
    let x = 1.25f32.to_bits();
    assert_eq!(result, [[1, 3, x, x], [u32::MAX, 3, x, x], [0, 1, x, x]]);
}

fn orders(pairs: &[(Point, Point, [u32; 3])]) -> Vec<[u32; 4]> {
    orders_with(pairs, &[])
}

fn orders_with(pairs: &[(Point, Point, [u32; 3])], features: &[&str]) -> Vec<[u32; 4]> {
    let mut data = Vec::new();
    for &(a, b, units) in pairs {
        for p in [a, b] {
            for v in p.xyz.into_iter().chain([p.d]) {
                data.extend(
                    v.to_le_bytes()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .copied()
                        .map(u32::from_le_bytes),
                );
            }
        }
        data.extend(units);
        data.push(0u32);
    }
    run_with("order", &data, pairs.len(), 4, features)
        .as_chunks::<4>()
        .0
        .to_vec()
}

fn xpoint(n: i128, d: i128) -> Point {
    Point { xyz: [n, 0, 0], d }
}

// Compare via continued fractions without widening into a 256-bit integer.
// Euclidean quotients handle an initially negative numerator as well.
fn compare(a: Point, b: Point) -> i32 {
    let (mut a, mut b, mut c, mut d) = (a.xyz[0], a.d, b.xyz[0], b.d);
    let mut sign = 1;
    loop {
        let (q, r) = (a.div_euclid(b), c.div_euclid(d));
        if q != r {
            return sign * (q - r).signum() as i32;
        }
        let (x, y) = (a.rem_euclid(b), c.rem_euclid(d));
        if x == 0 || y == 0 {
            return sign * (x - y).signum() as i32;
        }
        (a, b, c, d) = (b, x, d, y);
        sign = -sign;
    }
}

// Scale a ratio to 24 bits with host integer division and remainder.
// 95 denominator bits plus 24 significant bits fit a positive i128.
fn nearest(p: Point, unit: u32) -> u32 {
    let n = p.xyz[0].abs();
    if n == 0 {
        return 0;
    }
    let mut e = p.d.leading_zeros() as i32 - n.leading_zeros() as i32;
    if (n << (-e).max(0)) < (p.d << e.max(0)) {
        e -= 1;
    }
    let u = n << (23 - e).max(0);
    let v = p.d << (e - 23).max(0);
    let (mut q, r) = (u / v, u % v);
    if r * 2 > v || (r * 2 == v && q % 2 == 1) {
        q += 1;
    }
    let sign = u32::from(p.xyz[0] < 0) << 31;
    sign | (((e + 126 + unit as i32 - 150) as u32) * (1 << 23) + q as u32)
}

#[test]
#[ignore = "requires a GPU adapter"]
fn wide_products_rounding_and_refusals() {
    let mut pairs = Vec::new();
    let mut state = 73497523u128;
    let mut random = || {
        state = state
            .wrapping_mul(0x2360ed051fc65da44385df649fccf645)
            .wrapping_add(1);
        (state >> 33) as i128 | 1
    };
    for i in 0..1024 {
        let d = random();
        let e = random();
        let k = if i % 3 == 0 {
            -(1 << 30) + 1
        } else {
            (1 << 30) - 2
        };
        let a = xpoint(k * d + random() % d, d);
        let b = xpoint(k * e + random() % e, e);
        pairs.push((a, b, GRID));
        pairs.push((xpoint(random() % d, d), xpoint(random() % e, e), GRID));
        // Cross products differing by one, easily lost by rounding.
        let t = d.max(3);
        pairs.push((xpoint(k * t + 1, t), xpoint(k * (t - 1) + 1, t - 1), GRID));
    }
    for i in [0, 1, 2, 3, 0x7fffff] {
        let x = 2 * ((1i128 << 23) + i) + 1;
        let s = 1i128 << 24;
        pairs.push((xpoint(x, s), xpoint(-x, s), GRID));
    }
    let p = xpoint((1 << 125) + 1, (1 << 95) - 1);
    pairs.push((p, xpoint(-(1 << 125), p.d), [149; 3]));
    let last = pairs.len();
    pairs.push((xpoint(1, 1 << 94), xpoint(0, 1), [118; 3])); // minimum normal
    pairs.push((xpoint(1, 1 << 94), xpoint(0, 1), [117; 3])); // below minimum
    pairs.push((xpoint(1, 0), xpoint(0, 1), GRID));
    for q in [
        xpoint(0, 1 << 125),
        xpoint(1, -2),
        xpoint(i128::MIN, 2),
        xpoint(1 << 126, 1),
    ] {
        pairs.push((q, xpoint(0, 1), GRID));
    }
    // Would round up to the smallest normal if subnormals were allowed.
    pairs.push((xpoint((1 << 26) - 1, 1 << 26), xpoint(0, 1), [24; 3]));
    let got = orders(&pairs);
    for (&(a, b, units), &row) in pairs[..last].iter().zip(&got) {
        let cmp = compare(a, b);
        let (x, y) = (nearest(a, units[0]), nearest(b, units[0]));
        let status = if cmp != 0 && x == y { 3 } else { 1 };
        assert_eq!(row, [cmp as u32, status, x, y], "{a:?} {b:?}");
    }
    assert_eq!(got[last], [1, 1, 0x00800000, 0]);
    assert_eq!(got[last + 1], [1, 2, 0, 0]);
    assert_eq!(got[last + 2], [0, 2, 0, 0]);
    assert!(got[last + 3..].iter().all(|v| v[1..] == [2, 0, 0]));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn large_determinants_and_lossy_frames() {
    let l = (1 << 30) - 64;
    let a = [[0, 0, 0], [l, 0, 0], [0, l, 0]];
    let b = [[l / 2, 0, -l], [l / 2, 0, l], [l / 2, l, 0]];
    let mut input = Vec::new();
    for sign in [1, -1] {
        let reflect = |[x, y, z]: P| [sign * x, y, z];
        Case {
            a: a.map(reflect),
            b: b.map(reflect),
            units: [149; 3],
        }
        .pack(&mut input);
    }
    let simple = Case {
        a: [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        b: [[0, 1, 0], [1, 0, 1], [0, 1, 1]],
        units: GRID,
    };
    for k in 0..7 {
        let start = input.len();
        simple.pack(&mut input);
        match k {
            0 => input[start + 24] = 151, // Can't represent 1
            1 => input[start + 25] = 119, // Too many bits
            2 => input[start] = 1,        // Subnormal
            3 => input[start] = f32::NAN.to_bits(),
            4 => input[start] = 1f32.to_bits(), // repeated corner
            5 => input[start + 24] = u32::MAX,
            _ => {
                input[start + 8] = 2f32.to_bits();
                input[start + 9] = 0;
            }
        }
    }
    // Each individual face fits but their combined span is 3*2^30.
    let h = 3 << 29;
    let wall = |x| [[x, 0, 0], [x, 4, 0], [x, 0, 4]];
    Case {
        a: wall(-h),
        b: wall(h),
        units: [148; 3],
    }
    .pack(&mut input);
    let got = run("check", &input, 10, 148);
    for (i, row) in got.as_chunks::<148>().0.iter().enumerate() {
        if i >= 2 {
            assert_eq!(row[..3], [5, 0, 0]);
            continue;
        }
        assert_eq!(row[..3], [3, 2, 0]);
        for j in 0..2 {
            let p = decode_point(&row[4 + j * 24..]);
            assert!(p.d > 1 << 89);
            let x = if i == 0 { l / 2 } else { -l / 2 };
            assert_eq!(
                p.reduced(),
                Point {
                    xyz: [x, j as i128 * l / 2, 0],
                    d: 1
                }
            );
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn homogeneous_turns_agree_with_signed_expansion() {
    let mut state = 91373u128;
    let mut next = || {
        state = state
            .wrapping_mul(0x2360ed051fc65da44385df649fccf645)
            .wrapping_add(1);
        state as i128
    };
    let mut input = Vec::new();
    let mut expected = Vec::new();
    for i in 0..160 {
        let mut tri: [Point; 3] = std::array::from_fn(|j| {
            let d = (1 << 94) | ((next() >> 35).abs());
            // Near the upper limit, exact collinearity and turns that
            // survive cancellation only at the lowest words.
            let xyz = if i % 3 == 0 {
                std::array::from_fn(|k| ((1 << 30) - 7 + j as i128 + k as i128) * d)
            } else if i % 3 == 1 {
                std::array::from_fn(|k| ((1 << 30) - 1) * d + i128::from(k == j))
            } else {
                std::array::from_fn(|_| next() >> 4)
            };
            Point { xyz, d }
        });
        if i % 7 == 0 {
            tri[0].xyz = tri[0].xyz.map(|v| -v);
        }
        for order in PERM {
            let points = order.map(|j| tri[j]);
            for p in points {
                for v in p.xyz.into_iter().chain([p.d]) {
                    input.extend(
                        v.to_le_bytes()
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .copied()
                            .map(u32::from_le_bytes),
                    );
                }
            }
            expected.push(std::array::from_fn::<_, 3, _>(|axis| {
                oracle::turn(points, axis) as u32
            }));
        }
    }
    let got = run("turn", &input, expected.len(), 4);
    check_filter(&input, &expected);
    for (i, (actual, want)) in got.as_chunks::<4>().0.iter().zip(expected).enumerate() {
        assert_eq!(actual[..3], want, "triple {i}");
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn integer_turn_filter_scales_homogeneous_rows_independently() {
    let mut input = Vec::new();
    let mut expected = Vec::new();
    for bit in 30..=125 {
        let d = 1i128 << (bit - 30);
        for sign in [-1i128, 1] {
            for swap in [false, true] {
                // Alternate which of x and 2^30 d sets the scale. At
                // bit 125 the out-of-domain row must force uncertainty.
                for (x, den) in [(1i128 << bit, (d / 2).max(1)), (1i128 << (bit - 1), d)] {
                    let mut tri = [[0, 0, 0, 1], [sign * x, 0, 0, den], [0, 1 << 30, 0, 1]];
                    if swap {
                        tri.swap(1, 2);
                    }
                    for p in tri {
                        for v in p {
                            input.extend(
                                v.to_le_bytes()
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .copied()
                                    .map(u32::from_le_bytes),
                            );
                        }
                    }
                    let answer = if bit == 125 {
                        0
                    } else if swap {
                        -sign
                    } else {
                        sign
                    };
                    expected.push(answer as u32);
                }
            }
        }
    }
    // D = x*y*2^120 here. Exercise the upper-word guard on both
    // sides, including the all-ones high word at exactly -2^128.
    for sign in [-1i128, 1] {
        let mut check = |b: [i128; 4], c: [i128; 4], want: i128| {
            let mut tri = [[0, 0, 0, 1], b, c];
            for _ in 0..3 {
                for p in tri {
                    for v in p {
                        input.extend(
                            v.to_le_bytes()
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .copied()
                                .map(u32::from_le_bytes),
                        );
                    }
                }
                expected.push(want as u32);
                tri.rotate_left(1);
            }
        };
        for y in [127, 128, 255, 256, 257] {
            let want = if y > 256 || (y == 256 && sign > 0) {
                sign
            } else {
                0
            };
            check([sign, 0, 0, 1], [0, y, 0, 1], want);
        }
        // Nonzero discarded tails in both numerators and denominators.
        let m = (1i128 << 119) + 1;
        let d = (1i128 << 90) + 1;
        check([sign * m, 0, 0, d], [0, m, 0, d], sign);
        // Force the guard with y in each of the three row positions.
        check([1 << 30, 0, 0, 1], [0, sign * (1 << 125), 0, d], 0);
    }
    let got = run("filter_short", &input, expected.len(), 4);
    for (i, (actual, want)) in got.as_chunks::<4>().0.iter().zip(expected).enumerate() {
        assert_eq!(actual[..3], [0, 0, want], "row {i}");
    }
}

fn check_filter(input: &[u32], expected: &[[u32; 3]]) {
    let got = run("filter_short", input, expected.len(), 4);
    let mut certified = 0;
    for (i, (actual, want)) in got.as_chunks::<4>().0.iter().zip(expected).enumerate() {
        for k in 0..3 {
            if actual[k] != 0 {
                assert_eq!(actual[k], want[k], "short homogeneous turn {i} axis {k}");
                certified += 1;
            }
        }
    }
    assert!(certified > 0 && certified < 3 * expected.len());
    for flags in [
        &[][..],
        &["bench_fine_turns"][..],
        &["bench_mixed_turns"][..],
    ] {
        let got = run_with("filter_turn", input, expected.len(), 4, flags);
        let mut accepted = 0;
        for (i, (actual, want)) in got.as_chunks::<4>().0.iter().zip(expected).enumerate() {
            for k in 0..3 {
                if actual[k] != 0 {
                    assert_eq!(actual[k], want[k], "wrong certified turn {i} axis {k}");
                    accepted += 1;
                }
            }
        }
        assert!(accepted > 0 && accepted < 3 * expected.len(), "{flags:?}");
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn integer_turn_filter_handles_rounding_cells() {
    let mut input = vec![];
    let mut expected = vec![];
    for e in [0, 1, 14, 15, 16, 23, 24, 25, 28, 30] {
        for t in [-(1i128 << 29), 0, 1i128 << 29] {
            let m = 1i128 << e;
            for change in [-1, 0, 1, 3, 17, 257, 65537] {
                // Half-ULP ties, exact collinearity, reflections, tiny
                // residuals and exponent gaps larger than a word.
                let tri = [
                    Point {
                        xyz: [2 * t + 1, 2 * t, 1],
                        d: 2,
                    },
                    Point {
                        xyz: [2 * t + m + 1, 2 * t + m, 0],
                        d: 2,
                    },
                    Point {
                        xyz: [2 * t + 2 * m + 1, 2 * t + 2 * m + change, -1],
                        d: 2,
                    },
                ];
                for order in PERM {
                    let mut points = order.map(|j| tri[j]);
                    for p in &mut points {
                        if e % 2 != 0 {
                            p.xyz[2] *= 1 << 35;
                        }
                        for v in p.xyz.into_iter().chain([p.d]) {
                            input.extend(
                                v.to_le_bytes()
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .copied()
                                    .map(u32::from_le_bytes),
                            );
                        }
                    }
                    expected.push(std::array::from_fn(|k| oracle::turn(points, k) as u32));
                }
            }
        }
    }
    check_filter(&input, &expected);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn tilted_pairs_near_the_grid_bound() {
    let l = (1 << 30) - 256;
    let p = [-l, -l, -l];
    let q = [l, -l, l];
    let mut input = Vec::new();
    let units = [149; 3];
    // In z=x these triangles have a common base and a proper
    // crossing at the origin with an 8*l^2 denominator.
    Case {
        a: [p, q, [-l, l, -l]],
        b: [p, q, [l, l, l]],
        units,
    }
    .pack(&mut input);
    // Intersect z=x with an oblique triangle. Signed (z-x) values
    // are 3l/2, -2l, 3l/4, so the ratios are 3/7 and 8/11.
    let a = [p, q, [0, l, 0]];
    let b = [[-l, 0, l / 2], [l, 0, -l], [0, -l, 3 * l / 4]];
    Case { a, b, units }.pack(&mut input);
    Case { a: b, b: a, units }.pack(&mut input);
    let rows = run("check", &input, 3, 148);
    let grid = |xyz| Point { xyz, d: 1 };
    let expected = [
        vec![grid(p), grid([0; 3]), grid(q)],
        vec![
            Point {
                xyz: [-l, 0, -l],
                d: 7,
            },
            Point {
                xyz: [3 * l, -8 * l, 3 * l],
                d: 11,
            },
        ],
    ];
    for (i, r) in rows.as_chunks::<148>().0.iter().enumerate() {
        let want = &expected[i.min(1)];
        assert_eq!(r[1] as usize, want.len());
        let (kind, flat, masks) = match i {
            0 => (4, 1, &[[1, 1], [6, 5], [2, 2]][..]),
            1 => (3, 0, &[[7, 3], [7, 6]][..]),
            _ => (3, 0, &[[3, 7], [6, 7]][..]),
        };
        assert_eq!((r[0], r[2]), (kind, flat));
        for ((v, p), mask) in r[4..].as_chunks::<24>().0.iter().zip(want).zip(masks) {
            assert_eq!(&v[16..18], mask);
            let exact = decode_point(v);
            if i > 0 {
                assert!(exact.d > 1 << 93);
            } else if p.xyz == [0; 3] {
                assert_eq!(exact.d, 8 * l * l);
            }
            assert_eq!(exact.reduced(), p.reduced());
            assert_eq!(v[20..23], p.rounded(units));
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn projection_counts_a_single_crossing_only_with_a_strict_gap() {
    let a = [[0., 0., 0.], [1., 0., 2f32.powi(-28)], [0., 1., 0.]];
    let mut input = vec![];
    let mut expected = vec![];
    for axis in 0..3 {
        for (b, answer) in [
            ([[-2., -2., 16.], [2., -2., 16.], [0., 2., 16.]], 1),
            ([[0., 2., 16.], [2., -2., 16.], [-2., -2., 16.]], 1),
            ([[0., 1., 16.], [1., 1., 16.], [1., 0., 16.]], 0),
            // With equality at the limiting corner we still need
            // the full plane test, whose common grid is too wide.
            ([[-2., -2., 0.], [2., -2., 16.], [0., 2., 16.]], u32::MAX),
        ] {
            for mut p in a.into_iter().chain(b) {
                p.swap(2, axis);
                input.extend(p.map(f32::to_bits));
                input.push(0);
            }
            input.extend([axis as u32, 0, 0, 0]);
            expected.push(answer);
        }
    }
    assert_eq!(run("probe", &input, expected.len(), 1), expected);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn rounding_midpoints_and_full_division() {
    // Midpoint minus one, tie, and midpoint plus one for both signs
    // across limb boundaries, including carry to the next exponent.
    let mut pairs = Vec::new();
    for j in 0..94u32 {
        let half = (1i128 << j) | ((1i128 << (j / 2)) - 1);
        for q in [0x80_0000i128, 0x80_0001, 0xab_cdef, 0xff_fffe, 0xff_ffff] {
            for offset in [-1, 0, 1] {
                let n = (2 * q + 1) * half + offset;
                for unit in [1u32, 127, 150, 151, 152, 153, 154, 155, 180] {
                    pairs.push((xpoint(n, 2 * half), xpoint(-n, 2 * half), [unit; 3]));
                }
            }
        }
    }
    let maximum = ((1i128 << 24) - 1) << 102;
    let overflow_tie = ((1i128 << 25) - 1) << 101;
    for n in [1i128 << 125, maximum, overflow_tie - 1] {
        pairs.push((xpoint(n, 1), xpoint(-n, 1), [152; 3]));
    }
    let normal = pairs.len();
    for n in [overflow_tie, overflow_tie + 1, (1i128 << 126) - 1] {
        pairs.push((xpoint(n, 1), xpoint(-n, 1), [152; 3]));
    }
    pairs.push((
        xpoint(1i128 << 125, 1),
        xpoint(-(1i128 << 125), 1),
        [153; 3],
    ));
    let expected = orders_with(&pairs, &["bench_long_division"]);
    for (&(a, b, u), &r) in pairs[..normal].iter().zip(&expected) {
        assert_eq!(r, [1, 1, nearest(a, u[0]), nearest(b, u[0])], "{a:?} {u:?}");
    }
    assert_eq!(expected[normal - 1][2], f32::MAX.to_bits());
    assert!(expected[normal..].iter().all(|r| *r == [1, 2, 0, 0]));
    for flags in [
        &[][..],
        &["bench_poor_estimate"][..],
        &["bench_round_corrections"][..],
    ] {
        let got = orders_with(&pairs, flags);
        for (i, (want, row)) in expected.iter().zip(got).enumerate() {
            assert_eq!(*want, row, "{:?} {flags:?}", pairs[i]);
        }
    }
}

#[test]
#[ignore = "strict Metal, exact plane values and four strict edge pairs"]
fn crossing_table_words() {
    let mut cases = suite();
    // Both planes strictly straddle the opposing face. The intervals
    // on x=1,z=0 may agree, touch, partially overlap or be disjoint.
    let first = cases.len();
    let a = [[-2, 0, 0], [2, 0, 0], [0, 4, 0]];
    for (lo, hi) in [(0, 2), (-1, 0), (2, 4), (-1, 1), (1, 3), (-2, 5), (3, 4)] {
        let b = [[1, lo, -1], [1, lo, 1], [1, 2 * hi - lo, 1]];
        for (t, u) in [(a, b), (b, a)] {
            for x in PERM {
                for y in PERM {
                    cases.push(Case {
                        a: x.map(|i| t[i]),
                        b: y.map(|i| u[i]),
                        units: [151, 149, 148],
                    });
                }
            }
        }
    }
    let high = cases.len();
    let tilted = |[x, y, z]: P| [4 * x + y, x + z, y + z].map(|v| v * ((1 << 27) - 128));
    // The affine map preserves intersections and barycentric signs.
    // The first interval shares both endpoints, the second only overlaps.
    for (lo, hi) in [(0, 2), (-1, 1)] {
        let b = [[1, lo, -1], [1, lo, 1], [1, 2 * hi - lo, 1]];
        for (p, q) in [(a, b), (b, a)] {
            for x in PERM {
                for y in PERM {
                    cases.push(Case {
                        a: x.map(|i| tilted(p[i])),
                        b: y.map(|i| tilted(q[i])),
                        units: [149; 3],
                    });
                }
            }
        }
    }
    let l = (1 << 30) - 256;
    let a = [[-l, -l, -l], [l, -l, l], [0, l, 0]];
    let b = [[-l, 0, l / 2], [l, 0, -l], [0, -l, 3 * l / 4]];
    for (p, q) in [(a, b), (b, a)] {
        for x in PERM {
            for y in PERM {
                cases.push(Case {
                    a: x.map(|i| p[i]),
                    b: y.map(|i| q[i]),
                    units: [149; 3],
                });
            }
        }
    }
    let end = cases.len();
    let mut rows = Vec::new();
    for case in &cases {
        case.pack(&mut rows);
    }
    let expected = run("check", &rows, cases.len(), 148);
    let strict = run_with(
        "check",
        &rows[first * 28..end * 28],
        end - first,
        148,
        &[
            "bench_keep_planes",
            "bench_cross_table",
            "bench_strict_only",
        ],
    );
    assert!(strict == expected[first * 148..end * 148]);
    for (index, row) in strict
        .as_chunks::<148>()
        .0
        .iter()
        .enumerate()
        .skip(high - first)
    {
        assert_eq!(&row[..3], &[3, 2, 0], "large strict pair {}", first + index);
        if index < high - first + 72 {
            for v in row[4..52].as_chunks::<24>().0 {
                assert_eq!((v[16].count_ones(), v[17].count_ones()), (2, 2));
            }
        }
    }
    eprintln!(
        "{} triangle pairs, {} strict crossings or misses",
        cases.len(),
        end - first
    );
    assert!(
        strict
            .as_chunks::<148>()
            .0
            .iter()
            .all(|r| r[0] <= 3 && r[0] > 0)
    );
    for flags in [
        &["bench_keep_planes"][..],
        &["bench_keep_planes", "bench_cross_table"][..],
    ] {
        let actual = run_with("check", &rows, cases.len(), 148, flags);
        for (case, (want, got)) in cases.iter().zip(
            expected
                .as_chunks::<148>()
                .0
                .iter()
                .zip(actual.as_chunks::<148>().0.iter()),
        ) {
            assert_eq!(got, want, "{case:?} {flags:?}");
        }
    }
}

#[test]
#[ignore = "strict Metal, full-grid i128 signs and cutoff selection"]
fn local_spans() {
    let mut cases = Vec::new();
    let mut state = 731_977u64;
    for n in [
        1i128,
        (1 << 19) - 1,
        1 << 19,
        (1 << 19) + 1,
        (1 << 20) - 1,
        1 << 20,
        (1 << 20) + 1,
        (1 << 30) - 1,
        i32::MAX as i128,
    ] {
        for offset in [i32::MIN as i128, -(n / 2), i32::MAX as i128 - n] {
            let shift = |points: [P; 4]| points.map(|p| p.map(|v| v + offset));
            for v in [
                [[0; 3], [n, n, 0], [n, 0, n], [0, n, n]],
                [[0; 3], [n, n, 0], [0, n, n], [n, 0, n]],
                [[0; 3], [n, n, 0], [0, n, 0], [n, 0, 0]],
                [[0; 3], [n, n - 1, 0], [n - 1, (n - 2).max(0), 0], [0, 0, 1]],
            ] {
                cases.push(shift(v));
            }
            for _ in 0..384 {
                let mut v = [[0; 3]; 4];
                for x in v.iter_mut().flatten() {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *x = i128::from(state >> 16) % (n + 1);
                }
                cases.push(shift(v));
            }
        }
    }
    let mut rows = Vec::new();
    for t in &cases {
        for p in t {
            rows.extend(p.map(|v| i32::try_from(v).unwrap() as u32));
            rows.push(0);
        }
    }
    for bits in [19, 20] {
        let mut flags = vec!["bench_narrow"];
        if bits == 19 {
            flags.push("bench_narrow19");
        }
        let raw = run_with("span_sign", &rows, cases.len(), 4, &flags);
        let mut hits = 0;
        for (points, result) in cases.iter().zip(raw.as_chunks::<4>().0) {
            let [a, b, c, d] = *points;
            let delta = |p: P| [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
            let [x, y, z] = delta(b);
            let [r, s, t] = delta(c);
            let [u, v, w] = delta(d);
            let sign =
                (x * (s * w - t * v) - y * (r * w - t * u) + z * (r * v - s * u)).signum() as i32;
            let small = (0..3).all(|k| {
                let axis = points.map(|p| p[k]);
                axis.iter().max().unwrap() - axis.iter().min().unwrap() < 1 << bits
            });
            hits += usize::from(small);
            assert_eq!(
                result.map(|v| v as i32),
                [sign, sign, i32::from(small), 1],
                "{bits} {points:?}"
            );
        }
        println!("SPAN_SIGNS,{bits},{hits},{}", cases.len());
        for pair in [false, true] {
            if pair {
                flags.push("bench_narrow_pair");
            }
            let mut triangles = Vec::new();
            let cases = suite();
            for case in &cases {
                case.pack(&mut triangles);
            }
            let expected = run("check", &triangles, cases.len(), 148);
            let actual = run_with("check", &triangles, cases.len(), 148, &flags);
            assert!(expected == actual, "{flags:?}");
        }
    }
}
