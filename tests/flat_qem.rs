//! Compare evaluated quadrics to direct, unexpanded squared residuals.
#[path = "support/classify.rs"]
mod classify;
#[path = "support/device.rs"]
mod device;

type Point = [u32; 4];
type Trial = [Point; 6];

fn plane(a: Point, b: Point, c: Point, x: Point) -> Option<i128> {
    if [a, b, c].iter().any(|p| p[..3].iter().any(|&v| v > 127)) {
        return None;
    }
    let diff = |p: Point| [0, 1, 2].map(|i| p[i] as i128 - a[i] as i128);
    let [i, j, k] = diff(b);
    let [l, m, n] = diff(c);
    let [u, v, w] = diff(x);
    let normal = [j * n - k * m, k * l - i * n, i * m - j * l];
    if normal == [0; 3] {
        return None;
    }
    Some((u * normal[0] + v * normal[1] + w * normal[2]).pow(2))
}

fn cost([a, b, c, d, x, [planes, vertices, weight, _]]: Trial) -> Option<i128> {
    let valid = |s: Point| s[..3].iter().all(|&v| v <= 127) && s[3] <= 255;
    if !valid(x) || planes > 12288 || vertices > 8192 || weight > 65535 {
        return None;
    }
    let mut total = 0;
    for (origin, count) in [(a, planes / 3), (d, planes - planes / 3)] {
        if count != 0 {
            total += plane(origin, b, c, x)? * count as i128;
        }
    }
    for (origin, count) in [(a, vertices / 2), (d, vertices - vertices / 2)] {
        if count == 0 {
            continue;
        }
        if !valid(origin) {
            return None;
        }
        let delta = origin[3] as i128 - x[3] as i128;
        total += weight as i128 * count as i128 * delta.pow(2);
    }
    assert!((0..=i64::MAX as i128).contains(&total));
    Some(total)
}

#[test]
fn every_partial_quadric_sum_fits_signed_64_bits() {
    // Compute the proof from the limits actually exported by the shader.
    let limit = |name: &str| -> i128 {
        let prefix = format!("public const MAX_QEM_{name} = ");
        include_str!("../shaders/workgroup/qem.wesl")
            .lines()
            .find_map(|s| s.trim().strip_prefix(&prefix))
            .and_then(|s| s.strip_suffix("u;"))
            .unwrap_or_else(|| panic!("missing limit {name}"))
            .parse()
            .unwrap()
    };
    let r = limit("COORD");
    let geometry = limit("PLANES") * (12 * r.pow(3)).pow(2);
    let scalar = limit("VERTICES") * 4 * limit("SCALAR").pow(2);
    assert!(scalar <= i32::MAX as i128);
    assert!(geometry + limit("WEIGHT") * scalar <= i64::MAX as i128);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn exact_quadrics_match_independent_plane_and_colour_residuals() {
    let unit = [
        [0; 4],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0; 4],
        [64, 0, 0, 128],
        [16, 4, 65535, u32::MAX],
    ];
    assert_eq!(cost(unit), Some(1i128 << 32));
    // 65535 * (255² + 2 * 16²) = 2^32 - 1.
    let mut limit = unit;
    limit[0][3] = 255;
    limit[3][3] = 16;
    limit[4] = [0; 4];
    limit[5] = [0, 3, 65535, u32::MAX];
    assert_eq!(cost(limit), Some(u32::MAX as i128));
    let mut trials = vec![unit, limit];
    limit[5][3] -= 1;
    trials.push(limit);
    // Opposite windings on the same triangle must contribute the same
    // positive square. These four corners give determinant 2 * 127³.
    let corners = [
        [0, 0, 0, 0],
        [0, 127, 127, 0],
        [127, 0, 127, 0],
        [0, 0, 0, 0],
        [127, 127, 0, 0],
        [12288, 8192, 0, u32::MAX],
    ];
    assert_eq!(cost(corners), Some(12288 * (2 * 127i128.pow(3)).pow(2)));
    trials.push(corners);
    let mut invalid_first = corners;
    invalid_first[0][1] = 128;
    trials.push(invalid_first);
    for counts in [
        [0, 0, 0, 0],
        [1, 0, 0, 4095],
        [1, 0, 0, 4096],
        [0, 1, 1, 16384],
        [12288, 8192, 65535, 0],
        [12289, 1, 1, 0],
        [1, 8193, 1, 0],
        [1, 1, 65536, 0],
        [u32::MAX, 1, 1, 0],
        [1, u32::MAX, 1, 0],
    ] {
        let mut t = unit;
        t[5] = counts;
        trials.push(t);
    }
    for (i, j, value) in [
        (0, 0, 128),
        (1, 2, u32::MAX),
        (3, 3, 256),
        (4, 2, 128),
        (4, 3, 256),
        (2, 2, 0),
    ] {
        let mut t = unit;
        t[i][j] = value;
        trials.push(t);
    }
    let extreme = [
        [127, 127, 127, 255],
        [0, 127, 0, 0],
        [0, 0, 127, 0],
        [127, 127, 127, 255],
        [127, 127, 127, 255],
        [12288, 8192, 65535, 0],
    ];
    assert_eq!(cost(extreme), Some(0)); // cancellation at large coordinates
    trials.push(extreme);
    let mut opposite = extreme;
    opposite[4] = [0; 4];
    trials.push(opposite);
    let mut seed = 0x33217465u32;
    let mut roll = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed >> 8
    };
    for i in 0..4096 {
        let mut t = [[0u32; 4]; 6];
        let r = if i % 2 == 0 { 128 } else { 9 };
        for p in &mut t[..5] {
            *p = [roll() % r, roll() % r, roll() % r, roll() % 256];
        }
        t[5] = if i % 2 == 0 {
            [roll() % 12289, roll() % 8193, roll() % 65536, u32::MAX]
        } else {
            [roll() % 40, roll() % 30, roll() % 128, 0]
        };
        if let Some(value) = cost(t).and_then(|v| u32::try_from(v).ok()) {
            t[5][3] = value;
            trials.push(t);
            t[5][3] = value.saturating_sub(1);
        }
        trials.push(t);
    }
    let gpu = classify::run::<4>("flat_qem", &trials);
    let mut categories = [0u32; 4];
    for (i, (&trial, &actual)) in trials.iter().zip(&gpu).enumerate() {
        let expected = if let Some(value) = cost(trial) {
            let fits = value <= trial[5][3] as i128;
            categories[if fits {
                0
            } else if value <= u32::MAX as i128 {
                1
            } else {
                2
            }] += 1;
            [value as u32, (value >> 32) as u32, u32::from(fits), 1]
        } else {
            categories[3] += 1;
            [u32::MAX, u32::MAX, 0, 1]
        };
        assert_eq!(actual, expected, "case {i}: {trial:?}");
    }
    assert!(categories.iter().all(|&n| n > 0));
    println!(
        "{} cost evaluations, by outcome {categories:?}",
        trials.len()
    );
}
