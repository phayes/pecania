//! Exact triangle contact on stored f32 inputs. The CPU oracle uses
//! separating axes, independent of the GPU's exact interval and ray tests.
#[path = "../examples/support/workgroup.rs"]
#[allow(dead_code, unused_imports)]
mod app;
use mopmesh::workgroup::PreparedReport;
use mopmesh::workgroup::{
    Batch, ContactReport, ContactStatus, MeshInput,
    gpu::{Preparation, SetupError},
};

type P = [i128; 3];
type Tri = [P; 3];

fn sub(a: P, b: P) -> P {
    std::array::from_fn(|i| a[i] - b[i])
}
fn cross([x, y, z]: P, [a, b, c]: P) -> P {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}
fn dot([x, y, z]: P, [a, b, c]: P) -> i128 {
    x * a + y * b + z * c
}
fn edges(t: Tri) -> Tri {
    std::array::from_fn(|i| sub(t[(i + 1) % 3], t[i]))
}
fn normal(t: Tri) -> P {
    cross(sub(t[1], t[0]), sub(t[2], t[0]))
}

fn intersects(a: Tri, b: Tri) -> bool {
    let separated = |axis: P| {
        let mut x = a.map(|p| dot(p, axis));
        let mut y = b.map(|p| dot(p, axis));
        x.sort();
        y.sort();
        x[2] < y[0] || y[2] < x[0]
    };
    let (u, v) = (normal(a), normal(b));
    // A collapsed first or second triangle represents the opposite
    // segment in a shared-corner test. The other normal is still valid.
    assert!(u != [0; 3] || v != [0; 3]);
    if separated(u) || separated(v) {
        return false;
    }
    // Include in-plane edge normals in case the faces are coplanar.
    for e in edges(a).into_iter().chain(edges(b)) {
        if separated(cross(u, e)) || separated(cross(v, e)) {
            return false;
        }
    }
    for e in edges(a) {
        for f in edges(b) {
            if separated(cross(e, f)) {
                return false;
            }
        }
    }
    true
}

fn independent(a: Tri, b: Tri) -> u32 {
    assert_ne!(normal(a), [0; 3]);
    assert_ne!(normal(b), [0; 3]);
    if !intersects(a, b) {
        1
    } else if b.iter().all(|p| dot(normal(a), sub(*p, a[0])) == 0) {
        4
    } else {
        3
    }
}

fn next(seed: &mut u32) -> i128 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    i128::from((*seed >> 12) % 15) - 7
}

fn random_face(seed: &mut u32, flat: bool) -> Tri {
    loop {
        let p =
            std::array::from_fn(|_| [next(seed), next(seed), if flat { 0 } else { next(seed) }]);
        if normal(p) != [0; 3] {
            return p;
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn contact_matches_integer_sat_and_shared_feature_rules() {
    let (device, queue) = app::device();
    let shader = app::shader_from(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
        "flat_contact",
    );
    let module = device.create_shader_module(mopmesh::wgpu::ShaderModuleDescriptor {
        label: Some("exact contact"),
        source: mopmesh::wgpu::ShaderSource::Wgsl(shader.into()),
    });
    let kernel = app::Kernel::new(&device, &module, "check", None);
    let mut rows = Vec::new();
    let mut expected = Vec::new();
    let mut add = |a: Tri,
                   b: Tri,
                   ids: [u32; 3],
                   other: [u32; 3],
                   same: u32,
                   scale: [f32; 3],
                   refuse: bool| {
        // Exercise the original labels and the verifier's relabeling
        // in both directions, including the inverse shared-key map.
        let local = [0, 1, 2];
        let remap = |left: [u32; 3], right: [u32; 3]| {
            std::array::from_fn(|j| {
                left.iter().position(|&id| id == right[j]).unwrap_or(3 + j) as u32
            })
        };
        let answer = if refuse {
            [5, 5]
        } else {
            [independent(a, b), same]
        };
        for pair in [
            [(a, ids), (b, other)],
            [(a, local), (b, remap(ids, other))],
            [(b, local), (a, remap(other, ids))],
        ] {
            for (t, vs) in pair {
                for (p, id) in t.into_iter().zip(vs) {
                    let mut row = [0; 4];
                    for j in 0..3 {
                        row[j] = (p[j] as f32 * scale[j]).to_bits();
                    }
                    row[3] = id;
                    rows.push(row);
                }
            }
            expected.push(answer);
        }
    };
    let mut seed = 512;
    for i in 0..1500 {
        let a = random_face(&mut seed, i % 3 == 0);
        let b = random_face(&mut seed, i % 3 == 0);
        let scale = [2f32.powi(i % 29 - 14); 3];
        add(a, b, [0, 1, 2], [3, 4, 5], independent(a, b), scale, false);
    }
    let a = [[0, 0, 0], [6, 0, 0], [0, 6, 0]];
    let perms = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for (b, ids, answer) in [
        ([a[0], a[1], [0, 2, 0]], [0, 1, 3], 4),
        ([a[0], a[1], [0, -2, 0]], [0, 1, 3], 2),
        ([a[0], a[1], [0, 2, 1]], [0, 1, 3], 2),
        ([a[0], [-1, 0, 0], [0, -2, 0]], [0, 3, 4], 2),
        ([a[0], [1, 0, 0], [0, 2, 0]], [0, 3, 4], 4),
        ([a[0], [1, 1, 1], [1, 1, -1]], [0, 3, 4], 3),
        ([a[0], [-1, 1, 1], [-1, 1, -1]], [0, 3, 4], 2),
        ([a[0], [7, 0, 0], [1, 0, 1]], [0, 3, 4], 3),
        (a, [0, 1, 2], 4),
        (a, [3, 4, 5], 4),
        ([a[0], a[1], [0, -2, 0]], [3, 4, 5], 4),
        ([a[0], [-1, 0, 0], [0, -2, 0]], [3, 4, 5], 4),
        ([[3, 3, 0], [3, 3, 1], [4, 4, 1]], [3, 4, 5], 3),
    ] {
        for p in perms {
            for q in perms {
                let u = p.map(|i| a[i]);
                let v = q.map(|i| b[i]);
                let x = p.map(|i| i as u32);
                let y = q.map(|i| ids[i]);
                add(u, v, x, y, answer, [1.; 3], false);
                add(v, u, y, x, answer, [0.5, 2., 1.], false);
            }
        }
    }
    // Enumerate the plane-side triples of two triangles on intersecting
    // coordinate planes, including zero endpoints and whole edges.
    let triples = (0..27)
        .map(|i| [i % 3 - 1, (i / 3) % 3 - 1, i / 9 - 1].map(i128::from))
        .filter(|s| *s != [0; 3])
        .map(|[a, b, c]| [a, 2 * b, c])
        .collect::<Vec<_>>();
    for s in &triples {
        let a = [[-2, s[0], 0], [0, s[1], 0], [3, s[2], 0]];
        assert_ne!(normal(a), [0; 3]);
        for t in &triples {
            for h in [-5, -2, 0, 2, 5] {
                let b = [[h - 2, 0, t[0]], [h, 0, t[1]], [h + 3, 0, t[2]]];
                assert_ne!(normal(b), [0; 3]);
                add(
                    a,
                    b,
                    [0, 1, 2],
                    [3, 4, 5],
                    independent(a, b),
                    [0.25, 1., 2.],
                    false,
                );
            }
        }
    }
    // A common point other than the apex must reach at least one
    // opposite segment. Use independent integer SAT, including parallel
    // and antipodal boundary rays and both argument orders.
    for i in 0..4096 {
        let flat = i % 3 == 0;
        let a = random_face(&mut seed, flat);
        let mut b = random_face(&mut seed, flat);
        b[0] = a[0];
        if i % 5 == 0 {
            let direction = sub(a[1], a[0]);
            let multiple = if i % 2 == 0 { 2 } else { -2 };
            b[1] = std::array::from_fn(|k| a[0][k] + multiple * direction[k]);
        }
        if normal(b) == [0; 3] {
            continue;
        }
        let extra = intersects([a[1], a[2], a[1]], b) || intersects(a, [b[1], b[2], b[1]]);
        let actual = if extra { independent(a, b) } else { 2 };
        let p = perms[i % 6];
        let q = perms[(i / 6) % 6];
        let x = p.map(|k| k as u32);
        let y = q.map(|k| [0, 3, 4][k]);
        add(
            p.map(|k| a[k]),
            q.map(|k| b[k]),
            x,
            y,
            actual,
            [1., 2., 0.5],
            false,
        );
    }
    // Degeneracy, conflicting common IDs and a translated unit grid.
    add(a, [a[0]; 3], [0, 1, 2], [3, 4, 5], 5, [1.; 3], true);
    add(
        a,
        [a[1], a[0], a[2]],
        [0, 1, 2],
        [0, 1, 2],
        5,
        [1.; 3],
        false,
    );
    let shift = |t: Tri| t.map(|p| p.map(|x| x + 8_388_640));
    add(
        shift(a),
        shift([a[1], a[0], [0, -1, 0]]),
        [0, 1, 2],
        [1, 0, 3],
        2,
        [1.; 3],
        false,
    );
    // Use the whole signed positive range. The 32-bit case must
    // refuse without rounding the point onto the plane.
    for (k, refused) in [(29, false), (30, false), (31, true)] {
        let u = [[0, 0, 0], [1i128 << k, 0, 0], [0, 1i128 << k, 0]];
        let v = [[1, 0, 0], [2, 1, 0], [1, 1, 0]];
        add(u, v, [0, 1, 2], [3, 4, 5], 4, [0.5; 3], refused);
    }
    // One representable step either side of the slanted edge.
    let h = 1i128 << 24;
    for x in [h - 1, h, h + 2] {
        let u = [[0, 0, 0], [2 * h, 0, 0], [0, 2 * h, 0]];
        let v = [[x, h, 0], [2 * h, h, 0], [x, 2 * h, 0]];
        add(
            u,
            v,
            [0, 1, 2],
            [3, 4, 5],
            if x <= h { 4 } else { 1 },
            [2f32.powi(-25); 3],
            false,
        );
    }
    let input = app::storage(&device, "pair rows", &rows);
    let out = app::storage(&device, "results", &vec![[0u32; 2]; expected.len()]);
    let pass = kernel.bind(&[(0, &input), (1, &out)]);
    let mut e = device.create_command_encoder(&Default::default());
    pass.encode(&mut e, (expected.len() as u32).div_ceil(64));
    let words = app::finish(&device, &queue, e, &[&out]);
    let control = app::shader_features(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
        "flat_contact",
        &["bench_segment_contacts"],
    );
    let module = device.create_shader_module(mopmesh::wgpu::ShaderModuleDescriptor {
        label: Some("segment reference"),
        source: mopmesh::wgpu::ShaderSource::Wgsl(control.into()),
    });
    let reference = app::Kernel::new(&device, &module, "check", None);
    let mut e = device.create_command_encoder(&Default::default());
    e.clear_buffer(&out, 0, None);
    reference
        .bind(&[(0, &input), (1, &out)])
        .encode(&mut e, (expected.len() as u32).div_ceil(64));
    let segments = app::finish(&device, &queue, e, &[&out]);
    for (i, (got, want)) in words
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .zip(expected)
        .enumerate()
    {
        assert_eq!(got, want, "pair {i}, rows {:?}", &rows[i * 6..i * 6 + 6]);
        assert_eq!(segments[2 * i..2 * i + 2], want, "reference pair {i}");
    }
}

#[test]
fn refuse_invalid_witnesses() {
    let mut r = [1u32, 1, 65536, 1, 1, 0, 0, 0xfffeffff, u32::MAX, u32::MAX];
    let parse = |row: &[u32; 10]| ContactReport::from_bytes(bytemuck::cast_slice(row));
    assert_eq!(parse(&r).unwrap().first_contact, Some([65534, 65535]));
    r[7] = 0;
    assert!(parse(&r).is_none());
    r[7] = 1;
    r[2] = 1;
    assert!(parse(&r).is_none());
    r[2] = 3;
    r[6] = 1;
    r[9] = 0;
    assert!(parse(&r).is_none());
    r[9] = 2;
    assert_eq!(parse(&r).unwrap().first_skipped, Some(2));
    r[0] = 2;
    assert!(parse(&r).is_none());
    let max = u32::MAX;
    let limit = [3, 1, 0, 0, 0, 0, 0, max, max, max];
    assert_eq!(parse(&limit).unwrap().status, ContactStatus::TooManyFaces);
    let mut budget = [4, 1, 0, 0, 0, 0, 0, max, max, max];
    assert_eq!(parse(&budget).unwrap().status, ContactStatus::Budget);
    budget[1] = 0;
    assert!(parse(&budget).is_none());
}

#[test]
fn exhausted_capture_cannot_reuse_the_last_clean_result() {
    let max = u32::MAX;
    let r = [1, max, 1, 0, 0, 0, 0, max, max, max];
    let clean = ContactReport::from_bytes(bytemuck::cast_slice(&r)).unwrap();
    let slot = [1, 0, 1, 1, 1, 1, 0, 3, 1, 1, 0, 0, 1, max, 7, 1];
    let last = PreparedReport::from_bytes(bytemuck::cast_slice(&slot)).unwrap();
    assert!(clean.contact_free(last));
    let mut slot = [0u32; 16];
    slot[13] = max;
    slot[15] = 7;
    let expired = PreparedReport::from_bytes(bytemuck::cast_slice(&slot)).unwrap();
    assert!(!clean.contact_free(expired));
}

fn boxes_meet(a: Tri, b: Tri) -> bool {
    (0..3).all(|k| {
        let x = a.map(|p| p[k]);
        let y = b.map(|p| p[k]);
        x.iter().max() >= y.iter().min() && y.iter().max() >= x.iter().min()
    })
}

#[test]
#[ignore = "requires a GPU adapter"]
fn check_every_unordered_pair_and_isolate_bad_slots() {
    let (device, queue) = app::device();
    let mut seed = 43;
    let soup = (0..97)
        .map(|i| random_face(&mut seed, i % 4 == 1))
        .collect::<Vec<_>>();
    let faces = (0..soup.len() as u32)
        .map(|i| [i * 3, i * 3 + 1, i * 3 + 2])
        .collect::<Vec<_>>();
    let adjacent = [[0, 1, 2], [2, 1, 3]];
    let pair = &faces[..2];
    let tetra = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
    let pierced = [tetra[0], tetra[1], tetra[2], tetra[3], [4, 5, 6]];
    let inputs = [
        MeshInput::new(4, &adjacent),
        MeshInput::new(4, &adjacent),
        MeshInput::new(3 * soup.len() as u32, &faces),
        MeshInput::new(6, pair),
        MeshInput::new(6, pair),
        MeshInput::new(0, &[]),
        MeshInput::new(6, pair),
        MeshInput::new(4, &tetra),
        MeshInput::new(7, &pierced),
    ];
    let gpu = Batch::build(&inputs).unwrap().upload(&device).unwrap();
    let a = [0f32; 4];
    let b = [1., 0., 0., 0.];
    let c = [0., 1., 0., 0.];
    let mut xyz = vec![a, b, c, [1., 1., 0., 0.], a, b, c, [0.25, 0.25, 0., 0.]];
    xyz.extend(
        soup.iter()
            .flatten()
            .map(|&[x, y, z]| [x as f32, y as f32, z as f32, 0.]),
    );
    xyz.extend([
        a,
        b,
        c,
        a,
        a,
        c, // skipped face
        a,
        b,
        c,
        [2f32.powi(-31), 0., 0., 0.],
        b,
        c, // unresolved pair
        a,
        b,
        c,
        a,
        b,
        [f32::NAN; 4],
        a,
        b,
        c,
        [0., 0., 1., 0.],
        a,
        b,
        c,
        [0., 0., 1., 0.],
        [0.25, 0.25, -1., 0.],
        [0.25, 0.25, 0.25, 0.],
        [0.5, 0.25, 0.25, 0.],
    ]);
    let data = app::storage(&device, "sources", &xyz);
    let pos = gpu.positions(&data).unwrap();
    let base = Preparation::new(100);
    for plan in [base.with_features(), base.with_index()] {
        let surface = gpu.prepare_surface(&pos, plan).unwrap();
        assert!(matches!(
            surface.self_contacts(),
            Err(SetupError::MissingPreparedCapabilities)
        ));
    }
    let surface = gpu
        .prepare_surface(&pos, base.with_features().with_refit())
        .unwrap();
    let check = surface.self_contacts().unwrap();
    let short = surface.self_contacts_with_budget(1, u32::MAX).unwrap();
    let no_visits = surface.self_contacts_with_budget(u32::MAX, 0).unwrap();
    let mut tested = 0;
    let mut contacts = Vec::new();
    for (i, &t) in soup.iter().enumerate() {
        for (j, &u) in soup.iter().enumerate().skip(i + 1) {
            tested += u32::from(boxes_meet(t, u));
            if intersects(t, u) {
                contacts.push([i as u32, j as u32]);
            }
        }
    }
    for epoch in 1..=2 {
        if epoch == 2 {
            queue.write_buffer(&data, 7 * 16, bytemuck::cast_slice(&[1f32, 1.]));
        }
        let mut e = device.create_command_encoder(&Default::default());
        pos.mark_written(&mut e);
        surface.encode(&mut e);
        short.encode(&mut e);
        no_visits.encode(&mut e);
        check.encode(&mut e);
        let words = app::finish(
            &device,
            &queue,
            e,
            &[
                surface.descriptors(),
                check.reports(),
                short.reports(),
                no_visits.reports(),
            ],
        );
        let (snapshots, reports) = words.split_at(16 * inputs.len());
        let live = bytemuck::cast_slice(snapshots)
            .as_chunks::<{ PreparedReport::BYTES }>()
            .0
            .iter()
            .map(|row| PreparedReport::from_bytes(row).unwrap())
            .collect::<Vec<_>>();
        let r = bytemuck::cast_slice(reports)
            .as_chunks::<{ ContactReport::BYTES }>()
            .0
            .iter()
            .map(|row| ContactReport::from_bytes(row).unwrap())
            .collect::<Vec<_>>();
        assert!(r.iter().all(|x| x.epoch == epoch));
        let (r, budgets) = r.split_at(inputs.len());
        let (limited, none) = budgets.split_at(inputs.len());
        assert_eq!(limited[0], r[0]);
        assert_eq!(limited[2].status, ContactStatus::Budget);
        assert_eq!(limited[2].tested, 0);
        assert_eq!(none[0].status, ContactStatus::Budget);
        assert_eq!(none[5], r[5]);
        assert_eq!(r[0].tested, 1);
        assert!(r[0].contact_free(live[0]));
        assert!(!r[0].contact_free(PreparedReport {
            epoch: epoch + 1,
            ..live[0]
        }));
        assert_eq!(r[1].first_contact, (epoch == 1).then_some([0, 1]));
        assert_eq!(r[1].contact_free(live[1]), epoch == 2);
        assert_eq!(r[2].tested, tested);
        assert_eq!(r[2].unresolved, 0);
        assert_eq!(r[2].contacts as usize, contacts.len());
        assert_eq!(r[2].first_contact, contacts.first().copied());
        assert_eq!(r[3].first_skipped, Some(1));
        assert_eq!(r[4].first_unresolved, Some([0, 1]));
        assert_eq!(r[5].status, ContactStatus::Checked);
        assert_eq!(r[5].faces, 0);
        assert_eq!(r[6].status, ContactStatus::Unavailable);
        assert!(r[7].contact_free(live[7]));
        assert_eq!(r[7].tested, 6);
        assert_eq!(r[8].first_contact, Some([0, 4]));
        assert!(
            r[2..7]
                .iter()
                .zip(&live[2..])
                .all(|(x, &d)| !x.contact_free(d))
        );
    }
}
