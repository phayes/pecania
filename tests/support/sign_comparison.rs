use super::{Shape, app, cube_distance, elbow, elbow_distance, octa_distance};
use mopmesh::workgroup::{Batch, DistanceHit, DistanceJob, Region, gpu::Preparation};

#[test]
#[ignore = "requires a GPU adapter"]
fn downstream_pseudonormal_comparison() {
    let (device, queue) = app::device();
    let module = device.create_shader_module(mopmesh::wgpu::ShaderModuleDescriptor {
        label: Some("angular sign comparison"),
        source: mopmesh::wgpu::ShaderSource::Wgsl(app::shader("workgroup_sign_comparison").into()),
    });
    let kernel = app::Kernel::new(&device, &module, "compare_signs", None);
    let cube = Shape::default().cube([0.; 3], 4., false);
    let shapes = [
        cube.clone(),
        cube.cube([0.; 3], 2., true),
        elbow(),
        Shape::default().octa(4., false).octa(2., true),
    ];
    let gpu = Batch::build(&shapes.iter().map(Shape::input).collect::<Vec<_>>())
        .unwrap()
        .upload(&device)
        .unwrap();
    let xyz = shapes
        .iter()
        .flat_map(|s| s.xyz.iter().copied())
        .collect::<Vec<_>>();
    let positions = gpu
        .positions(&app::storage(&device, "points", &xyz))
        .unwrap();
    let solid = gpu
        .prepare_geometry(&positions, Preparation::new(24))
        .unwrap()
        .validate_solid()
        .unwrap();
    let surface = solid.surface();
    let mut jobs = Vec::new();
    let mut oracle = Vec::new();
    for x in -6..=5 {
        for y in -6..=5 {
            for z in -6..=5 {
                let p = [x, y, z].map(|k| k as f32 + 0.25);
                let outer = cube_distance(p, [0.; 3], 4.);
                let cavity = outer.max(-cube_distance(p, [0.; 3], 2.));
                let q = p.map(|v| v * 0.5 + 1.);
                let nested = octa_distance(p, 4.).max(-octa_distance(p, 2.));
                for (m, v, d) in [
                    (0, p, outer),
                    (1, p, cavity),
                    (2, q, elbow_distance(q)),
                    (3, p, nested),
                ] {
                    jobs.push(DistanceJob::new(m, 1, v).words());
                    oracle.push(d);
                }
            }
        }
    }
    let n = jobs.len();
    jobs.extend([
        DistanceJob::new(0, 1, [4.; 3]).words(),
        DistanceJob::new(0, 2, [0.; 3]).words(),
    ]);
    let work = app::storage(&device, "distance jobs", &jobs);
    let out = app::storage(&device, "comparison", &vec![[0u32; 12]; jobs.len()]);
    let run = kernel.bind(&[
        (0, surface.descriptors()),
        (1, surface.triangles()),
        (2, surface.nodes()),
        (3, solid.reports()),
        (4, surface.features().unwrap()),
        (5, &work),
        (6, &out),
    ]);
    let mut e = device.create_command_encoder(&Default::default());
    positions.mark_written(&mut e);
    solid.encode_capture(&mut e);
    solid.encode_validation(&mut e);
    run.encode(&mut e, (jobs.len() as u32).div_ceil(64));
    let data = app::finish(&device, &queue, e, &[&out]);
    let rows = data.as_chunks::<12>().0;
    let mut counts = [0; 3];
    let mut skipped = 0;
    for (i, (&row, want)) in rows.iter().zip(oracle).enumerate() {
        let check = DistanceHit::from_bytes(bytemuck::cast_slice(&row[..8])).unwrap();
        assert_eq!(
            check.region,
            if want < 0. {
                Region::Inside
            } else {
                Region::Outside
            },
            "sample {i}"
        );
        assert!((check.distance.unwrap() - want).abs() < 2e-5);
        let [sign, corners, incident, bits] = row[8..].try_into().unwrap();
        if sign == 4 {
            skipped += 1;
            continue;
        }
        let cosine = f32::from_bits(bits);
        assert!(cosine.is_finite() && cosine.abs() <= 1.00001);
        assert_eq!(
            sign,
            if want < 0. { 1 } else { 2 },
            "sample {i}, corners {corners}, dot {cosine}"
        );
        match corners {
            1 => assert!(incident >= 3),
            2 => assert_eq!(incident, 2),
            3 => assert_eq!(incident, 1),
            _ => panic!("invalid count {corners}"),
        }
        counts[(corners - 1) as usize] += 1;
    }
    assert_eq!(rows[n][0], 3);
    assert_eq!(rows[n + 1][0], 5);
    assert!(rows[n..].iter().all(|r| r[8] == 4 && r[9..] == [0; 3]));
    assert!(counts.iter().all(|&n| n > 0));
    assert_eq!(skipped, 0);
    println!(
        "pseudonormal predictions by feature [vertex, edge, face] {counts:?}, skipped {skipped}"
    );
}
