//! Compare Nibe-backed local flip decisions to an i128 determinant.
//! Inputs are in projected grid coordinates. No elevation is consulted.
#[path = "support/device.rs"]
mod device;
use wgpu::util::DeviceExt;

type Point = [i32; 2];
type Case = [Point; 4];

fn reference([a, b, c, d]: Case) -> [u32; 2] {
    for axis in 0..2 {
        let v = [a, b, c, d].map(|p| i64::from(p[axis]));
        if v.iter().max().unwrap() - v.iter().min().unwrap() > i64::from(i32::MAX) {
            return [0, 0];
        }
    }
    let diff = |u: Point, v: Point| {
        [
            i128::from(u[0]) - i128::from(v[0]),
            i128::from(u[1]) - i128::from(v[1]),
        ]
    };
    let cross = |p: [i128; 2], q: [i128; 2]| p[0] * q[1] - p[1] * q[0];
    let orient = |u: Point, v: Point, w: Point| cross(diff(v, u), diff(w, u)).signum();
    let abc = orient(a, b, c);
    let bad = orient(b, a, d);
    if abc == 0 || bad == 0 {
        return [1, 0];
    }
    if abc != bad {
        return [2, 0];
    }
    // The old endpoints must be strictly on opposite sides of c-d.
    if orient(c, d, a) * orient(c, d, b) != -1 {
        return [3, 0];
    }

    // Laplace expansion after translation by d. A 2x2 minor is twice
    // the area of a triangle in a square of side S, hence at most S².
    // Three terms of magnitude <= 2*S^4 fit in i128 when S < 2^31.
    let [u, v, w] = [a, b, c].map(|p| diff(p, d));
    let lift = |p: [i128; 2]| p[0] * p[0] + p[1] * p[1];
    let det = lift(u) * cross(v, w) - lift(v) * cross(u, w) + lift(w) * cross(u, v);
    // Also expand the original 4x4 determinant down its squared-norm
    // column. Each absolute lift is <= 2^63, each minor < 2^62.
    let norm = |p: Point| lift(p.map(i128::from));
    let minor = |p, q, r| cross(diff(q, p), diff(r, p));
    let absolute = norm(a) * minor(b, c, d) - norm(b) * minor(a, c, d) + norm(c) * minor(a, b, d)
        - norm(d) * minor(a, b, c);
    assert_eq!(absolute, det);
    match (abc * det).cmp(&0) {
        std::cmp::Ordering::Greater => [5, 1],
        std::cmp::Ordering::Less => [4, 0],
        std::cmp::Ordering::Equal => [6, u32::from(c.min(d) < a.min(b))],
    }
}

fn corpus() -> Vec<Case> {
    let lo = i32::MIN;
    let hi = i32::MAX;
    let mut input = Vec::new();
    let mut add = |[a, b, c, d]: Case| {
        input.extend([[a, b, c, d], [b, a, d, c], [a, b, d, c], [b, a, c, d]]);
    };
    for case in [
        [[0, 0], [1, 1], [0, 1], [1, 0]], // both diagonals on the same circle
        [[1, 0], [0, 1], [0, 0], [1, 1]],
        [[0, 0], [2, 0], [1, 1], [1, 0]],  // collinear
        [[0, 0], [2, 0], [1, 1], [1, 1]],  // fold
        [[0, 0], [2, 0], [3, 1], [3, -1]], // concave
        [[0, 0], [2, 0], [2, 1], [2, -1]], // zero-area prospective face
        [[0, 0], [hi, hi - 1], [hi - 1, hi - 2], [1, 1]], // determinants +1, -1
        [[lo, lo], [-1, -1], [lo, -1], [-1, lo]],
        [[0, 0], [hi, hi], [0, hi], [hi, 1]], // one unit inside a huge circle
        [[0, 0], [hi, hi - 1], [0, hi - 1], [hi, hi]],
        [[lo, 0], [0, 1], [-1, 2], [-1, -2]], // span too large by one
        [[lo, lo], [hi, hi], [lo, hi], [hi, lo]],
    ] {
        add(case);
    }
    let mut seed = 0x5a17_293bu32;
    let mut sample = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed as i32) >> 1
    };
    for _ in 0..1024 {
        add(std::array::from_fn(|_| [sample(), sample()]));
    }
    input
}

#[test]
fn ties_prefer_a_geometric_diagonal_and_never_reverse() {
    let mut seen = [false; 7];
    for case @ [a, b, c, d] in corpus() {
        let [status, wanted] = reference(case);
        seen[status as usize] = true;
        if wanted == 1 {
            // Stored c->d has forward child d-b-c, reverse a-d-c.
            assert_eq!(reference([c, d, b, a])[1], 0);
        }
    }
    assert_eq!(seen, [true; 7]);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn grid_flip_matches_wide_integer_reference() {
    let (device, queue) = device::gpu_device();
    let cases = corpus();
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("grid cases"),
        contents: bytemuck::cast_slice(&cases),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("grid decisions"),
        contents: bytemuck::cast_slice(&vec![u32::MAX; 2 * cases.len()]),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let mut resolver = wesl::resolver::StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shaders"
    ));
    for package in mopmesh::shader_packages() {
        resolver.add_package(package);
    }
    let wgsl = wesl::Compiler::default()
        .with_resolver(resolver)
        .compile_module(&"package::flat_grid".parse().unwrap())
        .unwrap()
        .to_string();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("grid"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        module: &module,
        entry_point: Some("classify"),
        layout: None,
        cache: None,
        compilation_options: Default::default(),
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups((cases.len() as u32).div_ceil(64), 1, 1);
    }
    let decisions = device::read_words(&device, &queue, encoder, &output);
    for (&case, &actual) in cases.iter().zip(decisions.as_chunks::<2>().0) {
        assert_eq!(actual, reference(case), "{case:?}");
    }
}
