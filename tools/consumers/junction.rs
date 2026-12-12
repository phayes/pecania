//! A Rust application that follows a cross-patch split with its own WESL.
//! The experimental dependency supplies the grid and the split operation.
use junction_consumer::{Kernel, device, finish, storage, take};
use junction_prototype::device::{Junctions, Midpoint, Outcome, SplitReport};
use mopmesh::wgpu;

fn main() {
    let (device, queue) = device();
    let grid = Junctions::paired();
    let a = grid.request([6, 4], [6, 6], 11).unwrap();
    let b = grid.request([6, 6], [6, 8], 12).unwrap();
    let c = grid.request([18, 4], [18, 6], 13).unwrap();
    assert!(grid.request([2, 2], [22, 12], 14).is_none());
    let requests = [a, b, c];
    let op = grid.prepare(&device, &requests).unwrap().with_midpoints();

    // A separate edit can produce the same numeric vertex ID at the
    // same revision. Neither request tags nor samples may bleed across.
    // Isolate the tag check at the first junction and the edge check
    // at the second. Reusing the tag on a different edge is deliberate.
    let mut branch = requests;
    branch[0].tag += 10;
    branch[1].tag += 10;
    branch[2] = grid.request([18, 6], [18, 8], c.tag).unwrap();
    let other = grid.prepare(&device, &branch).unwrap().with_midpoints();

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("shade published midpoints"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../shade.wgsl").into()),
    });
    let shade = Kernel::new(&device, &shader, "shade", None);
    let mut encoder = device.create_command_encoder(&Default::default());
    op.encode(&mut encoder);
    other.encode(&mut encoder);
    let mut run = |expected: &[_], vertices: &wgpu::Buffer| {
        let input = storage(&device, "input", expected);
        let colors = storage(&device, "color", &[[u32::MAX; 4]; 3]);
        shade
            .bind(&[(0, &colors), (2, vertices), (3, &input), (7, op.reports())])
            .encode(&mut encoder, requests.len() as u32);
        colors
    };
    let colors = run(&requests, op.vertices());
    let stale_request = run(&branch, op.vertices());
    let stale_vertex = run(&requests, other.vertices());
    let words = finish(
        &device,
        &queue,
        encoder,
        &[
            op.reports(),
            op.vertices(),
            other.reports(),
            other.vertices(),
            &colors,
            &stale_request,
            &stale_vertex,
        ],
    );
    let mut data = words.as_slice();
    let results = take::<[u32; SplitReport::WORDS]>(&mut data, 3);
    let vertices = take::<[u32; Midpoint::WORDS]>(&mut data, 3);
    let alternate = take::<[u32; SplitReport::WORDS]>(&mut data, 3);
    let old = take::<[u32; Midpoint::WORDS]>(&mut data, 3);
    let colors = take::<[u32; 4]>(&mut data, 3);
    assert_eq!(data, &[0; 24]);

    let expected = [[6, 5], [6, 7], [18, 5]];
    let mut published = [false; 3];
    for (i, q) in requests.into_iter().enumerate() {
        let report = SplitReport::for_request(q, &results[i]).unwrap();
        assert_eq!(report.revision, Some(1));
        assert!(SplitReport::for_request(branch[i], &results[i]).is_none());
        assert!(report.midpoint(&old[i]).is_none());
        if matches!(report.outcome, Outcome::Contended) {
            assert!(report.midpoint(&vertices[i]).is_none());
            assert_eq!(colors[i], [0; 4]);
            continue;
        }
        let point = report.midpoint(&vertices[i]).unwrap();
        published[i] = true;
        assert_eq!(point.xy, expected[i]);
        assert_eq!(point.copies, 3);
        assert_eq!(point.owner, if i == 2 { 3 } else { 0 });
        let sibling = SplitReport::for_request(branch[i], &alternate[i])
            .unwrap()
            .midpoint(&old[i])
            .unwrap();
        assert_eq!((sibling.revision, sibling.id), (point.revision, point.id));
        assert_eq!(sibling.xy, if i == 2 { [18, 7] } else { expected[i] });
        let [x, y] = point.xy;
        assert_eq!(colors[i], [3 * x, 3 * y, point.owner, 3]);
    }
    assert_ne!(published[0], published[1]);
    assert!(published[2]);
    println!("Read two published midpoints and rejected cross-attempt requests and samples.");
}
