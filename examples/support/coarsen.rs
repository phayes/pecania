//! One round of prioritized endpoint contractions. Rows are local to
//! the input revision. A stale proposal array refuses the whole job.
use super::*;

pub(super) struct Job {
    pub revision: u32,
    /// Priority, tie key, keep second, enabled. Largest key wins.
    pub proposals: Vec<[u32; 4]>,
}

pub(super) fn run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    input: &Scene,
    jobs: &[Job],
    lanes: u32,
) -> (Scene, Vec<[u32; 4]>) {
    assert_eq!(jobs.len(), input.bases.len());
    let mut data = vec![[0; 4]; jobs.len()];
    // Allow three words per row of all three kinds for row maps and
    // substitutions. Place all priority keys and sort buffers afterward.
    let mut scratch = 3 * input.handles.len();
    for (m, job) in jobs.iter().enumerate() {
        let d = input.topology.layout().meshes()[m];
        assert_eq!(job.proposals.len(), d.edge_count as usize);
        data[m] = [
            input.bases[m],
            job.revision,
            u32::try_from(data.len()).unwrap(),
            u32::try_from(scratch).unwrap(),
        ];
        data.extend_from_slice(&job.proposals);
        scratch += 4 * d.edge_count as usize;
    }
    assert!(u32::try_from(scratch).is_ok() && u32::try_from(data.len()).is_ok());
    execute(device, queue, input, &data, lanes, "coarsen", Some(scratch))
}

pub(super) fn demo(device: &wgpu::Device, queue: &wgpu::Queue) {
    let strip = [
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
    ];
    let scene = Scene::new(Batch::build(&[MeshInput::new(8, &strip)]).unwrap());
    let d = scene.topology.layout().meshes()[0];
    let mut proposals = vec![[0; 4]; d.edge_count as usize];
    for (e, row) in proposals.iter_mut().enumerate() {
        let at = d.ev as usize + 2 * e;
        let [a, b] = [scene.topology.words()[at], scene.topology.words()[at + 1]];
        let pair = [a.min(b), a.max(b)];
        if matches!(pair, [0, 1] | [2, 3]) {
            // Remove 0 and 3, keeping adjacent vertices 1 and 2.
            *row = [100, 0, u32::from(b == 1 || b == 2), 1];
        }
    }
    let (_, results) = run(
        device,
        queue,
        &scene,
        &[Job {
            revision: 0,
            proposals,
        }],
        64,
    );
    assert_eq!(results[0], [1, 1, 2, 2]);
    println!("One workgroup contracted two edges of the same connected strip");
}
