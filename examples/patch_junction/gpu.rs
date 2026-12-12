//! Host-supplied contracts for small, fixed junctions. No validation
//! pass can edit the table that defines the intended surface.
use super::*;
use mopmesh::{
    wgpu,
    workgroup::gpu::{GpuBatch, Validator},
};
use reference::Report;
use support::{Kernel, storage, take};
use workgroup::config::WorkgroupConfig;

struct Table {
    surfaces: wgpu::Buffer,
    elements: wgpu::Buffer,
    seen: wgpu::Buffer,
    reports: wgpu::Buffer,
}

impl Table {
    fn upload(device: &wgpu::Device, references: &[Reference], patches: usize) -> Self {
        assert!(!references.is_empty());
        let mut surfaces = vec![];
        let mut elements = vec![];
        let mut start = 0;
        for r in references {
            assert!((1..=32).contains(&r.patches));
            assert_ne!(r.revision, INVALID);
            let [v, e, f] = r.elements.each_ref().map(|table| table.len() as u32);
            surfaces.push([
                [start, r.patches as u32, elements.len() as u32, r.revision],
                [v, e, f, 0],
            ]);
            for item in r.elements.iter().flatten() {
                let [a, b, c] = item.vertices;
                let [x, y, z] = item.edges;
                elements.push([
                    [item.owner, item.copies, item.payload, 0],
                    [a, b, c, 0],
                    [x, y, z, 0],
                ]);
            }
            start += r.patches as u32;
        }
        assert_eq!(start as usize, patches);
        Self {
            surfaces: storage(device, "surface ranges", &surfaces),
            elements: storage(device, "reference elements", &elements),
            seen: storage(device, "replica masks", &vec![INVALID; elements.len()]),
            reports: storage(
                device,
                "surface reports",
                &vec![[INVALID; 2]; surfaces.len()],
            ),
        }
    }
}

#[derive(Default)]
pub struct Conditions<'a> {
    pub altered_words: Option<&'a [u32]>,
    pub skip_local: bool,
    pub scratch: Option<u32>,
}

pub fn inspect(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    snapshot: &Snapshot,
    references: &[Reference],
    lanes: u32,
    conditions: Conditions<'_>,
) -> Vec<Report> {
    let n = references.len();
    let gpu = GpuBatch::upload(device, &snapshot.topology).unwrap();
    let rows = storage(device, "patch identities", &snapshot.rows);
    let table = Table::upload(device, references, gpu.layout().meshes().len());
    let expected_words = conditions
        .altered_words
        .unwrap_or(snapshot.topology.words());
    if let Some(words) = conditions.altered_words {
        // Tests may corrupt a local relation, never the checked layout.
        assert_eq!(words.len(), snapshot.topology.words().len());
        let layout = mopmesh::workgroup::BatchLayout::from_words(words).unwrap();
        assert_eq!(&layout, snapshot.topology.layout());
        queue.write_buffer(gpu.mesh(), 0, bytemuck::cast_slice(words));
    }
    let observed = storage(device, "reader", &vec![[0u32; 4]; n]);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("junction checks"),
        source: wgpu::ShaderSource::Wgsl(support::shader("patch_junction").into()),
    });
    let local = Validator::with_rules(device, lanes, ValidationRules::simplicial())
        .unwrap()
        .for_batch(&gpu)
        .unwrap();
    let cfg =
        WorkgroupConfig::linear(lanes).with_scratch_words(conditions.scratch.unwrap_or(lanes));
    let global = Kernel::new(device, &module, "inspect", Some(cfg)).bind(&[
        (0, gpu.mesh()),
        (1, &rows),
        (2, local.reports()),
        (3, &table.surfaces),
        (4, &table.elements),
        (5, &table.seen),
        (6, &table.reports),
    ]);
    let read = Kernel::new(device, &module, "observe", None).bind(&[
        (0, gpu.mesh()),
        (1, &rows),
        (3, &table.surfaces),
        (6, &table.reports),
        (7, &observed),
    ]);
    let mut encoder = device.create_command_encoder(&Default::default());
    if !conditions.skip_local {
        local.encode(&mut encoder);
    }
    global.encode(&mut encoder, n as u32);
    read.encode(&mut encoder, n as u32);
    let output = support::finish(
        device,
        queue,
        encoder,
        &[&table.reports, &observed, gpu.mesh(), &rows],
    );
    let mut words = output.as_slice();
    let reports = take::<[u32; 2]>(&mut words, n);
    let reads = take::<Row>(&mut words, n);
    assert_eq!(
        take::<u32>(&mut words, expected_words.len()),
        expected_words
    );
    assert_eq!(take::<Row>(&mut words, snapshot.rows.len()), snapshot.rows);
    assert!(words.is_empty());
    let mut start = 0;
    reports
        .into_iter()
        .enumerate()
        .map(|(i, [bits, first])| {
            let report = Report { bits, first };
            let d = gpu.layout().meshes()[start];
            let expected = if report == Report::clean() {
                snapshot.rows[surface::bases(d)[VERTEX]]
            } else {
                [INVALID; 4]
            };
            assert_eq!(reads[i], expected, "reader on surface {i}");
            start += references[i].patches;
            report
        })
        .collect()
}
