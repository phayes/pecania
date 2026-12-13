//! Runner for the read-only topology validator. Each mesh's slot is
//! indexed by dispatch ID even when its descriptor cannot be decoded.

use super::kernel::GpuBatch;
use super::layout::{DESC_WORDS, HEADER_WORDS, INVALID};
use super::packed::{FaultKind, ValidationError, validate_packed};
use super::packed_tests::{faults, samples};
use super::tests::{build, mixed};
use crate::{compute as pipeline, test_support};
use wgpu::util::DeviceExt;
use workgroup::config::WorkgroupConfig;

pub fn wgsl() -> String {
    packaged("validate")
}

pub(super) fn packaged(name: &str) -> String {
    let mut resolver = wesl::resolver::StandardResolver::new(env!("CARGO_MANIFEST_DIR"));
    for package in crate::shader_packages() {
        resolver.add_package(package);
    }
    let mut compiler = wesl::Compiler::default();
    if matches!(
        name,
        "validate"
            | "summary"
            | "faces"
            | "positions"
            | "smooth"
            | "normals"
            | "analysis"
            | "frozen"
            | "relax_start"
            | "relax_step"
            | "surface_capture"
            | "surface_project"
            | "surface_publish"
            | "relax_finish"
            | "simplify_prepare"
            | "simplify_finish"
            | "boundaries"
            | "components"
            | "inspection"
            | "curvature"
    ) {
        compiler.options.features.set("mesh_read_only", true);
    }
    compiler
        .with_resolver(resolver)
        .compile_module(&format!("mopmesh::kernels::{name}").parse().unwrap())
        .unwrap()
        .to_string()
}

#[test]
fn flat_validation_kernel_passes_naga_validation() {
    let source = wgsl();
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
}

use crate::workgroup::{ValidationReport as Report, ValidationStatus};
use ValidationStatus::{
    InsufficientScratch as SCRATCH, InvalidTopology as INVALID_TOPOLOGY, Refused as REFUSED,
    Valid as OK,
};
const KINDS: usize = FaultKind::ALL.len();
const WORDS: usize = Report::WORDS;

fn clean(status: ValidationStatus) -> Report {
    Report {
        status,
        checked: if status == OK {
            FaultKind::Pillow as u32
        } else {
            0
        },
        count: [0; KINDS],
        first: [INVALID; KINDS],
    }
}

/// The storage bindings and reports are reusable for a sequence of dispatches.
pub struct Validator {
    kernel: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    reports: wgpu::Buffer,
    slots: u32,
}

impl Validator {
    pub fn new(
        device: &wgpu::Device,
        lanes: u32,
        mesh: &wgpu::Buffer,
        claims: &wgpu::Buffer,
        slots: usize,
    ) -> Self {
        static SOURCE: std::sync::LazyLock<String> = std::sync::LazyLock::new(wgsl);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flat validation"),
            source: wgpu::ShaderSource::Wgsl(SOURCE.as_str().into()),
        });
        let constants = super::WorkgroupConstants::new(WorkgroupConfig::linear(lanes));
        let kernel = pipeline::compute_pipeline_with(
            device,
            "flat validation",
            &module,
            "validate",
            None,
            wgpu::PipelineCompilationOptions {
                constants: &constants.as_wgpu(),
                ..Default::default()
            },
        );
        let reports = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("validation reports"),
            contents: bytemuck::cast_slice(&vec![0xdead_beefu32; WORDS * slots.max(1)]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let bindings = pipeline::bind_buffers(
            device,
            "flat validation",
            &kernel.get_bind_group_layout(0),
            &[mesh, claims, &reports],
        );
        Self {
            kernel,
            bindings,
            reports,
            slots: u32::try_from(slots).unwrap(),
        }
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        pipeline::dispatch(
            encoder,
            "flat validation",
            &self.kernel,
            &self.bindings,
            self.slots,
        );
    }

    pub fn run(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Report> {
        if self.slots == 0 {
            return Vec::new();
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        self.encode(&mut encoder);
        test_support::read_words(device, queue, encoder, &self.reports)
            .as_chunks::<WORDS>()
            .0
            .iter()
            .map(|r| Report::from_words(r).expect("inconsistent shader report"))
            .collect()
    }
}

impl GpuBatch {
    /// Check the edited storage in place, reusing the dirty flip claims.
    pub fn validate(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Report> {
        Validator::new(device, 64, &self.mesh, &self.claims, self.descs.len()).run(device, queue)
    }

    pub fn assert_valid(&self, device: &wgpu::Device, queue: &wgpu::Queue) {
        assert_eq!(
            self.validate(device, queue),
            vec![clean(OK); self.descs.len()]
        );
    }
}

impl Report {
    pub fn invalid_topology(&self) -> bool {
        self.status == INVALID_TOPOLOGY
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_validation_matches_cpu_and_overwrites_stale_results() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let b = samples();
    let gpu = GpuBatch::upload(&device, &b, 0xdead_beef);
    let cases = faults();
    for lanes in [1, 3, 64, 128, 256] {
        let kernel = Validator::new(&device, lanes, &gpu.mesh, &gpu.claims, b.descs.len());
        let run = |words: &[u32]| {
            queue.write_buffer(&gpu.mesh, 0, bytemuck::cast_slice(words));
            kernel.run(&device, &queue)
        };
        let success = vec![clean(OK); b.descs.len()];
        assert_eq!(run(&b.words), success);
        for case in &cases {
            let cpu = validate_packed(&case.words, b.claim_words, b.edit_words, &[]);
            let Err(ValidationError::Topology {
                mesh,
                kind,
                element,
            }) = cpu
            else {
                panic!("{cpu:?}")
            };
            let reports = run(&case.words);
            for (m, r) in reports.iter().enumerate() {
                let name = case.name;
                if mesh == m {
                    assert_eq!(r.status, INVALID_TOPOLOGY, "{name} {lanes} {r:?}");
                    assert_eq!(
                        r.first_fault(),
                        Some((kind, element)),
                        "{name} {lanes} {r:?}"
                    );
                    assert_eq!(r.count[kind as usize], 1, "{name}");
                    assert_eq!(
                        r.checked,
                        match kind as usize {
                            0..=2 => 3,
                            3..=5 => 6,
                            k => k as u32 + 1,
                        }
                    );
                    for k in 0..KINDS {
                        assert_eq!(r.first[k] == INVALID, r.count[k] == 0, "{name}");
                        if k >= r.checked as usize {
                            assert_eq!(r.count[k], 0, "{name}");
                        }
                    }
                } else {
                    assert_eq!(*r, clean(OK), "{name} {lanes} mesh {m}");
                }
            }
        }
        assert_eq!(run(&b.words), success);
        // Make several rows fail in the same stage and two words in a
        // single row. Count rows once, regardless of lane order.
        let mut bad = b.words.clone();
        let d = b.descs[2];
        for offset in [10, 5, 4, 0] {
            bad[(d.ev + offset) as usize] = INVALID;
        }
        bad[d.fe as usize + 3] = INVALID;
        bad[d.ef as usize + 5] = 20;
        let r = run(&bad)[2];
        assert_eq!(r.first_fault(), Some((FaultKind::EdgeVertex, 0)));
        assert_eq!(&r.count[..3], &[3, 1, 1]);
        assert_eq!(&r.first[..3], &[0, 1, 2]);

        // Descriptor refused after success. Scratch failure is distinct.
        for (field, expected) in [(0, REFUSED), (13, SCRATCH)] {
            let mut bad = b.words.clone();
            bad[HEADER_WORDS + DESC_WORDS + field] = INVALID;
            let mut want = success.clone();
            want[1] = clean(expected);
            assert_eq!(run(&bad), want);
        }
        assert_eq!(run(&b.words), success);
        let mut bad = b.words.clone();
        bad[0] = 0;
        assert_eq!(run(&bad), vec![clean(REFUSED); b.descs.len()]);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_validation_checks_mixed_batches_and_stays_in_live_claims() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    GpuBatch::upload(&device, &build(&[]), 0).assert_valid(&device, &queue);
    let b = build(&mixed());
    let dirty = 0xdead_beef;
    let gpu = GpuBatch::upload(&device, &b, dirty);
    let slots = b.descs.len() + 1;
    for lanes in [1, 3, 64, 256] {
        let kernel = Validator::new(&device, lanes, &gpu.mesh, &gpu.claims, slots);
        let mut want = vec![clean(OK); slots];
        want[slots - 1] = clean(REFUSED);
        assert_eq!(kernel.run(&device, &queue), want, "{lanes} lanes");
    }
    let claims = super::kernel::read_words(&device, &queue, &gpu.claims);
    let mut expected = vec![dirty; claims.len()];
    for d in &b.descs {
        let out = &mut expected[d.claim_base as usize..][..d.vertex_count as usize];
        out.fill(0);
        for i in 0..2 * d.edge_count {
            let v = b.words[(d.ev + i) as usize] as usize;
            out[v] += 1;
            if b.words[(d.ef + i) as usize] == INVALID
                || b.words[(d.ef + (i ^ 1)) as usize] == INVALID
            {
                out[v] |= 1 << 31;
            }
        }
    }
    assert_eq!(claims, expected);
    assert_eq!(
        super::kernel::read_words(&device, &queue, &gpu.mesh),
        b.words
    );
}
