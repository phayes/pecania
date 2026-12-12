//! Workgroup storage and prepared compute passes (feature `flat-gpu`).
//!
//! [`GpuBatch::upload`] is a convenience for applications using flips.
//! For your own storage, pass buffers directly to [`Validator::prepare`].
//! Keep the layout fixed while the GPU owns the topology. Only live counts,
//! revisions, and relation rows may change. Supply all resources from the
//! same device. The caller records, submits and consumes results.
//! Wgpu reports device mismatches, resource exhaustion and backend errors
//! through its usual error handling. [SetupError] covers preflight checks.
//!
//! ```no_run
//! use mopmesh::flat::{Batch, gpu::{GpuBatch, Validator}};
//! use mopmesh::wgpu;
//! fn record(device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder,
//!           batch: &Batch) -> Result<wgpu::Buffer, mopmesh::flat::gpu::SetupError> {
//!     let buffers = GpuBatch::upload(device, batch)?;
//!     let validator = Validator::new(device, 256)?;
//!     let pass = validator.for_batch(&buffers)?;
//!     pass.encode(encoder);
//!     Ok(pass.reports().clone())
//! }
//! ```
mod growth;
pub use growth::{AttributeCopy, Growth, GrowthError};

use super::{Batch, BatchLayout, ValidationReport};
use std::fmt;
use wgpu::util::DeviceExt;
use workgroup::config::WorkgroupConfig;

/// A resource or launch configuration the device cannot use.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SetupError {
    /// A byte length, workgroup dimension or dispatch count exceeds a device limit.
    Limit {
        resource: &'static str,
        needed: u64,
        limit: u64,
    },
    /// A supplied binding has insufficient room for this layout.
    TooShort {
        resource: &'static str,
        needed: u64,
        available: u64,
    },
    /// A buffer is missing the STORAGE usage.
    NotStorage { resource: &'static str },
    /// A relocation source or destination lacks the required copy usage.
    MissingCopyUsage { resource: &'static str },
    /// Bindings must consist of whole u32 words.
    PartialWord { resource: &'static str, bytes: u64 },
    /// Two roles that must not alias refer to the same buffer.
    AliasedBuffers,
    /// A compute workgroup must contain at least one lane.
    ZeroLanes,
}

impl fmt::Display for SetupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Limit {
                resource,
                needed,
                limit,
            } => write!(f, "{resource} requires {needed}, device limit is {limit}"),
            Self::TooShort {
                resource,
                needed,
                available,
            } => write!(
                f,
                "{resource} needs {needed} bytes, binding has {available}"
            ),
            Self::NotStorage { resource } => write!(f, "{resource} needs STORAGE usage"),
            Self::MissingCopyUsage { resource } => write!(f, "{resource} needs copy usage"),
            Self::PartialWord { resource, bytes } => {
                write!(f, "{resource} has {bytes} bytes, expected whole u32 words")
            }
            Self::AliasedBuffers => f.write_str("incompatible roles must use distinct buffers"),
            Self::ZeroLanes => f.write_str("workgroup size must be positive"),
        }
    }
}
impl std::error::Error for SetupError {}

fn require(resource: &'static str, needed: u64, limit: u64) -> Result<(), SetupError> {
    if needed > limit {
        Err(SetupError::Limit {
            resource,
            needed,
            limit,
        })
    } else {
        Ok(())
    }
}

fn storage_limit(limits: &wgpu::Limits) -> u64 {
    limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
        .min(u64::from(u32::MAX) * 4)
}

fn bytes(words: u32) -> u64 {
    u64::from(words.max(1)) * 4
}

fn groups(layout: &BatchLayout, limits: &wgpu::Limits) -> Result<u32, SetupError> {
    let n = layout.meshes().len() as u64;
    require(
        "mesh workgroups",
        n,
        u64::from(limits.max_compute_workgroups_per_dimension),
    )?;
    Ok(n as u32)
}

fn binding(
    resource: &'static str,
    buffer: &wgpu::Buffer,
    needed: u64,
    limits: &wgpu::Limits,
) -> Result<(), SetupError> {
    if !buffer.usage().contains(wgpu::BufferUsages::STORAGE) {
        return Err(SetupError::NotStorage { resource });
    }
    if buffer.size() < needed {
        return Err(SetupError::TooShort {
            resource,
            needed,
            available: buffer.size(),
        });
    }
    if !buffer.size().is_multiple_of(4) {
        return Err(SetupError::PartialWord {
            resource,
            bytes: buffer.size(),
        });
    }
    require(resource, buffer.size(), storage_limit(limits))
}

fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Uploaded topology and reusable scratch for the library flip functions.
/// Buffers have STORAGE, COPY_SRC and COPY_DST usage. Positions and other
/// application attributes belong to the caller.
#[derive(Debug)]
pub struct GpuBatch {
    layout: BatchLayout,
    mesh: wgpu::Buffer,
    claims: wgpu::Buffer,
    edits: wgpu::Buffer,
}

impl GpuBatch {
    /// Check topology and flip storage plus the one-dimensional dispatch
    /// limit before packing or uploading. Check attribute sizes separately.
    pub fn check_limits(layout: &BatchLayout, limits: &wgpu::Limits) -> Result<(), SetupError> {
        groups(layout, limits)?;
        let sizes = layout.sizes();
        let limit = storage_limit(limits);
        require("mesh bytes", bytes(sizes.mesh_words), limit)?;
        require("claim bytes", bytes(sizes.claim_words), limit)?;
        require("edit bytes", bytes(sizes.edit_words), limit)
    }

    /// Upload validated words and reserve scratch. No queue is required.
    pub fn upload(device: &wgpu::Device, batch: &Batch) -> Result<Self, SetupError> {
        let layout = batch.layout();
        Self::check_limits(layout, &device.limits())?;
        let sizes = layout.sizes();
        Ok(Self {
            layout: layout.clone(),
            mesh: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("flat mesh"),
                contents: bytemuck::cast_slice(batch.words()),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            }),
            claims: storage(device, "flat claims", bytes(sizes.claim_words)),
            edits: storage(device, "flat edits", bytes(sizes.edit_words)),
        })
    }
    /// Initial descriptors. GPU edits can change the live counts.
    pub fn layout(&self) -> &BatchLayout {
        &self.layout
    }
    /// The packed topology.
    pub fn mesh(&self) -> &wgpu::Buffer {
        &self.mesh
    }
    /// Atomic scratch shared by sequential validation and edit passes.
    pub fn claims(&self) -> &wgpu::Buffer {
        &self.claims
    }
    /// Flip candidates, results and statuses.
    pub fn edits(&self) -> &wgpu::Buffer {
        &self.edits
    }
}

const VALIDATOR_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/flat_validate.wgsl"));
const VALIDATOR_WORKGROUP_BYTES: u64 = 96;

/// A validation pipeline, reusable across batches on one device.
#[derive(Debug)]
pub struct Validator {
    device: wgpu::Device,
    pipeline: wgpu::ComputePipeline,
}

impl Validator {
    /// Create a linear pipeline with one workgroup per mesh.
    pub fn new(device: &wgpu::Device, lanes: u32) -> Result<Self, SetupError> {
        let limits = device.limits();
        if lanes == 0 {
            return Err(SetupError::ZeroLanes);
        }
        require(
            "validation lanes",
            u64::from(lanes),
            u64::from(
                limits
                    .max_compute_invocations_per_workgroup
                    .min(limits.max_compute_workgroup_size_x),
            ),
        )?;
        // 19 atomic words rounded to 16 bytes, plus the Nibe broadcast slot.
        require(
            "validation workgroup bytes",
            VALIDATOR_WORKGROUP_BYTES,
            u64::from(limits.max_compute_workgroup_storage_size),
        )?;
        require(
            "validation storage bindings",
            3,
            u64::from(limits.max_storage_buffers_per_shader_stage),
        )?;
        require(
            "validation bind groups",
            1,
            u64::from(limits.max_bind_groups),
        )?;
        require(
            "validation bindings per group",
            3,
            u64::from(limits.max_bindings_per_bind_group),
        )?;
        require(
            "validation non-sampler bindings",
            3,
            u64::from(limits.max_non_sampler_bindings),
        )?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flat validate"),
            source: wgpu::ShaderSource::Wgsl(VALIDATOR_WGSL.into()),
        });
        let names = WorkgroupConfig::linear(lanes)
            .pipeline_constants(&wesl::mangler::EscapeMangler)
            .expect("nonzero linear workgroup size already checked");
        let constants: Vec<_> = names.iter().map(|(n, v)| (n.as_str(), *v)).collect();
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("flat validate"),
            layout: None,
            module: &module,
            entry_point: Some("validate"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            cache: None,
        });
        Ok(Self {
            device: device.clone(),
            pipeline,
        })
    }

    /// Validate the current topology in an uploaded batch, reusing its
    /// claim storage. Allocate report slots once, when preparing the pass.
    pub fn for_batch(&self, batch: &GpuBatch) -> Result<ValidationPass, SetupError> {
        self.prepare(batch.layout(), batch.mesh(), batch.claims())
    }

    /// Bind whole caller-owned storage buffers and allocate report slots.
    /// The topology may be unverified, but its descriptor table and ranges
    /// must match `layout`. Keep offsets and capacities fixed during editing.
    /// Use [BatchLayout::from_words] to check the layout on import.
    /// After an untrusted write to the header or layout itself, recheck it
    /// before dispatch. The shader cannot detect overlap between groups.
    /// Claim storage must cover one word per vertex of capacity at each
    /// claim base. Scratch contents need no initialization.
    pub fn prepare(
        &self,
        layout: &BatchLayout,
        mesh: &wgpu::Buffer,
        claims: &wgpu::Buffer,
    ) -> Result<ValidationPass, SetupError> {
        let device = &self.device;
        let limits = device.limits();
        let count = groups(layout, &limits)?;
        if mesh == claims {
            return Err(SetupError::AliasedBuffers);
        }
        binding("mesh", mesh, bytes(layout.sizes().mesh_words), &limits)?;
        let claim_words = layout
            .meshes()
            .iter()
            .map(|m| m.claim_base + m.vertex_capacity)
            .max()
            .unwrap_or(0);
        binding("claims", claims, bytes(claim_words), &limits)?;
        let size = u64::from(count.max(1)) * ValidationReport::WORDS as u64 * 4;
        require("report bytes", size, storage_limit(&limits))?;
        let reports = storage(device, "flat validation reports", size);
        let entries: Vec<_> = [mesh, claims, &reports]
            .into_iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flat validation"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Ok(ValidationPass {
            pipeline: self.pipeline.clone(),
            bindings,
            reports,
            count,
        })
    }
}

/// Bound resources for a repeatable validation dispatch.
#[derive(Debug)]
pub struct ValidationPass {
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    reports: wgpu::Buffer,
    count: u32,
}

impl ValidationPass {
    /// Record validation without allocating buffers or submitting work.
    /// A batch with zero meshes records no commands.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.count == 0 {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("flat validation"),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        pass.dispatch_workgroups(self.count, 1, 1);
    }
    /// One `mopmesh::flat::validate::ValidationReport` per mesh in
    /// dispatch order, overwritten on each execution. For an empty batch
    /// the buffer has dummy storage and contains no reports.
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }
}

#[test]
fn validator_workgroup_limit_matches_the_linked_shader() {
    let module = naga::front::wgsl::parse_str(VALIDATOR_WGSL).unwrap();
    let mut layouts = naga::proc::Layouter::default();
    layouts.update(module.to_ctx()).unwrap();
    let bytes: u64 = module
        .global_variables
        .iter()
        .filter(|(_, v)| v.space == naga::AddressSpace::WorkGroup)
        .map(|(_, v)| u64::from(layouts[v.ty].size.next_multiple_of(16)))
        .sum();
    assert_eq!(bytes, VALIDATOR_WORKGROUP_BYTES);
}
