//! Pipeline identity includes every feature variant, override and lane count.
//! The catalog is also the build script's input and the reflection test inventory.
use super::*;
use crate::workgroup::{
    BlendReport, BooleanReport, BoxReport, ClassificationReport, ClosingReport, ContactReport,
    DecodeStatus, DistanceHit, FieldReport, MeshCheckReport, MeshletReport, PairReport,
    PointWinding, PreparedReport, QueryHit, RayHit, RefinementReport, RegionReport, SolidReport,
    WeldReport,
};
use Access::*;
use Layout::*;
use std::any::TypeId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Access {
    R,
    W,
    O,
}

macro_rules! row {
    ($row:ty) => {
        Rows(<$row>::BYTES, TypeId::of::<$row>)
    };
}

const fn words<const N: usize>() -> Layout {
    Rows(size_of::<[u32; N]>(), TypeId::of::<[u32; N]>)
}

pub(super) const SEAM_SLOT_BYTES: u64 = 112;
pub(super) const CLEANUP_ROW_BYTES: u64 = 80;
pub(super) const DONOR_BYTES: u64 = 32;

use workgroup::config::WorkgroupConfig;

#[derive(Clone, Copy)]
enum Layout {
    Rows(usize, fn() -> TypeId),
    // Dynamic uniform record size. Storage bindings follow the uniform.
    Device(u64),
}

struct Scratch {
    fixed: u64,
    per_lane: u32,
    atomic: fn(u32) -> u32,
}

const fn scratch(fixed: u64, per_lane: u32) -> Scratch {
    Scratch {
        fixed,
        per_lane,
        atomic: |_| 0,
    }
}

const fn one_shot(fixed: u64) -> Scratch {
    Scratch {
        fixed,
        per_lane: 1,
        atomic: |_| 1024,
    }
}

const fn radix_sort(fixed: u64, per_lane: u32) -> Scratch {
    Scratch {
        fixed,
        per_lane,
        atomic: |lanes| 16 * lanes.div_ceil(32),
    }
}

struct Spec {
    source: &'static str,
    entry: &'static str,
    access: &'static [Access],
    layout: Layout,
    scratch: Scratch,
    specialization: Option<(u16, u32)>,
    #[cfg(test)]
    features: &'static [&'static str],
}

macro_rules! specialization {
    () => {
        None
    };
    ($number:literal, $arg:ident) => {
        Some(($number, $arg as u32))
    };
}
macro_rules! kernels {
    ($($id:ident $(($arg:ident: $ty:ty = $number:literal))? => $domain:ident::$module:ident $(.$suffix:ident)? [$($feature:ident),*]
        $entry:ident, [$($access:ident),*], $output:expr, $scratch:expr;)*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub(super) enum Kernel {
            $($id $(($ty))?,)*
        }
        impl Kernel {
            #[cfg(test)]
            fn all() -> impl Iterator<Item=Self> {
                [$(Self::$id $((<$ty>::default()))?,)*].into_iter()
            }

            const fn spec(self) -> Spec {
                match self {
                    $(Self::$id $(($arg))? => Spec {
                        source: include_str!(concat!(env!("OUT_DIR"), "/", kernel_file!($domain::$module $(.$suffix)?))),
                        specialization: specialization!($($number, $arg)?),
                        entry: stringify!($entry),
                        access: &[$($access),*],
                        layout: $output,
                        scratch: $scratch,
                        #[cfg(test)]
                        features: &[$(stringify!($feature)),*],
                    },)*
                }
            }
        }
    };
}
include!("../../kernels.rs");

impl Kernel {
    pub(super) const fn source(self) -> &'static str {
        self.spec().source
    }
    pub(super) fn entry(self) -> &'static str {
        self.spec().entry
    }
    pub(super) fn slots(self) -> u64 {
        self.spec().access.len() as u64
    }
    pub(super) fn row_bytes<R: 'static>(self, output_slot: usize) -> usize {
        let Rows(bytes, ty) = self.spec().layout else {
            panic!("device kernel has no report rows")
        };
        assert_eq!(ty(), TypeId::of::<R>(), "wrong output type for {self:?}");
        assert_eq!(self.spec().access[output_slot], O, "{self:?}");
        bytes
    }
    pub(super) fn storage_access(self) -> impl Iterator<Item = bool> {
        self.spec().access.iter().map(|&access| access == R)
    }
    pub(super) fn uniform_bytes(self) -> Option<u64> {
        match self.spec().layout {
            Device(n) => Some(n),
            Rows(..) => None,
        }
    }

    pub(super) fn workgroup_bytes(self, lanes: u32) -> u64 {
        let spec = self.spec().scratch;
        let config = self.config(lanes);
        // Each retained array has its own arena. Unused arrays disappear
        // during linking, so only count those required by this variant.
        let mut total = spec.fixed;
        if spec.per_lane != 0 {
            total += config
                .scratch_storage_bytes()
                .expect("explicit scratch capacity");
        }
        if (spec.atomic)(lanes) != 0 {
            total += config
                .atomic_scratch_storage_bytes()
                .expect("explicit atomic capacity");
        }
        total
    }
    fn config(self, lanes: u32) -> WorkgroupConfig {
        let s = self.spec().scratch;
        let mut config = WorkgroupConfig::linear(lanes);
        if s.per_lane != 0 {
            config = config.with_scratch_words(s.per_lane * lanes);
        }
        let atomic = (s.atomic)(lanes);
        if atomic != 0 {
            config = config.with_atomic_scratch_words(atomic);
        }
        config
    }

    fn constants(self, lanes: u32) -> Vec<(String, f64)> {
        let config = self.config(lanes);
        let mut names = config
            .pipeline_constants(&wesl::mangler::EscapeMangler)
            .expect("nonzero linear workgroup size already checked");
        if let Some((id, value)) = self.spec().specialization {
            names.push((id.to_string(), f64::from(value)));
        }
        names
    }
}

#[derive(Debug, Clone)]
pub(super) struct Pipeline {
    pub(super) op: Kernel,
    pub(super) device: wgpu::Device,
    pub(super) pipeline: wgpu::ComputePipeline,
}

impl Pipeline {
    pub(super) fn check_limits(
        op: Kernel,
        limits: &wgpu::Limits,
        lanes: u32,
    ) -> Result<(), SetupError> {
        if lanes == 0 {
            return Err(SetupError::ZeroLanes);
        }
        require(
            "workgroup lanes",
            u64::from(lanes),
            u64::from(
                limits
                    .max_compute_invocations_per_workgroup
                    .min(limits.max_compute_workgroup_size_x),
            ),
        )?;
        require(
            "workgroup bytes",
            op.workgroup_bytes(lanes),
            u64::from(limits.max_compute_workgroup_storage_size),
        )?;
        require(
            "storage bindings",
            op.slots(),
            u64::from(limits.max_storage_buffers_per_shader_stage),
        )?;
        let bindings = op.slots() + u64::from(op.uniform_bytes().is_some());
        require("bind groups", 1, u64::from(limits.max_bind_groups))?;
        require(
            "bindings per group",
            bindings,
            u64::from(limits.max_bindings_per_bind_group),
        )?;
        require(
            "non-sampler bindings",
            bindings,
            u64::from(limits.max_non_sampler_bindings),
        )
    }

    pub(super) fn new(device: &wgpu::Device, op: Kernel, lanes: u32) -> Result<Self, SetupError> {
        Self::check_limits(op, &device.limits(), lanes)?;
        let layout = op
            .uniform_bytes()
            .map(|bytes| super::device::pipeline_layout(device, op, bytes))
            .transpose()?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(op.entry()),
            source: wgpu::ShaderSource::Wgsl(op.source().into()),
        });
        let names = op.constants(lanes);
        let constants: Vec<_> = names.iter().map(|(n, v)| (n.as_str(), *v)).collect();
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(op.entry()),
            layout: layout.as_ref(),
            module: &module,
            entry_point: Some(op.entry()),
            compilation_options: crate::geometry_pipeline_options(&constants),
            cache: None,
        });
        Ok(Self {
            op,
            device: device.clone(),
            pipeline,
        })
    }
}
#[test]
fn workgroup_limits_match_specialized_linked_shaders() {
    for op in Kernel::all() {
        let source = op.source();
        let module = naga::front::wgsl::parse_str(source).unwrap();
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            if op.spec().features.contains(&"subgroups") {
                naga::valid::Capabilities::SUBGROUP
            } else {
                naga::valid::Capabilities::empty()
            },
        )
        .validate(&module)
        .unwrap();
        if let Some((id, _)) = op.spec().specialization {
            assert!(
                module
                    .overrides
                    .iter()
                    .any(|(_, value)| value.id == Some(id)),
                "{op:?} override {id}"
            );
        }
        for lanes in [1, 3, 64, 128, 256] {
            let constants = op.constants(lanes).into_iter().collect();
            let (specialized, reflection) = naga::back::pipeline_constants::process_overrides(
                &module,
                &info,
                Some((naga::ShaderStage::Compute, op.entry())),
                &constants,
            )
            .unwrap();
            let mut layouts = naga::proc::Layouter::default();
            layouts.update(specialized.to_ctx()).unwrap();
            let active = reflection.get_entry_point(0);
            let mut bindings = Vec::new();
            for (handle, var) in specialized.global_variables.iter() {
                if let Some(binding) = var.binding.as_ref().filter(|_| !active[handle].is_empty()) {
                    assert_eq!(binding.group, 0, "{op:?}");
                    bindings.push(binding.binding);
                    if binding.binding == 0
                        && let Some(size) = op.uniform_bytes()
                    {
                        assert_eq!(var.space, naga::AddressSpace::Uniform);
                        assert_eq!(u64::from(layouts[var.ty].size), size, "{op:?}");
                    } else {
                        let naga::AddressSpace::Storage { access } = var.space else {
                            panic!("expected storage binding for {op:?}")
                        };
                        let index =
                            binding.binding as usize - usize::from(op.uniform_bytes().is_some());
                        assert_eq!(
                            access.contains(naga::StorageAccess::STORE),
                            op.spec().access[index] != R,
                            "{op:?} binding {}",
                            binding.binding
                        );
                        if op.spec().features.contains(&"optional_weights") && index == 18 {
                            assert_eq!(layouts[var.ty].size, 20, "{op:?} embedded options");
                        }
                    }
                }
            }
            bindings.sort_unstable();
            let total = op.slots() as u32 + u32::from(op.uniform_bytes().is_some());
            assert_eq!(bindings, (0..total).collect::<Vec<_>>(), "{op:?}");
            if let Rows(row_bytes, _) = op.spec().layout {
                let [report_slot] = op
                    .spec()
                    .access
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &a)| (a == O).then_some(i as u64))
                    .collect::<Vec<_>>()[..]
                else {
                    panic!("expected one report slot for {op:?}");
                };
                let output = specialized
                    .global_variables
                    .iter()
                    .find(|(_, v)| {
                        v.binding
                            .as_ref()
                            .is_some_and(|b| u64::from(b.binding) == report_slot)
                    })
                    .unwrap()
                    .1;
                let naga::TypeInner::Array { stride, .. } = specialized.types[output.ty].inner
                else {
                    panic!("expected report array")
                };
                assert_eq!(stride as usize, row_bytes, "{op:?}");

                let expected: &[(u32, u64)] = match op {
                    Kernel::FaceJobs => &[(4, size_of::<[u32; 3]>() as u64)],
                    Kernel::Match => &[(6, SEAM_SLOT_BYTES)],
                    Kernel::Zip => &[(2, SeamReport::BYTES as u64), (3, SEAM_SLOT_BYTES)],
                    Kernel::Resolve => &[
                        (0, SeamReport::BYTES as u64),
                        (1, RefinementReport::BYTES as u64),
                    ],
                    Kernel::Cleanup | Kernel::CleanupWide => &[(6, CLEANUP_ROW_BYTES)],
                    Kernel::Repack => &[(1, CLEANUP_ROW_BYTES), (6, DONOR_BYTES)],
                    Kernel::SimplifyStart => {
                        &[(0, size_of::<simplify::JobRow>() as u64), (1, 16), (2, 8)]
                    }
                    Kernel::SimplifyAdvance | Kernel::SimplifyFinish => {
                        &[(0, size_of::<simplify::JobRow>() as u64)]
                    }
                    Kernel::MeshletsBegin => {
                        &[(0, size_of::<meshlets::ChunkRow>() as u64), (1, 16)]
                    }
                    Kernel::MeshletsAdvance => &[(0, size_of::<meshlets::ChunkRow>() as u64)],
                    Kernel::MeshletsTotal => &[(0, MeshletReport::BYTES as u64), (1, 16)],
                    Kernel::MeshletsCopy => &[
                        (0, size_of::<meshlets::ChunkRow>() as u64),
                        (2, 16),
                        (3, size_of::<crate::workgroup::Meshlet>() as u64),
                    ],
                    Kernel::MeshletsFinish => &[
                        (0, size_of::<crate::workgroup::Meshlet>() as u64),
                        (1, 16),
                        (4, size_of::<crate::workgroup::MeshletBounds>() as u64),
                    ],
                    _ => &[],
                };
                for &(binding, bytes) in expected {
                    let (_, v) = specialized
                        .global_variables
                        .iter()
                        .find(|(_, v)| v.binding.as_ref().is_some_and(|b| b.binding == binding))
                        .unwrap();
                    let naga::TypeInner::Array { stride, .. } = specialized.types[v.ty].inner
                    else {
                        panic!("expected storage array")
                    };
                    assert_eq!(u64::from(stride), bytes, "{op:?} binding {binding}");
                }
            }
            let bytes: u64 = specialized
                .global_variables
                .iter()
                .filter(|(_, v)| v.space == naga::AddressSpace::WorkGroup)
                .map(|(_, v)| u64::from(layouts[v.ty].size.next_multiple_of(16)))
                .sum();
            assert_eq!(bytes, op.workgroup_bytes(lanes), "{op:?} at {lanes} lanes");
        }
    }
}
