//! Plan one indexed operation before allocating a reusable subdivision.
use super::super::{
    BooleanSource, IndexedMesh, Input, ReportPass, SetupError, Stage, boolean::Output, input,
    params,
};
use super::{BooleanOptions, BooleanPolicy, BooleanTriangulation, Intersections, PairJob, storage};
use crate::workgroup::{BooleanOp, BooleanReport};

/// Indexed output and the donor triangles used by its origins. The
/// underlying mesh has the same readback, capture and validation methods
/// as a mesh built from a prepared pair. No classification is retained.
#[derive(Debug)]
#[must_use = "inspect the Boolean reports before consuming any output"]
pub struct BooleanResult {
    mesh: IndexedMesh<BooleanSource>,
    faces: wgpu::Buffer,
    single_dispatch: bool,
}

impl std::ops::Deref for BooleanResult {
    type Target = IndexedMesh<BooleanSource>;
    fn deref(&self) -> &Self::Target {
        &self.mesh
    }
}

impl BooleanResult {
    /// Source rows for attribute interpolation. Only read pieces referenced
    /// by live origins. Use the layout and source base in the mesh report.
    /// The reserved word is private scratch. It can retain selection bits
    /// on the direct path and must be ignored on every path.
    pub fn faces(&self) -> &wgpu::Buffer {
        &self.faces
    }

    /// True if one workgroup per job produced the whole result in a
    /// single dispatch. Individual jobs may still have used the full split.
    pub fn is_single_dispatch(&self) -> bool {
        self.single_dispatch
    }

    /// Release donor rows after attribute transfer. The mesh keeps its
    /// geometry, origins, reports and any cleanup records.
    pub fn into_mesh(self) -> IndexedMesh<BooleanSource> {
        self.mesh
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Construction {
    Boundary,
    Geometry,
}

impl Intersections {
    /// Record one Boolean operation per job, including the intersections.
    /// Pass the combined input face capacity and the output face capacity
    /// separately. Setup errors leave the encoder unchanged.
    ///
    /// Where supported, ranked Fast mode with zero tolerance uses a single
    /// dispatch. Each workgroup can retry the full Fast construction using
    /// the same cuts. This call adds no solid checks on inputs or outputs.
    /// As with all Fast results, a successfully indexed mesh can describe
    /// the wrong region.
    ///
    /// The single dispatch selects the boundary to keep, including holes.
    /// For large cuts, reserve extra rows beyond the combined input face count.
    /// See [crate::workgroup::SplitLayout::boundary_face_capacity].
    ///
    /// To trace a live output face through donor pages, decode its origin with
    /// [crate::workgroup::BooleanOrigin] or the WESL helpers `piece_face` and
    /// `boolean::boundary::corner`. Attributes come from the parent triangle.
    /// Request `Checks::QUALITY` before projecting onto a result that may
    /// contain thin triangles.
    ///
    /// Verified mode, XOR, cleanup, lexicographic order and smaller device
    /// limits use multiple stages. For repeated selections, record
    /// [Self::encode_pair] instead.
    pub fn encode_one(
        self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        options: BooleanOptions,
        operation: BooleanOp,
        output_capacity: u32,
    ) -> Result<BooleanResult, SetupError> {
        self.into_workspace().encode_one(
            encoder,
            face_capacity,
            options,
            operation,
            output_capacity,
        )
    }

    /// Like [Self::encode_one], returning just the indexed mesh.
    /// Skip projection for donor weights on successful direct calls.
    /// If retriangulation cannot produce usable projection frames,
    /// accept thin triangles with the correct stored orientation. As in
    /// complete Fast, request `Checks::QUALITY` before projecting onto
    /// the result. Recovery and staged operations may compute weights.
    /// The same extra face capacity is available for sparse overflow.
    /// Use [Self::encode_one] if attributes will be transferred.
    pub fn encode_geometry(
        self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        options: BooleanOptions,
        operation: BooleanOp,
        output_capacity: u32,
    ) -> Result<IndexedMesh<BooleanSource>, SetupError> {
        self.into_workspace().encode_geometry(
            encoder,
            face_capacity,
            options,
            operation,
            output_capacity,
        )
    }

    /// Retain temporary storage for ordered Boolean operations on this job buffer.
    /// Every call reads the current jobs and recomputes the intersections.
    /// For several selections on the same cuts use [Self::encode_pair].
    pub fn into_workspace(self) -> BooleanWorkspace {
        BooleanWorkspace {
            plan: self,
            scratch: Default::default(),
            spares: vec![],
        }
    }

    fn one_stage(&self, policy: BooleanPolicy, operation: BooleanOp) -> Option<Stage> {
        if policy.verify_contacts
            || policy.tolerance != 0.
            || policy.triangulation != BooleanTriangulation::Ranked
            || operation == BooleanOp::Xor
        {
            return None;
        }
        // The shader divides shared buffers by arrayLength(jobs).
        // A larger caller-owned allocation can describe a staged prefix.
        if self.jobs.size() != u64::from(self.count) * PairJob::BYTES as u64 {
            return None;
        }

        let device = &self.defaults.device;
        let limits = device.limits();
        let stage = if device.features().contains(wgpu::Features::SUBGROUP) {
            Stage::OneSubgroups
        } else {
            Stage::One
        };
        let bindings = stage.slots();
        (bindings <= u64::from(limits.max_storage_buffers_per_shader_stage)
            && bindings <= u64::from(limits.max_bindings_per_bind_group)
            && bindings <= u64::from(limits.max_non_sampler_bindings)
            && stage.fits(&limits, super::super::DEFAULT_LANES))
        .then_some(stage)
    }
}

/// Reuses GPU storage for Boolean operations on the same prepared inputs
/// and job buffer. The job count and candidate capacity stay fixed.
/// Each call replaces intermediate face pairs and cuts. Earlier results keep
/// their donor faces. Only [Self::recycle] allows reuse of result buffers.
///
/// Submit calls in order on one queue. Keep each job's capture epochs in
/// sync with its inputs. To change jobs within one submission, record a
/// buffer copy between calls.
#[derive(Debug)]
pub struct BooleanWorkspace {
    plan: Intersections,
    scratch: Scratch,
    // All meshes share a device and job count but may have different capacities.
    spares: Vec<IndexedMesh<BooleanSource>>,
}

#[derive(Debug, Default)]
struct Scratch {
    geometry_rows: Option<wgpu::Buffer>,
    neighbors: Option<wgpu::Buffer>,
    regions: Option<wgpu::Buffer>,
    temp: Option<wgpu::Buffer>,
    membership: Option<wgpu::Buffer>,
    buckets: Option<wgpu::Buffer>,
}

// A table is smaller than the already checked split rows or output
// positions. Only their minimum lengths matter to the shader.
fn temporary<'a>(
    device: &wgpu::Device,
    slot: &'a mut Option<wgpu::Buffer>,
    name: &'static str,
    size: u64,
) -> Input<'a> {
    if slot.as_ref().is_some_and(|b| b.size() < size) {
        *slot = None;
    }
    input(
        name,
        slot.get_or_insert_with(|| storage(device, name, size)),
    )
}

impl BooleanWorkspace {
    /// As [Intersections::encode_one], with reusable temporary storage.
    pub fn encode_one(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        options: BooleanOptions,
        operation: BooleanOp,
        output_capacity: u32,
    ) -> Result<BooleanResult, SetupError> {
        self.construct_one(
            encoder,
            face_capacity,
            options,
            operation,
            output_capacity,
            Construction::Boundary,
        )
    }

    /// As [Intersections::encode_geometry], without retaining donor rows.
    pub fn encode_geometry(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        options: BooleanOptions,
        operation: BooleanOp,
        output_capacity: u32,
    ) -> Result<IndexedMesh<BooleanSource>, SetupError> {
        self.construct_one(
            encoder,
            face_capacity,
            options,
            operation,
            output_capacity,
            Construction::Geometry,
        )
        .map(BooleanResult::into_mesh)
    }

    /// Gives back a mesh you no longer need, so a later call can write into
    /// its buffers instead of allocating new ones.
    ///
    /// Submit all work that uses the mesh first. Reuse overwrites its geometry,
    /// origins and reports, even for buffer handles you cloned. In the new
    /// result, read only the ranges its `Indexed` reports describe. The unused
    /// space can hold old data.
    ///
    /// Only single-dispatch calls with the same output capacity reuse a mesh.
    /// Any other call drops all the meshes you gave back. Meshes from another
    /// device, from a batch with another job count or from XOR are never kept.
    pub fn recycle(&mut self, mesh: IndexedMesh<BooleanSource>) {
        let plan = &self.plan;
        if Output::matches(&mesh, plan.count) && mesh.defaults.device == plan.defaults.device {
            self.spares.push(mesh);
        }
    }

    fn construct_one(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        options: BooleanOptions,
        operation: BooleanOp,
        output_capacity: u32,
        construction: Construction,
    ) -> Result<BooleanResult, SetupError> {
        let policy = options.policy()?;
        if let Some(stage) = self.plan.one_stage(policy, operation) {
            return self.fused(
                encoder,
                face_capacity,
                policy,
                operation,
                output_capacity,
                (stage, construction),
            );
        }

        // Staged calls allocate their own results. Drop the spares so they
        // cannot pile up if every call is staged.
        self.spares.clear();

        // Finish all setup, including optional editing, before recording.
        let split = self.plan.corefine_with_options(face_capacity, options)?;
        let pair = split.classify()?;
        let output = pair.construct(operation, output_capacity)?;
        self.plan.encode(encoder);
        split.encode(encoder);
        pair.encode(encoder);
        Ok(BooleanResult {
            mesh: output.encode(encoder),
            faces: pair.faces,
            single_dispatch: false,
        })
    }

    fn fused(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        policy: BooleanPolicy,
        operation: BooleanOp,
        output_capacity: u32,
        (stage, construction): (Stage, Construction),
    ) -> Result<BooleanResult, SetupError> {
        let plan = &self.plan;
        let device = &plan.defaults.device;
        let count = plan.count;
        let layout = policy.layout;
        let rows = plan.face_slots(face_capacity, layout)?;
        // Match the output capacity exactly so each slot starts at the expected
        // offset. If nothing matches, drop the spares so they cannot pile up.
        let spare = self
            .spares
            .iter()
            .position(|mesh| mesh.cap == output_capacity.max(1));
        let (output, reports) = match spare {
            Some(i) => {
                let (output, reports) = Output::reuse(self.spares.swap_remove(i));
                (output, Some(reports))
            }
            None => {
                self.spares.clear();
                let output = Output::new(device, count, operation, output_capacity)?;
                (output, None)
            }
        };
        let config = [
            operation as u32,
            output.cap,
            plan.capacity,
            plan.visits,
            u32::from(construction == Construction::Boundary),
        ];
        let kernel = stage.split_kernel(&plan.defaults, layout)?;
        let options = params(device, &config);
        let table_bytes = rows * u64::from(layout.pieces()) * 4;
        let s = &mut self.scratch;
        // The kernel derives each job's face stride from this binding's
        // length. A larger previous allocation would change that stride.
        let bytes = rows * layout.face_bytes();
        let allocate = || storage(device, "split faces", bytes);
        let faces = if construction == Construction::Geometry {
            if s.geometry_rows.as_ref().is_some_and(|b| b.size() != bytes) {
                s.geometry_rows = None;
            }
            s.geometry_rows.get_or_insert_with(allocate).clone()
        } else {
            allocate()
        };
        let pass: ReportPass<BooleanReport> = kernel.bind_rows(
            count,
            u64::from(count),
            [
                input("pair jobs", &plan.jobs),
                input("descriptors", &plan.descriptors),
                input("triangles", &plan.triangles),
                input("features", &plan.features),
                input("BVH nodes", &plan.nodes),
                input("solid reports", &plan.solid_reports),
                input("face pairs", &plan.pairs),
                input("triangle cuts", &plan.cuts),
                input("split faces", &faces),
                temporary(
                    device,
                    &mut s.neighbors,
                    "piece neighbors",
                    rows * layout.link_bytes(),
                ),
                temporary(device, &mut s.regions, "piece regions", table_bytes),
                temporary(device, &mut s.temp, "contraction scratch", table_bytes),
                temporary(device, &mut s.membership, "piece membership", table_bytes),
                input("source pieces", &output.origins),
                temporary(
                    device,
                    &mut s.buckets,
                    "corner buckets",
                    16 * output.slots(),
                ),
                input("points", &output.points),
                input("indices", &output.triangles),
                input("counts", &output.sizes),
                input("Boolean operation and limits", &options),
            ],
            reports.as_ref(),
            None,
        )?;
        pass.encode(encoder);
        Ok(BooleanResult {
            mesh: output.finish(
                &plan.defaults,
                policy,
                options,
                pass.reports().clone(),
                None,
            ),
            faces,
            single_dispatch: true,
        })
    }
}
