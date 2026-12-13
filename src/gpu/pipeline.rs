//! Helpers for creating query pipelines, checking sizes, and recording GPU work.
use super::GpuError;
#[cfg(test)]
pub(super) use crate::compute::instrument;
pub(super) use crate::compute::{
    begin_pass, bind_buffers, bind_buffers_at, buffer_layout, compute_pipeline_with, dispatch,
    shader_module,
};

/// Number of shader invocations in each built-in query workgroup.
/// Must match the shaders' `@workgroup_size` declarations.
pub(super) const WORKGROUP_SIZE: u32 = 64;

/// Returns the largest storage buffer size, in bytes, allowed by both the
/// allocation limit and the per-binding limit.
pub(super) fn max_binding_bytes(limits: &wgpu::Limits) -> u64 {
    limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size)
}

/// Checks a buffer size in bytes against the storage-binding, allocation, and
/// `u32` word-index limits. `resource` names the buffer in any returned error.
pub(super) fn check_binding(
    limits: &wgpu::Limits,
    bytes: u64,
    resource: &'static str,
) -> Result<(), GpuError> {
    if bytes / 4 > u64::from(u32::MAX) || bytes > max_binding_bytes(limits) {
        return Err(GpuError::LimitsExceeded { resource });
    }
    Ok(())
}

/// Returns enough workgroups to cover `count` invocations, rounding up.
/// Returns zero for an empty input, or a limit error labeled with `resource`
/// if the one-dimensional dispatch would exceed the device limit.
pub(super) fn workgroups(
    limits: &wgpu::Limits,
    count: u32,
    resource: &'static str,
) -> Result<u32, GpuError> {
    let groups = count.div_ceil(WORKGROUP_SIZE);
    if groups > limits.max_compute_workgroups_per_dimension {
        return Err(GpuError::LimitsExceeded { resource });
    }
    Ok(groups)
}

/// Returns a two-dimensional workgroup grid covering `count` invocations: as
/// many groups along x as the device allows, then further rows along y.
/// Shaders recover the flat index with `shaders::parallel::grid::flat_index`.
/// Returns `[0, 0]` for an empty input, or a limit error labeled with
/// `resource` if even a square grid would exceed the device limit.
pub(super) fn workgroup_grid(
    limits: &wgpu::Limits,
    count: u32,
    resource: &'static str,
) -> Result<[u32; 2], GpuError> {
    group_grid(limits, count.div_ceil(WORKGROUP_SIZE), resource)
}

/// Arranges enough workgroups to cover `groups` in a two-dimensional grid
/// within the device limits. Returns `[0, 0]` for no work, or a limit error
/// labeled with `resource` if the grid would be too large.
/// Shaders use `shaders::parallel::grid::flat_group` to recover a workgroup's
/// index and must skip indices at or above `groups` in a partially filled row.
pub(super) fn group_grid(
    limits: &wgpu::Limits,
    groups: u32,
    resource: &'static str,
) -> Result<[u32; 2], GpuError> {
    let width = groups.min(limits.max_compute_workgroups_per_dimension);
    if groups == 0 {
        return Ok([0, 0]);
    }
    let rows = groups.div_ceil(width);
    if rows > limits.max_compute_workgroups_per_dimension {
        return Err(GpuError::LimitsExceeded { resource });
    }
    Ok([width, rows])
}

/// Like [`dispatch`], over a grid from [`workgroup_grid`].
pub(super) fn dispatch_grid(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bindings: &wgpu::BindGroup,
    grid: [u32; 2],
) {
    dispatch_grid_groups(encoder, label, pipeline, &[bindings], grid);
}

/// Records a query that processes patches in workgroups. Pass a `grid` from
/// [`group_grid`] using the mesh's patch count.
///
/// Binds `outputs` to group 0 in slice order and the arena and masks to group 1.
/// The pipeline must use the group 1 bindings from `topology::patch_arena`.
pub(super) fn dispatch_patches(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    outputs: &[&wgpu::Buffer],
    mesh: super::PatchBuffers,
    grid: [u32; 2],
) {
    let output = bind_buffers(device, label, &pipeline.get_bind_group_layout(0), outputs);
    let topology = bind_buffers(
        device,
        label,
        &pipeline.get_bind_group_layout(1),
        &[mesh.arena, mesh.masks],
    );
    dispatch_grid_groups(encoder, label, pipeline, &[&output, &topology], grid);
}

/// Records a compute dispatch over a two-dimensional workgroup grid.
/// Assigns each entry in `bindings` to the matching shader group number,
/// starting at group 0. Submit the encoder to execute the recorded work.
pub(super) fn dispatch_grid_groups(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bindings: &[&wgpu::BindGroup],
    [x, y]: [u32; 2],
) {
    let mut pass = begin_pass(encoder, label);
    pass.set_pipeline(pipeline);
    for (group, b) in bindings.iter().enumerate() {
        pass.set_bind_group(group as u32, *b, &[]);
    }
    pass.dispatch_workgroups(x, y, 1);
}

/// Like [`dispatch_grid_groups`], with the workgroup counts read on the GPU
/// from three `u32` words of `args` at byte `offset`, which needs
/// `INDIRECT` usage. Counts of zero launch nothing.
pub(super) fn dispatch_indirect_groups(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bindings: &[&wgpu::BindGroup],
    args: &wgpu::Buffer,
    offset: u64,
) {
    let mut pass = begin_pass(encoder, label);
    pass.set_pipeline(pipeline);
    for (group, b) in bindings.iter().enumerate() {
        pass.set_bind_group(group as u32, *b, &[]);
    }
    pass.dispatch_workgroups_indirect(args, offset);
}

/// Compilation options for the legacy patch kernels' compute pipelines. They
/// skip wgpu's default zero-fill of workgroup memory, so a shader built with
/// them must write each workgroup variable before reading it.
pub(super) const NO_ZERO_FILL: wgpu::PipelineCompilationOptions<'static> =
    wgpu::PipelineCompilationOptions {
        zero_initialize_workgroup_memory: false,
        ..crate::geometry_pipeline_options(&[])
    };

/// Creates a compute pipeline for `entry_point` in `module`, for the legacy
/// patch kernels. Pass `None` for `layout` to infer buffer bindings from the
/// shader.
///
/// Workgroup memory starts with unspecified contents, so the shader must
/// write each workgroup variable before reading it. A kernel that reaches
/// `workgroup::scratch`, directly or through a collective such as a
/// reduction, must use [`compute_pipeline_with`] and keep zero-fill on.
pub(super) fn compute_pipeline_no_zero_fill(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    entry_point: &str,
    layout: Option<&wgpu::PipelineLayout>,
) -> wgpu::ComputePipeline {
    compute_pipeline_with(device, label, module, entry_point, layout, NO_ZERO_FILL)
}

/// Creates a buffer bind-group layout with each entry at the binding number
/// paired with it, visible to compute shaders.
pub(super) fn buffer_layout_at(
    device: &wgpu::Device,
    label: &str,
    bindings: &[(u32, wgpu::BufferBindingType)],
) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = bindings
        .iter()
        .map(|&(binding, ty)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

/// Fills buffers with one `u32` value on the GPU, such as `INVALID_ID` in the
/// rows of unused IDs before a query writes the used ones.
pub(super) struct Fill {
    pipeline: wgpu::ComputePipeline,
}

impl Fill {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let module = shader_module(
            device,
            "MOPMesh fill",
            include_str!(concat!(env!("OUT_DIR"), "/fill.wgsl")),
        );
        Self {
            pipeline: compute_pipeline_no_zero_fill(device, "MOPMesh fill", &module, "main", None),
        }
    }

    /// Records a fill of the first `words` words of `buffer` with `value`.
    /// `buffer` needs `STORAGE` usage and at least `words` words. Returns
    /// [`GpuError::LimitsExceeded`], labeled with `resource`, before
    /// recording if the dispatch is too large.
    pub(super) fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        buffer: &wgpu::Buffer,
        words: u32,
        value: u32,
        resource: &'static str,
    ) -> Result<(), GpuError> {
        let grid = workgroup_grid(&device.limits(), words, resource)?;
        if words == 0 {
            return Ok(());
        }
        use wgpu::util::DeviceExt;
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("MOPMesh fill parameters"),
            contents: bytemuck::cast_slice(&[value, words]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bindings = bind_buffers(
            device,
            "MOPMesh fill",
            &self.pipeline.get_bind_group_layout(0),
            &[&params, buffer],
        );
        dispatch_grid(encoder, "MOPMesh fill", &self.pipeline, &bindings, grid);
        Ok(())
    }
}

/// Creates a zero-initialized buffer of `bytes` bytes with `STORAGE | COPY_SRC`
/// usage, suitable for shader results and copying to a readback buffer.
pub(super) fn output_buffer(device: &wgpu::Device, label: &str, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binding_checks_use_the_smaller_buffer_limit_and_u32_words() {
        let mut limits = wgpu::Limits {
            max_buffer_size: 1 << 40,
            max_storage_buffer_binding_size: 1 << 40,
            ..Default::default()
        };
        assert!(check_binding(&limits, 4 * u64::from(u32::MAX), "x").is_ok());
        assert_eq!(
            check_binding(&limits, 4 * u64::from(u32::MAX) + 4, "x"),
            Err(GpuError::LimitsExceeded { resource: "x" })
        );
        limits.max_storage_buffer_binding_size = 64;
        assert!(check_binding(&limits, 64, "x").is_ok());
        assert!(check_binding(&limits, 68, "x").is_err());
        limits.max_storage_buffer_binding_size = 1 << 40;
        limits.max_buffer_size = 32;
        assert!(check_binding(&limits, 32, "x").is_ok());
        assert!(check_binding(&limits, 36, "x").is_err());
    }

    #[test]
    fn workgroup_counts_round_up_and_respect_the_dispatch_limit() {
        let limits = wgpu::Limits {
            max_compute_workgroups_per_dimension: 2,
            ..Default::default()
        };
        assert_eq!(workgroups(&limits, 0, "x"), Ok(0));
        assert_eq!(workgroups(&limits, 1, "x"), Ok(1));
        assert_eq!(workgroups(&limits, 128, "x"), Ok(2));
        assert_eq!(
            workgroups(&limits, 129, "x"),
            Err(GpuError::LimitsExceeded { resource: "x" })
        );
    }
}
