//! Private compute helpers shared by the patch runtime and workgroup tests.
//! A single instrumentation scope covers all passes in a comparison.

/// Begins a compute pass labeled `label`. Test builds also count it and,
/// while benchmark timestamps are installed, time it.
pub(super) fn begin_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
) -> wgpu::ComputePass<'e> {
    #[cfg(any(test, feature = "workgroup-bench"))]
    if let Some((set, index)) = instrument::next_pass(label) {
        return encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                query_set: &set,
                beginning_of_pass_write_index: Some(2 * index),
                end_of_pass_write_index: Some(2 * index + 1),
            }),
        });
    }
    encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    })
}

pub(super) fn shader_module(
    device: &wgpu::Device,
    label: &str,
    wgsl: &'static str,
) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    })
}

/// Creates a compute pipeline for `entry_point` in `module` with `options`,
/// which set the pipeline's override constants and whether workgroup memory
/// is zero-filled. Pass `None` for `layout` to infer buffer bindings from the
/// shader.
///
/// Start with [crate::geometry_pipeline_options] for safe Metal arithmetic
/// and the workgroup memory zero-fill required by `workgroup::scratch`.
/// Turn zero-fill off only for a kernel that writes each workgroup variable
/// before reading it.
pub(super) fn compute_pipeline_with(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    entry_point: &str,
    layout: Option<&wgpu::PipelineLayout>,
    options: wgpu::PipelineCompilationOptions<'_>,
) -> wgpu::ComputePipeline {
    debug_assert!(options.metal_strict_math);
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout,
        module,
        entry_point: Some(entry_point),
        compilation_options: options,
        cache: None,
    })
}

/// Creates a buffer bind-group layout and a pipeline layout using it as group 0.
/// Slice positions become binding numbers, starting at zero; all bindings are
/// visible to compute shaders.
pub(super) fn buffer_layout(
    device: &wgpu::Device,
    label: &str,
    bindings: &[wgpu::BufferBindingType],
) -> (wgpu::BindGroupLayout, wgpu::PipelineLayout) {
    let entries: Vec<_> = bindings
        .iter()
        .enumerate()
        .map(|(binding, &ty)| wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    });
    let pipeline = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&group)],
        immediate_size: 0,
    });
    (group, pipeline)
}

/// Creates a bind group with each entire buffer bound at the binding number
/// paired with it. The bindings must match `layout`.
pub(super) fn bind_buffers_at(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    buffers: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

/// Creates a bind group with each entire buffer bound at its slice index.
/// The buffers must match the types and order required by `layout`.
pub(super) fn bind_buffers(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

/// Records a compute pass using `bindings` as group 0 and dispatching
/// `workgroups` groups along the x axis. Later passes can read this pass's writes.
pub(super) fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bindings: &wgpu::BindGroup,
    workgroups: u32,
) {
    let mut pass = begin_pass(encoder, label);
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bindings, &[]);
    pass.dispatch_workgroups(workgroups, 1, 1);
}

/// Benchmark instrumentation for test builds: every compute pass recorded
/// through this module is counted and, while a [`PassTimestamps`] is
/// installed on the thread, timed.
#[cfg(any(test, feature = "workgroup-bench"))]
pub(super) mod instrument {
    use std::cell::{Cell, RefCell};

    thread_local! {
        /// Compute dispatches recorded on this thread.
        pub static DISPATCHES: Cell<u64> = const { Cell::new(0) };
        /// The timestamp set that passes recorded on this thread write to.
        pub static PASS_TIMESTAMPS: RefCell<Option<PassTimestamps>> = const { RefCell::new(None) };
    }

    /// A timestamp query set with room for `capacity` passes. Pass `i`
    /// writes its start to query `2i` and its end to query `2i + 1`.
    pub struct PassTimestamps {
        pub set: wgpu::QuerySet,
        pub capacity: u32,
        /// Passes recorded so far, including any beyond `capacity`, which
        /// are not timed.
        pub passes: u32,
        /// The label of every pass recorded so far, in order.
        pub labels: Vec<String>,
    }

    /// Counts a pass labeled `label` and returns the query set and pass
    /// index to time it with, if a set is installed and has room.
    pub(super) fn next_pass(label: &str) -> Option<(wgpu::QuerySet, u32)> {
        DISPATCHES.with(|count| count.set(count.get() + 1));
        PASS_TIMESTAMPS.with_borrow_mut(|timestamps| {
            let t = timestamps.as_mut()?;
            let index = t.passes;
            t.passes += 1;
            t.labels.push(label.to_owned());
            (index < t.capacity).then(|| (t.set.clone(), index))
        })
    }
}
