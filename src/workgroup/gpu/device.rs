//! Ordered device-wide plans. No mesh count, implicit output or report ABI.
use super::{Defaults, Input, Kernel, Runtime, SetupError, bytes, require, storage_limit};
use nibe_gpu::plan::{Dispatch, Limits, SortOptions, SortPlan};
use wgpu::util::DeviceExt;

pub(super) fn pipeline_layout(
    device: &wgpu::Device,
    op: Kernel,
    bytes: u64,
) -> Result<wgpu::PipelineLayout, SetupError> {
    let limits = device.limits();
    require(
        "dynamic uniforms",
        1,
        limits
            .max_dynamic_uniform_buffers_per_pipeline_layout
            .into(),
    )?;
    require(
        "uniform bindings",
        1,
        limits.max_uniform_buffers_per_shader_stage.into(),
    )?;
    require(
        "uniform bytes",
        bytes,
        limits.max_uniform_buffer_binding_size,
    )?;
    let mut entries = vec![wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: wgpu::BufferSize::new(bytes),
        },
        count: None,
    }];
    for (i, read_only) in op.storage_access().enumerate() {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: i as u32 + 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(op.entry()),
        entries: &entries,
    });
    Ok(
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(op.entry()),
            bind_group_layouts: &[Some(&group)],
            immediate_size: 0,
        }),
    )
}

/// A reusable sequence of dispatches with fixed storage and per-step parameters.
/// Keep all bindings available through submission. Re-encoding overwrites outputs.
#[derive(Debug)]
#[must_use = "encode the plan to run all dispatches"]
pub struct DevicePass {
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    steps: Vec<Dispatch>,
}

impl DevicePass {
    pub(super) fn prepare<const N: usize>(
        defaults: &Defaults,
        op: Kernel,
        lanes: u32,
        parameters: &[u8],
        steps: &[Dispatch],
        inputs: [Input<'_>; N],
    ) -> Result<Self, SetupError> {
        let device = &defaults.device;
        let limits = device.limits();
        let size = op.uniform_bytes().expect("device kernel");
        assert_eq!(N as u64, op.slots());
        Input::check(&inputs, None, &limits)?;
        require(
            "device parameters",
            parameters.len() as u64,
            limits.max_buffer_size,
        )?;
        for step in steps {
            for n in step.workgroups {
                require(
                    "dispatch dimension",
                    n.into(),
                    limits.max_compute_workgroups_per_dimension.into(),
                )?;
            }
            let offset = step.parameter_offset;
            if !offset.is_multiple_of(limits.min_uniform_buffer_offset_alignment) {
                return Err(SetupError::ParameterAlignment);
            }
            require(
                "parameter record",
                u64::from(offset) + size,
                parameters.len() as u64,
            )?;
        }
        let pipeline = defaults.pipeline(op, lanes)?.pipeline;
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(op.entry()),
            contents: parameters,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let buffers = inputs.map(|input| input.materialize(device));
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &uniform,
                offset: 0,
                size: wgpu::BufferSize::new(size),
            }),
        }];
        entries.extend(
            buffers
                .iter()
                .enumerate()
                .map(|(i, buffer)| wgpu::BindGroupEntry {
                    binding: i as u32 + 1,
                    resource: buffer.as_entire_binding(),
                }),
        );
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(op.entry()),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Ok(Self {
            pipeline,
            bindings,
            steps: steps.to_vec(),
        })
    }

    /// Record the complete ordered plan without submission or CPU synchronization.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.steps.is_empty() {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.pipeline);
        for step in &self.steps {
            pass.set_bind_group(0, &self.bindings, &[step.parameter_offset]);
            let [x, y, z] = step.workgroups;
            pass.dispatch_workgroups(x, y, z);
        }
    }

    /// Number of dispatches per encoding.
    pub fn dispatch_count(&self) -> usize {
        self.steps.len()
    }
}

impl Runtime {
    /// Write IDs 0..count in stable ascending order of the first `count` u32 keys.
    /// Bind two distinct STORAGE buffers with at least one word, even when empty.
    /// The pass owns its temporary storage and leaves the keys unchanged.
    pub fn sort_indices(
        &self,
        keys: &wgpu::Buffer,
        indices: &wgpu::Buffer,
        count: u32,
    ) -> Result<DevicePass, SetupError> {
        self.plan_sort_indices(count)?.bind(keys, indices, None)
    }

    /// Size the sort workspace before allocating or sharing scratch storage.
    pub fn plan_sort_indices(&self, count: u32) -> Result<IndexSortPlan, SetupError> {
        let device = &self.0.device;
        let limits = device.limits();
        let options = SortOptions {
            limits: Limits {
                max_lanes: limits
                    .max_compute_invocations_per_workgroup
                    .min(limits.max_compute_workgroup_size_x),
                max_groups_per_dimension: limits.max_compute_workgroups_per_dimension,
                max_storage_binding_bytes: storage_limit(&limits),
            },
            ..Default::default()
        };
        let plan = SortPlan::new(count, super::DEFAULT_LANES, options).map_err(SetupError::Plan)?;
        Ok(IndexSortPlan {
            runtime: self.clone(),
            plan,
        })
    }
}

/// A stable u32 index sort on one device. The plan itself owns no GPU buffers.
#[derive(Debug)]
pub struct IndexSortPlan {
    runtime: Runtime,
    plan: SortPlan,
}

impl IndexSortPlan {
    /// Required scratch bytes. No initialization is needed.
    pub fn workspace_bytes(&self) -> u64 {
        self.plan.workspace_bytes()
    }

    /// Prepare one reusable sort. Supply distinct STORAGE buffers. Pass
    /// `None` for private workspace or share scratch between ordered passes.
    pub fn bind(
        &self,
        keys: &wgpu::Buffer,
        indices: &wgpu::Buffer,
        workspace: Option<&wgpu::Buffer>,
    ) -> Result<DevicePass, SetupError> {
        let plan = &self.plan;
        let count = plan.capacity();
        DevicePass::prepare(
            &self.runtime.0,
            Kernel::SortIndices,
            plan.lanes(),
            plan.parameters(),
            if count == 0 { &[] } else { plan.dispatches() },
            [
                Input::bound("sort keys", keys, bytes(count)),
                Input::bound("sorted indices", indices, plan.index_binding_bytes()),
                Input {
                    name: "sort workspace",
                    buffer: workspace,
                    bytes: plan.workspace_bytes(),
                },
            ],
        )
    }
}
