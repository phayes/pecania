//! The GPU chooses which meshlets to draw, draws them in two rounds of indirect calls and shades
//! each pixel once.
use pecania::wgpu::{self, BufferUsages as Usage, util::DeviceExt};
use pecania::workgroup::gpu::MeshletLod;

/// Reversed depth gives nearer surfaces larger values.
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// A column-major matrix, as WGSL stores it.
pub type Matrix = [[f32; 4]; 4];

/// Camera and visibility settings shared with `Camera` in `draw_meshlets.wesl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Camera {
    /// Projection matrix. Depth must decrease from 1 at the near plane to 0 in the distance.
    /// The projection must not mirror the image.
    pub clip_from_view: Matrix,
    /// Image size in pixels.
    pub image: [f32; 2],
    /// Distance to the near plane.
    pub near: f32,
    /// Pixel error budget for selecting a level of detail.
    pub threshold: f32,
    counts: [u32; 3],
    skip_unseen: u32,
}

impl Camera {
    pub fn new(clip_from_view: Matrix, image: [u32; 2], near: f32, threshold: f32) -> Self {
        Self {
            clip_from_view,
            image: image.map(|x| x as f32),
            near,
            threshold,
            counts: [0; 3],
            skip_unseen: 1,
        }
    }

    /// Draws hidden, back-facing and off-screen meshlets too. The level of detail and the
    /// resulting image stay the same.
    pub fn draw_unseen(mut self) -> Self {
        self.skip_unseen = 0;
        self
    }
}

/// A mesh and the transforms that place its instances in the scene.
#[derive(Clone, Copy)]
pub struct Scene<'a> {
    pub lod: &'a MeshletLod,
    /// Vertex positions used to build the meshlets.
    pub positions: &'a wgpu::Buffer,
    /// One mesh-to-view matrix per instance.
    pub instances: &'a [Matrix],
}

/// Surface data for one pixel. Matches `Surface` in `draw_meshlets.wesl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Surface {
    /// Position in mesh space.
    pub position: [f32; 3],
    /// Red, green, blue and alpha. All zero if the pixel is empty.
    pub color: [u8; 4],
    /// Rate of change in mesh position per pixel to the right.
    pub ddx: [f32; 3],
    padding: f32,
    /// Rate of change in mesh position per pixel down the image.
    pub ddy: [f32; 3],
    padding_2: f32,
}

/// Draw results and per-pixel data for one frame.
pub struct Frame {
    /// Pairs of instance and meshlet indices in draw order, with the first round first.
    pub drawn: wgpu::Buffer,
    /// Number of meshlets drawn in the first and second rounds, then the number retested.
    pub rounds: wgpu::Buffer,
    /// How each round was drawn. Matches `Draws` in `draw_meshlets.wesl`. The first word counts
    /// the indices drawn in the first round. Words 7, 15 and 19 count the indices of the second
    /// round and the meshlets of each round that didn't fit in the index buffer.
    pub draws: wgpu::Buffer,
    /// One word per tree node per instance. A value of 1 means the node passed.
    pub visited: wgpu::Buffer,
    /// Triangle IDs from `pack_triangle_id` in row order. Zero marks an empty pixel.
    pub pixels: wgpu::Buffer,
    /// One [`Surface`] per pixel, row by row.
    pub surfaces: wgpu::Buffer,
    placed: wgpu::Buffer,
    pyramid: wgpu::Texture,
}

// Buffers for writing and drawing the index buffer. The draw arguments are in `Frame::draws`.
struct Lists {
    // One uniform per round, holding its number.
    rounds: [wgpu::Buffer; 2],
    workgroups: wgpu::Buffer,
    indices: wgpu::Buffer,
    places: wgpu::Buffer,
    unindexed: wgpu::Buffer,
}

/// WESL features to turn on when you link `draw_meshlets.wesl` for this device.
pub fn shader_features(device: &wgpu::Device) -> &'static [&'static str] {
    if device.features().contains(wgpu::Features::PRIMITIVE_INDEX) {
        &["primitive_index"]
    } else {
        &[]
    }
}

pub struct Renderer {
    /// Most triangles each round can draw from the index buffer, at 12 bytes each. Meshlets that
    /// don't fit are drawn without it, which gives the same image but takes longer. Zero turns
    /// the index buffer off. Devices without `PRIMITIVE_INDEX` ignore this and never use it.
    pub most_indexed: u32,
    device: wgpu::Device,
    prepare: wgpu::ComputePipeline,
    cull: [wgpu::ComputePipeline; 2],
    visit: wgpu::ComputePipeline,
    copy_depth: wgpu::ComputePipeline,
    reduce_depth: wgpu::ComputePipeline,
    plan_indices: wgpu::ComputePipeline,
    write_indices: wgpu::ComputePipeline,
    draw_indexed: Option<wgpu::RenderPipeline>,
    draw_unindexed: wgpu::RenderPipeline,
    shade: wgpu::ComputePipeline,
}

impl Renderer {
    /// Creates the rendering pipelines from the source of `draw_meshlets.wesl`, linked with the
    /// features that [`shader_features`] returns for this device.
    pub fn new(device: &wgpu::Device, shader: &str) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("draw meshlets"),
            source: wgpu::ShaderSource::Wgsl(shader.into()),
        });
        let compute = |name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                module: &module,
                entry_point: Some(name),
                layout: None,
                cache: None,
                compilation_options: pecania::geometry_pipeline_options(&[]),
            })
        };
        let draw = |vertex, fragment| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vertex),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vertex),
                    compilation_options: pecania::geometry_pipeline_options(&[]),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fragment),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::TextureFormat::R32Uint.into())],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let indexed = !shader_features(device).is_empty();
        Self {
            most_indexed: 1 << 20,
            device: device.clone(),
            prepare: compute("prepare"),
            cull: ["cull_first", "cull_second"].map(compute),
            visit: compute("visit"),
            copy_depth: compute("copy_depth"),
            reduce_depth: compute("reduce_depth"),
            plan_indices: compute("plan_indices"),
            write_indices: compute("write_indices"),
            draw_indexed: indexed.then(|| draw("project_indexed", "name_indexed_triangle")),
            draw_unindexed: draw("project", "name_triangle"),
            shade: compute("shade"),
        }
    }

    /// Records one frame for a mesh with triangles and at least one instance.
    ///
    /// Pass a previous frame with the same image size and instance count to help skip hidden
    /// meshlets. With any such frame or none, the image stays the same except where surfaces
    /// have exactly equal depth.
    ///
    /// Panics if the image is empty, its width is not a multiple of 64, or the previous frame
    /// has a different size or instance count. Each dispatch can test at most `64 * 65535`
    /// pairs (about four million). Exceeding this limit for either instance and meshlet pairs
    /// or instance and node pairs also panics.
    ///
    /// Panics if a buffer exceeds the device limit. With wgpu's default limits the image can
    /// contain about 2.7 million pixels.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        mut camera: Camera,
        scene: Scene,
        before: Option<&Frame>,
    ) -> Frame {
        let lod = scene.lod;
        let tables = &lod.hierarchy;
        let instances = scene.instances.len() as u32;
        let (meshlets, nodes) = (tables.meshlets.len() as u32, tables.nodes.len() as u32);
        camera.counts = [instances, meshlets, nodes];
        let pairs = u64::from(instances) * u64::from(meshlets.max(nodes));
        assert!((1..=64 * 65535).contains(&pairs), "{pairs} pairs to test");

        // Reserve space for every meshlet in every instance in case all pass.
        let [width, height] = camera.image.map(|x| x as u32);
        assert!(width > 0 && height > 0 && width.is_multiple_of(64));
        let longest = self.device.limits().max_texture_dimension_2d;
        assert!(width.max(height) <= longest, "the image is too large");
        let largest = self.device.limits().max_storage_buffer_binding_size;
        let empty = |stride: u32, count: u32, usage| {
            let size = u64::from(stride) * u64::from(count);
            assert!(size <= largest, "a buffer of {size} bytes is too large");
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: usage | Usage::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let filled = |contents, usage| {
            let label = None;
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label,
                    contents,
                    usage,
                })
        };
        let uniform = filled(bytemuck::bytes_of(&camera), Usage::UNIFORM);
        let places = filled(bytemuck::cast_slice(scene.instances), Usage::STORAGE);
        let later = empty(8, instances * meshlets, Usage::STORAGE);
        let corners = 3 * tables
            .meshlets
            .iter()
            .map(|m| m.triangle_count)
            .max()
            .unwrap();

        // Each set of indexed draw arguments ends with the triangles reserved and the most
        // allowed. The second round's indices start halfway through the buffer.
        let most = self.draw_indexed.as_ref().map_or(0, |_| self.most_indexed);
        #[rustfmt::skip]
        let draws: [u32; 26] = [
            0, 1, 0, 0, 0, 0, most,
            0, 1, 3 * most, 0, 0, 0, most,
            corners, 0, 0, 0,
            corners, 0, 0, 0,
            0, 0, 0, 0,
        ];
        let lists = Lists {
            rounds: [&0u32, &1].map(|n| filled(bytemuck::bytes_of(n), Usage::UNIFORM)),
            workgroups: empty(12, 1, Usage::STORAGE | Usage::INDIRECT),
            indices: empty(24, most.max(1), Usage::STORAGE | Usage::INDEX),
            places: empty(4, instances * meshlets, Usage::STORAGE),
            unindexed: empty(4, instances * meshlets, Usage::STORAGE),
        };
        let frame = Frame {
            drawn: empty(8, instances * meshlets, Usage::STORAGE),
            rounds: filled(
                bytemuck::cast_slice(&[0u32; 3]),
                Usage::STORAGE | Usage::COPY_SRC,
            ),
            draws: filled(
                bytemuck::cast_slice(&draws),
                Usage::STORAGE | Usage::INDIRECT | Usage::COPY_SRC,
            ),
            visited: empty(4, instances * nodes, Usage::STORAGE),
            pixels: empty(4, width * height, Usage::COPY_DST),
            surfaces: empty(size_of::<Surface>() as u32, width * height, Usage::STORAGE),
            // A matrix, a view and one word, padded to a multiple of 16 bytes.
            placed: empty(64 + 176 + 16, instances, Usage::STORAGE),
            pyramid: self.texture(
                [width, height],
                width.max(height).ilog2() + 1,
                wgpu::TextureFormat::R32Float,
                wgpu::TextureUsages::STORAGE_BINDING,
            ),
        };

        // Without a previous frame, the new pyramid contains zeros. In reversed depth this
        // means infinitely far away, so nothing is hidden.
        let before = before.unwrap_or(&frame);
        assert_eq!(before.placed.size(), frame.placed.size());
        assert_eq!(before.pyramid.size(), frame.pyramid.size());
        let whole = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let pyramid = whole(&frame.pyramid);

        // Prepare each instance and build the first draw list.
        let groups = instances.div_ceil(64);
        let bindings = [(0, &uniform), (1, &places), (2, &frame.placed)];
        self.run(encoder, &self.prepare, [groups, 1], &bindings, &[]);
        let bindings = [
            (0, &uniform),
            (3, &frame.placed),
            (4, &lod.meshlets),
            (5, &lod.bounds),
            (6, &lod.groups),
            (8, &frame.drawn),
            (9, &frame.rounds),
            (15, &later),
            (18, &before.placed),
        ];
        let groups = (instances * meshlets).div_ceil(64);
        let views = [(19, &whole(&before.pyramid))];
        self.run(encoder, &self.cull[0], [groups, 1], &bindings, &views);

        // Build the depth pyramid from the first draw.
        let target = |format| {
            let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
            self.texture([width, height], 1, format, usage)
        };
        let names = target(wgpu::TextureFormat::R32Uint);
        let depth = whole(&target(DEPTH));
        let images = [&whole(&names), &depth];
        self.draw(encoder, 0, scene, &frame, &lists, images);
        self.build_pyramid(encoder, &depth, &frame.pyramid);

        // Retest deferred meshlets against the new depth and draw those still visible.
        let bindings = [
            (3, &frame.placed),
            (5, &lod.bounds),
            (8, &frame.drawn),
            (9, &frame.rounds),
            (16, &later),
        ];
        self.run(
            encoder,
            &self.cull[1],
            [groups, 1],
            &bindings,
            &[(19, &pyramid)],
        );
        self.draw(encoder, 1, scene, &frame, &lists, images);

        // Shade the nearest triangle at each pixel.
        let bindings = [
            (1, &places),
            (3, &frame.placed),
            (4, &lod.meshlets),
            (10, &frame.drawn),
            (11, &lod.vertices),
            (12, &lod.triangles),
            (13, scene.positions),
            (23, &frame.surfaces),
        ];
        let groups = [width.div_ceil(8), height.div_ceil(8)];
        let views = [(22, &whole(&names))];
        self.run(encoder, &self.shade, groups, &bindings, &views);

        // Save node test results and per-pixel triangle IDs for inspection.
        let bindings = [
            (0, &uniform),
            (3, &frame.placed),
            (7, &lod.nodes),
            (14, &frame.visited),
        ];
        let groups = (instances * nodes).div_ceil(64);
        self.run(encoder, &self.visit, [groups, 1], &bindings, &[]);
        encoder.copy_texture_to_buffer(
            names.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &frame.pixels,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * width),
                    rows_per_image: None,
                },
            },
            names.size(),
        );
        frame
    }

    fn texture(
        &self,
        [width, height]: [u32; 2],
        levels: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: usage | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    fn bind(
        &self,
        layout: wgpu::BindGroupLayout,
        buffers: &[(u32, &wgpu::Buffer)],
        views: &[(u32, &wgpu::TextureView)],
    ) -> wgpu::BindGroup {
        let buffers = buffers.iter().map(|&(i, b)| (i, b.as_entire_binding()));
        let views = views
            .iter()
            .map(|&(i, view)| (i, wgpu::BindingResource::TextureView(view)));
        let entries: Vec<_> = buffers
            .chain(views)
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &entries,
        })
    }

    fn run(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        [x, y]: [u32; 2],
        buffers: &[(u32, &wgpu::Buffer)],
        views: &[(u32, &wgpu::TextureView)],
    ) {
        let bindings = self.bind(pipeline.get_bind_group_layout(0), buffers, views);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }

    // Write the index buffer for one round and draw it. Then draw the meshlets that didn't fit,
    // with one draw instance each. Only the first round clears the image.
    fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        round: usize,
        scene: Scene,
        frame: &Frame,
        lists: &Lists,
        [names, depth]: [&wgpu::TextureView; 2],
    ) {
        // Run one workgroup per meshlet.
        let buffers = [
            (9, &frame.rounds),
            (17, &lists.rounds[round]),
            (24, &frame.draws),
            (26, &lists.workgroups),
        ];
        self.run(encoder, &self.plan_indices, [1, 1], &buffers, &[]);
        let buffers = [
            (3, &frame.placed),
            (4, &scene.lod.meshlets),
            (10, &frame.drawn),
            (12, &scene.lod.triangles),
            (17, &lists.rounds[round]),
            (24, &frame.draws),
            (27, &lists.indices),
            (28, &lists.places),
            (30, &lists.unindexed),
        ];
        let bindings = self.bind(self.write_indices.get_bind_group_layout(0), &buffers, &[]);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.write_indices);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups_indirect(&lists.workgroups, 0);
        }

        // Bind the buffers that both kinds of draw read, then those of each kind.
        let shared = [
            (3, &frame.placed),
            (4, &scene.lod.meshlets),
            (10, &frame.drawn),
            (11, &scene.lod.vertices),
            (13, scene.positions),
        ];
        let bind = |pipeline: &wgpu::RenderPipeline, own: &[(u32, &wgpu::Buffer)]| {
            let buffers = [&shared, own].concat();
            self.bind(pipeline.get_bind_group_layout(0), &buffers, &[])
        };
        let indexed = self
            .draw_indexed
            .as_ref()
            .map(|pipeline| (pipeline, bind(pipeline, &[(29, &lists.places)])));
        let own = [
            (12, &scene.lod.triangles),
            (17, &lists.rounds[round]),
            (25, &frame.draws),
            (31, &lists.unindexed),
        ];
        let unindexed = bind(&self.draw_unindexed, &own);

        let (color_load, depth_load) = if round == 0 {
            let color = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
            (color, wgpu::LoadOp::Clear(0.))
        } else {
            (wgpu::LoadOp::Load, wgpu::LoadOp::Load)
        };
        let store = wgpu::StoreOp::Store;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("draw meshlets"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: names,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: color_load,
                    store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        if let Some((pipeline, bindings)) = &indexed {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bindings, &[]);
            pass.set_index_buffer(lists.indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed_indirect(&frame.draws, 28 * round as u64);
        }
        pass.set_pipeline(&self.draw_unindexed);
        pass.set_bind_group(0, &unindexed, &[]);
        pass.draw_indirect(&frame.draws, 56 + 16 * round as u64);
    }

    fn build_pyramid(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        pyramid: &wgpu::Texture,
    ) {
        let levels: Vec<_> = (0..pyramid.mip_level_count())
            .map(|level| {
                pyramid.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        for (n, level) in levels.iter().enumerate() {
            let groups = [pyramid.width(), pyramid.height()].map(|x| (x >> n).max(1).div_ceil(8));
            if n == 0 {
                let views = [(20, depth), (21, level)];
                self.run(encoder, &self.copy_depth, groups, &[], &views);
            } else {
                let views = [(19, &levels[n - 1]), (21, level)];
                self.run(encoder, &self.reduce_depth, groups, &[], &views);
            }
        }
    }
}
