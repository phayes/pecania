//! A small renderer for meshlets. It culls on the GPU, then draws the remaining meshlets with one
//! indirect call and stores the triangle that covers each pixel.
use pecania::wgpu::{self, BufferUsages as Usage, util::DeviceExt};
use pecania::workgroup::gpu::MeshletLod;

/// Format of the depth buffer. Nearer surfaces have larger values.
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// A column-major matrix, as WGSL stores it.
pub type Matrix = [[f32; 4]; 4];

/// The camera and the tests to run. Matches `Camera` in `draw_meshlets.wesl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Camera {
    /// The projection. Depth must run from 1 at the near plane to 0 far away. It must not mirror
    /// the image.
    pub clip_from_view: Matrix,
    /// Image size in pixels.
    pub image: [f32; 2],
    /// Distance to the near plane.
    pub near: f32,
    /// Accepted error in pixels.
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

    /// Also draws the meshlets that face away or lie outside the view. The image stays the same.
    pub fn draw_unseen(mut self) -> Self {
        self.skip_unseen = 0;
        self
    }
}

/// One mesh and the places where it is drawn.
#[derive(Clone, Copy)]
pub struct Scene<'a> {
    pub lod: &'a MeshletLod,
    /// The vertex buffer that the meshlets were built from.
    pub positions: &'a wgpu::Buffer,
    /// A matrix from mesh space to view space per instance.
    pub instances: &'a [Matrix],
}

/// The buffers and image of one frame.
pub struct Frame {
    /// Pairs of instance and meshlet number, for as many entries as `arguments` says.
    pub drawn: wgpu::Buffer,
    /// Arguments of the draw. The second word is the number of drawn meshlets.
    pub arguments: wgpu::Buffer,
    /// One word per tree node of each instance, 1 if its test passed.
    pub visited: wgpu::Buffer,
    /// The triangle in each pixel, row by row, as `pack_triangle_id` stores it.
    pub pixels: wgpu::Buffer,
}

pub struct Renderer {
    device: wgpu::Device,
    prepare: wgpu::ComputePipeline,
    cull: wgpu::ComputePipeline,
    visit: wgpu::ComputePipeline,
    draw: wgpu::RenderPipeline,
}

impl Renderer {
    /// `shader` is the linked source of `draw_meshlets.wesl`.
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
        let draw = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("draw meshlets"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("project"),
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
                entry_point: Some("name_triangle"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::R32Uint.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            device: device.clone(),
            prepare: compute("prepare"),
            cull: compute("cull"),
            visit: compute("visit"),
            draw,
        }
    }

    /// Records one frame. The image width must be a multiple of 64. Pass a mesh with triangles and
    /// at least one instance. Panics above about four million pairs of instance and meshlet, which
    /// is the most that one dispatch can test.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        mut camera: Camera,
        scene: Scene,
    ) -> Frame {
        let tables = &scene.lod.hierarchy;
        let instances = scene.instances.len() as u32;
        let (meshlets, nodes) = (tables.meshlets.len() as u32, tables.nodes.len() as u32);
        camera.counts = [instances, meshlets, nodes];
        let pairs = u64::from(instances) * u64::from(meshlets.max(nodes));
        assert!((1..=64 * 65535).contains(&pairs), "{pairs} pairs to test");

        // The view of an instance takes 176 bytes. In the worst case every meshlet is drawn.
        let storage = |size: u32| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: size.into(),
                usage: Usage::STORAGE | Usage::COPY_SRC,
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
        let largest = tables.meshlets.iter().map(|m| m.triangle_count).max();
        let views = storage(176 * instances);
        let frame = Frame {
            drawn: storage(8 * instances * meshlets),
            arguments: filled(
                bytemuck::cast_slice(&[3 * largest.unwrap_or(0), 0, 0, 0]),
                Usage::STORAGE | Usage::INDIRECT | Usage::COPY_SRC,
            ),
            visited: storage(4 * instances * nodes),
            pixels: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("triangle of each pixel"),
                size: (4. * camera.image[0] * camera.image[1]) as u64,
                usage: Usage::COPY_SRC | Usage::COPY_DST,
                mapped_at_creation: false,
            }),
        };

        let bind = |layout, buffers: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = buffers
                .iter()
                .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &entries,
            })
        };

        // Choose the meshlets.
        let lod = scene.lod;
        let mut run =
            |pipeline: &wgpu::ComputePipeline, items: u32, buffers: &[(u32, &wgpu::Buffer)]| {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind(pipeline.get_bind_group_layout(0), buffers), &[]);
                pass.dispatch_workgroups(items.div_ceil(64), 1, 1);
            };
        run(
            &self.prepare,
            instances,
            &[(0, &uniform), (1, &places), (2, &views)],
        );
        run(
            &self.cull,
            instances * meshlets,
            &[
                (0, &uniform),
                (3, &views),
                (4, &lod.meshlets),
                (5, &lod.bounds),
                (6, &lod.groups),
                (8, &frame.drawn),
                (9, &frame.arguments),
            ],
        );
        run(
            &self.visit,
            instances * nodes,
            &[
                (0, &uniform),
                (3, &views),
                (7, &lod.nodes),
                (14, &frame.visited),
            ],
        );

        // Draw them. Each instance of the draw is one meshlet.
        let size = wgpu::Extent3d {
            width: camera.image[0] as u32,
            height: camera.image[1] as u32,
            depth_or_array_layers: 1,
        };
        let target = |format, usage| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let names = target(wgpu::TextureFormat::R32Uint, wgpu::TextureUsages::COPY_SRC);
        let depth = target(DEPTH, wgpu::TextureUsages::empty());
        let bindings = bind(
            self.draw.get_bind_group_layout(0),
            &[
                (0, &uniform),
                (1, &places),
                (4, &lod.meshlets),
                (10, &frame.drawn),
                (11, &lod.vertices),
                (12, &lod.triangles),
                (13, scene.positions),
            ],
        );
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("draw meshlets"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &names.create_view(&Default::default()),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth.create_view(&Default::default()),
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.draw);
            pass.set_bind_group(0, &bindings, &[]);
            pass.draw_indirect(&frame.arguments, 0);
        }
        encoder.copy_texture_to_buffer(
            names.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &frame.pixels,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * size.width),
                    rows_per_image: None,
                },
            },
            size,
        );
        frame
    }
}
