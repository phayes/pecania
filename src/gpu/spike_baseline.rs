//! Spike baseline: today's patch-and-ribbon edge flips, with a whole batch
//! of meshes uploaded as the disconnected parts of one [`GpuEditableMesh`],
//! so the cross-patch passes are recorded once per batch.
use super::bench_meshes::BenchMesh;
use super::editable::inspect;
use super::{EdgeFlipQuery, EditCapacity, FlipStatus, GpuEditableMesh, GpuError, pipeline};
use crate::test_support::read_buffer as read_words;
use crate::{Mesh, MeshBuilder};
use wgpu::util::DeviceExt;

/// The Delaunay example's rule as a pipeline, and the flip query it uses.
pub struct Baseline {
    query: EdgeFlipQuery,
    layout: wgpu::BindGroupLayout,
    delaunay: wgpu::ComputePipeline,
}

/// A batch of meshes joined into one CPU mesh at the default patch size.
pub struct BaselineInput {
    pub mesh: Mesh,
    positions: Vec<[f32; 4]>,
    /// Where each mesh's vertices start in the joined mesh, then the total.
    vertex_starts: Vec<u32>,
}

/// One fresh upload of a [`BaselineInput`].
pub struct BaselineBatch {
    pub gpu: GpuEditableMesh,
    positions: wgpu::Buffer,
}

/// Outcomes of one baseline batch, counted over every edge.
#[derive(Debug, Default, Clone, Copy)]
pub struct BaselineStats {
    pub flipped: u32,
    /// Boundary edges and degenerate quads have no candidate.
    pub ineligible: u32,
    /// Lost a shared vertex to another flip.
    pub lost: u32,
    /// A cross-patch flip still waiting when the rounds ran out.
    pub retry: u32,
    /// The other diagonal was already an edge.
    pub joined: u32,
    /// A patch had no room for the flip.
    pub out_of_room: u32,
}

impl BaselineInput {
    /// Joins `meshes` into one mesh of disconnected parts and builds it
    /// with the default patch size.
    pub fn new(meshes: &[BenchMesh]) -> Self {
        let (mut positions, mut triangles, mut vertex_starts) = (Vec::new(), Vec::new(), vec![0]);
        for mesh in meshes {
            let base = positions.len() as u32;
            positions.extend_from_slice(&mesh.positions);
            triangles.extend(mesh.triangles.iter().map(|t| t.map(|v| v + base)));
            vertex_starts.push(positions.len() as u32);
        }
        let mesh = MeshBuilder::new()
            .positions(&positions)
            .triangles(&triangles)
            .build()
            .unwrap();
        Self {
            mesh,
            positions: positions.iter().map(|&[x, y, z]| [x, y, z, 1.]).collect(),
            vertex_starts,
        }
    }

    /// Uploads the joined mesh with the default spare capacity.
    pub fn upload(&self, device: &wgpu::Device) -> Result<BaselineBatch, GpuError> {
        pipeline::check_binding(
            &device.limits(),
            16 * self.positions.len() as u64,
            "patch positions",
        )?;
        Ok(BaselineBatch {
            gpu: GpuEditableMesh::upload(device, &self.mesh, EditCapacity::default())?,
            positions: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spike baseline positions"),
                contents: bytemuck::cast_slice(&self.positions),
                usage: wgpu::BufferUsages::STORAGE,
            }),
        })
    }

    /// Reads `batch` back and returns each original mesh's triangles, with
    /// that mesh's own vertex numbering. Triangles come back in no
    /// particular order.
    pub fn read(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batch: &BaselineBatch,
    ) -> Vec<Vec<[u32; 3]>> {
        let arena = read_words(device, queue, batch.gpu.arena());
        let masks = read_words(device, queue, batch.gpu.masks());
        let maps = read_words(device, queue, batch.gpu.maps());
        inspect::check_invariants(&arena, &masks, &maps);
        let mut meshes = vec![Vec::new(); self.vertex_starts.len() - 1];
        for view in inspect::patch_views(&arena, &masks) {
            for face in view.owned_faces {
                let m = self
                    .vertex_starts
                    .partition_point(|&start| start <= face[0])
                    - 1;
                let range = self.vertex_starts[m]..self.vertex_starts[m + 1];
                assert!(face.iter().all(|v| range.contains(v)), "joined components");
                meshes[m].push(face.map(|v| v - range.start));
            }
        }
        meshes
    }
}

impl BaselineBatch {
    /// Bytes of resident topology: the arena, its masks and its maps.
    pub fn topology_bytes(&self) -> u64 {
        self.gpu.arena().size() + self.gpu.masks().size() + self.gpu.maps().size()
    }

    /// Bytes of scratch storage one batch allocates, worked out from the
    /// sizes `EdgeFlipQuery` and its cross-patch rounds allocate: per edge
    /// ID, 7 words of flip state, 2 of statuses and a 6-word request; per
    /// vertex ID, claims, partners, a taken word and a 14-word record;
    /// 8 words per patch; a copy of the masks and, for an explicit edge list,
    /// a request bitset. Small fixed buffers are
    /// left out.
    pub fn scratch_bytes(&self, all: bool) -> u64 {
        let edges = u64::from(self.gpu.edge_capacity());
        let vertices = u64::from(self.gpu.vertex_capacity());
        let patches = u64::from(self.gpu.patch_count());
        let mask = if all { edges.div_ceil(32) } else { 0 };
        4 * (15 * edges + 17 * vertices + 8 * patches + mask) + self.gpu.masks().size()
    }
}

impl Baseline {
    pub fn new(device: &wgpu::Device) -> Self {
        // The example's shader, linked against the packaged library.
        let mut resolver = wesl::resolver::StandardResolver::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/examples/shaders"
        ));
        resolver.add_package(&crate::mopmesh::PACKAGE);
        let wgsl = wesl::Compiler::default()
            .with_resolver(resolver)
            .compile_module(&"package::delaunay".parse().unwrap())
            .expect("link the Delaunay example")
            .to_string();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spike baseline Delaunay"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });

        // Positions at group 0, the library's flip pass at group 1.
        let query = EdgeFlipQuery::new(device);
        let layout = pipeline::buffer_layout_at(
            device,
            "spike baseline Delaunay",
            &[(0, wgpu::BufferBindingType::Storage { read_only: true })],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("spike baseline Delaunay"),
            bind_group_layouts: &[Some(&layout), Some(query.pass_layout())],
            immediate_size: 0,
        });
        let delaunay = pipeline::compute_pipeline_no_zero_fill(
            device,
            "spike baseline Delaunay",
            &module,
            "flip",
            Some(&pipeline_layout),
        );
        Self {
            query,
            layout,
            delaunay,
        }
    }

    /// Records one batch of the Delaunay rule: the example's dispatch, then
    /// the cross-patch rounds. Returns the status buffer, one word per edge
    /// ID.
    pub fn encode_delaunay(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        batch: &mut BaselineBatch,
    ) -> Result<wgpu::Buffer, GpuError> {
        let pass = self.query.begin_pass(device, &mut batch.gpu)?;
        let own = pipeline::bind_buffers(
            device,
            "spike baseline Delaunay",
            &self.layout,
            &[&batch.positions],
        );
        pipeline::dispatch_grid_groups(
            encoder,
            "delaunay interior",
            &self.delaunay,
            &[&own, pass.bind_group()],
            pass.patch_grid(),
        );
        let statuses = self.query.finish_pass(device, encoder, &batch.gpu, pass)?;
        Ok(statuses.buffer().clone())
    }

    /// Records one batch requesting every edge ID below `edge_count`.
    /// Returns the status buffer.
    pub fn encode_all(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        batch: &mut BaselineBatch,
        edge_count: u32,
    ) -> Result<wgpu::Buffer, GpuError> {
        let edges: Vec<u32> = (0..edge_count).collect();
        let statuses = self.query.encode(device, encoder, &mut batch.gpu, &edges)?;
        Ok(statuses.buffer().clone())
    }

    /// The benchmark never adds or removes edge IDs. Check that the
    /// unused suffix stays empty and every requested ID has a final status.
    pub fn stats(words: &[u32], edges: u32, all: bool) -> BaselineStats {
        let (live, spare) = words.split_at(edges as usize);
        assert!(spare.iter().all(|&w| w == 0));
        let mut stats = BaselineStats::default();
        for &word in live {
            match FlipStatus::from_word(word) {
                Some(FlipStatus::Flipped) => stats.flipped += 1,
                Some(FlipStatus::Boundary | FlipStatus::Degenerate) => stats.ineligible += 1,
                Some(FlipStatus::LostClaim) => stats.lost += 1,
                Some(FlipStatus::Retry) => stats.retry += 1,
                Some(FlipStatus::Connected) => stats.joined += 1,
                Some(FlipStatus::OutOfCapacity) => stats.out_of_room += 1,
                None if word == 0 && !all => {}
                _ => panic!("unexpected final patch status {word}"),
            }
        }
        stats
    }
}
