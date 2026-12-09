//! Benchmark-only variants of the crate's flip kernel for the phase 1
//! benchmark gate (P1.7), each changing one factor of `flat_flip`, and the
//! batches they run on. Each variant's output equals `flat_flip`'s for the
//! same input and parameters; only its cost differs.
use super::kernel::{FlipKernel, GpuBatch, Params, Results, compile, compile_with, read_words};
use super::layout::{
    DESC_WORDS, FLIP_RESULT_WORDS, FlatBatch, HEADER_WORDS, MeshDesc, flip_claim_words,
};
use wgpu::util::DeviceExt;

/// The library kernel, or one variant of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// `flat_flip` itself.
    Library,
    /// Each round clears only pending candidates' corner claims
    /// (`flat_bench_pending.wesl`).
    PendingClear,
    /// Each round clears every claim twice, each clear followed by its
    /// barrier (`flat_bench_double_clear.wesl`).
    DoubleClear,
    /// One word per candidate, corners re-read from the mesh
    /// (`flat_bench_one_word.wesl`).
    OneWord,
    /// Claims and taken bits in workgroup memory
    /// (`flat_bench_wg_claims.wesl`).
    WorkgroupClaims,
    /// Relations in three separate buffers (`flat_bench_split.wesl`).
    Split,
}

impl Variant {
    /// Every variant other than the library.
    pub const ALL: [Variant; 5] = [
        Variant::PendingClear,
        Variant::DoubleClear,
        Variant::OneWord,
        Variant::WorkgroupClaims,
        Variant::Split,
    ];

    /// A short name for tables.
    pub fn name(self) -> &'static str {
        match self {
            Variant::Library => "library",
            Variant::PendingClear => "pending-corner clear",
            Variant::DoubleClear => "double clear",
            Variant::OneWord => "one-word candidates",
            Variant::WorkgroupClaims => "workgroup claims",
            Variant::Split => "separate buffers",
        }
    }

    /// Words of workgroup claims a [`Variant::WorkgroupClaims`] kernel needs
    /// for `batch`: the most any of its meshes needs.
    pub fn claim_words(batch: &FlatBatch) -> u32 {
        batch
            .descs
            .iter()
            .map(|d| flip_claim_words(d.vertex_capacity) as u32)
            .max()
            .unwrap_or(1)
            .max(1)
    }

    /// Compiles this variant with `lanes` per workgroup, zero-filling
    /// workgroup memory only if `zero_fill`. A
    /// [`Variant::WorkgroupClaims`] kernel gets `claim_words` words of
    /// workgroup claims; the others ignore it. Panics if the device cannot
    /// give a workgroup that much memory.
    pub fn kernel(
        self,
        device: &wgpu::Device,
        lanes: u32,
        zero_fill: bool,
        claim_words: u32,
    ) -> FlipKernel {
        let (wgsl, extra) = match self {
            Variant::Library => (
                include_str!(concat!(env!("OUT_DIR"), "/flat_flip.wgsl")).to_string(),
                0,
            ),
            Variant::PendingClear => (compile("flat_bench_pending"), 0),
            Variant::DoubleClear => (compile("flat_bench_double_clear"), 0),
            Variant::OneWord => (compile("flat_bench_one_word"), 0),
            Variant::WorkgroupClaims => {
                let limit = device.limits().max_compute_workgroup_storage_size;
                assert!(
                    4 * claim_words + 256 <= limit,
                    "{claim_words} claim words do not fit in {limit} bytes of workgroup memory"
                );
                (
                    compile_with("flat_bench_wg_claims", &[("CLAIM_WORDS", claim_words)]),
                    0,
                )
            }
            Variant::Split => (compile("flat_bench_split"), 3),
        };
        FlipKernel::from_wgsl_with(device, &wgsl, lanes, extra, zero_fill)
    }
}

/// A [`FlatBatch`] on the GPU in the layout one [`Variant`] reads.
pub struct VariantBatch {
    pub variant: Variant,
    /// The batch as built by the library.
    pub batch: FlatBatch,
    /// The buffers the kernel binds: for [`Variant::Split`] the mesh buffer
    /// holds only the header and descriptors; for [`Variant::OneWord`] the
    /// descriptors' edit bases are packed for one-word candidates.
    pub gpu: GpuBatch,
    /// [`Variant::Split`]'s EV, FE and EF buffers.
    relations: Option<[wgpu::Buffer; 3]>,
}

impl VariantBatch {
    /// Uploads `batch` for `variant`, with scratch filled with
    /// `scratch_fill`.
    pub fn upload(
        device: &wgpu::Device,
        batch: &FlatBatch,
        variant: Variant,
        scratch_fill: u32,
    ) -> Self {
        let mut uploaded = batch.clone();
        let mut relations = None;
        match variant {
            Variant::OneWord => {
                // Each mesh's edit scratch: results, a word per candidate, a
                // status per edge.
                let mut base = 0;
                for d in &mut uploaded.descs {
                    d.edit_base = base;
                    base += FLIP_RESULT_WORDS + 2 * d.edge_capacity;
                }
                uploaded.edit_words = base;
                write_descs(&mut uploaded.words, &uploaded.descs);
            }
            Variant::Split => {
                // Move each relation into its own buffer, rebasing the
                // descriptors on it.
                let mut parts = [Vec::new(), Vec::new(), Vec::new()];
                for d in &mut uploaded.descs {
                    let rows = [
                        (&mut d.ev, 2 * d.edge_capacity),
                        (&mut d.fe, 3 * d.face_capacity),
                        (&mut d.ef, 2 * d.edge_capacity),
                    ];
                    for ((start, len), part) in rows.into_iter().zip(&mut parts) {
                        let from = *start as usize;
                        *start = part.len() as u32;
                        part.extend_from_slice(&batch.words[from..from + len as usize]);
                    }
                }
                uploaded
                    .words
                    .truncate(HEADER_WORDS + DESC_WORDS * batch.descs.len());
                write_descs(&mut uploaded.words, &uploaded.descs);
                relations = Some(parts.map(|words| {
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("flat split relation"),
                        contents: bytemuck::cast_slice(&[&words[..], &[0]].concat()),
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    })
                }));
            }
            _ => {}
        }
        Self {
            variant,
            batch: batch.clone(),
            gpu: GpuBatch::upload(device, &uploaded, scratch_fill),
            relations,
        }
    }

    /// Records one dispatch of `kernel`, which must be this batch's
    /// variant, with `params`.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        kernel: &FlipKernel,
        params: Params,
    ) {
        let extra: Vec<&wgpu::Buffer> = self.relations.iter().flatten().collect();
        self.gpu
            .encode_with(device, encoder, kernel, params, &extra);
    }

    /// Reads the meshes back as a packed buffer in [`batch`](Self::batch)'s
    /// layout, whatever layout the variant uses.
    pub fn mesh_words(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<u32> {
        let Some(relations) = &self.relations else {
            // Only the descriptors may differ from the library's layout.
            let mut words = read_words(device, queue, &self.gpu.mesh);
            write_descs(&mut words, &self.batch.descs);
            return words;
        };
        let parts = relations.each_ref().map(|b| read_words(device, queue, b));
        let mut words = self.batch.words.clone();
        for (d, split) in self.batch.descs.iter().zip(&self.gpu.descs) {
            let rows = [
                (d.ev, split.ev, 2 * d.edge_capacity),
                (d.fe, split.fe, 3 * d.face_capacity),
                (d.ef, split.ef, 2 * d.edge_capacity),
            ];
            for ((to, from, len), part) in rows.into_iter().zip(&parts) {
                words[to as usize..][..len as usize]
                    .copy_from_slice(&part[from as usize..][..len as usize]);
            }
        }
        words
    }

    /// Each mesh's result block and per-edge statuses.
    pub fn results(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<(Results, Vec<u32>)> {
        let edits = read_words(device, queue, &self.gpu.edits);
        self.gpu
            .descs
            .iter()
            .map(|d| {
                let stride = if self.variant == Variant::OneWord {
                    1
                } else {
                    5
                };
                let at = d.edit_base + FLIP_RESULT_WORDS + stride * d.edge_capacity;
                let statuses = edits[at as usize..][..d.edge_count as usize].to_vec();
                (super::kernel::results(&edits, d), statuses)
            })
            .collect()
    }

    /// Each mesh's result block alone, copied out of the edit buffer so
    /// that only those words cross to the CPU. Blocks until the GPU has
    /// finished all submitted work.
    pub fn result_blocks(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Results> {
        // Gather the blocks into one small buffer.
        let block = u64::from(FLIP_RESULT_WORDS) * 4;
        let gathered = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flat result blocks"),
            size: block * self.gpu.descs.len().max(1) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        for (m, d) in self.gpu.descs.iter().enumerate() {
            let from = u64::from(d.edit_base) * 4;
            encoder.copy_buffer_to_buffer(
                &self.gpu.edits,
                from,
                &gathered,
                block * m as u64,
                block,
            );
        }
        queue.submit([encoder.finish()]);

        // Decode them as if each started an edit buffer.
        let words = read_words(device, queue, &gathered);
        words
            .chunks(FLIP_RESULT_WORDS as usize)
            .take(self.gpu.descs.len())
            .map(|w| {
                let d = MeshDesc {
                    edit_base: 0,
                    ..self.gpu.descs[0]
                };
                super::kernel::results(w, &d)
            })
            .collect()
    }

    /// Bytes of resident topology: the mesh buffer, and for
    /// [`Variant::Split`] its relation buffers.
    pub fn resident_bytes(&self) -> u64 {
        let relations: u64 = self.relations.iter().flatten().map(|b| b.size()).sum();
        self.gpu.mesh.size() + relations
    }

    /// Bytes of storage scratch the kernel uses: the edit buffer, and the
    /// claim buffer unless claims are in workgroup memory.
    pub fn scratch_bytes(&self) -> u64 {
        let claims = if self.variant == Variant::WorkgroupClaims {
            0
        } else {
            self.gpu.claims.size()
        };
        self.gpu.edits.size() + claims
    }
}

/// Writes `descs` into the descriptor rows of packed buffer `words`.
fn write_descs(words: &mut [u32], descs: &[MeshDesc]) {
    for (m, d) in descs.iter().enumerate() {
        let at = HEADER_WORDS + DESC_WORDS * m;
        words[at..at + DESC_WORDS].copy_from_slice(&d.words());
    }
}

#[cfg(test)]
mod tests {
    use super::super::kernel::Rule;
    use super::super::layout::MeshInput;
    use super::*;
    use crate::gpu::spike_mesh;
    use crate::gpu::test_support;

    /// Scratch contents a kernel must not depend on.
    const DIRTY: u32 = 0xdead_beef;

    /// The spike's four inputs at about `faces` faces, each copy varied.
    fn batch(faces: u32) -> FlatBatch {
        let meshes: Vec<_> = spike_mesh::inputs(faces)
            .iter()
            .enumerate()
            .map(|(i, m)| spike_mesh::varied(m, i as u32))
            .collect();
        let inputs: Vec<_> = meshes
            .iter()
            .map(|m| MeshInput::new(&m.positions, &m.triangles))
            .collect();
        FlatBatch::build(&inputs).unwrap()
    }

    /// The bench-only copies of the library's quad, select and batch modules
    /// must stay exact copies, so the separate-buffers variant differs from
    /// the library only in its layout module.
    #[test]
    fn split_copies_match_the_library() {
        let pairs = [
            (
                include_str!("../../../shaders/flat/quad.wesl"),
                include_str!("../../../runtime_shaders/flat_split/quad.wesl"),
            ),
            (
                include_str!("../../../shaders/flat/select.wesl"),
                include_str!("../../../runtime_shaders/flat_split/select.wesl"),
            ),
            (
                include_str!("../../../shaders/flat/batch.wesl"),
                include_str!("../../../runtime_shaders/flat_split/batch.wesl"),
            ),
        ];
        for (library, copy) in pairs {
            assert_eq!(library, copy);
        }
    }

    #[test]
    fn variants_compile_to_one_entry_point() {
        for name in [
            "flat_bench_pending",
            "flat_bench_double_clear",
            "flat_bench_one_word",
            "flat_bench_split",
        ] {
            let wgsl = compile(name);
            assert_eq!(wgsl.matches("@compute").count(), 1, "{name}");
        }
        let wgsl = compile_with("flat_bench_wg_claims", &[("CLAIM_WORDS", 64)]);
        assert_eq!(wgsl.matches("@compute").count(), 1);
    }

    /// Each variant, from dirty scratch, leaves the same relations, statuses
    /// and result blocks as `flat_flip`, at 128 and 256 lanes: for one pass
    /// requesting every edge, one cut short at two rounds so that some
    /// requests are left to retry, and up to eight passes of the valence
    /// rule.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn variants_match_the_library_kernel() {
        let (device, queue) = test_support::device(wgpu::Limits::default());
        let batch = batch(512);
        let claim_words = Variant::claim_words(&batch);
        let settings = [
            Params {
                rounds: 48,
                ..Params::once(Rule::All, 7)
            },
            Params {
                rounds: 48,
                passes: 8,
                ..Params::once(Rule::Valence, 11)
            },
            Params {
                rounds: 2,
                ..Params::once(Rule::All, 5)
            },
        ];
        for lanes in [128, 256] {
            let library = Variant::Library.kernel(&device, lanes, false, claim_words);
            for params in settings {
                // The library's output.
                let expected = VariantBatch::upload(&device, &batch, Variant::Library, DIRTY);
                expected.gpu.run(&device, &queue, &library, params);
                let words = expected.mesh_words(&device, &queue);
                let results = expected.results(&device, &queue);
                let flips: u32 = results.iter().map(|(r, _)| r.flips_total).sum();
                assert!(flips > 0, "{params:?}");
                println!("{lanes} lanes, {:?}: {flips} flips", params.rule);

                // Each variant's.
                for variant in Variant::ALL {
                    let kernel = variant.kernel(&device, lanes, false, claim_words);
                    let gpu = VariantBatch::upload(&device, &batch, variant, DIRTY);
                    let mut encoder = device.create_command_encoder(&Default::default());
                    gpu.encode(&device, &mut encoder, &kernel, params);
                    queue.submit([encoder.finish()]);
                    let what = format!("{} at {lanes} lanes, {params:?}", variant.name());
                    assert!(
                        words == gpu.mesh_words(&device, &queue),
                        "{what}: relations"
                    );
                    assert_eq!(results, gpu.results(&device, &queue), "{what}");
                }
            }
        }
    }
}
