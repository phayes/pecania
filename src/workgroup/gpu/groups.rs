//! Group nearby meshlets at one level and lock shared positions so the groups can be simplified
//! independently without leaving gaps.
use super::{DevicePass, Kernel, Runtime, SetupError, input, require, storage, storage_limit};
use nibe_gpu::plan::Dispatch;

// Match the window sizes and workspace layout in the partition, link and lock shaders.
const WINDOW_MESHLETS: u32 = 512;
const WINDOW_WORDS_PER_MESHLET: u64 = 8;
const MESHLETS_PER_TILE: u32 = 64;
const TILE: u32 = 1024;

/// The meshlets of one level. Their vertex lists fill `vertices` without gaps.
#[derive(Clone, Copy, Debug)]
pub(super) struct Level<'a> {
    pub meshlets: &'a wgpu::Buffer,
    pub bounds: &'a wgpu::Buffer,
    pub vertices: &'a wgpu::Buffer,
    pub meshlet_count: u32,
    /// Total length of the vertex lists.
    pub entries: u32,
}

/// Map mesh vertices to shared positions.
#[derive(Debug)]
pub(super) struct Places<'a> {
    /// One position ID per vertex. Vertices on opposite sides of a seam can share an ID.
    pub numbers: &'a wgpu::Buffer,
    pub vertices: u32,
    /// Number of different positions.
    pub count: u32,
}

/// Ordered passes that identify shared positions and group the meshlets.
#[derive(Debug)]
pub(super) struct GroupPass {
    steps: [DevicePass; 4],
    keys: wgpu::Buffer,
    order: wgpu::Buffer,
    links: wgpu::Buffer,
    groups: wgpu::Buffer,
}

impl GroupPass {
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        for step in &self.steps {
            step.encode(encoder);
        }
    }

    /// Returns one representative meshlet index per meshlet. Members of a group share the same
    /// index.
    pub fn groups(&self) -> &wgpu::Buffer {
        &self.groups
    }
}

impl Runtime {
    /// Targets `goal` meshlets per group. Set the first window length `lead` from 1 to 512 to
    /// shift window boundaries between levels.
    pub(super) fn group_meshlets(
        &self,
        level: Level<'_>,
        places: &Places<'_>,
        goal: u32,
        lead: u32,
        lanes: u32,
    ) -> Result<GroupPass, SetupError> {
        assert!((1..=WINDOW_MESHLETS).contains(&lead));
        let device = &self.0.device;
        let limit = storage_limit(&device.limits());
        let (meshlets, entries) = (level.meshlet_count, level.entries);
        let window_bytes = 4 * WINDOW_WORDS_PER_MESHLET * u64::from(meshlets);
        require("meshlet links", 8 * u64::from(entries), limit)?;
        require("grouping words", window_bytes, limit)?;

        let words = |label, count: u64| storage(device, label, 4 * count.max(1));
        let keys = words("entry positions", entries.into());
        let owners = words("entry meshlets", entries.into());
        let order = words("entry order", entries.into());
        let links = words("meshlet links", 2 * u64::from(entries.max(1)));
        let window = storage(device, "grouping words", window_bytes.max(4));
        let shared = words("shared positions", meshlets.into());
        let groups = words("meshlet groups", meshlets.into());

        let link = |phase: u32, workgroups: u32| {
            self.phases(
                Kernel::MeshletsLink,
                lanes,
                &[([phase, meshlets, entries, 0], workgroups)],
                [
                    input("meshlets", level.meshlets),
                    input("meshlet vertices", level.vertices),
                    input("position numbers", places.numbers),
                    input("entry positions", &keys),
                    input("entry meshlets", &owners),
                    input("entry order", &order),
                    input("meshlet links", &links),
                ],
            )
        };
        let windows = 1 + meshlets.saturating_sub(lead).div_ceil(WINDOW_MESHLETS);
        Ok(GroupPass {
            steps: [
                link(0, meshlets.div_ceil(MESHLETS_PER_TILE))?,
                self.sort_indices(&keys, &order, entries)?,
                link(1, entries.div_ceil(TILE))?,
                self.phases(
                    Kernel::MeshletsGroup,
                    lanes,
                    &[([meshlets, goal, lead, 0], windows)],
                    [
                        input("meshlets", level.meshlets),
                        input("meshlet bounds", level.bounds),
                        input("meshlet links", &links),
                        input("grouping words", &window),
                        input("shared positions", &shared),
                        input("meshlet groups", &groups),
                    ],
                )?,
            ],
            keys,
            order,
            links,
            groups,
        })
    }

    /// Prepares the two-word vertex tags described by
    /// [`SimplificationInput::tags`](super::SimplificationInput::tags). Locks positions shared
    /// by multiple groups and applies the caller's flags to every vertex at the same position.
    /// Supply one `locks` word per vertex. Missing trailing words count as zero.
    pub(super) fn lock_groups(
        &self,
        pass: &GroupPass,
        entries: u32,
        places: &Places<'_>,
        locks: &wgpu::Buffer,
        tags: &wgpu::Buffer,
        lanes: u32,
    ) -> Result<DevicePass, SetupError> {
        let bytes = 4 * u64::from(places.count.max(1));
        let shared = storage(&self.0.device, "position locks", bytes);
        let step = |phase: u32, count: u32| ([phase, count, 0, 0], count.div_ceil(TILE));
        self.phases(
            Kernel::MeshletsLock,
            lanes,
            &[
                step(0, places.count),
                step(1, entries),
                step(2, places.vertices),
                step(3, places.vertices),
            ],
            [
                input("meshlet links", &pass.links),
                input("position numbers", places.numbers),
                input("entry order", &pass.order),
                input("entry positions", &pass.keys),
                input("meshlet groups", &pass.groups),
                input("position locks", &shared),
                input("vertex tags", tags),
                input("vertex locks", locks),
            ],
        )
    }

    /// Prepares ordered dispatches with four parameter words and a workgroup count per step.
    /// Skips steps with zero workgroups.
    pub(super) fn phases<const N: usize>(
        &self,
        kernel: Kernel,
        lanes: u32,
        steps: &[([u32; 4], u32)],
        inputs: [super::Input<'_>; N],
    ) -> Result<DevicePass, SetupError> {
        // Put the records at the alignment that the device needs.
        let limits = self.0.device.limits();
        let stride = limits.min_uniform_buffer_offset_alignment.max(16);
        let mut parameters = vec![0u8; steps.len() * stride as usize];
        for (record, (words, _)) in parameters.chunks_mut(stride as usize).zip(steps) {
            record[..16].copy_from_slice(bytemuck::cast_slice(words));
        }
        let dispatches: Vec<_> = (0..)
            .zip(steps)
            .filter(|(_, (_, workgroups))| *workgroups != 0)
            .map(|(i, &(_, workgroups))| Dispatch {
                parameter_offset: i * stride,
                workgroups: [workgroups, 1, 1],
            })
            .collect();
        DevicePass::prepare(&self.0, kernel, lanes, &parameters, &dispatches, inputs)
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{
        Built, Gpu, border, build, device, read, seamed_torus, torus, upload,
    };
    use super::*;
    use crate::workgroup::gpu::DEFAULT_LANES;
    use std::collections::{HashMap, HashSet};

    const GOAL: u32 = 16;
    // Exercise a position lock, seam protection, both flags together and an unknown bit.
    const KEPT: [u32; 5] = [0, 1, 2, 3, 4];

    struct Grouped {
        groups: Vec<u32>,
        tags: Vec<[u32; 2]>,
    }

    fn numbers(points: &[[f32; 4]]) -> (Vec<u32>, u32) {
        let mut seen = HashMap::new();
        let numbers = points
            .iter()
            .map(|p| {
                let next = seen.len() as u32;
                *seen
                    .entry([p[0], p[1], p[2]].map(f32::to_bits))
                    .or_insert(next)
            })
            .collect();
        (numbers, seen.len() as u32)
    }

    // Groups the meshlets and locks the positions between groups.
    fn group(gpu: &Gpu, points: &[[f32; 4]], built: &Built, lead: u32, lanes: u32) -> Grouped {
        let (numbers, count) = numbers(points);
        let places = Places {
            numbers: &upload(gpu, &numbers),
            vertices: points.len() as u32,
            count,
        };
        let level = Level {
            meshlets: &upload(gpu, &built.meshlets),
            bounds: &upload(gpu, &built.bounds),
            vertices: &upload(gpu, &built.vertices),
            meshlet_count: built.meshlets.len() as u32,
            entries: built.vertices.len() as u32,
        };
        let runtime = Runtime::new(&gpu.0);
        let pass = runtime
            .group_meshlets(level, &places, GOAL, lead, lanes)
            .unwrap();
        let tags = storage(&gpu.0, "tags", 8 * points.len() as u64);
        let kept = upload(gpu, &KEPT);
        let lock = runtime
            .lock_groups(&pass, level.entries, &places, &kept, &tags, lanes)
            .unwrap();
        let mut encoder = gpu.0.create_command_encoder(&Default::default());
        pass.encode(&mut encoder);
        // First lock every meshlet boundary. Regrouping must clear obsolete locks.
        let alone = upload(gpu, &(0..level.meshlet_count).collect::<Vec<_>>());
        encoder.copy_buffer_to_buffer(&alone, 0, pass.groups(), 0, alone.size());
        lock.encode(&mut encoder);
        pass.encode(&mut encoder);
        lock.encode(&mut encoder);
        let [groups, tags] = read(gpu, encoder, [pass.groups(), &tags]);
        Grouped {
            groups: bytemuck::pod_collect_to_vec(&groups),
            tags: bytemuck::pod_collect_to_vec(&tags),
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn groups_have_short_borders() {
        let gpu = device();
        let (points, list) = torus();
        let built = build(&gpu, &points, &list, DEFAULT_LANES);
        let groups = group(&gpu, &points, &built, WINDOW_MESHLETS, DEFAULT_LANES).groups;

        let mut sizes: HashMap<u32, u32> = HashMap::new();
        for &g in &groups {
            *sizes.entry(g).or_default() += 1;
        }
        assert!(sizes.keys().all(|&g| groups[g as usize] == g));
        assert!(sizes.values().all(|&size| size <= GOAL + GOAL / 3));

        // The reference tool's `geometry torus20k` gives 10 groups with a border of
        // 37.3 for level 0.
        let pieces = (0..groups.len()).flat_map(|m| {
            let piece = groups[m] as usize;
            built.corners(m).map(move |corners| (corners, piece))
        });
        let border = border(&points, pieces);
        println!("{} groups, border {border:.1}", sizes.len());
        assert!(sizes.len() <= 11, "{} groups", sizes.len());
        assert!(border <= 1.1 * 37.3, "border {border}");
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn positions_between_groups_are_locked() {
        let gpu = device();
        let (points, list) = seamed_torus();
        let built = build(&gpu, &points, &list, DEFAULT_LANES);
        let (numbers, count) = numbers(&points);
        for lead in [WINDOW_MESHLETS, 70] {
            let found = group(&gpu, &points, &built, lead, DEFAULT_LANES);
            let mut users = vec![HashSet::new(); count as usize];
            for (m, meshlet) in built.meshlets.iter().enumerate() {
                let window = |m: u32| m >= lead;
                assert_eq!(window(found.groups[m]), window(m as u32));
                let first = meshlet.first_vertex as usize;
                for &v in &built.vertices[first..first + meshlet.vertex_count as usize] {
                    users[numbers[v as usize] as usize].insert(found.groups[m]);
                }
            }
            let mut shared = 0;
            for (v, tag) in found.tags.iter().enumerate() {
                let locked = u32::from(users[numbers[v] as usize].len() > 1);
                // Position i belongs to vertex i and, along the seam, to one additional vertex.
                let kept = [0, 1, 2, 3, 0].get(numbers[v] as usize).unwrap_or(&0);
                assert_eq!(*tag, [numbers[v], locked | kept], "vertex {v}");
                shared += locked;
            }
            assert!(shared > 100 && shared < count / 2);
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn every_lane_count_makes_the_same_groups() {
        let gpu = device();
        let (points, list) = torus();
        let built = build(&gpu, &points, &list, DEFAULT_LANES);
        let one = group(&gpu, &points, &built, 70, 1);
        // An unwritten window contains only zeros, so it would lack the expected group
        // representatives.
        let groups = &one.groups;
        assert!(
            groups[70..]
                .iter()
                .all(|&g| groups[g as usize] == g && g >= 70)
        );
        for lanes in [3, 64, 128, 256] {
            let other = group(&gpu, &points, &built, 70, lanes);
            assert!(other.groups == one.groups, "{lanes} lanes");
            assert!(other.tags == one.tags, "{lanes} lanes");
        }
    }
}
