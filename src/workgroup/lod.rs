//! Build settings for [`super::gpu::Runtime::build_meshlet_lod`].
use super::MeshletOptions;

/// Controls meshlet size, group size and how simplification treats seams.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshletLodOptions {
    /// Meshlet limits used at every level.
    pub meshlets: MeshletOptions,
    /// Target number of meshlets per group, from 2 to 64. Merging can raise this by up to one
    /// third. Larger groups leave more room to simplify, but the renderer switches detail for a
    /// whole group at once.
    pub group_size: u32,
    /// Retry groups that lose too few triangles, allowing the retry to break seams. UVs can
    /// jump or stretch even though the surface stays joined. Disable retries or protect
    /// individual seams where this would be visible.
    pub permissive: bool,
    /// Fraction of the original surface area to aim for at every level, from 0 to 1. Leaves and
    /// needles that remain in a coarse level grow to make up for those that are gone, so a tree
    /// doesn't look bare from afar. Try 0.9. 0 turns this off.
    ///
    /// Use this only for meshes made entirely of small separate pieces. Build trunks and
    /// branches as a separate mesh without it. In a shared mesh their area hides the loss, so
    /// the leaves still disappear, and the trunk itself can grow.
    ///
    /// Growing adds vertices. See [`MeshletLod::grown`](super::gpu::MeshletLod::grown). It also
    /// raises the errors of coarse levels.
    pub keep_area: f32,
    /// How far vertices may move in one step when pieces grow, as a multiple of the group's
    /// error before that step. Use a value below 1 to keep pieces closer to their original size,
    /// at the cost of area. `f32::INFINITY` sets no limit.
    pub growth_limit: f32,
}

impl Default for MeshletLodOptions {
    /// Uses default meshlet limits, targets 16 meshlets per group and allows permissive
    /// retries. Pieces don't grow.
    fn default() -> Self {
        Self {
            meshlets: MeshletOptions::default(),
            group_size: 16,
            permissive: true,
            keep_area: 0.,
            growth_limit: 1.,
        }
    }
}

impl MeshletLodOptions {
    pub(super) fn valid(&self) -> bool {
        self.meshlets.valid()
            && (2..=64).contains(&self.group_size)
            && (0. ..=1.).contains(&self.keep_area)
            && self.growth_limit >= 0.
    }

    /// Returns the group size limit including the allowance for merging.
    pub(super) fn most_in_group(&self) -> u32 {
        self.group_size + self.group_size / 3
    }
}
