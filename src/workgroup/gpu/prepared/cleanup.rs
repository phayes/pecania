//! Edit controls shared by early matching and selected-boundary cleanup.
use super::{
    PreparedPair, ReportPass, SetupError, Stage, input, params, require, storage, storage_limit,
};
use crate::workgroup::gpu::kernel::{CLEANUP_ROW_BYTES, DONOR_BYTES};
use crate::workgroup::{BooleanReport, report::decode_words};

/// Independent lengths in input units. Zero disables that operation.
/// With Intersections::match_seams, match on the original solids before
/// cuts and classify once for every operation. With construct_with_cleanup
/// edit the selected boundary in one isolated round (split XOR trace-only).
/// These are local controls, not a bound on changes to solid membership.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BooleanCleanup {
    /// Allow removal of short cut segments up to this length.
    pub short_edge: f32,
    /// Maximum edge length for removing redundant near-planar samples.
    pub simplify_distance: f32,
    /// Largest deviation from coplanarity within each operand, in [0,90).
    pub simplify_angle_degrees: f32,
    /// Bound the turn of every surviving affected face, in [0,90).
    pub max_normal_change_degrees: f32,
    /// With attributes, guard texture discontinuities on each operand.
    pub uv_tolerance: f32,
    /// With attributes, bound changes in shading normals, in [0,90).
    pub normal_tolerance_degrees: f32,
}

impl Default for BooleanCleanup {
    fn default() -> Self {
        Self {
            short_edge: 0.,
            simplify_distance: 0.,
            simplify_angle_degrees: 0.,
            max_normal_change_degrees: 30.,
            uv_tolerance: 0.,
            normal_tolerance_degrees: 0.,
        }
    }
}

/// One row per split slot, including padding between jobs. Attribute
/// indices in a row follow the original source triangle's corner order.
/// Group changes always lock a star within an operand if data is supplied.
#[derive(Clone, Copy, Debug)]
pub struct BooleanAttributes {
    pub group: u32,
    pub uv: [[f32; 2]; 3],
    pub normals: [[f32; 3]; 3],
}

impl Default for BooleanAttributes {
    fn default() -> Self {
        Self {
            group: 0,
            uv: [[0.; 2]; 3],
            normals: [[0., 0., 1.]; 3],
        }
    }
}

fn cosine(deg: f32) -> Result<f32, SetupError> {
    if !(0.0..90.0).contains(&deg) {
        return Err(SetupError::InvalidTolerance);
    }
    Ok(deg.to_radians().cos())
}

impl BooleanCleanup {
    pub(super) fn words(
        self,
        snap_distance: f32,
        rows: u64,
        attributes: Option<&[BooleanAttributes]>,
        limit: u64,
    ) -> Result<Vec<u32>, SetupError> {
        let lengths = [
            snap_distance,
            self.short_edge,
            self.simplify_distance,
            self.uv_tolerance,
        ];
        if lengths
            .iter()
            .any(|&d| d != 0. && !(2f32.powi(-30)..=2f32.powi(30)).contains(&d))
        {
            return Err(SetupError::InvalidTolerance);
        }
        let mut words = vec![
            snap_distance.to_bits(),
            self.short_edge.to_bits(),
            self.simplify_distance.to_bits(),
            cosine(self.simplify_angle_degrees)?.to_bits(),
            cosine(self.max_normal_change_degrees)?.to_bits(),
            self.uv_tolerance.to_bits(),
            cosine(self.normal_tolerance_degrees)?.to_bits(),
            u32::from(attributes.is_some()),
        ];
        if let Some(data) = attributes {
            require("cleanup attribute rows", rows, data.len() as u64)?;
            require("cleanup settings", 32 + 64 * rows, limit)?;
            for a in &data[..rows as usize] {
                let valid = |x: &f32| x.abs() <= 1073741824.;
                if !a.uv.iter().flatten().all(valid)
                    || !a
                        .normals
                        .iter()
                        .all(|n| n.iter().all(valid) && n.iter().any(|x| x.abs() >= 2f32.powi(-30)))
                {
                    return Err(SetupError::InvalidTolerance);
                }
                words.push(a.group);
                words.extend(a.uv.iter().flatten().map(|v| v.to_bits()));
                words.extend(a.normals.iter().flatten().map(|v| v.to_bits()));
            }
        } else {
            // One dummy row for the runtime storage array.
            words.resize(24, 0);
        }
        Ok(words)
    }
}

/// One row per output. Counts describe the attempt, even if subsequent
/// solid preparation refuses it. Inspect the construction report for availability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CleanupReport {
    pub input_faces: u32,
    pub input_vertices: u32,
    /// Directed edges marked by the original intersection.
    pub cut_edges: u32,
    /// Directed edges introduced by subdivision.
    pub new_edges: u32,
    /// Directed edges without a unique reverse before cleanup. Skipped
    /// for high fan counts, in which case all vertices are locked.
    pub unmatched: u32,
    /// Original directed corner index or u32::MAX.
    pub first_unmatched: u32,
    /// Excluded before the search. All on split XOR or fan size over 32.
    pub locked: u32,
    pub attempted: u32,
    /// Number of input vertices for which no distinct stored f32 position
    /// can lie within the positive short-edge limit. Zero when disabled.
    pub below_spacing: u32,
    pub short_collapses: u32,
    pub simplifications: u32,
    pub geometry_rejections: u32,
    pub attribute_rejections: u32,
    pub conflicts: u32,
    /// Approximate f32 length of the longest accepted move. May round down.
    pub max_move: f32,
}

impl CleanupReport {
    pub const BYTES: usize = 64;
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [
            input_faces,
            input_vertices,
            cut_edges,
            new_edges,
            unmatched,
            first_unmatched,
            locked,
            attempted,
            below_spacing,
            reserved1,
            short_collapses,
            simplifications,
            geometry_rejections,
            attribute_rejections,
            conflicts,
            bits,
        ] = decode_words(bytes)?;
        let max_move = f32::from_bits(bits);
        if !max_move.is_finite()
            || max_move < 0.
            || input_faces > 65536
            || input_vertices > 3 * input_faces
            || locked > input_vertices
            || attempted > input_vertices - locked
            || cut_edges.max(new_edges).max(unmatched) > 3 * input_faces
            || if unmatched == 0 {
                first_unmatched != u32::MAX
            } else {
                first_unmatched >= 3 * input_faces || locked != input_vertices
            }
            || below_spacing > input_vertices
            || reserved1 != 0
            || (max_move > 0.) != (short_collapses.max(simplifications) > 0)
            || [
                short_collapses,
                simplifications,
                geometry_rejections,
                attribute_rejections,
                conflicts,
            ]
            .iter()
            .map(|&x| u64::from(x))
            .sum::<u64>()
                != u64::from(attempted)
        {
            return None;
        }
        Some(Self {
            input_faces,
            input_vertices,
            cut_edges,
            new_edges,
            unmatched,
            first_unmatched,
            locked,
            attempted,
            below_spacing,
            short_collapses,
            simplifications,
            geometry_rejections,
            attribute_rejections,
            conflicts,
            max_move,
        })
    }
}

#[derive(Debug, Clone)]
pub struct BooleanEdits {
    reports: wgpu::Buffer,
    corners: wgpu::Buffer,
}

impl BooleanEdits {
    /// One CleanupReport per selection slot.
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }
    /// Each result triangle has three 32-byte rows, one per corner.
    /// The WESL type `boolean::cleanup::Donor` gives the layout for the
    /// interpolation weights, source, flags and original IDs used for transfer.
    pub fn corners(&self) -> &wgpu::Buffer {
        &self.corners
    }
}

pub(super) struct Buffers<'a> {
    pub indexed: &'a wgpu::Buffer,
    pub points: &'a wgpu::Buffer,
    pub triangles: &'a wgpu::Buffer,
    pub sizes: &'a wgpu::Buffer,
    pub origins: &'a wgpu::Buffer,
}
#[derive(Debug)]
pub(super) struct CleanupPass {
    pub plan: ReportPass<CleanupReport>,
    pub repack: ReportPass<BooleanReport>,
}

impl CleanupPass {
    pub fn new(
        pair: &PreparedPair,
        count: u32,
        options: BooleanCleanup,
        attributes: Option<&[BooleanAttributes]>,
        b: Buffers<'_>,
    ) -> Result<(Self, BooleanEdits), SetupError> {
        let defaults = &pair.defaults;
        let d = &defaults.device;
        let limit = storage_limit(&d.limits());
        let n = b.triangles.size() / 4;
        require("Boolean edit workspace", CLEANUP_ROW_BYTES * n, limit)?;
        let settings = params(
            d,
            &options.words(
                0.,
                pair.faces().size() / pair.layout().face_bytes(),
                attributes,
                limit,
            )?,
        );
        let work = storage(d, "Boolean edit workspace", CLEANUP_ROW_BYTES * n);
        let corners = storage(d, "Boolean corner donors", DONOR_BYTES * n);
        let groups = u64::from(pair.pass.len());
        let plan = Stage::Cleanup
            .split_kernel(defaults, pair.layout())?
            .bind_rows(
                count,
                groups,
                [
                    input("indexed", b.indexed),
                    input("split faces", pair.faces()),
                    input("origins", b.origins),
                    input("positions", b.points),
                    input("indices", b.triangles),
                    input("settings", &settings),
                    input("workspace", &work),
                ],
                None,
                None,
            )?;
        let repack = Stage::Repack.kernel(defaults)?.bind_rows(
            count,
            groups,
            [
                input("indexed", b.indexed),
                input("workspace", &work),
                input("origins", b.origins),
                input("positions", b.points),
                input("indices", b.triangles),
                input("counts", b.sizes),
                input("corners", &corners),
            ],
            None,
            None,
        )?;
        let edits = BooleanEdits {
            reports: plan.reports().clone(),
            corners,
        };
        Ok((Self { plan, repack }, edits))
    }
}
