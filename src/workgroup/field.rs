//! Dense, negative-inside scalar fields. Coordinates are in a single local frame.
use super::report::decode_words;

/// Coordinates refer to nodes, including the positive border on all sides.
/// Strides and offset are in f32 samples. The source is immutable for a pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleGrid {
    pub size: [u32; 3],
    pub offset: u32,
    pub origin: [f32; 3],
    pub step: f32,
    pub row: u32,
    pub layer: u32,
    pub isovalue: f32,
    /// Caller-supplied nonzero identity echoed in the report.
    pub generation: u32,
    /// Require this many strictly exterior layers at every boundary.
    pub padding: u32,
}
impl SampleGrid {
    pub const MAX_SAMPLES: u32 = 262144;
    /// Device-wide extraction accepts up to 256³ nodes, subject to binding limits.
    pub const MAX_DEVICE_SAMPLES: u32 = 1 << 24;

    /// X varies fastest. Invalid dimensions receive a [FieldStatus::InvalidGrid]
    /// report. Zero is the default isovalue.
    pub fn dense(size: [u32; 3], origin: [f32; 3], step: f32) -> Self {
        Self {
            size,
            offset: 0,
            origin,
            step,
            row: size[0],
            layer: size[0].saturating_mul(size[1]),
            isovalue: 0.,
            generation: 1,
            padding: 1,
        }
    }
    /// Up to 262,144 logical nodes. See [Self::device_samples] for larger grids.
    pub fn samples(self) -> Option<u32> {
        self.device_samples().filter(|&n| n <= Self::MAX_SAMPLES)
    }
    /// Logical nodes for device-wide extraction, excluding stride gaps.
    pub fn device_samples(self) -> Option<u32> {
        let [x, y, z] = self.size;
        let n = x.checked_mul(y)?.checked_mul(z)?;
        (x >= 3 && y >= 3 && z >= 3 && n <= Self::MAX_DEVICE_SAMPLES).then_some(n)
    }
    /// Required input length including offset and any row or layer gaps.
    /// Returns `None` above 262,144 nodes. See [Self::device_required_values].
    pub fn required_values(self) -> Option<u32> {
        self.samples()?;
        self.device_required_values()
    }
    /// Required sample buffer length for device-wide extraction, including gaps.
    pub fn device_required_values(self) -> Option<u32> {
        self.device_samples()?;
        let [x, y, z] = self.size;
        if x > self.row || self.row.checked_mul(y)? > self.layer {
            return None;
        }
        self.offset
            .checked_add((z - 1).checked_mul(self.layer)?)?
            .checked_add((y - 1).checked_mul(self.row)?)?
            .checked_add(x)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Extractor {
    /// One vertex per active cell. Refuse multiple sheets and dual edges.
    SurfaceNets = 1,
    /// Edge loops with a trilinear topology test. Refuse unproved interiors.
    #[default]
    MarchingCubes = 2,
    /// Fit one vertex per active cell to the trilinear crossing planes.
    /// The fit stays 1/1024 of a cell inside each boundary before rounding.
    /// Uses the same topology and refusal rules as [Self::SurfaceNets].
    DualContouring = 3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldJob {
    pub grid: SampleGrid,
    pub method: Extractor,
}
impl FieldJob {
    pub const BYTES: usize = 64;
    pub const MAX_FACES: u32 = 65536;
    pub fn new(grid: SampleGrid, method: Extractor) -> Self {
        Self { grid, method }
    }
    /// WESL Grid. Capacity and scratch slots are common across all jobs.
    pub fn words(self, capacity: u32, slots: u32) -> [u32; 16] {
        let g = self.grid;
        let [x, y, z] = g.size;
        let [a, b, c] = g.origin.map(f32::to_bits);
        [
            x,
            y,
            z,
            g.offset,
            a,
            b,
            c,
            g.step.to_bits(),
            g.row,
            g.layer,
            g.isovalue.to_bits(),
            g.generation,
            g.padding,
            self.method as u32,
            capacity,
            slots,
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum FieldStatus {
    InvalidGrid = 1,
    BadSample = 2,
    Clipped = 3,
    Uncertain = 4,
    Multiple = 5,
    Singular = 6,
    Capacity = 7,
    Resource = 8,
    /// Intermediate only. Do not publish until Valid.
    Indexed = 9,
    BuildFailed = 10,
    NotSolid = 11,
    Valid = 12,
}

/// A failure has no live topology, even when the report has nonzero counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldReport {
    pub status: FieldStatus,
    pub generation: u32,
    pub method: Extractor,
    pub capacity: u32,
    pub samples: u32,
    pub active_cells: u32,
    /// Number of cells with more than one boundary loop.
    pub multiple: u32,
    pub tunnels: u32,
    pub vertices: u32,
    pub faces: u32,
    /// First rejected node or cell origin in x-fastest logical order.
    pub first: Option<u32>,
    pub build: u32,
    pub solid: u32,
    pub epoch: u32,
    pub components: u32,
    pub ties: u32,
}
impl FieldReport {
    pub const BYTES: usize = 64;
    /// Whether the final solid check ran out of tests or node visits.
    /// Retry with higher budgets and require a new valid report.
    pub fn validation_budget_exhausted(self) -> bool {
        self.status == FieldStatus::NotSolid
            && super::SolidStatus::from_code(self.solid) == Some(super::SolidStatus::Budget)
    }

    /// Minimum shared vertex/face allocation for a capacity retry.
    pub fn required_capacity(self) -> Option<u32> {
        (self.status == FieldStatus::Capacity).then_some(self.vertices.max(self.faces))
    }
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        use FieldStatus::*;
        let [
            code,
            generation,
            algorithm,
            capacity,
            samples,
            active_cells,
            multiple,
            tunnels,
            vertices,
            faces,
            first,
            build,
            solid,
            epoch,
            components,
            ties,
        ] = decode_words(bytes)?;
        let method = match algorithm {
            1 => Extractor::SurfaceNets,
            2 => Extractor::MarchingCubes,
            3 => Extractor::DualContouring,
            _ => return None,
        };
        let status = match code {
            1 => InvalidGrid,
            2 => BadSample,
            3 => Clipped,
            4 => Uncertain,
            5 => Multiple,
            6 => Singular,
            7 => Capacity,
            8 => Resource,
            9 => Indexed,
            10 => BuildFailed,
            11 => NotSolid,
            12 => Valid,
            _ => return None,
        };
        let first = (first != u32::MAX).then_some(first);
        if samples > SampleGrid::MAX_DEVICE_SAMPLES
            || ties > samples
            || active_cells > samples
            || multiple > active_cells
            || tunnels > multiple
            || first.is_some_and(|v| v >= samples)
            || capacity == 0
            || capacity > FieldJob::MAX_FACES
            || (status == Valid) != (epoch != 0)
            || (status == Capacity) != (faces.max(vertices) > capacity)
            || (status == Valid
                && (generation == 0
                    || samples < 27
                    || first.is_some()
                    || build != 1
                    || solid != if faces == 0 { 5 } else { 1 }
                    || (vertices == 0) != (faces == 0)
                    || vertices > faces
                    || faces % 2 != 0
                    || (active_cells == 0) != (faces == 0)
                    || (faces != 0 && vertices < 4)
                    || (method != Extractor::MarchingCubes
                        && (vertices != active_cells || multiple != 0))
                    || (components == 0) != (faces == 0)
                    || components > faces / 4))
        {
            return None;
        }
        Some(Self {
            status,
            generation,
            method,
            capacity,
            samples,
            active_cells,
            multiple,
            tunnels,
            vertices,
            faces,
            first,
            build,
            solid,
            epoch,
            components,
            ties,
        })
    }
}

#[test]
fn dual_contouring_wire_format() {
    let grid = SampleGrid::dense([3; 3], [0.; 3], 1.);
    assert_eq!(
        FieldJob::new(grid, Extractor::DualContouring).words(12, 27)[13],
        3
    );
    let read = |method, cells| {
        let words = [
            12,
            1,
            method,
            12,
            27,
            cells,
            0,
            0,
            8,
            12,
            u32::MAX,
            1,
            1,
            1,
            1,
            0,
        ];
        FieldReport::from_bytes(words.map(u32::to_le_bytes).as_flattened())
    };
    assert_eq!(read(3, 8).unwrap().method, Extractor::DualContouring);
    assert!(read(3, 7).is_none());
    assert!(read(4, 8).is_none());
}

#[test]
fn device_grid_size_is_separate_from_the_workgroup_limit() {
    let mut g = SampleGrid::dense([256; 3], [0.; 3], 1.);
    assert_eq!(g.samples(), None);
    assert_eq!(g.required_values(), None);
    assert_eq!(g.device_samples(), Some(16_777_216));
    g.row = 257;
    g.layer = 65792;
    g.offset = 2;
    assert_eq!(g.device_required_values(), Some(16_842_753));
    g.offset = u32::MAX;
    assert_eq!(g.device_required_values(), None);
    g.size[0] = 257;
    assert_eq!(g.device_samples(), None);
    let decode = |samples| {
        let words = [12, 1, 2, 1, samples, 0, 0, 0, 0, 0, u32::MAX, 1, 5, 1, 0, 0];
        FieldReport::from_bytes(words.map(u32::to_le_bytes).as_flattened())
    };
    assert_eq!(decode(16_777_216).unwrap().status, FieldStatus::Valid);
    assert!(decode(16_777_217).is_none());
}
