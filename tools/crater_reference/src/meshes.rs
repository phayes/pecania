//! Prepare repeatable meshes, sample points and rays for the benchmarks.
use crater::Mesh;

#[derive(Clone)]
pub struct Shape {
    pub positions: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
}

impl Shape {
    pub fn padded(&self) -> impl Iterator<Item = [f32; 4]> + '_ {
        self.positions.iter().map(|p| [p[0], p[1], p[2], 1.0])
    }
    pub fn crater(&self) -> Mesh {
        Mesh::new(self.positions.clone(), self.faces.clone()).unwrap()
    }
    pub fn corners(&self, face: usize) -> [[f32; 3]; 3] {
        self.faces[face].map(|v| self.positions[v as usize])
    }
}

/// The same seed gives the same sequence of values in [-1, 1).
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0
    }
    fn triple(&mut self) -> [f32; 3] {
        [self.next(), self.next(), self.next()]
    }
}

/// Generate a ring for a numeric triangle count or load an OFF file by path.
/// Prefix the count with `uneven` (for example, `uneven100000`) for bumps on only half the ring.
pub fn load(name: &str) -> Shape {
    let (count, uneven) = match name.strip_prefix("uneven") {
        Some(count) => (count, true),
        None => (name, false),
    };
    match count.parse() {
        Ok(triangles) => torus(triangles, uneven),
        Err(_) => {
            let (positions, faces) = read_off(name);
            Shape {
                positions: positions.iter().map(|p| p.map(|x| x as f32)).collect(),
                faces,
            }
        }
    }
}

/// Read vertex positions and triangle indices from a plain OFF file.
pub fn read_off(path: &str) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut words = text
        .split_whitespace()
        .skip(1)
        .map(|word| word.parse::<f64>().unwrap());
    let mut next = || words.next().unwrap();
    let (vertices, faces, _) = (next() as usize, next() as usize, next());
    let positions = (0..vertices).map(|_| [next(), next(), next()]).collect();
    let faces = (0..faces)
        .map(|_| {
            assert_eq!(next(), 3.0, "{path} has a face that is not a triangle");
            [next() as u32, next() as u32, next() as u32]
        })
        .collect();
    (positions, faces)
}

/// Generate a bumpy ring with roughly the requested number of triangles.
fn torus(triangles: usize, uneven: bool) -> Shape {
    use std::f32::consts::TAU;
    let across = ((triangles / 4) as f64).sqrt().round() as u32;
    let around = 2 * across;
    let (mut positions, mut faces) = (vec![], vec![]);
    for i in 0..around {
        for j in 0..across {
            let a = TAU * i as f32 / around as f32;
            let b = TAU * j as f32 / across as f32;
            let bumps = (9.0 * a).sin() * (5.0 * b).cos() + 0.3 * (41.0 * a + 23.0 * b).sin();
            let fade = if uneven {
                (0.5 - 6.0 * a.sin()).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let tube = 0.4 + 0.03 * bumps * fade;
            let ring = 1.0 + tube * b.cos();
            positions.push([ring * a.cos(), ring * a.sin(), tube * b.sin()]);

            let at = |i: u32, j: u32| (i % around) * across + j % across;
            faces.push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
            faces.push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
        }
    }
    Shape { positions, faces }
}

#[derive(Clone, Copy)]
pub struct Bounds {
    pub low: [f32; 3],
    pub high: [f32; 3],
}

impl Bounds {
    pub const EMPTY: Self = Self {
        low: [f32::MAX; 3],
        high: [f32::MIN; 3],
    };

    pub fn of(points: impl IntoIterator<Item = [f32; 3]>) -> Self {
        points
            .into_iter()
            .fold(Self::EMPTY, |b, p| b.join(Self { low: p, high: p }))
    }
    pub fn join(self, other: Self) -> Self {
        Self {
            low: std::array::from_fn(|k| self.low[k].min(other.low[k])),
            high: std::array::from_fn(|k| self.high[k].max(other.high[k])),
        }
    }
    pub fn middle(self) -> [f32; 3] {
        std::array::from_fn(|k| (self.low[k] + self.high[k]) / 2.0)
    }
}

/// Encode each triangle's bounding box center as a 30-bit Morton code.
/// Sorting by these codes tends to group nearby triangles.
pub fn position_keys(shape: &Shape) -> Vec<u32> {
    let boxes: Vec<_> = (0..shape.faces.len())
        .map(|f| Bounds::of(shape.corners(f)))
        .collect();
    let all = boxes.iter().fold(Bounds::EMPTY, |a, b| a.join(*b));
    let key = |b: &Bounds| {
        let mut code = 0;
        for k in 0..3 {
            let part = (b.middle()[k] - all.low[k]) / (all.high[k] - all.low[k]);
            let cell = (part * 1024.0).clamp(0.0, 1023.0) as u32;
            for bit in 0..10 {
                code |= (cell >> bit & 1) << (3 * bit + k);
            }
        }
        code
    };
    boxes.iter().map(key).collect()
}

pub struct Queries {
    pub points: Vec<[f32; 3]>,
    /// Each ray starts above the mesh and points into its bounding box.
    pub rays: Vec<([f32; 3], [f32; 3])>,
}

/// Generate `count` points in a box 15% wider on each axis than the mesh
/// and `count` rays aimed at the mesh's bounding box.
pub fn queries(shape: &Shape, count: usize) -> Queries {
    let mut random = Random(11);
    let all = Bounds::of(shape.positions.iter().copied());
    let middle = all.middle();
    let place = |unit: [f32; 3], scale: [f32; 3]| -> [f32; 3] {
        std::array::from_fn(|k| middle[k] + (all.high[k] - all.low[k]) / 2.0 * scale[k] * unit[k])
    };
    let points = (0..count)
        .map(|_| place(random.triple(), [1.15; 3]))
        .collect();
    let rays = (0..count)
        .map(|_| {
            let from = place([random.next(), random.next(), 1.0], [2.0, 2.0, 5.0]);
            let to = place(random.triple(), [1.0; 3]);
            (from, std::array::from_fn(|k| to[k] - from[k]))
        })
        .collect();
    Queries { points, rays }
}
