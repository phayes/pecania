//! CPU control for the placed bunny and teapot. See docs/boolean_boolmesh_study.md.
use boolmesh::prelude::*;
use std::fs::File;
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

// Catch accidental runs with a different internal precision.
const _: boolmesh::Real = 1.0_f32;

struct Operand {
    coordinates: Vec<f64>,
    indices: Vec<usize>,
}

impl Operand {
    fn load(path: &Path, vertices: usize, faces: usize) -> Self {
        let text = std::fs::read_to_string(path).unwrap();
        let mut fields = text.split_whitespace();
        assert_eq!(fields.next(), Some("OFF"));
        for n in [vertices, faces, 0] {
            assert_eq!(fields.next().unwrap().parse::<usize>().unwrap(), n);
        }
        // The constructor takes doubles even with the f32 feature enabled.
        let coordinates = (0..3 * vertices)
            .map(|_| f64::from(fields.next().unwrap().parse::<f32>().unwrap()))
            .collect();
        let mut indices = Vec::with_capacity(3 * faces);
        for _ in 0..faces {
            assert_eq!(fields.next(), Some("3"));
            for _ in 0..3 {
                indices.push(fields.next().unwrap().parse().unwrap());
            }
        }
        assert!(fields.next().is_none());
        Self {
            coordinates,
            indices,
        }
    }

    fn prepare(&self) -> Manifold {
        Manifold::new(&self.coordinates, &self.indices).unwrap()
    }
}

struct Indexed {
    positions: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

fn construct(a: &Manifold, b: &Manifold, op: OpType) -> Indexed {
    let result = compute_boolean(a, b, op).unwrap();
    Indexed {
        positions: result.ps.iter().map(|p| p.to_array()).collect(),
        indices: result
            .hs
            .iter()
            .map(|h| u32::try_from(h.tail).unwrap())
            .collect(),
    }
}

fn four(a: &Manifold, b: &Manifold) -> [Indexed; 4] {
    [
        construct(a, b, OpType::Subtract),
        construct(b, a, OpType::Subtract),
        construct(a, b, OpType::Intersect),
        construct(a, b, OpType::Add),
    ]
}

fn export(path: &Path, mesh: &Indexed) {
    let mut out = BufWriter::new(File::create_new(path).unwrap());
    assert!(!mesh.positions.is_empty() && !mesh.indices.is_empty());
    assert!(mesh.indices.len().is_multiple_of(3));
    writeln!(
        out,
        "OFF\n{} {} 0",
        mesh.positions.len(),
        mesh.indices.len() / 3
    )
    .unwrap();
    for [x, y, z] in &mesh.positions {
        assert!(x.is_finite() && y.is_finite() && z.is_finite());
        writeln!(out, "{x} {y} {z}").unwrap();
    }
    for [x, y, z] in mesh.indices.as_chunks::<3>().0 {
        writeln!(out, "3 {x} {y} {z}").unwrap();
    }
    out.flush().unwrap();
}

// Stop once the caller owns the indexed arrays. Do not time their destruction.
fn measure<T>(f: impl FnOnce() -> T) -> f64 {
    let start = Instant::now();
    let value = black_box(f());
    let elapsed = start.elapsed();
    drop(value);
    elapsed.as_secs_f64() * 1e3
}

fn main() {
    let root = std::env::args_os()
        .nth(1)
        .expect("path to placed OFF directory");
    let dir = Path::new(&root);
    let a = Operand::load(&dir.join("a.off"), 452, 900);
    let b = Operand::load(&dir.join("b.off"), 625, 1250);
    let prepare = || (a.prepare(), b.prepare());
    let (left, right) = prepare();
    let one = || construct(&left, &right, OpType::Subtract);
    let all = || four(&left, &right);

    println!("sample,prepare_ms,difference_ms,four_ms");
    for i in 0..26 {
        let mut elapsed = [0.; 3];
        for k in 0..3 {
            let j = (i + k) % 3;
            elapsed[j] = match j {
                0 => measure(prepare),
                1 => measure(one),
                _ => measure(all),
            };
        }
        if i >= 5 {
            let [prep, diff, four] = elapsed;
            println!("{},{prep:.6},{diff:.6},{four:.6}", i - 4);
        }
    }
    for (name, mesh) in ["difference", "reverse", "intersection", "union"]
        .into_iter()
        .zip(all())
    {
        export(&dir.join(format!("boolmesh-{name}.off")), &mesh);
    }
}
