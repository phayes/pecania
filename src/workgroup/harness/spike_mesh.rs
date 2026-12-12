//! The meshes the workgroup-mesh benchmark and its correctness tests run on.
use crate::test_support::bench_meshes::{self, BenchMesh};

/// The benchmark inputs with about `faces` triangles each: a sheared grid
/// and a twisted UV sphere with high-valence poles, both needing many flips
/// to become Delaunay, then a shuffled copy of each.
pub fn inputs(faces: u32) -> Vec<BenchMesh> {
    let side = ((faces as f64 / 2.).sqrt().round() as u32 + 1).max(2);
    let mut meshes = bench_meshes::generated(faces);
    meshes.truncate(2);
    let [grid, sphere] = &mut meshes[..] else {
        unreachable!()
    };

    // Shear the grid as the Delaunay example's `skewed_grid` does.
    grid.name = format!("skewed grid {side}x{side}");
    for (i, p) in grid.positions.iter_mut().enumerate() {
        let (x, y) = (i as u32 % side, i as u32 / side);
        let jitter = ((x * 7919 + y * 104_729) % 1000) as f32 / 1000. - 0.5;
        *p = [
            x as f32 - 0.4 * y as f32 + 0.2 * jitter,
            y as f32 - 0.2 * jitter,
            0.,
        ];
    }

    // Twist the sphere about its axis, more toward the south pole, so its
    // quads are sheared too.
    sphere.name = format!("twisted {}", sphere.name);
    for p in &mut sphere.positions {
        let turn = 1.5 * (1. - p[2]);
        let (sin, cos) = turn.sin_cos();
        *p = [p[0] * cos - p[1] * sin, p[0] * sin + p[1] * cos, p[2]];
    }
    let shuffled: Vec<BenchMesh> = meshes.iter().map(bench_meshes::shuffled).collect();
    meshes.extend(shuffled);
    meshes
}

/// A copy of `mesh` for slot `copy` of a batch. Copies after the first get
/// their vertices nudged by a small repeatable amount, different for each
/// copy, so a kernel that read another mesh's rows would not reproduce the
/// result expected for this one.
pub fn varied(mesh: &BenchMesh, copy: u32) -> BenchMesh {
    // A flat mesh has unit spacing and stays in its plane; the unit sphere's
    // edges are much shorter.
    let mut positions = mesh.positions.clone();
    let flat = positions.iter().all(|p| p[2] == 0.);
    let scale = if flat { 0.02 } else { 0.002 };
    if copy > 0 {
        for (i, p) in positions.iter_mut().enumerate() {
            let h = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(copy.wrapping_mul(40_503));
            let nudge = |shift: u32| scale * (((h >> shift) % 1024) as f32 / 1024. - 0.5);
            let z = if flat { 0. } else { nudge(20) };
            *p = [p[0] + nudge(0), p[1] + nudge(10), p[2] + z];
        }
    }
    BenchMesh {
        name: mesh.name.clone(),
        positions,
        triangles: mesh.triangles.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::layout::MeshRelations;
    use super::super::validate::{check_surface, violations};
    use super::*;

    #[test]
    fn inputs_are_valid_surfaces_that_need_flips() {
        let homogeneous = |positions: &[[f32; 3]]| -> Vec<[f32; 4]> {
            positions.iter().map(|&[x, y, z]| [x, y, z, 1.]).collect()
        };
        for mesh in inputs(8192) {
            let flat = MeshRelations::build(mesh.positions.len(), &mesh.triangles);
            flat.check()
                .unwrap_or_else(|e| panic!("{}: {e}", mesh.name));
            assert_eq!(flat.triangles(), mesh.triangles, "{}", mesh.name);
            let surface = check_surface(mesh.positions.len(), &mesh.triangles).unwrap();
            assert_eq!(surface.edges, flat.edge_count());
            let found = violations(&homogeneous(&mesh.positions), &mesh.triangles);
            println!(
                "{}: {} faces, {} edges, {found:?}",
                mesh.name,
                mesh.triangles.len(),
                flat.edge_count()
            );
            assert!(found.total > flat.edge_count() / 10, "{}", mesh.name);

            // A nudged copy is still the same surface with similar work.
            let copy = varied(&mesh, 3);
            assert_ne!(copy.positions, mesh.positions);
            let nudged = homogeneous(&copy.positions);
            assert!(violations(&nudged, &mesh.triangles).total > flat.edge_count() / 10);
        }
    }
}
