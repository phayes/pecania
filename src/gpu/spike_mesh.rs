//! Spike: the flat, ribbon-free mesh layout of `runtime_shaders/spike_flat.wesl`
//! on the CPU, batches of such meshes on the GPU, the benchmark inputs, and
//! the checks every kernel's result must pass.
use super::INVALID_ID;
use super::bench_meshes::{self, BenchMesh};
use std::collections::{HashMap, HashSet};
use wgpu::util::DeviceExt;

/// Words per mesh in the descriptor buffer; `DESC_WORDS` in the shader.
pub const DESC_WORDS: usize = 8;

/// One mesh in the flat layout, with mesh-local IDs.
#[derive(Clone)]
pub struct FlatMesh {
    pub positions: Vec<[f32; 4]>,
    /// Two vertices per edge, in the edge's stored order.
    pub ev: Vec<u32>,
    /// Three words per face in winding order: `edge << 1 | reversed`.
    pub fe: Vec<u32>,
    /// Two faces per edge: the one running it in stored order, then the one
    /// running it reversed. A missing face is `INVALID_ID`.
    pub ef: Vec<u32>,
}

impl FlatMesh {
    /// Builds the layout from consistently wound triangles. Edges are
    /// numbered in the order the faces first use them. Panics if an edge has
    /// two faces running it the same way, or more than two faces.
    pub fn build(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> Self {
        let mut edges: HashMap<[u32; 2], u32> = HashMap::new();
        let (mut ev, mut fe, mut ef) = (Vec::new(), Vec::new(), Vec::new());
        for (f, t) in triangles.iter().enumerate() {
            for i in 0..3 {
                let (from, to) = (t[i], t[(i + 1) % 3]);
                let (edge, reversed) = match edges.get(&[to, from]) {
                    Some(&edge) => (edge, 1),
                    None => {
                        let edge = (ev.len() / 2) as u32;
                        assert!(
                            edges.insert([from, to], edge).is_none(),
                            "edge run twice the same way"
                        );
                        ev.extend([from, to]);
                        ef.extend([INVALID_ID; 2]);
                        (edge, 0)
                    }
                };
                let slot = &mut ef[(2 * edge + reversed) as usize];
                assert_eq!(*slot, INVALID_ID, "edge with more than two faces");
                *slot = f as u32;
                fe.push(edge << 1 | reversed);
            }
        }
        Self {
            positions: positions.iter().map(|&[x, y, z]| [x, y, z, 1.]).collect(),
            ev,
            fe,
            ef,
        }
    }

    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }
    pub fn edge_count(&self) -> usize {
        self.ev.len() / 2
    }
    pub fn face_count(&self) -> usize {
        self.fe.len() / 3
    }

    /// Returns each face's three vertices in winding order, read through FE
    /// and EV.
    pub fn triangles(&self) -> Vec<[u32; 3]> {
        self.fe
            .chunks_exact(3)
            .map(|face| [0, 1, 2].map(|i| self.ev[(2 * (face[i] >> 1) + (face[i] & 1)) as usize]))
            .collect()
    }

    /// Checks that EV, FE and EF describe the same mesh: every face's edges
    /// chain head to tail, and EF lists exactly the faces that FE says run
    /// each edge, in the right slot. Returns the first disagreement.
    pub fn check_relations(&self) -> Result<(), String> {
        // What FE says each edge's two faces are.
        let mut expected = vec![INVALID_ID; self.ef.len()];
        for (f, face) in self.fe.chunks_exact(3).enumerate() {
            if let Some(word) = face
                .iter()
                .find(|&&w| (w >> 1) as usize >= self.edge_count())
            {
                return Err(format!("face {f}: edge {} out of range", word >> 1));
            }
            for i in 0..3 {
                let (edge, reversed) = (face[i] >> 1, face[i] & 1);
                let next = face[(i + 1) % 3];
                let end = self.ev[(2 * edge + 1 - reversed) as usize];
                let next_start = self.ev[(2 * (next >> 1) + (next & 1)) as usize];
                if end != next_start {
                    return Err(format!("face {f}: edges {i} and the next don't chain"));
                }
                let slot = &mut expected[(2 * edge + reversed) as usize];
                if *slot != INVALID_ID {
                    return Err(format!("edge {edge}: two faces run it the same way"));
                }
                *slot = f as u32;
            }
        }
        match (0..self.ef.len()).find(|&i| self.ef[i] != expected[i]) {
            Some(i) => Err(format!(
                "edge {}: EF slot {} holds {}, FE says {}",
                i / 2,
                i % 2,
                self.ef[i],
                expected[i]
            )),
            None => Ok(()),
        }
    }
}

/// What [`check_surface`] found.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct Surface {
    pub edges: usize,
    pub boundary_edges: usize,
}

/// Checks that `triangles` form an oriented manifold surface over vertices
/// `0..vertex_count`: no repeated corner, no edge run twice the same way,
/// so at most two faces per edge and never a duplicate edge, and the faces
/// around every used vertex form one fan. Returns the edge counts, or the
/// first fault.
pub fn check_surface(vertex_count: usize, triangles: &[[u32; 3]]) -> Result<Surface, String> {
    // Every directed edge is used once; its face and the corner it starts at.
    let mut directed: HashMap<[u32; 2], (u32, usize)> = HashMap::new();
    for (f, t) in triangles.iter().enumerate() {
        if t.iter().any(|&v| v as usize >= vertex_count) {
            return Err(format!("face {f}: vertex out of range"));
        }
        if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
            return Err(format!("face {f}: repeated corner {t:?}"));
        }
        for i in 0..3 {
            if directed
                .insert([t[i], t[(i + 1) % 3]], (f as u32, i))
                .is_some()
            {
                return Err(format!(
                    "edge {} -> {} run twice the same way",
                    t[i],
                    t[(i + 1) % 3]
                ));
            }
        }
    }
    let boundary_edges = directed
        .keys()
        .filter(|[a, b]| !directed.contains_key(&[*b, *a]))
        .count();
    let edges = (directed.len() + boundary_edges) / 2;

    // Around each vertex, stepping from face to face must visit every face
    // that uses it: start where no face precedes, if the vertex is on the
    // boundary, and follow each face's edge into the vertex to the next face.
    let mut incident = vec![0u32; vertex_count];
    let mut start: Vec<Option<(u32, usize)>> = vec![None; vertex_count];
    for (f, t) in triangles.iter().enumerate() {
        for i in 0..3 {
            let v = t[i] as usize;
            incident[v] += 1;
            let preceded = directed.contains_key(&[t[(i + 1) % 3], t[i]]);
            if start[v].is_none() || !preceded {
                start[v] = Some((f as u32, i));
            }
        }
    }
    for v in 0..vertex_count {
        let Some((first, mut corner)) = start[v] else {
            continue;
        };
        let (mut face, mut visited) = (first, 0);
        loop {
            visited += 1;
            let t = triangles[face as usize];
            let into = [t[(corner + 2) % 3], t[corner]];
            match directed.get(&[into[1], into[0]]) {
                Some(&(next, at)) if next != first => (face, corner) = (next, at),
                _ => break,
            }
            if visited > incident[v] {
                break;
            }
        }
        if visited != incident[v] {
            return Err(format!(
                "vertex {v}: {} faces but a fan of {visited}",
                incident[v]
            ));
        }
    }
    Ok(Surface {
        edges,
        boundary_edges,
    })
}

/// Checks that an edited mesh's `triangles` are still a valid surface over
/// the same vertices as `original`, with the same numbers of faces, edges
/// and boundary edges. Returns the first fault.
pub fn check_edited(
    original: &[[u32; 3]],
    vertex_count: usize,
    triangles: &[[u32; 3]],
) -> Result<(), String> {
    let before = check_surface(vertex_count, original)?;
    let after = check_surface(vertex_count, triangles)?;
    if triangles.len() != original.len() || before != after {
        return Err(format!(
            "{} faces, {before:?} became {} faces, {after:?}",
            original.len(),
            triangles.len()
        ));
    }
    let used = |t: &[[u32; 3]]| t.iter().flatten().copied().collect::<HashSet<u32>>();
    if used(original) != used(triangles) {
        return Err("the set of used vertices changed".into());
    }
    Ok(())
}

/// Delaunay state of a surface, by the example's rule evaluated on the CPU.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Violations {
    /// The largest amount, in radians, by which a counted edge that can
    /// flip exceeds the threshold. An excess near `f32` rounding of the
    /// angle sum (about 1e-6) means the GPU's arithmetic judged the edge to
    /// be just inside the threshold.
    pub worst_excess: f32,
    /// Interior edges whose opposite angles sum past 180 degrees plus the
    /// tolerance.
    pub total: usize,
    /// Those that can't flip because their other diagonal is already an edge.
    pub blocked: usize,
    /// Those that can flip and have all four corners in one vertex group;
    /// zero when no groups were given.
    pub in_group: usize,
}

/// Counts the interior edges of `triangles` that the Delaunay rule would
/// flip. The GPU evaluates the same formula in its own `f32` arithmetic, so
/// an edge within rounding of the threshold may be counted differently.
pub fn violations(positions: &[[f32; 4]], triangles: &[[u32; 3]]) -> Violations {
    violations_in(positions, triangles, None)
}

/// Like [`violations`], also counting those inside one of the vertex
/// groups `labels`.
pub fn violations_in(
    positions: &[[f32; 4]],
    triangles: &[[u32; 3]],
    labels: Option<&[u32]>,
) -> Violations {
    let mut opposite: HashMap<[u32; 2], u32> = HashMap::new();
    for t in triangles {
        for i in 0..3 {
            opposite.insert([t[i], t[(i + 1) % 3]], t[(i + 2) % 3]);
        }
    }
    let p = |v: u32| {
        let [x, y, z, _] = positions[v as usize];
        [x, y, z]
    };
    let angle = |corner: [f32; 3], p: [f32; 3], q: [f32; 3]| {
        let unit = |v: [f32; 3]| {
            let d = [v[0] - corner[0], v[1] - corner[1], v[2] - corner[2]];
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            d.map(|x| x / len)
        };
        let (u, v) = (unit(p), unit(q));
        (u[0] * v[0] + u[1] * v[1] + u[2] * v[2])
            .clamp(-1., 1.)
            .acos()
    };
    let mut out = Violations::default();
    for (&[a, b], &c) in &opposite {
        let Some(&d) = opposite.get(&[b, a]) else {
            continue;
        };
        if a > b {
            continue;
        }
        let sum = angle(p(c), p(a), p(b)) + angle(p(d), p(a), p(b));
        if sum > std::f32::consts::PI + 1e-3 {
            out.total += 1;
            let joined = opposite.contains_key(&[c, d]) || opposite.contains_key(&[d, c]);
            out.blocked += usize::from(joined);
            if !joined {
                out.worst_excess = out.worst_excess.max(sum - (std::f32::consts::PI + 1e-3));
            }
            let grouped =
                labels.is_some_and(|l| [b, c, d].iter().all(|&v| l[v as usize] == l[a as usize]));
            out.in_group += usize::from(grouped && !joined);
        }
    }
    out
}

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

/// Splits the vertices of a surface into at most `parts` connected groups
/// of similar size and returns each vertex's group. Seeds are spread by
/// repeatedly taking the vertex farthest, in edge hops, from the seeds so
/// far; every vertex then joins its nearest seed. Vertices that no seed
/// reaches (other components, once the seeds run out) join group 0's list
/// but are not connected to it.
pub fn partition(vertex_count: usize, triangles: &[[u32; 3]], parts: usize) -> Vec<u32> {
    // Vertex neighbours, in compressed rows.
    let mut starts = vec![0u32; vertex_count + 1];
    for t in triangles {
        for &v in t {
            starts[v as usize + 1] += 2;
        }
    }
    for v in 0..vertex_count {
        starts[v + 1] += starts[v];
    }
    let mut fill = starts.clone();
    let mut neighbours = vec![0u32; starts[vertex_count] as usize];
    for t in triangles {
        for i in 0..3 {
            for other in [t[(i + 1) % 3], t[(i + 2) % 3]] {
                neighbours[fill[t[i] as usize] as usize] = other;
                fill[t[i] as usize] += 1;
            }
        }
    }

    // Grow outward from each new seed, taking over the vertices it is
    // nearer to than every earlier seed.
    let mut distance = vec![u32::MAX; vertex_count];
    let mut label = vec![0u32; vertex_count];
    let mut queue = std::collections::VecDeque::new();
    for part in 0..parts.min(vertex_count) as u32 {
        let seed = (0..vertex_count)
            .max_by_key(|&v| (distance[v], std::cmp::Reverse(v)))
            .unwrap();
        if distance[seed] == 0 {
            break;
        }
        distance[seed] = 0;
        label[seed] = part;
        queue.push_back(seed as u32);
        while let Some(v) = queue.pop_front() {
            let next = distance[v as usize] + 1;
            let row = starts[v as usize] as usize..starts[v as usize + 1] as usize;
            for &n in &neighbours[row] {
                if next < distance[n as usize] {
                    distance[n as usize] = next;
                    label[n as usize] = part;
                    queue.push_back(n);
                }
            }
        }
    }
    label
}

/// Returns `mesh` renumbered so each group of `labels` is contiguous:
/// vertices ordered by group, and faces by the smallest group among their
/// corners. Also returns the new vertices' groups, which ascend.
pub fn grouped(mesh: &BenchMesh, labels: &[u32]) -> (BenchMesh, Vec<u32>) {
    let mut order: Vec<u32> = (0..mesh.positions.len() as u32).collect();
    order.sort_by_key(|&v| labels[v as usize]);
    let mut new_id = vec![0u32; order.len()];
    for (new, &old) in order.iter().enumerate() {
        new_id[old as usize] = new as u32;
    }
    let mut triangles: Vec<[u32; 3]> = mesh
        .triangles
        .iter()
        .map(|t| t.map(|v| new_id[v as usize]))
        .collect();
    let new_labels: Vec<u32> = order.iter().map(|&v| labels[v as usize]).collect();
    triangles.sort_by_key(|t| t.iter().map(|&v| new_labels[v as usize]).min());
    let grouped = BenchMesh {
        name: mesh.name.clone(),
        positions: order.iter().map(|&v| mesh.positions[v as usize]).collect(),
        triangles,
    };
    (grouped, new_labels)
}

/// How much of a mesh one lane per vertex group can flip without help.
#[derive(Debug, Clone, Copy, Default)]
pub struct Eligible {
    /// Interior edges (two faces).
    pub interior_edges: usize,
    /// Interior edges whose four corners are in one group: what variant B's
    /// first stage can flip.
    pub same_group: usize,
    /// Interior edges whose four corners are each surrounded only by faces
    /// of one patch, when a face belongs to the group most of its corners
    /// are in: what a patch can flip alone under ribbon rules.
    pub patch_interior: usize,
}

/// Counts the edges of `mesh` that a lane could flip alone, for vertex
/// groups `labels`.
pub fn eligible(mesh: &FlatMesh, labels: &[u32]) -> Eligible {
    // Each face's patch, and whether each vertex sees only its own patch.
    let triangles = mesh.triangles();
    let owner = |t: &[u32; 3]| {
        let l = t.map(|v| labels[v as usize]);
        if l[1] == l[2] { l[1] } else { l[0] }
    };
    let mut patch = vec![u32::MAX; mesh.vertex_count()];
    let mut interior = vec![true; mesh.vertex_count()];
    for t in &triangles {
        for &v in t {
            let seen = &mut patch[v as usize];
            if *seen != u32::MAX && *seen != owner(t) {
                interior[v as usize] = false;
            }
            *seen = owner(t);
        }
    }

    // The four corners of every interior edge.
    let mut out = Eligible::default();
    for e in 0..mesh.edge_count() {
        let (first, second) = (mesh.ef[2 * e], mesh.ef[2 * e + 1]);
        if first == INVALID_ID || second == INVALID_ID {
            continue;
        }
        let opposite = |face: u32| {
            let t = triangles[face as usize];
            *t.iter()
                .find(|&&v| v != mesh.ev[2 * e] && v != mesh.ev[2 * e + 1])
                .unwrap()
        };
        let corners = [
            mesh.ev[2 * e],
            mesh.ev[2 * e + 1],
            opposite(first),
            opposite(second),
        ];
        out.interior_edges += 1;
        let same = |of: &dyn Fn(u32) -> u32| corners.iter().all(|&v| of(v) == of(corners[0]));
        out.same_group += usize::from(same(&|v| labels[v as usize]));
        let inside = corners.iter().all(|&v| interior[v as usize]);
        out.patch_interior += usize::from(inside && same(&|v| patch[v as usize]));
    }
    out
}

/// A batch of flat meshes in GPU buffers, each mesh a range of every buffer.
pub struct FlatBatch {
    /// `DESC_WORDS` words per mesh: vertex base and count, edge base and
    /// count, face base and count, then two unused words.
    pub desc: wgpu::Buffer,
    pub positions: wgpu::Buffer,
    pub ev: wgpu::Buffer,
    pub fe: wgpu::Buffer,
    pub ef: wgpu::Buffer,
    pub mesh_count: u32,
    pub vertex_count: u32,
    pub edge_count: u32,
    pub face_count: u32,
    /// Each mesh's descriptor words.
    pub descs: Vec<[u32; DESC_WORDS]>,
}

/// The words of a [`FlatBatch`], before upload.
pub struct FlatLayout {
    /// Each mesh's descriptor. Words 6 and 7 are zero and free for a kernel
    /// to fill in before [`create`](Self::create).
    pub descs: Vec<[u32; DESC_WORDS]>,
    positions: Vec<[f32; 4]>,
    ev: Vec<u32>,
    fe: Vec<u32>,
    ef: Vec<u32>,
}

impl FlatLayout {
    /// Uploads the batch.
    pub fn create(self, device: &wgpu::Device) -> FlatBatch {
        let buffer = |label, contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            })
        };
        FlatBatch {
            desc: buffer("spike desc", bytemuck::cast_slice(&self.descs)),
            positions: buffer("spike positions", bytemuck::cast_slice(&self.positions)),
            ev: buffer("spike EV", bytemuck::cast_slice(&self.ev)),
            fe: buffer("spike FE", bytemuck::cast_slice(&self.fe)),
            ef: buffer("spike EF", bytemuck::cast_slice(&self.ef)),
            mesh_count: self.descs.len() as u32,
            vertex_count: self.positions.len() as u32,
            edge_count: (self.ev.len() / 2) as u32,
            face_count: (self.fe.len() / 3) as u32,
            descs: self.descs,
        }
    }
}

impl FlatBatch {
    /// Lays `meshes` out one after another; IDs stay mesh-local.
    pub fn layout(meshes: &[FlatMesh]) -> FlatLayout {
        let mut out = FlatLayout {
            descs: Vec::new(),
            positions: Vec::new(),
            ev: Vec::new(),
            fe: Vec::new(),
            ef: Vec::new(),
        };
        for mesh in meshes {
            out.descs.push([
                out.positions.len() as u32,
                mesh.vertex_count() as u32,
                (out.ev.len() / 2) as u32,
                mesh.edge_count() as u32,
                (out.fe.len() / 3) as u32,
                mesh.face_count() as u32,
                0,
                0,
            ]);
            out.positions.extend_from_slice(&mesh.positions);
            out.ev.extend_from_slice(&mesh.ev);
            out.fe.extend_from_slice(&mesh.fe);
            out.ef.extend_from_slice(&mesh.ef);
        }
        out
    }

    /// Uploads `meshes` one after another into one set of buffers.
    pub fn upload(device: &wgpu::Device, meshes: &[FlatMesh]) -> Self {
        Self::layout(meshes).create(device)
    }

    /// Bytes of resident topology (EV, FE, EF and descriptors); positions
    /// are not counted.
    pub fn topology_bytes(&self) -> u64 {
        self.desc.size() + self.ev.size() + self.fe.size() + self.ef.size()
    }

    /// Reads the batch's relations back and splits them into its meshes.
    /// `originals` supplies each mesh's positions.
    pub fn read(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        originals: &[FlatMesh],
    ) -> Vec<FlatMesh> {
        let read = |buffer| super::spike_support::read_words(device, queue, buffer);
        let (ev, fe, ef) = (read(&self.ev), read(&self.fe), read(&self.ef));
        self.descs
            .iter()
            .zip(originals)
            .map(|(d, original)| {
                let [_, _, e, edges, f, faces, ..] = d.map(|w| w as usize);
                FlatMesh {
                    positions: original.positions.clone(),
                    ev: ev[2 * e..2 * (e + edges)].to_vec(),
                    fe: fe[3 * f..3 * (f + faces)].to_vec(),
                    ef: ef[2 * e..2 * (e + edges)].to_vec(),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inputs_are_valid_surfaces_that_need_flips() {
        for mesh in inputs(8192) {
            let flat = FlatMesh::build(&mesh.positions, &mesh.triangles);
            flat.check_relations()
                .unwrap_or_else(|e| panic!("{}: {e}", mesh.name));
            assert_eq!(flat.triangles(), mesh.triangles, "{}", mesh.name);
            let surface = check_surface(flat.vertex_count(), &mesh.triangles).unwrap();
            assert_eq!(surface.edges, flat.edge_count());
            let found = violations(&flat.positions, &mesh.triangles);
            println!(
                "{}: {} faces, {} edges, {found:?}",
                mesh.name,
                flat.face_count(),
                flat.edge_count()
            );
            assert!(found.total > flat.edge_count() / 10, "{}", mesh.name);

            // A nudged copy is still the same surface with similar work.
            let copy = varied(&mesh, 3);
            assert_ne!(copy.positions, mesh.positions);
            let nudged: Vec<[f32; 4]> = copy
                .positions
                .iter()
                .map(|&[x, y, z]| [x, y, z, 1.])
                .collect();
            assert!(violations(&nudged, &mesh.triangles).total > flat.edge_count() / 10);
        }
    }

    #[test]
    fn checks_reject_broken_meshes() {
        let (positions, triangles) = super::super::test_support::fixtures::grid(4);
        let flat = FlatMesh::build(&positions, &triangles);
        assert!(flat.check_relations().is_ok());
        assert!(check_edited(&triangles, positions.len(), &triangles).is_ok());

        // A stale EF word, as a flip that skipped one update would leave.
        let mut stale = flat.clone();
        let interior = (0..flat.edge_count())
            .find(|&e| flat.ef[2 * e + 1] != INVALID_ID)
            .unwrap();
        stale.ef[2 * interior] = stale.ef[2 * interior + 1];
        assert!(stale.check_relations().is_err());

        // Faces that don't chain, a flipped winding, a duplicated face and a
        // pinched vertex.
        let mut unchained = flat.clone();
        unchained.fe.swap(0, 1);
        assert!(unchained.check_relations().is_err());
        let mut wound = triangles.clone();
        wound[0].swap(0, 1);
        assert!(check_surface(positions.len(), &wound).is_err());
        let mut doubled = triangles.clone();
        doubled.push(triangles[0]);
        assert!(check_surface(positions.len(), &doubled).is_err());
        let pinched = [[0, 1, 2], [0, 3, 4]];
        assert!(check_surface(5, &pinched).is_err());

        // Dropping a face changes the counts, and so fails as an edit.
        assert!(check_edited(&triangles, positions.len(), &triangles[1..]).is_err());
    }
}
