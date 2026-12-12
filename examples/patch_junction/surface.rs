use super::*;

pub fn edge(a: u32, b: u32) -> Edge {
    [a.min(b), a.max(b)]
}

pub fn sides([a, b, c]: Triangle) -> [Edge; 3] {
    [edge(a, b), edge(b, c), edge(c, a)]
}

#[derive(Clone)]
pub struct Face {
    pub vertices: Triangle,
    pub owner: usize,
    pub material: u32,
}

#[derive(Clone)]
pub struct Surface {
    pub patches: usize,
    pub centers: Vec<u32>,
    pub xy: Vec<u32>,
    pub ids: BTreeMap<Edge, u32>,
    pub features: BTreeMap<Edge, u32>,
    pub faces: Vec<Face>,
}

impl Surface {
    // Adjacent tiles share a column of vertices. Opposite quadrants in a
    // four-way junction have no common owned edge. Rotate patch numbers
    // to change who wins the minimum-incident-owner rule.
    pub fn grid(arity: usize, tiles: usize, rotate: usize) -> Self {
        assert!(matches!(arity, 3 | 4) && (1..=2).contains(&tiles));
        let width = 6 * tiles as u32;
        let vertex = |x, y| y * (width + 1) + x;
        let centers = (3..width).step_by(6).map(|x| vertex(x, 3)).collect();
        let mut xy = Vec::new();
        let mut faces = Vec::new();
        let mut pairs = BTreeSet::new();
        let mut features = BTreeMap::new();
        for y in 0..=6 {
            for x in 0..=width {
                xy.push((2 * x) | ((2 * y) << 16));
                if y == 6 || x == width {
                    continue;
                }
                let a = vertex(x, y);
                let b = vertex(x, y + 1);
                if x % 6 == 3 {
                    features.insert([a, b], 42);
                }
                let region = match (x % 6 < 3, y < 3) {
                    (true, true) => 0,
                    (false, true) => 1,
                    (false, false) => 2,
                    (true, false) => 3 % arity,
                };
                let owner = x as usize / 6 * arity + (region + rotate) % arity;
                for vertices in [[a, a + 1, b + 1], [a, b + 1, b]] {
                    pairs.extend(sides(vertices));
                    faces.push(Face {
                        vertices,
                        owner,
                        material: 7 + region as u32,
                    });
                }
            }
        }
        let ids = pairs
            .into_iter()
            .enumerate()
            .map(|(i, pair)| (pair, i as u32))
            .collect();
        Self {
            patches: tiles * arity,
            centers,
            xy,
            ids,
            features,
            faces,
        }
    }

    fn patch(&self, patch: usize) -> Patch {
        // Grow from the owned region by one ring of faces, including
        // neighbors that touch an owned face at just one corner.
        let owned: BTreeSet<_> = self
            .faces
            .iter()
            .filter(|f| f.owner == patch)
            .flat_map(|f| f.vertices)
            .collect();
        let mut ids: Vec<_> = self
            .faces
            .iter()
            .enumerate()
            .filter(|(_, f)| f.vertices.iter().any(|v| owned.contains(v)))
            .map(|(i, _)| i)
            .collect();
        let mut vertices: Vec<_> = ids
            .iter()
            .flat_map(|&i| self.faces[i].vertices)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if patch % 2 == 1 {
            vertices.reverse();
            ids.reverse();
        }
        let rotation = 5 * patch % ids.len();
        ids.rotate_left(rotation);
        // Make the central copy's local ID differ on every participant.
        let center = self.centers.iter().find(|v| owned.contains(v)).unwrap();
        let i = vertices.iter().position(|v| v == center).unwrap();
        vertices.swap(i, patch);
        let local: BTreeMap<_, _> = vertices
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i as u32))
            .collect();
        let faces = ids
            .into_iter()
            .enumerate()
            .map(|(i, id)| {
                let mut triangle = self.faces[id].vertices.map(|v| local[&v]);
                triangle.rotate_left((i + patch) % 3);
                (id as u32, triangle)
            })
            .collect();
        let n = patch as u32 + 1;
        Patch {
            vertices,
            faces,
            spare: Counts {
                vertices: n,
                edges: n + 2,
                faces: n + 1,
            },
        }
    }

    fn records(&self, p: &Patch, d: MeshDesc, words: &[u32], rows: &mut [Row]) {
        // Determine owners and labels directly from the indexed input.
        // A local cut can have one incident face even on a smooth interior edge.
        let [v, e, f] = bases(d);
        for (i, &id) in p.vertices.iter().enumerate() {
            let owner = self
                .faces
                .iter()
                .filter(|f| f.vertices.contains(&id))
                .map(|f| f.owner)
                .min()
                .unwrap();
            rows[v + i] = [id, owner as u32, 0, self.xy[id as usize]];
        }
        for i in 0..d.edge_count as usize {
            let at = d.ev as usize + 2 * i;
            let [a, b] = [0, 1].map(|j| p.vertices[words[at + j] as usize]);
            let pair = edge(a, b);
            let mut incident = self
                .faces
                .iter()
                .filter(|f| f.vertices.contains(&a) && f.vertices.contains(&b));
            let first = incident.next().unwrap().owner;
            let second = incident.next().map(|f| f.owner);
            let label = self.features.get(&pair).copied().unwrap_or_default() << 1;
            let owner = first.min(second.unwrap_or(first));
            rows[e + i] = [
                self.ids[&pair],
                owner as u32,
                0,
                label | u32::from(second.is_none()),
            ];
        }
        for (i, &(id, _)) in p.faces.iter().enumerate() {
            let face = &self.faces[id as usize];
            rows[f + i] = [id, face.owner as u32, 0, face.material];
        }
    }
}

pub struct Patch {
    pub vertices: Vec<u32>,
    pub faces: Vec<(u32, Triangle)>,
    pub spare: Counts,
}

// Dense Batch::build allocations only.
pub fn bases(d: MeshDesc) -> [usize; 3] {
    let v = (d.vertex_base + d.edge_base + d.face_base) as usize;
    let e = v + d.vertex_capacity as usize;
    [v, e, e + d.edge_capacity as usize]
}

pub struct Snapshot {
    pub topology: Batch,
    pub rows: Vec<Row>,
}

impl Snapshot {
    pub fn pack(surfaces: &[Surface], mut customize: impl FnMut(usize, usize, &mut Patch)) -> Self {
        let mut patches = Vec::new();
        for (s, surface) in surfaces.iter().enumerate() {
            for i in 0..surface.patches {
                let mut p = surface.patch(i);
                customize(s, i, &mut p);
                patches.push((surface, p));
            }
        }
        let triangles: Vec<Vec<_>> = patches
            .iter()
            .map(|(_, p)| p.faces.iter().map(|&(_, t)| t).collect())
            .collect();
        let inputs: Vec<_> = patches
            .iter()
            .zip(&triangles)
            .map(|((_, p), t)| MeshInput::new(p.vertices.len() as u32, t).with_spare(p.spare))
            .collect();
        let topology = Batch::build(&inputs).unwrap();
        strict(&topology);
        let n = topology.layout().sizes().rows;
        let mut rows = vec![[INVALID; 4]; (n.vertices + n.edges + n.faces) as usize];
        let mut next = 0;
        for ((s, p), &d) in patches.iter().zip(topology.layout().meshes()) {
            let [v, _, f] = bases(d);
            assert_eq!(v, next);
            next = f + d.face_capacity as usize;
            s.records(p, d, topology.words(), &mut rows);
        }
        assert_eq!(next, rows.len());
        Self { topology, rows }
    }

    pub fn patches(&self, start: usize, count: usize) -> Patches<'_> {
        Patches {
            meshes: &self.topology.layout().meshes()[start..start + count],
            words: self.topology.words(),
            rows: &self.rows,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Patches<'a> {
    pub meshes: &'a [MeshDesc],
    pub words: &'a [u32],
    pub rows: &'a [Row],
}

impl Patches<'_> {
    pub fn vertices(&self, d: MeshDesc, e: usize) -> Edge {
        let [v, _, _] = bases(d);
        let at = d.ev as usize + 2 * e;
        let [a, b] = [0, 1].map(|j| self.rows[v + self.words[at + j] as usize][0]);
        edge(a, b)
    }

    pub fn triangle(&self, d: MeshDesc, f: usize) -> (Triangle, Triangle) {
        let [v, e, _] = bases(d);
        let directed = [0, 1, 2].map(|j| self.words[d.fe as usize + 3 * f + j] as usize);
        let corners = directed.map(|h| self.rows[v + self.words[d.ev as usize + h] as usize][0]);
        let edges = directed.map(|h| self.rows[e + (h >> 1)][0]);
        (corners, edges)
    }
}
