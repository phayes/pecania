//! Slow, serial reference for fixed-endpoint simplification of small 3D surfaces.
//! All IDs refer to the original input, including after a contraction.
use super::cases::{Triangle, rebuild, signature};
use mopmesh::workgroup::{Batch, MeshInput, ValidationRules};
use std::collections::{BTreeMap, BTreeSet};

type Point = [f64; 3];
type Edge = [u32; 2];
type Uv = [f32; 2];
pub type Faces = BTreeMap<u32, Face>;

#[derive(Clone, Copy, Debug)]
pub struct Vertex {
    pub position: [f32; 3],
    pub scalar: f32,
    pub pinned: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    pub tri: Triangle,
    pub uv: [Uv; 3],
    pub material: u32,
}

#[derive(Clone)]
pub struct Surface {
    pub vertices: Vec<Vertex>,
    pub faces: Faces,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    Reached,
    Constrained,
    Budget,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edit {
    pub remove: u32,
    pub keep: u32,
    pub cost: f64,
}

#[derive(Debug, Clone)]
pub struct Outcome {
    pub faces: Faces,
    pub owner: Vec<u32>,
    pub edits: Vec<Edit>,
    pub stop: Stop,
}

fn sub(a: Point, b: Point) -> Point {
    [0, 1, 2].map(|i| a[i] - b[i])
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sides(t: Triangle) -> impl Iterator<Item = (Edge, [usize; 2])> {
    (0..3).map(move |i| {
        let j = (i + 1) % 3;
        let ends = if t[i] < t[j] { [i, j] } else { [j, i] };
        (ends.map(|k| t[k]), ends)
    })
}

#[derive(Debug, Default, PartialEq)]
struct Protected {
    boundary: BTreeSet<Edge>,
    seams: BTreeSet<Edge>,
}

impl Protected {
    fn classify(faces: &Faces) -> Self {
        let mut seen = BTreeMap::new();
        let mut result = Self::default();
        for face in faces.values() {
            for (edge, ends) in sides(face.tri) {
                let side = (face.material, ends.map(|i| face.uv[i]));
                if let Some(other) = seen.remove(&edge) {
                    if side != other {
                        result.seams.insert(edge);
                    }
                } else {
                    seen.insert(edge, side);
                }
            }
        }
        result.boundary = seen.into_keys().collect();
        result
    }
}

impl Surface {
    pub fn new(points: &[[f32; 3]], triangles: &[Triangle]) -> Self {
        Self {
            vertices: points
                .iter()
                .map(|&position| Vertex {
                    position,
                    scalar: 0.,
                    pinned: false,
                })
                .collect(),
            faces: triangles
                .iter()
                .enumerate()
                .map(|(i, &tri)| {
                    (
                        i as u32,
                        Face {
                            tri,
                            uv: [[0.; 2]; 3],
                            material: 0,
                        },
                    )
                })
                .collect(),
        }
    }

    fn point(&self, v: u32) -> Point {
        self.vertices[v as usize].position.map(f64::from)
    }

    fn normal(&self, t: Triangle) -> Point {
        let [a, b, c] = t.map(|v| self.point(v));
        let [x, y, z] = sub(b, a);
        let [i, j, k] = sub(c, a);
        [y * k - z * j, z * i - x * k, x * j - y * i]
    }

    // Same admissible domain as the shader, tested in f64 without
    // rescaling or choosing an edge pair for the cross product.
    fn resolved(&self, t: Triangle, normal: Point) -> bool {
        let [a, b, c] = t.map(|v| self.point(v));
        let edges = [sub(a, b), sub(a, c), sub(b, c)];
        let span = edges.into_iter().flatten().map(f64::abs).fold(0., f64::max);
        let longest_squared = edges.map(|e| dot(e, e)).into_iter().fold(0., f64::max);
        (2f64.powi(-30)..=2f64.powi(30)).contains(&span)
            && dot(normal, normal) > (longest_squared / 4096.).powi(2)
    }

    // Use actual distances to the input planes, one term for every original
    // vertex-face incidence. Even faces erased earlier are still samples.
    pub fn cost(&self, owner: &[u32], keep: u32, remove: u32, weight: f64) -> f64 {
        let sample = |v: u32| [keep, remove].contains(&owner[v as usize]);
        let target = self.point(keep);
        let mut total = 0.;
        for face in self.faces.values() {
            let multiplicity = face.tri.into_iter().filter(|&v| sample(v)).count();
            if multiplicity == 0 || face.tri.contains(&keep) {
                continue;
            }
            let n = self.normal(face.tri);
            let residual = dot(n, sub(target, self.point(face.tri[0])));
            total += multiplicity as f64 * residual.powi(2) / dot(n, n);
        }
        let scalar = f64::from(self.vertices[keep as usize].scalar);
        for (i, v) in self.vertices.iter().enumerate() {
            if sample(i as u32) {
                total += weight * (scalar - f64::from(v.scalar)).powi(2);
            }
        }
        total
    }

    // Rebuild the whole surface for the cheapest surviving proposals until
    // one passes. This avoids copying the shader's link condition.
    fn offers(
        &self,
        state: &Outcome,
        locks: &Protected,
        weight: f64,
    ) -> impl Iterator<Item = Edit> + use<> {
        let faces: Vec<_> = state.faces.values().map(|f| f.tri).collect();
        let n = self.vertices.len() as u32;
        let before = signature(n, &faces);
        let edges: BTreeSet<_> = faces.iter().flat_map(|&t| sides(t).map(|s| s.0)).collect();
        let mut offers = vec![];
        for [a, b] in edges {
            if locks.seams.iter().any(|e| e.contains(&a) || e.contains(&b)) {
                continue;
            }
            for (remove, keep) in [(a, b), (b, a)] {
                if self.vertices[remove as usize].pinned
                    || locks.boundary.iter().any(|e| e.contains(&remove))
                {
                    continue;
                }
                if faces
                    .iter()
                    .filter(|t| t.contains(&remove) && !t.contains(&keep))
                    .any(|&t| {
                        let new = t.map(|v| if v == remove { keep } else { v });
                        let normal = self.normal(new);
                        dot(self.normal(t), normal) <= 0. || !self.resolved(new, normal)
                    })
                {
                    continue;
                }
                offers.push(Edit {
                    remove,
                    keep,
                    cost: self.cost(&state.owner, keep, remove, weight),
                });
            }
        }
        offers.sort_unstable_by(|a, b| {
            a.cost
                .total_cmp(&b.cost)
                .then((a.remove, a.keep).cmp(&(b.remove, b.keep)))
        });
        offers
            .into_iter()
            .filter(move |e| rebuild(n, &faces, before, e.keep, e.remove))
    }

    #[cfg(feature = "workgroup-gpu")]
    pub fn first_offers(&self, weight: f32) -> Vec<Edit> {
        let start = self.simplify(self.faces.len(), 0, weight).unwrap();
        self.offers(&start, &Protected::classify(&self.faces), weight.into())
            .collect()
    }

    pub fn simplify(
        &self,
        target: usize,
        limit: usize,
        weight: f32,
    ) -> Result<Outcome, &'static str> {
        if !weight.is_finite()
            || weight < 0.
            || self
                .vertices
                .iter()
                .any(|v| !v.scalar.is_finite() || !v.position.iter().all(|s| s.is_finite()))
            || self
                .faces
                .values()
                .any(|f| !f.uv.iter().flatten().all(|s| s.is_finite()))
        {
            return Err("invalid attribute or weight");
        }
        let n = u32::try_from(self.vertices.len()).map_err(|_| "vertex count")?;
        let tris: Vec<_> = self.faces.values().map(|f| f.tri).collect();
        let batch = Batch::build(&[MeshInput::new(n, &tris)]).map_err(|_| "invalid topology")?;
        let sizes = batch.layout().sizes();
        ValidationRules::simplicial()
            .validate_packed(batch.words(), sizes.claim_words, sizes.edit_words, &[])
            .map_err(|_| "invalid topology")?;
        let uv = self.corner_values()?;
        let locks = Protected::classify(&self.faces);
        let mut state = Outcome {
            faces: self.faces.clone(),
            owner: (0..n).collect(),
            edits: vec![],
            stop: Stop::Reached,
        };
        while state.faces.len() > target {
            if state.edits.len() == limit {
                state.stop = Stop::Budget;
                break;
            }
            let Some(edit) = self.offers(&state, &locks, f64::from(weight)).next() else {
                state.stop = Stop::Constrained;
                break;
            };
            state.apply(edit, &uv, &locks);
        }
        Ok(state)
    }

    fn corner_values(&self) -> Result<Vec<Uv>, &'static str> {
        let mut uv = vec![[0.; 2]; self.vertices.len()];
        for face in self.faces.values() {
            if !self.resolved(face.tri, self.normal(face.tri)) {
                return Err("degenerate face");
            }
            for (v, corner) in face.tri.into_iter().zip(face.uv) {
                uv[v as usize] = corner;
            }
        }
        Ok(uv)
    }
}

impl Outcome {
    fn apply(&mut self, edit: Edit, uv: &[Uv], locks: &Protected) {
        let Edit { keep, remove, .. } = edit;
        let count = self.faces.len();
        self.faces.retain(|_, f| {
            if let Some(i) = f.tri.iter().position(|&v| v == remove) {
                if f.tri.contains(&keep) {
                    return false;
                }
                f.tri[i] = keep;
                // A valid destination has exactly one UV across its fan.
                f.uv[i] = uv[keep as usize];
            }
            true
        });
        assert_eq!(self.faces.len() + 2, count);
        assert_eq!(&Protected::classify(&self.faces), locks);
        for v in &mut self.owner {
            if *v == remove {
                *v = keep;
            }
        }
        self.edits.push(edit);
    }
}

pub struct Rounds {
    pub result: Outcome,
    pub revisions: Vec<u32>,
    pub offered: u32,
    pub won: u32,
}

impl Surface {
    // Serial model of a workgroup round. Process the cheaper admissible
    // orientation of each edge in order. Even a losing bid can prevent
    // a later one from winning in this round.
    pub fn parallel(
        &self,
        target: usize,
        limit: usize,
        weight: f32,
        cap: u32,
        first_only: bool,
    ) -> Rounds {
        assert!(cap > 0);
        let locks = Protected::classify(&self.faces);
        let uv = self.corner_values().unwrap();
        let mut state = self.simplify(self.faces.len(), 0, weight).unwrap();
        let mut revisions = vec![];
        let (mut offered, mut won, mut revision) = (0, 0, 0);
        while state.faces.len() > target {
            if state.edits.len() == limit || (first_only && revision > 0) {
                state.stop = Stop::Budget;
                break;
            }
            let mut seen = BTreeSet::new();
            let mut claimed = BTreeSet::new();
            let mut winners = vec![];
            for e in self.offers(&state, &locks, weight.into()) {
                let edge = [e.keep.min(e.remove), e.keep.max(e.remove)];
                if !seen.insert(edge) {
                    continue;
                }
                offered += 1;
                let star: BTreeSet<_> = state
                    .faces
                    .values()
                    .filter(|f| f.tri.contains(&e.remove))
                    .flat_map(|f| f.tri)
                    .collect();
                if claimed.is_disjoint(&star) {
                    winners.push(e);
                }
                claimed.extend(star);
            }
            if winners.is_empty() {
                state.stop = Stop::Constrained;
                break;
            }
            won += winners.len() as u32;
            let need = (state.faces.len() - target).div_ceil(2);
            winners.truncate(need.min(limit - state.edits.len()).min(cap as usize));
            // Require every accepted bid to stay legal, at its original
            // cost, after any earlier winners in either serial order.
            let mut reverse = state.clone();
            let check = |s: &mut Outcome, e: Edit| {
                assert!(
                    self.offers(s, &locks, weight.into())
                        .any(|candidate| candidate == e)
                );
                s.apply(e, &uv, &locks);
            };
            revision += 1;
            for &e in &winners {
                check(&mut state, e);
                revisions.push(revision);
            }
            for &e in winners.iter().rev() {
                check(&mut reverse, e);
            }
            assert_eq!(state.owner, reverse.owner);
            assert_eq!(state.faces, reverse.faces);
        }
        Rounds {
            result: state,
            revisions,
            offered,
            won,
        }
    }
}
