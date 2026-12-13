//! Deliberately serial reference for tiny, uniformly sized fixtures. Keep
//! stable IDs, rebuild incidence after every edit, and compare full surfaces
//! after contractions. The GPU need not use this representation.
use super::{
    cases::{Triangle, signature},
    closest::{self, Point, cross, dot, minus},
};
use mopmesh::workgroup::{Batch, Counts, MeshInput, ValidationRules};
use std::collections::{BTreeMap, BTreeSet};

pub type Edge = [u32; 2];
// Edge, optional survivor and squared length or quality improvement.
pub type Pick = (Edge, Option<u32>, f64);

pub fn edge(a: u32, b: u32) -> Edge {
    [a.min(b), a.max(b)]
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Face {
    pub v: Triangle,
    pub chart: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Mesh {
    pub points: BTreeMap<u32, Point>,
    pub faces: Vec<Face>,
    pub next_id: u32,
}

// The directed side and opposite vertex in the incident triangle.
#[derive(Clone, Copy)]
struct Side {
    face: usize,
    vertices: Triangle,
}
type Edges = BTreeMap<Edge, Vec<Side>>;

fn plus(a: Point, b: Point) -> Point {
    [0, 1, 2].map(|i| a[i] + b[i])
}
fn scale(a: Point, t: f64) -> Point {
    a.map(|x| x * t)
}
fn norm2(p: Point) -> f64 {
    dot(p, p)
}

fn supported(p: Point) -> bool {
    p.into_iter().all(|x| x.abs() <= 2f64.powi(30))
}

impl Mesh {
    pub fn new(points: &[Point], faces: &[Triangle]) -> Self {
        Mesh {
            points: (0u32..).zip(points.iter().copied()).collect(),
            faces: faces.iter().map(|&v| Face { v, chart: 0 }).collect(),
            next_id: points.len().try_into().unwrap(),
        }
    }

    pub fn triangles(&self) -> Vec<Triangle> {
        self.faces.iter().map(|f| f.v).collect()
    }

    pub fn topology(&self) -> [i32; 4] {
        signature(self.next_id, &self.triangles())
    }

    fn edges(&self) -> Edges {
        let mut result = Edges::new();
        for (face, f) in self.faces.iter().enumerate() {
            let mut v = f.v;
            for _ in 0..3 {
                result
                    .entry(edge(v[0], v[1]))
                    .or_default()
                    .push(Side { face, vertices: v });
                v.rotate_left(1);
            }
        }
        result
    }

    pub fn counts(&self) -> Counts {
        Counts {
            vertices: self.points.len() as u32,
            edges: self.edges().len() as u32,
            faces: self.faces.len() as u32,
        }
    }

    fn length2(&self, [a, b]: Edge) -> f64 {
        norm2(minus(self.points[&a], self.points[&b]))
    }

    fn normal(&self, t: Triangle) -> Point {
        let [a, b, c] = t.map(|v| self.points[&v]);
        cross(minus(b, a), minus(c, a))
    }

    fn resolved(&self, t: Triangle) -> bool {
        let [a, b, c] = t.map(|v| self.points[&v]);
        let sides = [minus(b, a), minus(c, a), minus(c, b)];
        let span = sides.into_iter().flatten().map(f64::abs).fold(0., f64::max);
        let longest = sides.map(norm2).into_iter().fold(0., f64::max);
        (2f64.powi(-30)..=2f64.powi(30)).contains(&span)
            && norm2(self.normal(t)) > (longest / 4096.).powi(2)
    }

    fn quality(&self, [a, b, c]: Triangle) -> f64 {
        let sum = self.length2([a, b]) + self.length2([b, c]) + self.length2([c, a]);
        (12. * norm2(self.normal([a, b, c]))).sqrt() / sum
    }

    // In the directed link of a vertex, each face contributes one
    // successor. The link must be a single path or a single cycle.
    fn simplicial(&self) -> bool {
        let mut seen = BTreeSet::new();
        let mut links = BTreeMap::<u32, BTreeMap<u32, u32>>::new();
        for f in &self.faces {
            let mut key = f.v;
            key.sort_unstable();
            if key[0] == key[1] || key[1] == key[2] || !seen.insert(key) {
                return false;
            }
            let mut corners = f.v;
            for _ in 0..3 {
                let [center, from, to] = corners;
                if links.entry(center).or_default().insert(from, to).is_some() {
                    return false;
                }
                corners.rotate_left(1);
            }
        }
        for mut next in links.into_values() {
            let incoming: BTreeSet<_> = next.values().copied().collect();
            if incoming.len() != next.len() {
                return false;
            }
            let mut v = *next
                .keys()
                .find(|v| !incoming.contains(v))
                .unwrap_or_else(|| next.keys().next().unwrap());
            while let Some(to) = next.remove(&v) {
                v = to;
            }
            if !next.is_empty() {
                return false;
            }
        }
        true
    }

    fn valid(&self) -> bool {
        if !self.simplicial()
            || self.points.values().any(|&p| !supported(p))
            || self
                .faces
                .iter()
                .any(|f| f.v.iter().any(|v| !self.points.contains_key(v)) || !self.resolved(f.v))
        {
            return false;
        }
        let triangles = self.triangles();
        Batch::build(&[MeshInput::new(self.next_id, &triangles)]).is_ok_and(|b| {
            let sizes = b.layout().sizes();
            ValidationRules::simplicial()
                .validate_packed(b.words(), sizes.claim_words, sizes.edit_words, &[])
                .is_ok()
        })
    }
}

/// Exact protection. Every boundary, feature and chart separator keeps
/// both endpoints. Extra pins protect only positions and vertex survival.
pub struct Reference {
    original: Mesh,
    surface: Vec<closest::Triangle>,
    fixed: BTreeSet<u32>,
    protected: BTreeMap<Edge, [Option<u32>; 2]>,
}

// Keep the label on each oriented side, including a missing boundary side.
fn charts(mesh: &Mesh, sides: &[Side]) -> [Option<u32>; 2] {
    let mut labels = [None; 2];
    for side in sides {
        let [a, b, _] = side.vertices;
        labels[usize::from(a > b)] = Some(mesh.faces[side.face].chart);
    }
    labels
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Edits {
    pub splits: u32,
    pub collapses: u32,
    pub flips: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    Budget,
    Stationary,
    NeedCapacity(Counts),
    UnsafeProjection,
    Deviation,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Metrics {
    pub short: u32,
    pub long: u32,
    pub protected_outside: u32,
    pub worst_quality: f64,
    pub area: f64,
    pub max_distance: f64,
    pub reverse_distance: f64,
    pub lengths: [f64; 3],
}

#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    pub mesh: Mesh,
    pub steps: u32,
    pub edits: Edits,
    pub stop: Stop,
    pub before: Metrics,
    pub after: Metrics,
}

#[derive(Clone, Copy)]
struct Band {
    low: f64,
    high: f64,
}

impl Band {
    fn new(target: f64) -> Option<Self> {
        if !(2f64.powi(-30)..=2f64.powi(30)).contains(&target) {
            return None;
        }
        let low = (target * (2. / 3.)).powi(2);
        Some(Self {
            low,
            high: 4. * low,
        })
    }
}

impl Reference {
    pub fn new(mesh: Mesh, pins: &[u32], features: &[Edge]) -> Option<Self> {
        if !mesh.valid()
            || mesh.faces.is_empty()
            || pins.iter().any(|v| !mesh.points.contains_key(v))
        {
            return None;
        }
        let edges = mesh.edges();
        let mut fixed: BTreeSet<_> = pins.iter().copied().collect();
        // Isolates have no source triangle or tangent plane.
        let used: BTreeSet<_> = edges.keys().flatten().copied().collect();
        fixed.extend(mesh.points.keys().filter(|v| !used.contains(v)));
        let mut protected = BTreeMap::new();
        for &[a, b] in features {
            let e = edge(a, b);
            protected.insert(e, charts(&mesh, edges.get(&e)?));
        }
        for (e, sides) in edges {
            let labels = charts(&mesh, &sides);
            if sides.len() == 1 || labels[0] != labels[1] {
                protected.insert(e, labels);
            }
        }
        for &e in protected.keys() {
            fixed.extend(e);
        }
        let surface = triangles(&mesh);
        Some(Self {
            original: mesh,
            surface,
            fixed,
            protected,
        })
    }

    pub fn preserved(&self, mesh: &Mesh) -> bool {
        let edges = mesh.edges();
        self.fixed
            .iter()
            .all(|v| mesh.points.get(v) == self.original.points.get(v))
            && self
                .protected
                .iter()
                .all(|(e, labels)| edges.get(e).is_some_and(|s| charts(mesh, s) == *labels))
            && edges.iter().all(|(e, s)| {
                self.protected.contains_key(e)
                    || (s.len() == 2 && mesh.faces[s[0].face].chart == mesh.faces[s[1].face].chart)
            })
    }

    fn distances(&self, mesh: &Mesh) -> (f64, f64) {
        let trial = triangles(mesh);
        (
            sample_error(&trial, &self.surface),
            sample_error(&self.surface, &trial),
        )
    }

    fn measure(&self, mesh: &Mesh, band: Band) -> Metrics {
        let (max_distance, reverse_distance) = self.distances(mesh);
        let mut result = Metrics {
            short: 0,
            long: 0,
            protected_outside: 0,
            worst_quality: 1.,
            area: triangles(mesh).iter().map(|t| 0.5 * t.area2).sum(),
            max_distance,
            reverse_distance,
            lengths: [f64::INFINITY, 0., 0.],
        };
        let edges = mesh.edges();
        for &e in edges.keys() {
            let d = mesh.length2(e);
            result.short += u32::from(d < band.low);
            result.long += u32::from(d > band.high);
            result.protected_outside +=
                u32::from((d < band.low || d > band.high) && self.protected.contains_key(&e));
            let l = d.sqrt();
            result.lengths[0] = result.lengths[0].min(l);
            result.lengths[1] += l;
            result.lengths[2] = result.lengths[2].max(l);
        }
        result.lengths[1] /= edges.len() as f64;
        for f in &mesh.faces {
            result.worst_quality = result.worst_quality.min(mesh.quality(f.v));
        }
        result
    }

    // Split one longest eligible edge. Preserve orientation and reject
    // a new spoke longer than the parent. This also limits propagation
    // from an oversized fixed rim. Rounding the midpoint can shorten a
    // half below the low bound or move it across a triangle's outer edge.
    fn split(&self, mesh: &mut Mesh, band: Band, capacity: Counts) -> Result<Option<Pick>, Stop> {
        let edges = mesh.edges();
        let mut candidates: Vec<_> = edges
            .keys()
            .copied()
            .filter(|e| !self.protected.contains_key(e) && mesh.length2(*e) > band.high)
            .collect();
        candidates.sort_by(|a, b| mesh.length2(*b).total_cmp(&mesh.length2(*a)));
        for e in candidates {
            let mut trial = mesh.clone();
            let new = trial.next_id;
            trial.next_id += 1;
            let [p, q] = e.map(|i| mesh.points[&i]);
            trial.points.insert(new, scale(plus(p, q), 0.5));
            let parent = mesh.length2(e);
            if e.iter()
                .any(|&v| !(band.low..parent).contains(&trial.length2([new, v])))
            {
                continue;
            }
            let mut ok = true;
            for side in &edges[&e] {
                let [a, b, c] = side.vertices;
                let [left, right] = [[a, new, c], [new, b, c]];
                let old = mesh.normal(side.vertices);
                if trial.length2([new, c]) > parent
                    || [left, right]
                        .into_iter()
                        .any(|child| !trial.resolved(child) || dot(old, trial.normal(child)) <= 0.)
                {
                    ok = false;
                    break;
                }
                let chart = trial.faces[side.face].chart;
                trial.faces[side.face].v = left;
                trial.faces.push(Face { v: right, chart });
            }
            if !ok {
                continue;
            }
            let need = trial.counts();
            if !fits(need, capacity) {
                return Err(Stop::NeedCapacity(need));
            }
            *mesh = trial;
            return Ok(Some((e, None, parent)));
        }
        Ok(None)
    }

    // A fixed endpoint may receive a neighbour. Changing neither the
    // retained point nor the just-split pair avoids immediate reversals.
    fn collapse(&self, mesh: &mut Mesh, band: Band, inserted: Option<u32>) -> Option<Pick> {
        let edges = mesh.edges();
        let mut candidates: Vec<_> = edges
            .keys()
            .copied()
            .filter(|e| inserted.is_none_or(|v| !e.contains(&v)) && mesh.length2(*e) < band.low)
            .collect();
        candidates.sort_by(|a, b| mesh.length2(*a).total_cmp(&mesh.length2(*b)));
        let mut expected = mesh.topology();
        expected[0] -= 1;
        for [a, b] in candidates {
            for (remove, keep) in [(a, b), (b, a)] {
                if self.fixed.contains(&remove) {
                    continue;
                }
                let mut trial = mesh.clone();
                trial
                    .faces
                    .retain(|f| !(f.v.contains(&remove) && f.v.contains(&keep)));
                let mut ok = true;
                for f in &mut trial.faces {
                    if !f.v.contains(&remove) {
                        continue;
                    }
                    let new = f.v.map(|v| if v == remove { keep } else { v });
                    if new.iter().any(|&v| {
                        v != keep
                            && !edges.contains_key(&edge(v, keep))
                            && mesh.length2([v, keep]) > band.high
                    }) || !mesh.resolved(new)
                        || dot(mesh.normal(f.v), mesh.normal(new)) <= 0.
                    {
                        ok = false;
                        break;
                    }
                    f.v = new;
                }
                if !ok
                    || !trial.simplicial()
                    || trial.topology() != expected
                    || !self.preserved(&trial)
                {
                    continue;
                }
                let score = mesh.length2([a, b]);
                trial.points.remove(&remove);
                *mesh = trial;
                return Some(([a, b], Some(keep), score));
            }
        }
        None
    }

    // Improve the worse of two incident triangles. Require the new
    // diagonal to be in-band and both normals to agree with both old ones.
    fn flip(&self, mesh: &mut Mesh, band: Band) -> Option<Pick> {
        let edges = mesh.edges();
        let mut best_gain = 1e-6;
        let mut best = None;
        for (e, sides) in &edges {
            if self.protected.contains_key(e) {
                continue;
            }
            let [first, second] = sides.as_slice() else {
                continue;
            };
            let [a, b, c] = first.vertices;
            let d = second.vertices[2];
            if edges.contains_key(&edge(c, d))
                || !(band.low..=band.high).contains(&mesh.length2([c, d]))
            {
                continue;
            }
            let old = [first.vertices, second.vertices];
            let new = [[c, d, b], [d, c, a]];
            if new.iter().any(|&after| {
                !mesh.resolved(after)
                    || old
                        .iter()
                        .any(|&before| dot(mesh.normal(before), mesh.normal(after)) <= 0.)
            }) {
                continue;
            }
            let worst = |pair: [Triangle; 2]| mesh.quality(pair[0]).min(mesh.quality(pair[1]));
            let gain = worst(new) - worst(old);
            if gain > best_gain {
                best_gain = gain;
                best = Some((*e, first.face, second.face, new));
            }
        }
        let (e, left, right, [a, b]) = best?;
        mesh.faces[left].v = a;
        mesh.faces[right].v = b;
        Some((e, None, best_gain))
    }

    // Simultaneous tangent motion, then projection to the immutable
    // original. Fall back to a smaller step if any triangle turns over.
    // Even with motion disabled, newly inserted vertices need projection.
    fn relax(
        &self,
        mesh: &mut Mesh,
        tolerance: Option<f64>,
        target: f64,
    ) -> Result<(f64, Option<Stop>), Stop> {
        let edges = mesh.edges();
        let mut deltas = BTreeMap::new();
        for (&v, &p) in &mesh.points {
            if self.fixed.contains(&v) {
                continue;
            }
            let mut sum = [0.; 3];
            let mut count = 0;
            for &[a, b] in edges.keys() {
                if v != a && v != b {
                    continue;
                }
                let other = if v == a { b } else { a };
                sum = plus(sum, minus(mesh.points[&other], p));
                count += 1;
            }
            assert!(count > 0);
            let (n, area_sum) = mesh
                .faces
                .iter()
                .filter(|f| f.v.contains(&v))
                .map(|f| mesh.normal(f.v))
                .fold(([0.; 3], 0.), |(sum, area), v| {
                    (plus(sum, v), area + norm2(v).sqrt())
                });
            let mean = scale(sum, 1. / f64::from(count));
            // Nearly cancelling faces also give an ill-defined tangent plane.
            if norm2(n) <= (area_sum / 4096.).powi(2) {
                return Err(Stop::UnsafeProjection);
            }
            let motion = minus(mean, scale(n, dot(mean, n) / norm2(n)));
            deltas.insert(v, motion);
        }
        let mut reason = Stop::UnsafeProjection;
        'step: for alpha in [0.5, 0.25, 0.] {
            let mut trial = mesh.clone();
            let mut moved = 0f64;
            for (&v, &delta) in &deltas {
                let p = mesh.points[&v];
                let candidate = plus(p, scale(delta, alpha));
                if !supported(candidate) {
                    continue 'step;
                }
                let q = nearest(&self.surface, candidate).0;
                if !supported(q) {
                    continue 'step;
                }
                // Discount re-projection noise only on a quiet tangent step.
                if norm2(scale(delta, alpha)).sqrt() > 1e-6 * target
                    || (0..3).any(|i| {
                        (p[i] - q[i]).abs() > f64::from(f32::EPSILON) * p[i].abs().max(q[i].abs())
                    })
                {
                    moved = moved.max(norm2(minus(q, p)).sqrt());
                }
                trial.points.insert(v, q);
            }
            if mesh
                .faces
                .iter()
                .all(|f| trial.resolved(f.v) && dot(mesh.normal(f.v), trial.normal(f.v)) > 0.)
            {
                if let Some(limit) = tolerance {
                    let (outward, inward) = self.distances(&trial);
                    if outward.max(inward) > limit {
                        reason = Stop::Deviation;
                        continue;
                    }
                }
                *mesh = trial;
                return Ok((moved, (alpha != 0.5).then_some(reason)));
            }
        }
        Err(reason)
    }

    // Compare three separate choices on identical inputs before testing
    // the effects of committing them sequentially.
    #[cfg(feature = "workgroup-gpu")]
    pub fn choices(&self, h: f64, inserted: Option<u32>) -> [Option<Pick>; 3] {
        let band = Band::new(h).unwrap();
        let room = Counts {
            vertices: u32::MAX,
            edges: u32::MAX,
            faces: u32::MAX,
        };
        [
            self.split(&mut self.original.clone(), band, room).unwrap(),
            self.collapse(&mut self.original.clone(), band, inserted),
            self.flip(&mut self.original.clone(), band),
        ]
    }

    #[cfg(feature = "workgroup-gpu")]
    pub fn split_only(&self, h: f64, capacity: Counts) -> Mesh {
        let mut mesh = self.original.clone();
        assert!(
            self.split(&mut mesh, Band::new(h).unwrap(), capacity)
                .unwrap()
                .is_some()
        );
        mesh
    }

    #[cfg(feature = "workgroup-gpu")]
    pub fn trial(&self, h: f64, capacity: Counts) -> Result<(Mesh, Edits), Stop> {
        self.apply_edits(&self.original, Band::new(h).unwrap(), capacity)
    }

    #[cfg(feature = "workgroup-gpu")]
    pub fn pinned(&self, v: u32) -> bool {
        self.fixed.contains(&v)
    }

    #[cfg(feature = "workgroup-gpu")]
    pub fn marked(&self, e: Edge) -> bool {
        self.protected.contains_key(&e)
    }

    fn apply_edits(
        &self,
        current: &Mesh,
        band: Band,
        capacity: Counts,
    ) -> Result<(Mesh, Edits), Stop> {
        let mut trial = current.clone();
        let split = self.split(&mut trial, band, capacity)?.is_some();
        let collapse = self
            .collapse(&mut trial, band, split.then_some(current.next_id))
            .is_some();
        let flip = self.flip(&mut trial, band).is_some();
        Ok((
            trial,
            Edits {
                splits: u32::from(split),
                collapses: u32::from(collapse),
                flips: u32::from(flip),
            },
        ))
    }

    pub fn run(&self, target: f64, capacity: Counts, budget: u32) -> Option<Outcome> {
        self.run_checked(target, capacity, budget, None)
    }

    pub fn run_checked(
        &self,
        target: f64,
        capacity: Counts,
        budget: u32,
        tolerance: Option<f64>,
    ) -> Option<Outcome> {
        if tolerance.is_some_and(|distance| !distance.is_finite() || distance <= 0.) {
            return None;
        }
        let band = Band::new(target)?;
        if !fits(self.original.counts(), capacity) {
            return None;
        }
        let mut mesh = self.original.clone();
        let before = self.measure(&mesh, band);
        let mut edits = Edits::default();
        let mut steps = 0;
        let mut stop = Stop::Budget;
        for _ in 0..budget {
            let (mut trial, changes) = match self.apply_edits(&mesh, band, capacity) {
                Ok(result) => result,
                Err(why) => {
                    stop = why;
                    break;
                }
            };
            let (moved, reduced) = match self.relax(&mut trial, tolerance, target) {
                Ok(d) => d,
                Err(why) => {
                    stop = why;
                    break;
                }
            };
            let quiet = changes == Edits::default() && moved <= 1e-6 * target;
            if quiet && let Some(why) = reduced {
                // A rejected displacement cannot certify convergence.
                stop = why;
                break;
            }
            assert!(trial.valid() && self.preserved(&trial));
            assert_eq!(&trial.topology()[1..], &self.original.topology()[1..]);
            assert!(fits(trial.counts(), capacity));
            mesh = trial;
            steps += 1;
            edits.splits += changes.splits;
            edits.collapses += changes.collapses;
            edits.flips += changes.flips;
            if quiet {
                stop = Stop::Stationary;
                break;
            }
        }
        let after = self.measure(&mesh, band);
        Some(Outcome {
            mesh,
            steps,
            edits,
            stop,
            before,
            after,
        })
    }
}

fn triangles(mesh: &Mesh) -> Vec<closest::Triangle> {
    mesh.faces
        .iter()
        .map(|f| closest::Triangle::new(f.v.map(|i| mesh.points[&i])).unwrap())
        .collect()
}

fn nearest(surface: &[closest::Triangle], p: Point) -> (Point, f64) {
    let (t, h) = surface
        .iter()
        .map(|t| (t, t.closest(p)))
        .min_by(|a, b| a.1.squared.total_cmp(&b.1.squared))
        .unwrap();
    (t.at(h.barycentric), h.squared.sqrt())
}

// A diagnostic sample set. It can miss the true maximum between samples.
fn sample_error(source: &[closest::Triangle], target: &[closest::Triangle]) -> f64 {
    let mut worst = 0f64;
    for t in source {
        if target.contains(t) {
            continue;
        }
        for bary in [
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [0.5, 0.5, 0.],
            [0., 0.5, 0.5],
            [0.5, 0., 0.5],
            [1. / 3.; 3],
        ] {
            worst = worst.max(nearest(target, t.at(bary)).1);
        }
    }
    worst
}

fn fits(need: Counts, capacity: Counts) -> bool {
    need.vertices <= capacity.vertices
        && need.edges <= capacity.edges
        && need.faces <= capacity.faces
}
