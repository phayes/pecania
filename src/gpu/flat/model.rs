//! A CPU model of a flip batch on one flat mesh: the quad, the two-fan
//! existing-edge check, the flip, and selection in rounds, each matching
//! the WESL in `shaders/workgroup/` step for step, so the GPU's statuses can be
//! compared with it exactly.
use super::layout::{INVALID, MeshRelations};

/// Per-edge statuses; `FLIP_*` in `shaders/workgroup/quad.wesl`.
pub const NOT_REQUESTED: u32 = 0;
pub const FLIPPED: u32 = 1;
pub const BOUNDARY: u32 = 2;
pub const DEGENERATE: u32 = 3;
pub const JOINED: u32 = 4;
pub const LOST_CLAIM: u32 = 5;
pub const RETRY: u32 = 6;
pub const FAN_LIMIT: u32 = 7;
pub const INVALID_TOPOLOGY: u32 = 8;
pub const PENDING: u32 = 9;
pub const SELECTED: u32 = 10;

/// Chris Wellons' `lowbias32`, as used by Nibe.
pub fn lowbias32(value: u32) -> u32 {
    let mut x = value;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// The bid of `edge` under `seed`; `flip_bid` in the shaders.
pub fn bid(edge: u32, seed: u32) -> u32 {
    lowbias32(edge ^ seed)
}

/// The two triangles on an edge: `first` runs a -> b -> c with the edge at
/// `first_slot`, `second` runs b -> a -> d with it at `second_slot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quad {
    pub edge: u32,
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub d: u32,
    pub first: u32,
    pub second: u32,
    pub first_slot: usize,
    pub second_slot: usize,
}

impl Quad {
    pub fn corners(&self) -> [u32; 4] {
        [self.a, self.b, self.c, self.d]
    }
}

/// One mesh's relations with its vertex count.
#[derive(Clone, Debug)]
pub struct Mesh {
    pub relations: MeshRelations,
    pub vertex_count: u32,
}

impl Mesh {
    fn face(&self, f: u32) -> [u32; 3] {
        let at = 3 * f as usize;
        [
            self.relations.fe[at],
            self.relations.fe[at + 1],
            self.relations.fe[at + 2],
        ]
    }

    fn ends(&self, e: u32) -> [u32; 2] {
        [
            self.relations.ev[2 * e as usize],
            self.relations.ev[2 * e as usize + 1],
        ]
    }

    fn faces(&self, e: u32) -> [u32; 2] {
        [
            self.relations.ef[2 * e as usize],
            self.relations.ef[2 * e as usize + 1],
        ]
    }

    fn start(&self, packed: u32) -> u32 {
        self.ends(packed >> 1)[(packed & 1) as usize]
    }

    fn edge_count(&self) -> u32 {
        self.relations.edge_count() as u32
    }

    fn face_count(&self) -> u32 {
        self.relations.face_count() as u32
    }

    /// `quad_of`: the quad of `edge`, or the status that stops it.
    pub fn quad(&self, edge: u32) -> Result<Quad, u32> {
        // Both faces must exist and be in range.
        let [f0, f1] = self.faces(edge);
        if f0 == INVALID && f1 == INVALID {
            return Err(INVALID_TOPOLOGY);
        }
        if f0 == INVALID || f1 == INVALID {
            return Err(BOUNDARY);
        }
        if f0 >= self.face_count() || f1 >= self.face_count() || f0 == f1 {
            return Err(INVALID_TOPOLOGY);
        }

        // Each face holds the edge in the direction EF files it under.
        let (first, second) = (self.face(f0), self.face(f1));
        let slot = |face: [u32; 3], packed| face.iter().position(|&w| w == packed);
        let (Some(s0), Some(s1)) = (slot(first, edge << 1), slot(second, edge << 1 | 1)) else {
            return Err(INVALID_TOPOLOGY);
        };

        // The four outer edges are edges of this mesh.
        let outer = [
            first[(s0 + 1) % 3],
            first[(s0 + 2) % 3],
            second[(s1 + 1) % 3],
            second[(s1 + 2) % 3],
        ];
        if outer.iter().any(|&packed| packed >> 1 >= self.edge_count()) {
            return Err(INVALID_TOPOLOGY);
        }
        let [a, b] = self.ends(edge);
        let c = self.start(first[(s0 + 2) % 3]);
        let d = self.start(second[(s1 + 2) % 3]);

        // Corners in range, no repeated corner in either triangle.
        let in_range = [a, b, c, d].iter().all(|&v| v < self.vertex_count);
        if !in_range || a == b || c == a || c == b || d == a || d == b {
            return Err(INVALID_TOPOLOGY);
        }
        if c == d {
            return Err(DEGENERATE);
        }
        Ok(Quad {
            edge,
            a,
            b,
            c,
            d,
            first: f0,
            second: f1,
            first_slot: s0,
            second_slot: s1,
        })
    }

    /// `edge_joined`, as a status: `None` when c and d are not joined,
    /// otherwise `JOINED`, `FAN_LIMIT` or `INVALID_TOPOLOGY`.
    pub fn joined(&self, q: &Quad, limit: u32) -> Option<u32> {
        let mut walks = [
            Fan::new(q.d, q.first, (q.first_slot + 2) % 3, (q.first_slot + 1) % 3),
            Fan::new(
                q.c,
                q.second,
                (q.second_slot + 2) % 3,
                (q.second_slot + 1) % 3,
            ),
        ];
        for _ in 0..limit {
            for walk in &mut walks {
                match walk.step(self) {
                    Step::Walking => {}
                    Step::Found => return Some(JOINED),
                    Step::Done => return None,
                    Step::Broken => return Some(INVALID_TOPOLOGY),
                }
            }
        }
        Some(FAN_LIMIT)
    }

    /// `flip_quad`: rewrites the 12 words of flipping `q`, and the VE words
    /// of a and b that name its edge.
    pub fn flip(&mut self, q: &Quad) {
        // The outer edges as the faces run them.
        let (first, second) = (self.face(q.first), self.face(q.second));
        let bc = first[(q.first_slot + 1) % 3];
        let ca = first[(q.first_slot + 2) % 3];
        let ad = second[(q.second_slot + 1) % 3];
        let db = second[(q.second_slot + 2) % 3];

        // The edge runs c -> d; the faces become a-d-c and d-b-c.
        let r = &mut self.relations;
        let e = 2 * q.edge as usize;
        r.ev[e..e + 2].copy_from_slice(&[q.c, q.d]);
        r.ef[e..e + 2].copy_from_slice(&[q.second, q.first]);
        let f = 3 * q.first as usize;
        r.fe[f..f + 3].copy_from_slice(&[ad, q.edge << 1 | 1, ca]);
        let s = 3 * q.second as usize;
        r.fe[s..s + 3].copy_from_slice(&[db, bc, q.edge << 1]);
        r.ef[(2 * (bc >> 1) + (bc & 1)) as usize] = q.second;
        r.ef[(2 * (ad >> 1) + (ad & 1)) as usize] = q.first;

        // An entry of a or b naming the edge moves to the outer edge that
        // starts there: a-d in the second face, b-c in the first.
        if r.ve[q.a as usize] >> 1 == q.edge {
            r.ve[q.a as usize] = ad;
        }
        if r.ve[q.b as usize] >> 1 == q.edge {
            r.ve[q.b as usize] = bc;
        }
    }
}

/// How one fan walk step ended.
enum Step {
    Walking,
    Found,
    Done,
    Broken,
}

/// A walk around one vertex looking for an edge to `sought`; `FanWalk` in
/// the shaders.
struct Fan {
    sought: u32,
    start: u32,
    back_slot: usize,
    face: u32,
    slot: usize,
    outgoing: bool,
    turned: bool,
}

impl Fan {
    fn new(sought: u32, start: u32, out_slot: usize, in_slot: usize) -> Self {
        Self {
            sought,
            start,
            back_slot: in_slot,
            face: start,
            slot: out_slot,
            outgoing: true,
            turned: false,
        }
    }

    /// `fan_step`: examines one edge and moves to the next face.
    fn step(&mut self, mesh: &Mesh) -> Step {
        // The far end of the edge, as this face runs it.
        let packed = mesh.face(self.face)[self.slot];
        let (edge, rev) = (packed >> 1, (packed & 1) as usize);
        if edge >= mesh.edge_count() {
            return Step::Broken;
        }
        let far = mesh.ends(edge)[if self.outgoing { 1 - rev } else { rev }];
        if far == self.sought {
            return Step::Found;
        }

        // Cross it, turning back once at the boundary.
        let next = mesh.faces(edge)[1 - rev];
        if next == INVALID {
            if self.turned {
                return Step::Done;
            }
            self.turned = true;
            self.face = self.start;
            self.slot = self.back_slot;
            self.outgoing = false;
            return Step::Walking;
        }
        if next >= mesh.face_count() {
            return Step::Broken;
        }
        let Some(slot) = mesh.face(next).iter().position(|&w| w == packed ^ 1) else {
            return Step::Broken;
        };
        if next == self.start {
            return Step::Done;
        }
        self.face = next;
        self.slot = (slot + if self.outgoing { 1 } else { 2 }) % 3;
        Step::Walking
    }
}

/// What [`select`] decided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    /// One status per candidate, in candidate order: `SELECTED`, `JOINED`,
    /// `FAN_LIMIT`, `INVALID_TOPOLOGY`, `LOST_CLAIM` or `RETRY`.
    pub statuses: Vec<u32>,
    /// Rounds run.
    pub rounds: u32,
}

/// `flip_select` on `candidates`, quads of distinct edges of `mesh`, in at
/// most `rounds` rounds.
pub fn select(
    mesh: &Mesh,
    candidates: &[Quad],
    seed: u32,
    rounds: u32,
    fan_limit: u32,
) -> Selection {
    select_by(
        mesh,
        candidates,
        |e| [bid(e, seed), 0, 0],
        rounds,
        fan_limit,
    )
}

// Compare the entire tuple directly, independently of the GPU digit passes.
fn select_by(
    mesh: &Mesh,
    candidates: &[Quad],
    rank: impl Fn(u32) -> [u32; 3],
    rounds: u32,
    fan_limit: u32,
) -> Selection {
    let mut statuses = vec![PENDING; candidates.len()];
    let mut taken = vec![false; mesh.vertex_count as usize];
    let mut round = 0;
    while round < rounds && statuses.contains(&PENDING) {
        // Candidates next to a taken corner lose; the others bid.
        let mut claim = vec![[0u32; 3]; mesh.vertex_count as usize];
        for (q, status) in candidates.iter().zip(&mut statuses) {
            if *status != PENDING {
                continue;
            }
            if q.corners().iter().any(|&v| taken[v as usize]) {
                *status = LOST_CLAIM;
                continue;
            }
            for v in q.corners() {
                claim[v as usize] = claim[v as usize].max(rank(q.edge));
            }
        }

        // A candidate holding all its corners is decided by the check.
        for (q, status) in candidates.iter().zip(&mut statuses) {
            let mine = rank(q.edge);
            if *status != PENDING || q.corners().iter().any(|&v| claim[v as usize] != mine) {
                continue;
            }
            *status = mesh.joined(q, fan_limit).unwrap_or(SELECTED);
            if *status == SELECTED {
                for v in q.corners() {
                    taken[v as usize] = true;
                }
            }
        }
        round += 1;
    }
    for status in &mut statuses {
        if *status == PENDING {
            *status = RETRY;
        }
    }
    Selection {
        statuses,
        rounds: round,
    }
}

/// Counts from one pass of a batch, as the per-mesh result block reports
/// them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassCounts {
    pub requested: u32,
    pub flipped: u32,
    pub retry: u32,
    pub boundary: u32,
    pub degenerate: u32,
    pub joined: u32,
    pub lost: u32,
    pub fan_limit: u32,
    pub invalid: u32,
    pub rounds: u32,
}

impl PassCounts {
    /// Whether another pass would change nothing: nothing flipped and
    /// nothing left to retry.
    pub fn settled(&self) -> bool {
        self.flipped == 0 && self.retry == 0
    }
}

/// One pass of a batch on `mesh`: offers every edge, asks `wants` about each
/// one whose quad is ok, selects, and flips the selected edges. Returns
/// every edge's status and the counts.
pub fn pass(
    mesh: &mut Mesh,
    wants: &mut dyn FnMut(&Mesh, &Quad) -> bool,
    seed: u32,
    rounds: u32,
    fan_limit: u32,
) -> (Vec<u32>, PassCounts) {
    pass_by(mesh, wants, |e| [bid(e, seed), 0, 0], rounds, fan_limit)
}

pub fn pass_by(
    mesh: &mut Mesh,
    wants: &mut dyn FnMut(&Mesh, &Quad) -> bool,
    rank: impl Fn(u32) -> [u32; 3],
    rounds: u32,
    fan_limit: u32,
) -> (Vec<u32>, PassCounts) {
    // Offer every edge.
    let mut statuses = vec![NOT_REQUESTED; mesh.edge_count() as usize];
    let mut counts = PassCounts::default();
    let mut candidates = Vec::new();
    for e in 0..mesh.edge_count() {
        match mesh.quad(e) {
            Ok(q) if wants(mesh, &q) => candidates.push(q),
            Ok(_) => {}
            Err(status) => statuses[e as usize] = status,
        }
    }
    for &s in &statuses {
        counts.boundary += u32::from(s == BOUNDARY);
        counts.degenerate += u32::from(s == DEGENERATE);
        counts.invalid += u32::from(s == INVALID_TOPOLOGY);
    }

    // Select and apply.
    let selection = select_by(mesh, &candidates, rank, rounds, fan_limit);
    counts.requested = candidates.len() as u32;
    counts.rounds = selection.rounds;
    for (q, &status) in candidates.iter().zip(&selection.statuses) {
        let status = if status == SELECTED {
            mesh.flip(q);
            FLIPPED
        } else {
            status
        };
        statuses[q.edge as usize] = status;
        counts.flipped += u32::from(status == FLIPPED);
        counts.retry += u32::from(status == RETRY);
        counts.joined += u32::from(status == JOINED);
        counts.lost += u32::from(status == LOST_CLAIM);
        counts.fan_limit += u32::from(status == FAN_LIMIT);
        counts.invalid += u32::from(status == INVALID_TOPOLOGY);
    }
    (statuses, counts)
}

/// What [`settle`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Settle {
    /// Passes run, the settling one included.
    pub passes: u32,
    pub flips_total: u32,
    /// The last pass's counts.
    pub last: PassCounts,
}

/// Runs passes of [`pass`] with the same settings until one settles or
/// `max_passes` have run, as the kernel's settle loop does.
pub fn settle(
    mesh: &mut Mesh,
    wants: &mut dyn FnMut(&Mesh, &Quad) -> bool,
    seed: u32,
    rounds: u32,
    fan_limit: u32,
    max_passes: u32,
) -> Settle {
    let mut out = Settle::default();
    while out.passes < max_passes {
        let (_, counts) = pass(mesh, wants, seed, rounds, fan_limit);
        out.passes += 1;
        out.flips_total += counts.flipped;
        out.last = counts;
        if counts.settled() {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::test_support::fixtures;

    fn grid(n: u32) -> Mesh {
        let (positions, triangles) = fixtures::grid(n);
        Mesh {
            relations: MeshRelations::build(positions.len(), &triangles),
            vertex_count: positions.len() as u32,
        }
    }

    /// Selecting in bid order, each candidate taking its corners unless one
    /// is taken or its new edge exists, picks the same set as the rounds.
    #[test]
    fn rounds_select_what_bid_order_selects() {
        let mesh = grid(12);
        let quads: Vec<Quad> = (0..mesh.edge_count())
            .filter_map(|e| mesh.quad(e).ok())
            .collect();
        for seed in [0, 1, 0x1234_5678, u32::MAX] {
            let rounds = select(&mesh, &quads, seed, u32::MAX, 4096);
            let mut order: Vec<usize> = (0..quads.len()).collect();
            order.sort_by_key(|&i| std::cmp::Reverse(bid(quads[i].edge, seed)));
            let mut taken = vec![false; mesh.vertex_count as usize];
            let mut greedy = vec![LOST_CLAIM; quads.len()];
            for i in order {
                let q = &quads[i];
                if q.corners().iter().any(|&v| taken[v as usize]) {
                    continue;
                }
                greedy[i] = mesh.joined(q, 4096).unwrap_or(SELECTED);
                if greedy[i] == SELECTED {
                    q.corners().iter().for_each(|&v| taken[v as usize] = true);
                }
            }
            assert_eq!(rounds.statuses, greedy, "seed {seed}");
            assert!(rounds.statuses.contains(&SELECTED) && rounds.rounds > 1);
        }
    }

    /// Selected quads share no vertex, and with fewer rounds what was
    /// decided stays decided the same way.
    #[test]
    fn fewer_rounds_leave_retries_and_change_no_decision() {
        let mesh = grid(10);
        let quads: Vec<Quad> = (0..mesh.edge_count())
            .filter_map(|e| mesh.quad(e).ok())
            .collect();
        let full = select(&mesh, &quads, 7, u32::MAX, 4096);
        let mut used = std::collections::HashSet::new();
        for (q, &s) in quads.iter().zip(&full.statuses) {
            if s == SELECTED {
                assert!(q.corners().iter().all(|&v| used.insert(v)));
            }
        }
        for rounds in 1..full.rounds {
            let part = select(&mesh, &quads, 7, rounds, 4096);
            assert_eq!(part.rounds, rounds);
            assert!(part.statuses.contains(&RETRY));
            for (&p, &f) in part.statuses.iter().zip(&full.statuses) {
                assert!(p == RETRY || p == f);
            }
        }
    }

    /// Flipping every selected edge keeps a valid mesh with the same counts.
    #[test]
    fn a_pass_keeps_the_mesh_valid() {
        let (positions, triangles) = fixtures::grid(9);
        let mut mesh = grid(9);
        let (statuses, counts) = pass(&mut mesh, &mut |_, _| true, 3, u32::MAX, 4096);
        assert!(counts.flipped > 0 && counts.retry == 0);
        assert_eq!(
            counts.requested,
            counts.flipped + counts.joined + counts.lost
        );
        assert_eq!(
            statuses.iter().filter(|&&s| s == BOUNDARY).count() as u32,
            counts.boundary
        );
        mesh.relations.check().unwrap();
        super::super::validate::check_edited(
            &triangles,
            positions.len(),
            &mesh.relations.triangles(),
        )
        .unwrap();
    }
}
