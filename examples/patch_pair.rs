//! Phase 4.0 experiment. Two overlapping local meshes per surface.
//! cargo run --release --no-default-features --features flat-gpu --example patch_pair
#[path = "support/workgroup.rs"]
mod support;
use mopmesh::{
    flat::{
        Batch, BatchLayout, Counts, INVALID, MeshInput, ValidationRules,
        gpu::{GpuBatch, Validator},
    },
    wgpu,
};
use std::collections::{BTreeMap, BTreeSet};
use support::{Kernel, storage, take};
use workgroup::config::WorkgroupConfig;

type Tags = [u32; 4];
type Face = [u32; 3];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Case {
    Clean,
    Stale,
    Duplicate,
    Disagree,
    ChangedLabel,
    Reversed,
    MissingHalo,
    FalseBoundary,
    SwappedEdges,
    Orphan,
    MovedVertex,
    Outside,
    MissingId,
    OldSnapshot,
}

fn edge(a: u32, b: u32) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

struct Grid {
    faces: Vec<Face>,
    edges: BTreeMap<[u32; 2], u32>,
}

impl Grid {
    fn new() -> Self {
        let mut faces = vec![];
        let mut pairs = BTreeSet::new();
        for y in 0..3 {
            for x in 0..4 {
                let a = y * 5 + x;
                for [u, v, w] in [[a, a + 1, a + 6], [a, a + 6, a + 5]] {
                    pairs.extend([edge(u, v), edge(v, w), edge(w, u)]);
                    faces.push([u, v, w]);
                }
            }
        }
        let edges = pairs
            .into_iter()
            .enumerate()
            .map(|(i, p)| (p, i as u32))
            .collect();
        Self { faces, edges }
    }

    fn spec(&self) -> Tags {
        [20, self.edges.len() as u32, self.faces.len() as u32, 0]
    }

    fn patch(&self, right: bool, case: Case) -> Patch {
        // Owner faces span two columns. Include one extra column on
        // either side of x=2, except when deliberately testing a gap.
        let (lo, hi) = if right {
            (1, 4)
        } else if case == Case::MissingHalo {
            (0, 2)
        } else {
            (0, 3)
        };
        let mut vertices: Vec<_> = (0..20).filter(|v| (lo..=hi).contains(&(v % 5))).collect();
        let mut faces: Vec<_> = (0..self.faces.len())
            .filter(|i| (lo..hi).contains(&((*i as u32 / 2) % 4)))
            .collect();
        if right {
            vertices.reverse();
            faces.reverse();
        }
        let triangles = faces
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let mut tri =
                    self.faces[id].map(|v| vertices.iter().position(|&x| x == v).unwrap() as u32);
                if right {
                    tri.rotate_left(i % 3);
                    if case == Case::Reversed {
                        tri.swap(0, 1);
                    }
                }
                tri
            })
            .collect();
        Patch {
            vertices,
            faces,
            triangles,
        }
    }
}

struct Patch {
    vertices: Vec<u32>,
    faces: Vec<usize>,
    triangles: Vec<Face>,
}

struct PairBatch {
    topology: Batch,
    rows: Vec<Tags>,
    expected: Vec<Tags>,
}

const SPARE: Counts = Counts {
    vertices: 1,
    edges: 3,
    faces: 2,
};

impl PairBatch {
    #[cfg(test)]
    fn build(cases: &[Case]) -> Self {
        Self::with_spare(cases, |_| SPARE)
    }
    fn with_spare(cases: &[Case], spare: impl Fn(usize) -> Counts) -> Self {
        let grid = Grid::new();
        let patches: Vec<_> = cases
            .iter()
            .flat_map(|&c| [grid.patch(false, c), grid.patch(true, c)])
            .collect();
        let inputs: Vec<_> = patches
            .iter()
            .enumerate()
            .map(|(i, p)| {
                MeshInput::new(p.vertices.len() as u32, &p.triangles).with_spare(spare(i))
            })
            .collect();
        let topology = Batch::build(&inputs).unwrap();
        let sizes = topology.layout().sizes();
        ValidationRules::simplicial()
            .validate_packed(topology.words(), sizes.claim_words, sizes.edit_words, &[])
            .unwrap();
        let n = sizes.rows;
        let mut rows = vec![[INVALID; 4]; (n.vertices + n.edges + n.faces) as usize];
        for (m, (d, patch)) in topology.layout().meshes().iter().zip(&patches).enumerate() {
            let vb = (d.vertex_base + d.edge_base + d.face_base) as usize;
            let eb = vb + d.vertex_capacity as usize;
            let fb = eb + d.edge_capacity as usize;
            for (i, &v) in patch.vertices.iter().enumerate() {
                let (x, y) = (v % 5, v / 5);
                // Even grid units leave room for the first midpoint.
                rows[vb + i] = [v, u32::from(x > 2), 0, 2 * x + ((2 * y) << 16)];
            }
            for e in 0..d.edge_count {
                let at = (d.ev + 2 * e) as usize;
                let [a, b] = [0, 1].map(|i| patch.vertices[topology.words()[at + i] as usize]);
                let x = a % 5;
                let y = a / 5;
                let border =
                    (b % 5 == x && (x == 0 || x == 4)) || (b / 5 == y && (y == 0 || y == 3));
                let feature = if x == 2 && b % 5 == 2 { 42 << 1 } else { 0 };
                rows[eb + e as usize] = [
                    grid.edges[&edge(a, b)],
                    u32::from(x > 2 || b % 5 > 2),
                    0,
                    feature | u32::from(border),
                ];
            }
            for (i, &f) in patch.faces.iter().enumerate() {
                let side = u32::from(f / 2 % 4 >= 2);
                rows[fb + i] = [f as u32, side, 0, 7 + side];
            }
            if m % 2 == 1 {
                let find = |a, b| {
                    eb + rows[eb..eb + d.edge_count as usize]
                        .iter()
                        .position(|r| r[0] == grid.edges[&edge(a, b)])
                        .unwrap()
                };
                let seam = find(7, 12);
                let other = find(2, 7);
                let boundary = find(4, 9);
                let vertex = vb + patch.vertices.iter().position(|&v| v == 7).unwrap();
                assert_eq!(patch.faces[0], 23); // only present on the right
                match cases[m / 2] {
                    Case::Stale => rows[seam][2] = 9,
                    Case::Duplicate => rows[seam][0] = rows[other][0],
                    Case::Disagree => rows[seam][1] = 1,
                    Case::ChangedLabel => rows[seam][3] = 2,
                    Case::FalseBoundary => rows[boundary][3] = 0,
                    Case::Orphan => rows[fb][1] = 0,
                    Case::MovedVertex => rows[vertex][3] += 1,
                    Case::Outside => rows[fb][0] = INVALID,
                    // Both labels and owner agree, only the association
                    // between stable edge IDs and their endpoints changes.
                    Case::SwappedEdges => rows.swap(seam, other),
                    _ => {}
                }
            }
        }
        Self {
            topology,
            rows,
            expected: cases
                .iter()
                .map(|&c| {
                    let mut spec = grid.spec();
                    spec[0] += u32::from(c == Case::MissingId);
                    spec[3] += u32::from(c == Case::OldSnapshot);
                    spec
                })
                .collect(),
        }
    }
}

type Requests = [Tags; 2];

fn requests() -> Requests {
    let g = Grid::new();
    [
        [g.edges[&edge(7, 12)], 0, 20, 0],
        [g.edges[&edge(2, 7)], 0, 10, 0],
    ]
}

struct Trial {
    source: Batch,
    source_rows: Vec<Tags>,
    before: Vec<u32>,
    decisions: Vec<[u32; 5]>,
    observed: Vec<[Tags; 2]>,
    words: Vec<u32>,
    rows: Vec<Tags>,
}

impl Trial {
    // Compare what the consumer actually saw with the authoritative
    // buffer selected by the decision. A refused input has no readers.
    fn check_observations(&self) {
        let layout = BatchLayout::from_words(&self.words).unwrap();
        for (m, seen) in self.observed.iter().enumerate() {
            let (d, rows) = match self.decisions[m / 2][0] {
                INVALID => {
                    assert_ne!(self.before[m / 2], 0);
                    assert_eq!(self.decisions[m / 2][4], INVALID);
                    assert_eq!(*seen, [[INVALID; 4]; 2]);
                    continue;
                }
                0 => (&self.source.layout().meshes()[m], &self.source_rows),
                1 => (&layout.meshes()[m], &self.rows),
                _ => panic!("unrecognized bank"),
            };
            assert_eq!(d.revision, self.decisions[m / 2][4]);
            let last = d.vertex_base + d.edge_base + d.face_base + d.vertex_count - 1;
            assert_eq!(
                seen[0],
                [d.vertex_count, d.edge_count, d.face_count, d.revision]
            );
            assert_eq!(seen[1], rows[last as usize]);
        }
    }
}

#[path = "support/patch_pair_gpu.rs"]
mod gpu;

#[cfg(test)]
fn run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    batch: &PairBatch,
    requests: &[Requests],
    lanes: u32,
) -> Trial {
    gpu::rounds(device, queue, batch, requests, lanes, None).0
}

#[cfg(test)]
fn inspect(device: &wgpu::Device, queue: &wgpu::Queue, batch: &PairBatch, lanes: u32) -> Vec<u32> {
    let disabled = vec![[[INVALID; 4]; 2]; batch.expected.len()];
    let trial = run(device, queue, batch, &disabled, lanes);
    assert_eq!(trial.words, batch.topology.words());
    assert_eq!(trial.rows, batch.rows);
    trial.before
}

const CASES: [Case; 15] = [
    Case::Clean,
    Case::Stale,
    Case::Duplicate,
    Case::Disagree,
    Case::ChangedLabel,
    Case::Reversed,
    Case::MissingHalo,
    Case::FalseBoundary,
    Case::SwappedEdges,
    Case::Orphan,
    Case::MovedVertex,
    Case::Outside,
    Case::MissingId,
    Case::OldSnapshot,
    Case::Clean,
];

fn main() {
    let (device, queue) = support::device();
    let mut jobs = [requests(); CASES.len()];
    jobs[CASES.len() - 1][0][3] = 1; // simulate one lost update
    let batch = PairBatch::with_spare(&CASES, |m| if m == 1 { Counts::default() } else { SPARE });
    let capacities = vec![
        Counts {
            vertices: 17,
            edges: 36,
            faces: 20
        };
        2 * CASES.len()
    ];
    let followups = [[[INVALID; 4]; 2]; CASES.len()];
    let (trial, next) = gpu::rounds(
        &device,
        &queue,
        &batch,
        &jobs,
        64,
        Some((&capacities, &followups)),
    );
    let next = next.unwrap();
    for (i, case) in CASES.iter().enumerate() {
        let [bank, result, _, bits, _] = trial.decisions[i];
        let selection = match bank {
            0 => "original",
            1 => "updated",
            _ => "invalid input",
        };
        println!("{case:?} -> {selection} (result {result}, checks {bits:#04x})");
        assert_eq!(*case == Case::Clean, bank != INVALID);
    }
    assert_eq!(trial.decisions[0], [0, 3, INVALID, 0b1111_1000, 0]);
    assert_eq!(next.decisions[0], [1, 0, jobs[0][0][0], 0, 1]);
    println!("After growing the right patch, the retry published revision 1");
    assert_eq!(trial.decisions.last().unwrap()[0], 0);
}

#[cfg(test)]
#[path = "support/patch_pair_tests.rs"]
mod tests;
