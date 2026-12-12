//! A whole mesh and four overlapping patches over the same global triangles.
use super::*;
use surface::{Face, sides};

#[derive(Clone, Copy, Debug)]
pub(super) enum Case {
    Idle,
    Sparse,
    Single,
    Contested,
    Independent,
    Fan,
}

// A square perimeter sampled at even coordinates gives 96 distinct
// triangles with an exact integer midpoint on every spoke. Each patch
// needs the entire fan, even when it owns only one quadrant.
fn fan() -> Surface {
    let mut xy = vec![24 | (24 << 16)];
    for i in 0..96 {
        let a = 2 * (i % 24);
        let (x, y) = match i / 24 {
            0 => (a, 0),
            1 => (48, a),
            2 => (48 - a, 48),
            _ => (0, 48 - a),
        };
        xy.push(x | (y << 16));
    }
    let mut pairs = BTreeSet::new();
    let mut features = BTreeMap::new();
    let mut faces = Vec::new();
    for i in 0..96 {
        let vertices = [0, i + 1, (i + 1) % 96 + 1];
        pairs.extend(sides(vertices));
        features.insert([0, i + 1], 42);
        faces.push(Face {
            vertices,
            owner: (i / 24) as usize,
            material: i / 24 + 7,
        });
    }
    Surface {
        patches: 4,
        centers: vec![0],
        xy,
        features,
        faces,
        ids: pairs
            .into_iter()
            .enumerate()
            .map(|(i, e)| (e, i as u32))
            .collect(),
    }
}

pub(super) const OFF: Row = [INVALID; 4];
pub(super) const LOST: u32 = 5;

impl Case {
    pub fn surface(self) -> Surface {
        match self {
            Self::Fan => fan(),
            _ => Surface::grid(4, 1, 0),
        }
    }
}

pub(super) struct Scene {
    pub original: Snapshot,
    pub refs: Vec<Reference>,
    pub requests: Vec<Jobs>,
    expected: Reference,
    status: [u32; 3],
    pub wins: usize,
    pub conflicts: usize,
}

impl Scene {
    pub fn new(case: Case, whole: bool, n: usize) -> Self {
        Self::build(case, whole, n, false)
    }

    pub fn for_schedule(case: Case, n: usize) -> Self {
        Self::build(case, false, n, true)
    }

    fn build(case: Case, whole: bool, n: usize, reserve_three: bool) -> Self {
        let mut s = case.surface();
        if whole {
            s.patches = 1;
            for face in &mut s.faces {
                face.owner = 0;
            }
        }
        let job = |edge, priority| [s.ids[&edge], 0, priority, 0];
        let (jobs, status) = match case {
            Case::Idle => ([OFF; 3], [0; 3]),
            Case::Single => ([job([24, 31], 30), OFF, OFF], [WON, 0, 0]),
            Case::Sparse | Case::Contested => (
                [job([3, 10], 10), job([24, 31], 30), job([17, 24], 20)],
                [LOST, WON, LOST],
            ),
            Case::Independent => (
                [job([3, 10], 10), job([38, 45], 20), OFF],
                [if whole { LOST } else { WON }, WON, 0],
            ),
            Case::Fan => (
                [job([0, 1], 20), job([0, 33], 30), job([0, 65], 10)],
                [LOST, WON, LOST],
            ),
        };
        let requests: Vec<_> = (0..n)
            .map(|i| {
                if matches!(case, Case::Sparse) && i % 16 != 0 {
                    [OFF; 3]
                } else {
                    jobs
                }
            })
            .collect();
        let winners: Vec<_> = jobs
            .iter()
            .zip(status)
            .filter_map(|(r, v)| (v == WON).then_some(r[0]))
            .collect();
        let active = requests.iter().filter(|&&r| r != [OFF; 3]).count();
        let expected = split::reference(&s, &winners, u32::from(!winners.is_empty()));
        let surfaces = vec![s; n];
        let refs = surfaces.iter().map(Reference::new).collect();
        let original = Snapshot::pack(&surfaces, |_, _, p| {
            if reserve_three {
                p.spare = Counts {
                    vertices: 3,
                    edges: 9,
                    faces: 6,
                };
            }
        });
        Self {
            original,
            refs,
            requests,
            expected,
            status,
            wins: active * winners.len(),
            conflicts: active * status.iter().filter(|&&v| v == LOST).count(),
        }
    }

    pub fn check(&self, device: &wgpu::Device, queue: &wgpu::Queue, r: &Round) {
        let trial = self.read(device, queue, r, None);
        self.check_first(&trial);
    }

    // Read the actual last trial, without re-encoding the edit.
    pub fn read(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        r: &Round,
        carried: Option<&Snapshot>,
    ) -> Trial {
        let enc = device.create_command_encoder(&Default::default());
        let mut buffers = r.outputs().to_vec();
        buffers.extend([&r.input.before.reports, &r.after.reports]);
        let words = support::finish(device, queue, enc, &buffers);
        let mut data = words.as_slice();
        // Relocation copies the published live rows. Spare capacity
        // may contain data from an earlier, busier submission.
        let relocated = carried.map(|expected| {
            let mut head = data;
            let actual = Snapshot {
                topology: Batch::from_words(take(&mut head, expected.topology.words().len()))
                    .unwrap(),
                rows: take(&mut head, expected.rows.len()),
            };
            crate::edit_tests::same_live_rows(&actual, expected);
            actual
        });
        let trial = r.decode(
            relocated.as_ref().unwrap_or(&self.original),
            &self.refs,
            &mut data,
        );
        assert_eq!(
            take::<[u32; 2]>(&mut data, 2 * self.refs.len()),
            vec![[0, INVALID]; 2 * self.refs.len()]
        );
        assert!(data.is_empty());
        strict(&trial.snapshot.topology);
        trial
    }

    pub fn check_first(&self, trial: &Trial) {
        for (i, input) in self.refs.iter().enumerate() {
            let active = self.requests[i] != [OFF; 3];
            let (expected, status, decision) = if active {
                (&self.expected, self.status, [1, 1, PUBLISHED, 0])
            } else {
                (input, [0; 3], [0, 0, 1, 0])
            };
            assert_eq!(trial.plans[i].map(|p| p.status), status, "surface {i}");
            assert_eq!(
                trial.plans[i].map(|p| p.edge),
                self.requests[i].map(|j| j[0])
            );
            assert_eq!(trial.decisions[i], decision);
            trial.check_table(i, expected);
            let visible = if active {
                &trial.snapshot
            } else {
                &self.original
            };
            let p = visible.patches(i * input.patches, input.patches);
            assert_eq!(expected.inspect(p), Report::clean());
            expected.reconstruct(p);
        }
    }
}

#[test]
fn fan_copies_every_triangle_and_sparse_cases_keep_the_same_winners() {
    for whole in [true, false] {
        let s = Scene::new(Case::Fan, whole, 1);
        let r = &s.refs[0];
        assert_eq!(r.elements[VERTEX][0].incident.len(), 96);
        assert!(
            r.elements[FACE]
                .iter()
                .all(|f| f.copies == (1 << r.patches) - 1)
        );
        r.reconstruct(s.original.patches(0, r.patches));
        let sparse = Scene::new(Case::Sparse, whole, 17);
        assert_eq!((sparse.wins, sparse.conflicts), (2, 4));
        assert_eq!(sparse.requests[0], sparse.requests[16]);
        assert!(sparse.requests[1..16].iter().all(|r| r == &[OFF; 3]));
    }
}
