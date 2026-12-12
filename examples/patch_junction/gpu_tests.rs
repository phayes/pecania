use super::*;
use reference::{Fault, Report};
use surface::bases;
use tests::index;

#[derive(Debug, Clone, Copy)]
enum Damage {
    Clean,
    Reversed,
    Gap,
    Local,
    Owner,
    Stale,
    Feature,
    Material,
    Position,
    Border,
    Duplicate,
    Range,
    Multiple,
}

#[derive(Debug, Clone, Copy)]
struct Case {
    arity: usize,
    side: usize,
    owned: bool,
    damage: Damage,
}

impl Case {
    // Choose shared IDs from the independent table. Each patch has a
    // physical boundary and internal edges in both roles.
    fn corrupt(self, b: &mut Snapshot, r: &Reference, start: usize) {
        if matches!(
            self.damage,
            Damage::Clean | Damage::Reversed | Damage::Gap | Damage::Local
        ) {
            return;
        }
        let patch = start + self.side;
        let find = |kind: usize, boundary: bool| {
            let id = r.elements[kind]
                .iter()
                .position(|item| {
                    item.copies & (1 << self.side) != 0
                        && item.copies.count_ones() > 1
                        && (item.owner == self.side as u32) == self.owned
                        && (kind != EDGE || (item.payload & 1 != 0) == boundary)
                })
                .unwrap_or_else(|| panic!("{self:?} kind {kind} boundary {boundary}"));
            index(b, patch, kind, id as u32)
        };
        let v = find(VERTEX, false);
        let e = find(EDGE, false);
        let f = find(FACE, false);
        let border = find(EDGE, true);
        match self.damage {
            Damage::Owner => {
                b.rows[v][1] = ((self.side + usize::from(self.owned)) % self.arity) as u32
            }
            Damage::Stale => b.rows[e][2] = 1,
            Damage::Feature => b.rows[e][3] ^= 2,
            Damage::Material => b.rows[f][3] += 1,
            Damage::Position => b.rows[v][3] ^= 1,
            Damage::Border => b.rows[border][3] ^= 1,
            Damage::Duplicate => {
                let base = bases(b.topology.layout().meshes()[patch])[FACE];
                b.rows[f] = b.rows[base + usize::from(f == base)];
            }
            Damage::Range => b.rows[e][0] = INVALID,
            Damage::Multiple => {
                b.rows[e][0] = INVALID;
                b.rows[f][0] = INVALID;
                b.rows[v][2] = 1;
                b.rows[border][3] ^= 3;
            }
            _ => (),
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn owner_and_replica_errors_block_only_their_surface_at_every_width() {
    use Damage::*;
    let mut cases = vec![];
    for (arity, order) in [(3, &[2, 0, 1][..]), (4, &[2, 0, 1, 3][..])] {
        for &side in order {
            for damage in [Clean, Reversed, Gap, Local] {
                cases.push(Case {
                    arity,
                    side,
                    owned: false,
                    damage,
                });
            }
            for owned in [true, false] {
                for damage in [
                    Owner, Stale, Feature, Material, Position, Border, Duplicate, Range, Multiple,
                ] {
                    cases.push(Case {
                        arity,
                        side,
                        owned,
                        damage,
                    });
                }
            }
        }
    }
    cases.push(Case {
        arity: 3,
        side: 0,
        owned: false,
        damage: Clean,
    });
    let surfaces: Vec<_> = cases
        .iter()
        .map(|c| {
            let mut s = Surface::grid(c.arity, 1, 0);
            // Give all interior edges a nonzero feature in this fault batch.
            for &pair in s.ids.keys() {
                s.features.insert(pair, 42);
            }
            s
        })
        .collect();
    let mut snapshot = Snapshot::pack(&surfaces, |i, j, p| {
        if cases[i].side != j {
            return;
        }
        match cases[i].damage {
            Reversed => {
                for (_, t) in &mut p.faces {
                    t.reverse();
                }
            }
            Gap => {
                // Drop one outer triangle of the central fan. The patch
                // remains simplicial and its other copies are untouched.
                let triangle = [[24, 25, 32], [23, 24, 31], [16, 17, 24], [17, 25, 24]][j];
                let before = p.faces.len();
                p.faces
                    .retain(|&(id, _)| surfaces[i].faces[id as usize].vertices != triangle);
                assert_eq!(p.faces.len() + 1, before);
            }
            _ => (),
        }
    });
    let references: Vec<_> = surfaces.iter().map(Reference::new).collect();
    let mut words = snapshot.topology.words().to_vec();
    let mut expected = vec![];
    let mut start = 0;
    for (&case, r) in cases.iter().zip(&references) {
        let d = snapshot.topology.layout().meshes()[start + case.side];
        snapshot.rows[bases(d)[VERTEX] + d.vertex_count as usize] = snapshot.rows[bases(d)[VERTEX]];
        case.corrupt(&mut snapshot, r, start);
        let report = if matches!(case.damage, Local) {
            words[d.ev as usize] = INVALID;
            Report {
                bits: 1 << 8,
                first: (8 << 28) | case.side as u32,
            }
        } else {
            r.inspect(snapshot.patches(start, r.patches))
        };
        let bit = |f: Fault| 1u32 << f as u32;
        let bits = match case.damage {
            Clean => 0,
            Reversed => bit(Fault::Connectivity),
            Gap => bit(Fault::Copies),
            Local => 1 << 8,
            Owner => bit(Fault::Owner),
            Stale => bit(Fault::Stale),
            Feature | Material | Position => bit(Fault::Payload),
            Border => bit(Fault::Boundary),
            Duplicate => bit(Fault::Duplicate) | bit(Fault::Copies) | bit(Fault::Connectivity),
            Range => bit(Fault::Range) | bit(Fault::Copies) | bit(Fault::Connectivity),
            Multiple => {
                bit(Fault::Range)
                    | bit(Fault::Copies)
                    | bit(Fault::Stale)
                    | bit(Fault::Boundary)
                    | bit(Fault::Payload)
                    | (report.bits & bit(Fault::Connectivity))
            }
        };
        assert_eq!(report.bits, bits, "{case:?}");
        expected.push(report);
        start += case.arity;
    }
    let (device, queue) = support::device();
    for lanes in [1, 3, 64, 128, 256] {
        let actual = gpu::inspect(
            &device,
            &queue,
            &snapshot,
            &references,
            lanes,
            gpu::Conditions {
                altered_words: Some(&words),
                ..Default::default()
            },
        );
        assert_eq!(actual.len(), expected.len());
        for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(a, b, "{} lanes, surface {i}, {:?}", lanes, cases[i]);
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn same_failure_across_copies_uses_global_order_after_local_renumbering() {
    let surfaces = [
        Surface::grid(4, 1, 0),
        Surface::grid(4, 1, 0),
        Surface::grid(3, 2, 0),
    ];
    let mut b = Snapshot::pack(&surfaces, |i, _, p| {
        if i == 1 {
            p.faces.reverse();
            p.vertices.reverse();
            for (_, t) in &mut p.faces {
                *t = t.map(|v| p.vertices.len() as u32 - 1 - v);
                t.rotate_left(1);
            }
        }
    });
    let references = surfaces.each_ref().map(Reference::new);
    let mut expected = vec![];
    for start in [0, 4] {
        for patch in (start..start + 4).rev() {
            for (kind, id) in [
                (FACE, 42),
                (EDGE, surfaces[0].ids[&[17, 24]]),
                (VERTEX, 24),
                (VERTEX, 23),
            ] {
                let i = index(&b, patch, kind, id);
                b.rows[i][2] = 1;
            }
        }
        let result = references[start / 4].inspect(b.patches(start, 4));
        assert_eq!(
            result,
            Report {
                bits: 1 << 4,
                first: (4 << 28) | (23 << 5)
            }
        );
        expected.push(result);
    }
    expected.push(Report::clean());
    let (device, queue) = support::device();
    for lanes in [1, 3, 64, 128, 256] {
        let actual = gpu::inspect(&device, &queue, &b, &references, lanes, Default::default());
        assert_eq!(actual, expected, "{lanes} lanes");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn revisions_and_missing_validation_resources_fail_closed() {
    use gpu::Conditions;
    let surfaces = [Surface::grid(3, 2, 0), Surface::grid(4, 1, 0)];
    let mut references = surfaces.each_ref().map(Reference::new);
    let mut b = Snapshot::pack(&surfaces, |_, _, _| {});
    set_revisions(&mut b, &mut references, &[71, INVALID - 1]);
    let mut words = b.topology.words().to_vec();
    let (device, queue) = support::device();
    let run = |snapshot: &Snapshot, options| {
        gpu::inspect(&device, &queue, snapshot, &references, 64, options)
    };
    assert_eq!(run(&b, Conditions::default()), [Report::clean(); 2]);
    assert_eq!(
        run(
            &b,
            Conditions {
                skip_local: true,
                ..Default::default()
            }
        ),
        [Report {
            bits: 1 << 8,
            first: 8 << 28
        }; 2]
    );
    assert_eq!(
        run(
            &b,
            Conditions {
                scratch: Some(1),
                ..Default::default()
            }
        ),
        [Report {
            bits: 1 << 9,
            first: 9 << 28
        }; 2]
    );
    let at = words[4] as usize + 5 * mopmesh::workgroup::DESC_WORDS + 12;
    words[at] -= 1;
    b.topology = Batch::from_words(words).unwrap();
    let stale = references[0].inspect(b.patches(0, 6));
    assert_eq!(stale.bits, 1 << Fault::Stale as u32);
    assert_eq!(run(&b, Conditions::default()), [stale, Report::clean()]);
}

pub(super) fn set_revisions(b: &mut Snapshot, references: &mut [Reference], values: &[u32]) {
    assert_eq!(references.len(), values.len());
    let mut words = b.topology.words().to_vec();
    let base = words[4] as usize;
    let desc = |i: usize| base + i * mopmesh::workgroup::DESC_WORDS + 12;
    let mut first = 0;
    for (r, revision) in references.iter_mut().zip(values.iter().copied()) {
        r.revision = revision;
        for i in first..first + r.patches {
            words[desc(i)] = revision;
            let d = b.topology.layout().meshes()[i];
            for (start, count) in
                bases(d)
                    .into_iter()
                    .zip([d.vertex_count, d.edge_count, d.face_count])
            {
                for row in &mut b.rows[start..start + count as usize] {
                    row[2] = revision;
                }
            }
        }
        first += r.patches;
    }
    b.topology = Batch::from_words(words).unwrap();
}
