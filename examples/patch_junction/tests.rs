use super::*;
use reference::{Fault, Report};
use surface::{bases, sides};

pub(super) fn index(b: &Snapshot, patch: usize, kind: usize, id: u32) -> usize {
    let d = b.topology.layout().meshes()[patch];
    let base = bases(d)[kind];
    let n = [d.vertex_count, d.edge_count, d.face_count][kind] as usize;
    base + b.rows[base..base + n]
        .iter()
        .position(|r| r[0] == id)
        .unwrap()
}

#[test]
fn all_owner_rotations_reconstruct_even_with_live_looking_spares() {
    for arity in [3, 4] {
        for rotation in 0..arity {
            let surfaces = [
                Surface::grid(arity, 1, rotation),
                Surface::grid(arity, 2, rotation),
            ];
            let mut b = Snapshot::pack(&surfaces, |_, _, _| {});
            for &d in b.topology.layout().meshes() {
                let base = bases(d);
                for (k, n) in [d.vertex_count, d.edge_count, d.face_count]
                    .into_iter()
                    .enumerate()
                {
                    b.rows[base[k] + n as usize] = b.rows[base[k]];
                }
            }
            let mut start = 0;
            for s in &surfaces {
                let r = Reference::new(s);
                let p = b.patches(start, s.patches);
                assert_eq!(r.inspect(p), Report::clean());
                r.reconstruct(p);
                for (i, &v) in s.centers.iter().enumerate() {
                    let mask = ((1 << arity) - 1) << (i * arity);
                    assert_eq!(r.elements[VERTEX][v as usize].copies, mask);
                    let mut local = BTreeSet::new();
                    for j in i * arity..(i + 1) * arity {
                        assert!(
                            local.insert(
                                index(&b, start + j, VERTEX, v) - bases(p.meshes[j])[VERTEX]
                            )
                        );
                    }
                    for &f in &r.elements[VERTEX][v as usize].incident {
                        assert_eq!(r.elements[FACE][f as usize].copies, mask);
                    }
                }
                start += s.patches;
            }
        }
    }
}

#[test]
fn one_ring_includes_corner_neighbors_and_stops_before_the_second_ring() {
    let s = Surface::grid(4, 1, 0);
    let r = Reference::new(&s);
    // Around the middle vertex all four patches participate. On the
    // upper seam away from it only the northern pair participate.
    // Face 0 lives at the top left corner, outside every other ribbon.
    assert_eq!(r.elements[FACE][0].copies, 0b0001);
    assert_eq!(r.elements[EDGE][s.ids[&[3, 10]] as usize].copies, 0b0011);
    let seam = s.ids[&[17, 24]];
    let e = &r.elements[EDGE][seam as usize];
    assert_eq!(e.copies, 0b1111);
    let owners = e.incident.iter().fold(0, |mask, &id| {
        mask | (1 << r.elements[FACE][id as usize].owner)
    });
    assert_eq!(owners, 0b0011);
    // An agreed but wrong feature on every copy must still fail.
    let mut b = Snapshot::pack(&[s], |_, _, _| {});
    for patch in 0..4 {
        let i = index(&b, patch, EDGE, seam);
        b.rows[i][3] ^= 2;
    }
    let result = r.inspect(b.patches(0, 4));
    assert_eq!(result.bits, 1 << Fault::Payload as u32);
    assert_eq!(result.first & 31, 0);
}

#[test]
fn opposite_patch_shares_one_corner_and_needs_the_whole_ring() {
    let s = Surface::grid(4, 1, 0);
    let region = |i| s.faces.iter().filter(move |face| face.owner == i);
    let vertices = |i| region(i).flat_map(|f| f.vertices).collect::<BTreeSet<_>>();
    let edges = |i| {
        region(i)
            .flat_map(|f| sides(f.vertices))
            .collect::<BTreeSet<_>>()
    };
    assert!(edges(0).is_disjoint(&edges(2)));
    assert_eq!(
        vertices(0)
            .intersection(&vertices(2))
            .copied()
            .collect::<Vec<_>>(),
        s.centers
    );
    let reference = Reference::new(&s);
    for patch in [2, 0] {
        let missing = s
            .faces
            .iter()
            .position(|f| f.owner == 2 - patch && f.vertices.contains(&s.centers[0]))
            .unwrap();
        let b = Snapshot::pack(std::slice::from_ref(&s), |_, j, p| {
            if j == patch {
                p.faces.retain(|&(id, _)| id as usize != missing);
            }
        });
        // The packed mesh is still simplicial. The global check sees
        // the absent face (and possibly a missing outer edge).
        assert_eq!(
            reference.inspect(b.patches(0, 4)).bits,
            1 << Fault::Copies as u32
        );
    }
}

#[test]
fn locally_valid_reversed_patch_is_not_a_rotation() {
    let s = Surface::grid(3, 1, 0);
    let r = Reference::new(&s);
    for patch in [2, 0, 1] {
        let b = Snapshot::pack(std::slice::from_ref(&s), |_, j, p| {
            if j == patch {
                for (_, t) in &mut p.faces {
                    t.swap(0, 1);
                }
            }
        });
        assert_eq!(
            r.inspect(b.patches(0, 3)).bits,
            1 << Fault::Connectivity as u32
        );
    }
}

#[test]
fn corrupt_shared_rows_are_local_to_one_surface_and_first_failure_is_stable() {
    let surfaces = [Surface::grid(3, 1, 0), Surface::grid(3, 1, 0)];
    let s = &surfaces[0];
    let r = Reference::new(s);
    let mut b = Snapshot::pack(&surfaces, |_, _, _| {});
    let center = s.centers[0];
    let seam = s.ids[&[center - 7, center]];
    let v = index(&b, 2, VERTEX, center);
    let e = index(&b, 2, EDGE, seam);
    let check = |b: &Snapshot| {
        assert_eq!(r.inspect(b.patches(3, 3)), Report::clean());
        r.inspect(b.patches(0, 3))
    };
    b.rows[v][1] = 2;
    let owner = check(&b);
    assert_eq!(owner.bits, 1 << Fault::Owner as u32);
    b.rows[e][2] = 1;
    b.rows[e][3] ^= 3;
    let errors = check(&b);
    assert_eq!(errors.first, owner.first);
    assert_eq!(
        errors.bits,
        owner.bits
            | 1 << Fault::Stale as u32
            | 1 << Fault::Payload as u32
            | 1 << Fault::Boundary as u32
    );
    let first = bases(b.topology.layout().meshes()[2])[VERTEX];
    b.rows[first] = b.rows[v];
    assert_ne!(check(&b).bits & (1 << Fault::Duplicate as u32), 0);
    b.rows[first][0] = INVALID;
    assert_ne!(check(&b).bits & (1 << Fault::Range as u32), 0);
}

#[test]
fn a_local_cut_is_not_a_physical_boundary() {
    let s = Surface::grid(3, 1, 0);
    let r = Reference::new(&s);
    let mut b = Snapshot::pack(&[s], |_, _, _| {});
    let d = b.topology.layout().meshes()[2];
    let base = bases(d)[EDGE];
    let cut = (0..d.edge_count as usize)
        .find(|&i| {
            let at = d.ef as usize + 2 * i;
            b.topology.words()[at..at + 2].contains(&INVALID) && b.rows[base + i][3] & 1 == 0
        })
        .unwrap();
    assert_eq!(r.inspect(b.patches(0, 3)), Report::clean());
    b.rows[base + cut][3] |= 1;
    assert_eq!(r.inspect(b.patches(0, 3)).bits, 1 << Fault::Boundary as u32);
}

#[test]
#[should_panic(expected = "edge endpoints")]
fn reconstruction_rejects_swapped_edges_with_identical_incidence() {
    let s = Surface::grid(4, 1, 0);
    let r = Reference::new(&s);
    let [a, b] = [[5, 6], [6, 13]].map(|pair| s.ids[&pair]);
    assert_eq!(
        r.elements[EDGE][a as usize].incident,
        r.elements[EDGE][b as usize].incident
    );
    let mut batch = Snapshot::pack(&[s], |_, _, _| {});
    let [i, j] = [a, b].map(|e| index(&batch, 1, EDGE, e));
    batch.rows.swap(i, j);
    let p = batch.patches(0, 4);
    assert_eq!(r.inspect(p).bits, 1 << Fault::Connectivity as u32);
    r.reconstruct(p);
}

#[test]
#[should_panic(expected = "duplicate owner")]
fn reconstruction_rejects_duplicate_owners() {
    let s = Surface::grid(3, 1, 0);
    let r = Reference::new(&s);
    let mut b = Snapshot::pack(&[s], |_, _, _| {});
    let i = index(&b, 2, VERTEX, 24);
    b.rows[i][1] = 2;
    r.reconstruct(b.patches(0, 3));
}

#[test]
#[should_panic(expected = "missing owner")]
fn reconstruction_requires_every_owner_face() {
    let s = Surface::grid(3, 1, 0);
    let r = Reference::new(&s);
    let mut b = Snapshot::pack(&[s], |_, _, _| {});
    let i = index(&b, 0, FACE, 0);
    b.rows[i][1] = 2;
    r.reconstruct(b.patches(0, 3));
}

#[test]
#[should_panic(expected = "owner face cycle")]
fn reconstruction_rejects_a_reflection() {
    let s = Surface::grid(3, 1, 0);
    let r = Reference::new(&s);
    let b = Snapshot::pack(&[s], |_, j, p| {
        if j == 2 {
            for (_, t) in &mut p.faces {
                t.reverse();
            }
        }
    });
    r.reconstruct(b.patches(0, 3));
}

#[test]
fn exact_coverage_rejects_an_unneeded_copy() {
    let s = Surface::grid(4, 1, 0);
    let r = Reference::new(&s);
    let b = Snapshot::pack(&[s], |_, j, p| {
        if j == 2 {
            let n = p.vertices.len() as u32;
            p.vertices.extend([0, 1, 8]);
            p.faces.push((0, [n, n + 1, n + 2]));
        }
    });
    assert_eq!(r.inspect(b.patches(0, 4)).bits, 1 << Fault::Copies as u32);
}

#[test]
fn diagnostic_order_and_ranges_do_not_depend_on_traversal() {
    let s = Surface::grid(4, 1, 0);
    let r = Reference::new(&s);
    let mut b = Snapshot::pack(&[s], |_, _, _| {});
    for (patch, kind, id) in [
        (2, FACE, 42),
        (2, VERTEX, 24),
        (3, VERTEX, 23),
        (1, VERTEX, 23),
    ] {
        let i = index(&b, patch, kind, id);
        b.rows[i][2] = 1;
    }
    let p = b.patches(0, 4);
    assert_eq!(r.inspect(p).first, (4 << 28) | (23 << 5) | 1);
    let mut descs = p.meshes.to_vec();
    descs[0].revision = 1;
    assert_eq!(
        r.inspect(surface::Patches {
            meshes: &descs,
            ..p
        })
        .first,
        4 << 28
    );

    let mut b = Snapshot::pack(&[Surface::grid(4, 1, 0)], |_, _, _| {});
    let at = bases(b.topology.layout().meshes()[0]);
    let boundary = index(&b, 0, EDGE, 0);
    assert_eq!(b.rows[boundary][3] & 1, 1);
    b.rows[boundary][3] &= !1;
    assert_eq!(r.inspect(b.patches(0, 4)).bits, 1 << Fault::Boundary as u32);
    b.rows[boundary][3] |= 1;
    for k in [FACE, EDGE, VERTEX] {
        let id = b.rows[at[k]][0];
        b.rows[at[k]][0] = INVALID;
        let result = r.inspect(b.patches(0, 4));
        assert_eq!(result.first, ((k as u32) << 26) | (0x1f_ffff << 5));
        let bits = (1 << Fault::Range as u32) | (1 << Fault::Copies as u32);
        let connectivity = u32::from(k != FACE) << Fault::Connectivity as u32;
        assert_eq!(result.bits, bits | connectivity);
        b.rows[at[k]][0] = id;
    }
}
