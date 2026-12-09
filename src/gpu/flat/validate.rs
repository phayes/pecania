//! Checks that test code runs on flat meshes after a GPU edit: the stored
//! relations agree, the surface is still a valid oriented manifold, and how
//! many edges still fail the Delaunay rule.
pub use super::layout::check_surface;
use super::layout::{INVALID, MeshRelations};
use std::collections::{HashMap, HashSet};

/// Checks that EV, FE, EF and VE describe the same mesh: every face's edges
/// chain head to tail, EF lists exactly the faces that FE says run each
/// edge, in the right slot, and VE follows the rule in
/// [`MeshRelations::ve`] for each of its `ve.len()` vertices. Returns the
/// first disagreement, EV, FE and EF before VE.
pub fn check_relations(ev: &[u32], fe: &[u32], ef: &[u32], ve: &[u32]) -> Result<(), String> {
    // What FE says each edge's two faces are.
    let edge_count = ev.len() / 2;
    let mut expected = vec![INVALID; ef.len()];
    for (f, face) in fe.as_chunks::<3>().0.iter().enumerate() {
        if let Some(word) = face.iter().find(|&&w| (w >> 1) as usize >= edge_count) {
            return Err(format!("face {f}: edge {} out of range", word >> 1));
        }
        for i in 0..3 {
            let (edge, reversed) = (face[i] >> 1, face[i] & 1);
            let next = face[(i + 1) % 3];
            let end = ev[(2 * edge + 1 - reversed) as usize];
            let next_start = ev[(2 * (next >> 1) + (next & 1)) as usize];
            if end != next_start {
                return Err(format!("face {f}: edges {i} and the next don't chain"));
            }
            let slot = &mut expected[(2 * edge + reversed) as usize];
            if *slot != INVALID {
                return Err(format!("edge {edge}: two faces run it the same way"));
            }
            *slot = f as u32;
        }
    }
    if let Some(i) = (0..ef.len()).find(|&i| ef[i] != expected[i]) {
        return Err(format!(
            "edge {}: EF slot {} holds {}, FE says {}",
            i / 2,
            i % 2,
            ef[i],
            expected[i]
        ));
    }
    check_vertex_edges(ev, ef, ve)
}

/// Checks VE against EV and EF, which must already agree with each other.
fn check_vertex_edges(ev: &[u32], ef: &[u32], ve: &[u32]) -> Result<(), String> {
    // Which vertices have an edge, and which a boundary edge.
    let mut has_edge = vec![false; ve.len()];
    let mut boundary = vec![false; ve.len()];
    for (i, &v) in ev.iter().enumerate() {
        let Some(slot) = has_edge.get_mut(v as usize) else {
            return Err(format!("edge {}: vertex {v} out of range", i / 2));
        };
        *slot = true;
        let edge = i / 2;
        boundary[v as usize] |= ef[2 * edge] == INVALID || ef[2 * edge + 1] == INVALID;
    }

    // Each vertex's entry.
    for (v, &word) in ve.iter().enumerate() {
        if !has_edge[v] {
            if word != INVALID {
                return Err(format!("vertex {v}: no edge, but VE holds {word}"));
            }
            continue;
        }
        let (edge, end) = ((word >> 1) as usize, (word & 1) as usize);
        if word == INVALID || 2 * edge >= ev.len() || ev[2 * edge + end] != v as u32 {
            return Err(format!("vertex {v}: VE holds {word}, not an edge at it"));
        }
        if boundary[v] && (ef[2 * edge + end] == INVALID || ef[2 * edge + 1 - end] != INVALID) {
            return Err(format!(
                "vertex {v}: VE names edge {edge}, not the boundary edge leaving it"
            ));
        }
    }
    Ok(())
}

impl MeshRelations {
    /// [`check_relations`] on these relations.
    pub fn check(&self) -> Result<(), String> {
        check_relations(&self.ev, &self.fe, &self.ef, &self.ve)
    }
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

/// The angle at `corner` between the directions to `p` and `q`, in radians.
fn angle(corner: [f32; 3], p: [f32; 3], q: [f32; 3]) -> f32 {
    let unit = |v: [f32; 3]| {
        let d = [v[0] - corner[0], v[1] - corner[1], v[2] - corner[2]];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        d.map(|x| x / len)
    };
    let (u, v) = (unit(p), unit(q));
    (u[0] * v[0] + u[1] * v[1] + u[2] * v[2])
        .clamp(-1., 1.)
        .acos()
}

#[cfg(test)]
mod tests {
    use super::super::layout::{
        FlatBatch, HEADER_WORDS, LayoutError, MeshInput, check_layout, flip_claim_words,
        flip_edit_words,
    };
    use super::*;
    use crate::gpu::test_support::fixtures;

    #[test]
    fn checks_reject_broken_meshes() {
        let (positions, triangles) = fixtures::grid(4);
        let flat = MeshRelations::build(positions.len(), &triangles);
        assert!(flat.check().is_ok());
        assert_eq!(flat.triangles(), triangles);
        assert!(check_edited(&triangles, positions.len(), &triangles).is_ok());

        // A stale EF word, as a flip that skipped one update would leave.
        let mut stale = flat.clone();
        let interior = (0..flat.edge_count())
            .find(|&e| flat.ef[2 * e + 1] != INVALID)
            .unwrap();
        stale.ef[2 * interior] = stale.ef[2 * interior + 1];
        assert!(stale.check().is_err());

        // Faces that don't chain, a flipped winding, a duplicated face and a
        // pinched vertex.
        let mut unchained = flat.clone();
        unchained.fe.swap(0, 1);
        assert!(unchained.check().is_err());
        let mut wound = triangles.clone();
        wound[0].swap(0, 1);
        assert!(check_surface(positions.len(), &wound).is_err());
        let mut doubled = triangles.clone();
        doubled.push(triangles[0]);
        assert!(check_surface(positions.len(), &doubled).is_err());
        let pinched = [[0, 1, 2], [0, 3, 4]];
        assert!(check_surface(5, &pinched).is_err());

        // VE: an interior vertex naming an edge not at it, or its own edge
        // with the wrong end; a boundary vertex naming an interior edge, or
        // the boundary edge that enters it; an isolated vertex naming an
        // edge; a vertex with edges holding INVALID.
        let interior = (0..positions.len())
            .find(|&v| {
                let e = (flat.ve[v] >> 1) as usize;
                flat.ef[2 * e] != INVALID && flat.ef[2 * e + 1] != INVALID
            })
            .unwrap();
        let corner = 0;
        let entering = (0..flat.edge_count() as u32)
            .find(|&e| {
                let end = (0..2).find(|&end| flat.ev[(2 * e + end) as usize] == corner as u32);
                end.is_some_and(|end| {
                    flat.ef[(2 * e + end) as usize] == INVALID
                        && flat.ef[(2 * e + 1 - end) as usize] != INVALID
                })
            })
            .unwrap();
        let entering_word = entering << 1 | u32::from(flat.ev[2 * entering as usize] != 0);
        let interior_edge = |e: usize| flat.ef[2 * e] != INVALID && flat.ef[2 * e + 1] != INVALID;
        let (rim, rim_word) = (0..2 * flat.edge_count())
            .filter(|&i| interior_edge(i / 2))
            .map(|i| (flat.ev[i] as usize, i as u32))
            .find(|&(v, _)| !interior_edge((flat.ve[v] >> 1) as usize))
            .unwrap();
        let mut isolated = flat.clone();
        isolated.ve.push(flat.ve[interior]);
        let mut missing = flat.clone();
        missing.ve[interior] = INVALID;
        let faults = [
            (interior, flat.ve[corner]),
            (interior, flat.ve[interior] ^ 1),
            (corner, flat.ve[interior]),
            (rim, rim_word),
            (corner, entering_word),
        ];
        for (v, word) in faults {
            let mut bad = flat.clone();
            bad.ve[v] = word;
            let fault = bad.check().unwrap_err();
            assert!(fault.contains(&format!("vertex {v}")), "{fault}");
        }
        assert!(isolated.check().unwrap_err().contains("no edge"));
        assert!(missing.check().is_err());

        // Dropping a face changes the counts, and so fails as an edit.
        assert!(check_edited(&triangles, positions.len(), &triangles[1..]).is_err());
    }

    /// Two grids and an empty mesh, the second grid with spare rows.
    fn three_meshes() -> FlatBatch {
        let (p3, t3) = fixtures::grid(3);
        let (p5, t5) = fixtures::grid(5);
        let spare = MeshInput {
            spare: [2, 3, 1],
            ..MeshInput::new(&p5, &t5)
        };
        FlatBatch::build(&[MeshInput::new(&p3, &t3), spare, MeshInput::new(&[], &[])]).unwrap()
    }

    #[test]
    fn builder_packs_meshes_one_after_another() {
        let batch = three_meshes();
        let (p5, t5) = fixtures::grid(5);
        assert_eq!(
            check_layout(&batch.words, batch.claim_words, batch.edit_words),
            Ok(batch.descs.clone())
        );

        // Counts are the mesh's own, capacities add the spare rows, and
        // every base follows the mesh before.
        let [first, second, empty] = &batch.descs[..] else {
            unreachable!()
        };
        assert_eq!(first.ev as usize, HEADER_WORDS + 3 * 16);
        assert_eq!(second.vertex_count as usize, p5.len());
        assert_eq!(second.vertex_capacity as usize, p5.len() + 2);
        assert_eq!(second.edge_capacity, second.edge_count + 3);
        assert_eq!(second.face_capacity as usize, t5.len() + 1);
        assert_eq!(second.vertex_base, first.vertex_capacity);
        assert_eq!(
            second.claim_base as u64,
            flip_claim_words(first.vertex_capacity)
        );
        assert_eq!(
            second.edit_base as u64,
            flip_edit_words(first.edge_capacity)
        );
        assert_eq!((empty.vertex_count, empty.edge_capacity), (0, 0));
        assert_eq!(batch.words[2] as usize, batch.words.len());

        // Each mesh reads back as its own triangles; spare rows are INVALID
        // and spare positions NaN.
        let relations = batch.relations(&batch.words, 1);
        assert_eq!(relations.triangles(), t5);
        relations.check().unwrap();
        let spare_ev = (second.ev + 2 * second.edge_count) as usize;
        assert!(
            batch.words[spare_ev..second.fe as usize]
                .iter()
                .all(|&w| w == INVALID)
        );
        let spare_ve = (second.ve + second.vertex_count) as usize;
        assert_eq!(second.ve, second.ef + 2 * second.edge_capacity);
        assert_eq!(batch.words[spare_ve..][..2], [INVALID; 2]);
        let spare_vertex = (second.vertex_base + second.vertex_count) as usize;
        assert!(batch.positions[spare_vertex][0].is_nan());
    }

    #[test]
    fn builder_rejects_bad_meshes() {
        let (p, t) = fixtures::grid(3);
        let mut out_of_range = t.clone();
        out_of_range[2][1] = p.len() as u32;
        assert_eq!(
            FlatBatch::build(&[MeshInput::new(&p, &t), MeshInput::new(&p, &out_of_range)])
                .unwrap_err(),
            LayoutError::VertexOutOfRange { mesh: 1, face: 2 }
        );
        let pinched = [[0, 1, 2], [0, 3, 4]];
        let five = [[0.; 3]; 5];
        assert!(matches!(
            FlatBatch::build(&[MeshInput::new(&five, &pinched)]),
            Err(LayoutError::NotManifold { mesh: 0, .. })
        ));
    }

    #[test]
    fn layout_check_rejects_overlaps_and_bad_ranges() {
        let batch = three_meshes();
        let check = |words: &[u32]| check_layout(words, batch.claim_words, batch.edit_words);
        let desc = |m: usize, field: usize| HEADER_WORDS + 16 * m + field;

        // The second mesh's EV starting inside the first mesh's EF.
        let mut words = batch.words.clone();
        words[desc(1, 0)] = batch.descs[0].ef + 1;
        assert_eq!(
            check(&words),
            Err(LayoutError::Overlap {
                buffer: "mesh",
                first: 0,
                second: 1
            })
        );

        // One mesh's own FE starting inside its EV.
        let mut words = batch.words.clone();
        words[desc(0, 1)] = batch.descs[0].ev + 1;
        assert_eq!(
            check(&words),
            Err(LayoutError::Overlap {
                buffer: "mesh",
                first: 0,
                second: 0
            })
        );

        // Overlapping claims, edits and vertex rows.
        for (field, buffer) in [(13, "claim"), (14, "edit"), (9, "vertex")] {
            let mut words = batch.words.clone();
            words[desc(1, field)] -= 1;
            assert_eq!(
                check(&words),
                Err(LayoutError::Overlap {
                    buffer,
                    first: 0,
                    second: 1
                }),
                "{buffer}"
            );
        }

        // A count above its capacity, relations past the end, scratch past
        // its buffer, and a header that disagrees with the length.
        let mut words = batch.words.clone();
        words[desc(1, 4)] = batch.descs[1].edge_capacity + 1;
        assert!(matches!(
            check(&words),
            Err(LayoutError::BadDescriptor { mesh: 1, .. })
        ));
        let mut words = batch.words.clone();
        words[desc(1, 2)] = batch.words.len() as u32;
        assert!(matches!(
            check(&words),
            Err(LayoutError::BadDescriptor { mesh: 1, .. })
        ));
        assert!(matches!(
            check_layout(&batch.words, batch.claim_words - 1, batch.edit_words),
            Err(LayoutError::BadDescriptor { mesh: 1, .. })
        ));
        assert!(matches!(
            check(&batch.words[1..]),
            Err(LayoutError::BadHeader { .. })
        ));
    }
}
