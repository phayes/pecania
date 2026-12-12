//! Substitute in the unpartitioned triangle soup. No packed topology,
//! GPU plans, local edge directions or shader transfer helpers are used.
use super::*;
use surface::edge;

pub fn reference(s: &Surface, winners: &[u32], revision: u32) -> Reference {
    let mut updated = s.clone();
    let original = Reference::new(s);
    let mut masks = original
        .elements
        .each_ref()
        .map(|table| table.iter().map(|e| e.copies).collect::<Vec<_>>());
    for &id in winners {
        let &[a, b] = s.ids.iter().find(|&(_, &i)| i == id).unwrap().0;
        let mask = original.elements[EDGE][id as usize].copies;
        let mid = updated.xy.len() as u32;
        let first = updated.ids.len() as u32;
        let xy = |v: u32| updated.xy[v as usize];
        let average = |shift: u32| {
            let axis = |v| (xy(v) >> shift) & 0xffff;
            let sum = axis(a) + axis(b);
            assert_eq!(sum % 2, 0);
            (sum / 2) << shift
        };
        updated.xy.push(average(0) | average(16));
        masks[VERTEX].push(mask);
        assert_eq!(updated.ids.remove(&[a, b]), Some(id));
        let label = updated.features.remove(&[a, b]).unwrap();
        for (end, id) in [(a, id), (b, first)] {
            updated.ids.insert(edge(end, mid), id);
            updated.features.insert(edge(end, mid), label);
        }
        masks[EDGE].push(mask);
        // Keep the old ID on the child retaining the smaller endpoint.
        // Forward then reverse along the GLOBAL edge fixes the IDs of
        // the two new faces and spokes regardless of local numbering.
        for [u, v] in [[a, b], [b, a]] {
            let f = s
                .faces
                .iter()
                .position(|face| {
                    (0..3).any(|i| face.vertices[i] == u && face.vertices[(i + 1) % 3] == v)
                })
                .unwrap();
            let parent = &s.faces[f];
            let opposite = *parent.vertices.iter().find(|&&x| x != a && x != b).unwrap();
            let inherited = original.elements[FACE][f].copies;
            assert_eq!(inherited, mask);
            let spoke = updated.ids.len() as u32;
            updated.ids.insert(edge(opposite, mid), spoke);
            masks[EDGE].push(inherited);
            let child = |remove| {
                let mut face = parent.clone();
                face.vertices = parent.vertices.map(|x| if x == remove { mid } else { x });
                face
            };
            updated.faces[f] = child(b);
            updated.faces.push(child(a));
            masks[FACE].push(inherited);
        }
    }
    let mut result = Reference::new(&updated);
    result.revision = revision;
    for (table, coverage) in result.elements.iter_mut().zip(masks) {
        assert_eq!(table.len(), coverage.len());
        for (element, copies) in table.iter_mut().zip(coverage) {
            // Retain all existing copies. New children inherit their
            // parents' locations. Every minimal one-ring must still fit.
            assert_eq!(element.copies & !copies, 0);
            element.copies = copies;
        }
    }
    result
}
