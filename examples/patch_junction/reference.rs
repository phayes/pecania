//! Derive required copies from global incidence, independently of the
//! patch builder. This experiment fixes ownership and the initial ribbon.
use super::*;
use surface::{Patches, bases, sides};

pub struct Element {
    pub owner: u32,
    pub copies: u32,
    pub payload: u32,
    pub incident: Vec<u32>,
    pub vertices: Triangle,
    pub edges: Triangle,
}

impl Element {
    fn new(payload: u32) -> Self {
        Self {
            owner: INVALID,
            copies: 0,
            payload,
            incident: vec![],
            vertices: [INVALID; 3],
            edges: [INVALID; 3],
        }
    }

    fn attach(&mut self, id: u32, owner: u32) {
        self.incident.push(id);
        self.owner = self.owner.min(owner);
    }
}

pub struct Reference {
    pub elements: [Vec<Element>; 3],
    pub patches: usize,
    pub revision: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Fault {
    Range,
    Duplicate,
    Copies,
    Owner,
    Stale,
    Boundary,
    Payload,
    Connectivity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Report {
    pub bits: u32,
    pub first: u32,
}

impl Report {
    pub fn clean() -> Self {
        Self {
            bits: 0,
            first: INVALID,
        }
    }

    // Sort by check, kind, global ID, then patch. Cap malformed IDs at
    // the last representable value. All valid fixture IDs fit in 21 bits.
    fn fail(&mut self, fault: Fault, kind: usize, id: u32, patch: usize) {
        self.bits |= 1 << fault as u32;
        let key = ((fault as u32) << 28)
            | ((kind as u32) << 26)
            | (id.min(0x1f_ffff) << 5)
            | patch as u32;
        self.first = self.first.min(key);
    }
}

impl Reference {
    pub fn new(s: &Surface) -> Self {
        assert!((1..=32).contains(&s.patches));
        let mut vertices: Vec<_> = s.xy.iter().copied().map(Element::new).collect();
        let mut edges: Vec<_> = (0..s.ids.len()).map(|_| Element::new(0)).collect();
        for (&[a, b], &id) in &s.ids {
            let e = &mut edges[id as usize];
            e.vertices = [a, b, INVALID];
            e.payload = s.features.get(&[a, b]).copied().unwrap_or_default() << 1;
        }
        let mut faces = vec![];
        let mut regions = vec![0; vertices.len()];
        for (i, face) in s.faces.iter().enumerate() {
            assert!(face.owner < s.patches);
            let mut f = Element::new(face.material);
            f.owner = face.owner as u32;
            f.vertices = face.vertices;
            f.edges = sides(f.vertices).map(|pair| s.ids[&pair]);
            for v in f.vertices {
                regions[v as usize] |= 1 << f.owner;
                vertices[v as usize].attach(i as u32, f.owner);
            }
            for e in f.edges {
                edges[e as usize].attach(i as u32, f.owner);
            }
            faces.push(f);
        }
        // A face is required everywhere a corner belongs to an owned
        // face. Its entire boundary must be present on the same patches.
        for f in &mut faces {
            f.copies = f
                .vertices
                .iter()
                .fold(0, |mask, &v| mask | regions[v as usize]);
            for v in f.vertices {
                vertices[v as usize].copies |= f.copies;
            }
            for e in f.edges {
                edges[e as usize].copies |= f.copies;
            }
        }
        for e in &mut edges {
            assert!(matches!(e.incident.len(), 1 | 2));
            e.payload |= u32::from(e.incident.len() == 1);
        }
        let elements = [vertices, edges, faces];
        assert!(elements.iter().all(|table| table.len() < 1 << 21));
        Self {
            elements,
            patches: s.patches,
            revision: 0,
        }
    }

    // Local topology was validated before following any local references.
    // Never use a global ID to address the table before checking its range.
    pub fn inspect(&self, p: Patches<'_>) -> Report {
        assert_eq!(p.meshes.len(), self.patches);
        let mut report = Report::clean();
        for (kind, table) in self.elements.iter().enumerate() {
            let mut seen = vec![0u32; table.len()];
            for (patch, &d) in p.meshes.iter().enumerate() {
                let base = bases(d)[kind];
                let count = [d.vertex_count, d.edge_count, d.face_count][kind] as usize;
                let bit = 1 << patch;
                for (i, &[id, owner, revision, payload]) in
                    p.rows[base..base + count].iter().enumerate()
                {
                    let mut fail = |fault| report.fail(fault, kind, id, patch);
                    let Some(entry) = table.get(id as usize) else {
                        fail(Fault::Range);
                        continue;
                    };
                    if seen[id as usize] & bit != 0 {
                        fail(Fault::Duplicate);
                    }
                    seen[id as usize] |= bit;
                    if owner != entry.owner {
                        fail(Fault::Owner);
                    }
                    if revision != self.revision || d.revision != self.revision {
                        fail(Fault::Stale);
                    }
                    let diff = payload ^ entry.payload;
                    if kind == EDGE && diff & 1 != 0 {
                        fail(Fault::Boundary);
                    }
                    if diff > u32::from(kind == EDGE) {
                        fail(Fault::Payload);
                    }
                    if kind == EDGE && p.vertices(d, i) != entry.vertices[..2] {
                        fail(Fault::Connectivity);
                    }
                    if kind == FACE {
                        let (mut v, mut e) = p.triangle(d, i);
                        for _ in 0..3 {
                            if v[0] == entry.vertices[0] {
                                break;
                            }
                            v.rotate_left(1);
                            e.rotate_left(1);
                        }
                        if v != entry.vertices || e != entry.edges {
                            fail(Fault::Connectivity);
                        }
                    }
                }
            }
            for (id, entry) in table.iter().enumerate() {
                let diff = entry.copies ^ seen[id];
                if diff != 0 {
                    report.fail(
                        Fault::Copies,
                        kind,
                        id as u32,
                        diff.trailing_zeros() as usize,
                    );
                }
            }
        }
        report
    }

    // Reassemble from owner rows, resolving their local references via
    // replicas. Recompute incidence and check every owner's complete fan.
    pub fn reconstruct(&self, p: Patches<'_>) {
        let mut owned = [BTreeMap::new(), BTreeMap::new(), BTreeMap::new()];
        let mut triangles = BTreeMap::new();
        let mut edge_ids = BTreeMap::new();
        for (patch, &d) in p.meshes.iter().enumerate() {
            assert_eq!(d.revision, self.revision);
            let base = bases(d);
            for (kind, count) in [d.vertex_count, d.edge_count, d.face_count]
                .into_iter()
                .enumerate()
            {
                for i in 0..count as usize {
                    let row = p.rows[base[kind] + i];
                    let id = row[0];
                    if row[1] != patch as u32 {
                        continue;
                    }
                    assert!(owned[kind].insert(id, row).is_none(), "duplicate owner");
                    if kind == EDGE {
                        assert!(edge_ids.insert(p.vertices(d, i), id).is_none());
                    }
                    if kind == FACE {
                        triangles.insert(id, p.triangle(d, i));
                    }
                }
            }
        }
        for (table, owners) in self.elements.iter().zip(&owned) {
            assert!(
                owners.keys().copied().eq(0..table.len() as u32),
                "missing owner or wrong ID"
            );
        }
        for (id, e) in self.elements[EDGE].iter().enumerate() {
            let [a, b, _] = e.vertices;
            assert_eq!(edge_ids.get(&[a, b]), Some(&(id as u32)), "edge endpoints");
        }
        let nv = owned[VERTEX].len();
        let mut soup = Vec::new();
        for (id, (t, edges)) in triangles {
            let expected = &self.elements[FACE][id as usize];
            assert!(
                (0..3).any(|shift| (0..3).all(|k| {
                    let j = (shift + k) % 3;
                    t[k] == expected.vertices[j] && edges[k] == expected.edges[j]
                })),
                "owner face cycle"
            );
            soup.push(t);
        }
        strict(&Batch::build(&[MeshInput::new(nv as u32, &soup)]).unwrap());
        let mut fans = [vec![vec![]; nv], vec![vec![]; edge_ids.len()]];
        for (i, &t) in soup.iter().enumerate() {
            for v in t {
                fans[VERTEX][v as usize].push(i as u32);
            }
            for pair in sides(t) {
                fans[EDGE][edge_ids[&pair] as usize].push(i as u32);
            }
        }
        for (kind, table) in self.elements.iter().enumerate() {
            for (id, e) in table.iter().enumerate() {
                let id = id as u32;
                assert_eq!(owned[kind][&id], [id, e.owner, self.revision, e.payload]);
                if kind == FACE {
                    continue;
                }
                assert_eq!(fans[kind][id as usize], e.incident);
                let d = p.meshes[e.owner as usize];
                let mut local = vec![];
                for f in 0..d.face_count as usize {
                    let (v, edges) = p.triangle(d, f);
                    if [v, edges][kind].contains(&id) {
                        local.push(p.rows[bases(d)[FACE] + f][0]);
                    }
                }
                local.sort_unstable();
                assert_eq!(local, e.incident);
            }
        }
    }
}
