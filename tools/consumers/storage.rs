//! Application-owned buffers, including padding outside every writable
//! range. Run a successful edit, damage just one descriptor, then repair it.
use mixed_consumer::{device, finish, storage};
use mopmesh::workgroup::{
    Batch, BatchLayout, Counts, DESC_WORDS, FaceGeometry, FaceReport, GridError, HEADER_WORDS,
    LayoutError, LegalizationReport, MeshInput, SummaryReport, ValidationReport, ValidationStatus,
    gpu::{
        FaceQuery, GpuReport, GridAttributes, GridBuffers, GridConfig, GridLegalizer, SetupError,
        Summarizer, Validator,
    },
};

const N: usize = 3;
const GUARD: [u32; 4] = [0xc001d00d, 19, 23, 27];
const DIRTY: u32 = 0xa5a5a5a5;

// Split the single readback at buffer boundaries. Every output has
// extra words that must survive all three submissions.
fn guarded<'a>(rest: &mut &'a [u32], len: usize) -> &'a [u32] {
    let (data, tail) = rest.split_at(len);
    let (guard, tail) = tail.split_at(GUARD.len());
    assert_eq!(guard, GUARD);
    *rest = tail;
    data
}

fn reports<R: GpuReport>(rest: &mut &[u32]) -> [R; N] {
    let bytes: &[u8] = bytemuck::cast_slice(guarded(rest, N * R::BYTES / 4));
    std::array::from_fn(|m| R::from_bytes(&bytes[m * R::BYTES..][..R::BYTES]).unwrap())
}

struct Snapshot {
    mesh: Vec<u32>,
    validation: [ValidationReport; N],
    edits: [LegalizationReport; N],
    summaries: [SummaryReport; N],
    faces: [FaceReport; N],
    geometry: Vec<u32>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (device, queue) = device();
    let quad = MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]]);
    let mut words = Batch::build(&[
        quad.with_spare(Counts {
            vertices: 2,
            edges: 3,
            faces: 6,
        }),
        MeshInput::new(0, &[]),
        quad,
    ])?
    .into_words();
    // Layout v2 allows arbitrary bases for zero-capacity attribute
    // domains. Give the empty neighbor no address in any bound array.
    let empty = HEADER_WORDS + DESC_WORDS;
    words[empty + 9..empty + 12].fill(u32::MAX);
    let imported = Batch::from_words(words.clone())?;
    let layout = BatchLayout::from_words(&words)?;
    let sizes = layout.sizes();
    let mut xy = layout.vertex_values([0i32; 2])?;
    for m in [0, 2] {
        xy.mesh_mut(m)?[..4].copy_from_slice(&[[0, 0], [2, 0], [3, 2], [0, 1]]);
    }
    let mut flags = layout.edge_values(0u32)?;
    flags.set(0, imported.mesh(0)?.edge_between(0, 2)?, 1)?;
    let points = storage(&device, "grid", xy.as_slice());
    let protected = storage(&device, "protected", flags.as_slice());
    let xyz: Vec<_> = xy
        .as_slice()
        .iter()
        .map(|&[x, y]| [x as f32, y as f32, 0., 1.])
        .collect();
    let positions = storage(&device, "positions", &xyz);
    let padded = |label, mut data: Vec<u32>| {
        data.extend(GUARD);
        storage(&device, label, &data)
    };
    let dirty = |label, count: usize| padded(label, vec![DIRTY; count]);
    let mesh = padded("mesh", words.clone());
    let claims = dirty("claims", sizes.claim_words as usize);
    let edits = dirty("edits", sizes.edit_words as usize);
    let checks = dirty("validation", N * ValidationReport::WORDS);
    let results = dirty("edit results", N * LegalizationReport::WORDS);
    let summaries = dirty("summary", N * SummaryReport::WORDS);
    let rows = dirty("face reports", N * FaceReport::WORDS);
    let geometry_words = FaceGeometry::buffer_bytes(&layout) as usize / 4;
    let geometry = dirty("geometry", geometry_words);
    let inputs = GridBuffers {
        mesh: &mesh,
        claims: &claims,
        edits: &edits,
        attributes: GridAttributes::new(&points).protected_edges(&protected),
    };
    let pipeline = GridLegalizer::new(&device, GridConfig::default().lanes(3))?;
    let short = storage(&device, "short grid", &xy.as_slice()[1..]);
    let missing = GridBuffers {
        attributes: GridAttributes::new(&short).protected_edges(&protected),
        ..inputs
    };
    assert!(matches!(
        pipeline.prepare_into(&layout, missing, &results),
        Err(SetupError::TooShort {
            resource: "points",
            ..
        })
    ));
    assert!(matches!(
        pipeline.prepare_into(&layout, inputs, &edits),
        Err(SetupError::AliasedBuffers)
    ));

    let validate = Validator::new(&device, 3)?.prepare_into(&layout, &mesh, &claims, &checks)?;
    let edit = pipeline.prepare_into(&layout, inputs, &results)?;
    let summarize = Summarizer::new(&device, 3)?.prepare_into(&layout, &mesh, &summaries)?;
    let faces =
        FaceQuery::new(&device, 3)?.prepare_into(&layout, &mesh, &positions, &geometry, &rows)?;
    let run = || {
        // Poison the neighbors' unchanged reports so skips are visible.
        // Keep the target's old reports to test overwriting real results.
        for (output, words) in [
            (&checks, ValidationReport::WORDS),
            (&results, LegalizationReport::WORDS),
            (&summaries, SummaryReport::WORDS),
            (&rows, FaceReport::WORDS),
        ] {
            queue.write_buffer(output, 0, bytemuck::cast_slice(&vec![DIRTY; 2 * words]));
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        validate.encode(&mut encoder);
        edit.encode(&mut encoder);
        summarize.encode(&mut encoder);
        faces.encode(&mut encoder);
        let words = finish(
            &device,
            &queue,
            encoder,
            &[
                &claims, &edits, &mesh, &checks, &results, &summaries, &rows, &geometry,
            ],
        );
        let mut rest = words.as_slice();
        guarded(&mut rest, sizes.claim_words as usize);
        guarded(&mut rest, sizes.edit_words as usize);
        let result = Snapshot {
            mesh: guarded(&mut rest, sizes.mesh_words as usize).to_vec(),
            validation: reports(&mut rest),
            edits: reports(&mut rest),
            summaries: reports(&mut rest),
            faces: reports(&mut rest),
            geometry: guarded(&mut rest, geometry_words).to_vec(),
        };
        assert!(rest.is_empty());
        result
    };
    let first = run();
    assert!(first.validation.iter().all(ValidationReport::valid));
    let live = Batch::from_words(first.mesh.clone())?;
    // In this packed fixture only the final mesh can change. Compare
    // both neighbors with the upload, including all spare relation slots.
    let target = layout.meshes()[2];
    let descriptor = HEADER_WORDS + 2 * DESC_WORDS;
    assert_eq!(first.mesh[..descriptor], words[..descriptor]);
    let neighbors = descriptor + DESC_WORDS..target.ev as usize;
    assert_eq!(first.mesh[neighbors.clone()], words[neighbors]);
    live.mesh(0)?.edge_between(0, 2)?;
    live.mesh(2)?.edge_between(1, 3)?;
    for (m, d) in layout.meshes().iter().enumerate() {
        let revision = u32::from(m == 2);
        let counts = Counts {
            vertices: d.vertex_count,
            edges: d.edge_count,
            faces: d.face_count,
        };
        assert!(matches!(first.edits[m], LegalizationReport::Converged(p)
            if p.flips == revision && p.revision == revision));
        assert!(matches!(first.summaries[m], SummaryReport::Ready(r)
            if r.counts == counts && r.revision == revision));
        assert_eq!(
            first.faces[m],
            FaceReport::Ready {
                revision,
                faces: counts.faces
            }
        );
        let mut areas = Vec::new();
        for f in 0..d.face_capacity {
            let start = (d.face_base + f) as usize * FaceGeometry::BYTES / 4;
            let row = &first.geometry[start..][..FaceGeometry::BYTES / 4];
            if f < counts.faces {
                let face = FaceGeometry::from_bytes(bytemuck::cast_slice(row)).unwrap();
                assert!((face.normal[2] - 1.).abs() < 1e-5);
                areas.push(face.area);
            } else {
                assert!(row.iter().all(|&word| word == DIRTY));
            }
        }
        // Equal total area for either diagonal. The two areas differ.
        areas.sort_by(f32::total_cmp);
        let expected: &[f32] = [&[1.5, 2.0][..], &[], &[1.0, 2.5]][m];
        assert_eq!(areas.len(), expected.len());
        for (a, b) in areas.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    // Inject a bad live count after setup, leaving every capacity, base
    // and scratch range unchanged. Never import untrusted ranges this way.
    let at = descriptor + 3;
    let mut damaged = first.mesh.clone();
    damaged[at] = u32::MAX;
    assert!(matches!(
        BatchLayout::from_words(&damaged),
        Err(LayoutError::BadDescriptor { mesh: 2, .. })
    ));
    let write_count =
        |value: u32| queue.write_buffer(&mesh, 4 * at as u64, bytemuck::bytes_of(&value));
    write_count(damaged[at]);
    // A refusal must leave these rows alone. Repair must replace them
    // even though the topology revision is the same as on the first run.
    let mut poisoned = first.geometry.clone();
    let start = target.face_base as usize * FaceGeometry::BYTES / 4;
    let rows = &mut poisoned[start..][..target.face_count as usize * FaceGeometry::BYTES / 4];
    rows.fill(DIRTY);
    queue.write_buffer(&geometry, 4 * start as u64, bytemuck::cast_slice(rows));
    let bad = run();
    assert_eq!(bad.validation[2].status(), ValidationStatus::Refused);
    assert_eq!(bad.edits[2], LegalizationReport::Refused(GridError::Layout));
    assert_eq!(bad.summaries[2], SummaryReport::Refused);
    assert_eq!(bad.faces[2], FaceReport::Refused);
    assert_eq!(bad.mesh, damaged);
    assert_eq!(bad.geometry, poisoned);

    write_count(first.mesh[at]);
    let repaired = run();
    assert_eq!(repaired.mesh, first.mesh);
    assert_eq!(repaired.geometry, first.geometry);
    assert!(repaired.validation[2].valid());
    assert_eq!(repaired.summaries, first.summaries);
    assert_eq!(repaired.faces, first.faces);
    assert!(
        matches!(repaired.edits[2], LegalizationReport::Converged(p) if p.flips == 0 && p.revision == 1)
    );
    for other in [&bad, &repaired] {
        assert_eq!(other.validation[..2], first.validation[..2]);
        assert_eq!(other.edits[..2], first.edits[..2]);
        assert_eq!(other.faces[..2], first.faces[..2]);
        assert_eq!(other.summaries[..2], first.summaries[..2]);
    }
    println!("Borrowed storage passed validation, refusal and recovery on the same bindings.");
    Ok(())
}
