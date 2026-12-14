//! Optional independent checks for indexed results from native drivers.
//! Input sizes, coordinates and face order must match the corpus exactly.
//! All operations on the exported surfaces start from their f32 positions.
use super::*;

// Export the same placed operands used for prepared_totals, without a
// second implementation of corpus placement in external drivers.
#[test]
#[ignore = "opt-in research fixtures for native benchmarks"]
fn prepared_inputs() {
    use std::io::{BufWriter, Write};
    let Some(root) = std::env::var_os("MOPMESH_BOOLEAN_EXPORTS") else {
        return;
    };
    let Some((_, pair)) = inputs() else {
        return;
    };
    let base = Path::new(&root).join("bunny-teapot-x");
    std::fs::create_dir_all(&base).unwrap();
    for (name, shape) in ["a.off", "b.off"].into_iter().zip(pair) {
        let path = base.join(name);
        let mut out = BufWriter::new(std::fs::File::create_new(&path).unwrap());
        writeln!(out, "OFF\n{} {} 0", shape.xyz.len(), shape.faces.len()).unwrap();
        for [x, y, z, _] in shape.xyz {
            writeln!(out, "{x:.17} {y:.17} {z:.17}").unwrap();
        }
        for [a, b, c] in shape.faces {
            writeln!(out, "3 {a} {b} {c}").unwrap();
        }
        out.flush().unwrap();
    }
}

fn off(path: &Path) -> Shape {
    let text = std::fs::read_to_string(path).unwrap();
    let mut fields = text.split_whitespace();
    assert_eq!(fields.next(), Some("OFF"));
    let nv = fields.next().unwrap().parse::<u32>().unwrap();
    let nf = fields.next().unwrap().parse::<u32>().unwrap();
    let _edges = fields.next().unwrap().parse::<u32>().unwrap();
    assert!(nv <= 65536 && nf <= 65536, "{path:?}");
    let xyz = (0..nv)
        .map(|_| {
            let point: [f32; 3] = std::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
            assert!(point.into_iter().all(f32::is_finite));
            [point[0], point[1], point[2], 1.]
        })
        .collect();
    let faces = (0..nf)
        .map(|_| {
            assert_eq!(fields.next(), Some("3"));
            std::array::from_fn(|_| {
                let index = fields.next().unwrap().parse().unwrap();
                assert!(index < nv);
                index
            })
        })
        .collect();
    assert!(fields.next().is_none());
    Shape { xyz, faces }
}

fn check(lab: &Lab, shapes: &[Shape]) -> Vec<MeshCheckReport> {
    let a = Arrays::resident(lab, shapes);
    let mesh = lab
        .runtime
        .indexed_mesh(&a.points, &a.ids, &a.counts, a.slots, a.vertices, a.faces)
        .unwrap();
    let checks = mesh.validate(Checks::ALL).unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    checks.encode(&mut e);
    app::finish(&lab.d, &lab.q, e, &[checks.reports()])
        .as_chunks::<26>()
        .0
        .iter()
        .map(|row| MeshCheckReport::from_bytes(bytemuck::cast_slice(row)).unwrap())
        .collect()
}

#[test]
#[ignore = "strict Metal and independent geometry audits of native f32 exports"]
fn native_outputs() {
    use super::super::super::super::differences::corpus_cases;
    let Some(dir) = std::env::var_os("MOPMESH_BOOLEAN_EXPORTS") else {
        return;
    };
    let Some((lab, _)) = inputs() else {
        return;
    };
    let only = std::env::var("MOPMESH_EXPORT_CASE").ok();
    let engines: &[&str] = match std::env::var("MOPMESH_EXPORT_ENGINE").as_deref() {
        Ok("boolmesh") => &["boolmesh"],
        Err(std::env::VarError::NotPresent) => &[
            "epick-four",
            "epeck-four",
            "m-four",
            "m-fourIDs",
            "t",
            "t-graph",
        ],
        _ => panic!("expected MOPMESH_EXPORT_ENGINE=boolmesh or unset"),
    };
    let mut visited = 0;
    let mut expected = 0;
    let mut found = 0;
    for (tag, pair, _) in corpus_cases() {
        let stem = tag.replace(",3,", "-").replace(',', "-");
        if only.as_ref().is_some_and(|key| *key != stem) {
            continue;
        }
        visited += 1;
        let base = Path::new(&dir).join(&stem);
        for (file, actual) in ["a.off", "b.off"].into_iter().zip(&pair) {
            let source = off(&base.join(file));
            assert!(
                source.xyz == actual.xyz && source.faces == actual.faces,
                "input mismatch {tag} {file}"
            );
        }
        for engine in engines {
            let mut meshes = Vec::new();
            let mut operations = Vec::new();
            for (op, name) in
                OPS.into_iter()
                    .zip(["difference", "intersection", "union", "reverse"])
            {
                expected += 1;
                let path = base.join(format!("{engine}-{name}.off"));
                if !path.exists() {
                    println!("NATIVE_MISSING,{stem},{engine},{op:?}");
                    continue;
                }
                let mesh = off(&path);
                if mesh.faces.is_empty() {
                    println!("NATIVE_EMPTY,{stem},{engine},{op:?}");
                    continue;
                }
                meshes.push(mesh);
                operations.push(op);
            }
            if meshes.is_empty() {
                continue;
            }
            let reports = check(&lab, &meshes);
            assert_eq!(reports.len(), meshes.len());
            for ((mesh, op), report) in meshes.iter().zip(operations).zip(reports) {
                let audit = sat::audit::audit(&pair[0], &pair[1], mesh, op).unwrap();
                assert_eq!(report.vertices as usize, mesh.xyz.len());
                assert_eq!(report.faces as usize, mesh.faces.len());
                let (f, g) = audit
                    .contact
                    .map_or((-1, -1), |(f, g)| (f as i32, g as i32));
                println!(
                    "NATIVE,{stem},{engine},{op:?},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                    report.vertices,
                    report.faces,
                    report.failed.bits(),
                    report.unresolved.bits(),
                    audit.topology,
                    audit.flat,
                    audit.thin,
                    audit.altitude_ratio,
                    f,
                    g,
                    audit.embedded(),
                    audit.probes,
                    audit.missed,
                    audit.near_probes,
                    audit.near_missed,
                    audit.ambiguous,
                    report.witness(Checks::QUALITY).unwrap_or(u32::MAX),
                    report.min_altitude_ratio.unwrap_or(-1.)
                );
                if *engine == "boolmesh" && stem == "bunny-teapot-x" {
                    assert_eq!(report.passed(), Checks::ALL);
                    assert!(audit.agrees_at_far_samples(), "{audit:?}");
                }
                found += 1;
            }
        }
    }
    assert!(visited != 0 && found != 0);
    println!("NATIVE_TOTAL,{visited},{found},{expected}");
    if engines == ["boolmesh"] {
        assert_eq!(found, expected, "missing or empty BoolMesh outputs");
    }
}
