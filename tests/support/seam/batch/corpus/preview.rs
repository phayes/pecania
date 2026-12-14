//! Coarse visibility and storage experiments with exact escalation.
use super::*;

const PACK: &str = "bench_packed_preview";
const INT: &str = "bench_integer_visibility";
const HALF: &str = "bench_half_visibility";
const AUDIT: &str = "bench_gap_audit";

#[test]
#[ignore = "strict Metal, first rejection and storage of projected cells"]
fn previews() {
    let base = &["width256", "packed_split", "path_split"][..];
    let variant = |extra: &[&'static str]| [base, extra].concat();
    let packed = variant(&[PACK]);
    let integer = variant(&[INT]);
    let half = variant(&[HALF]);
    let both = variant(&[PACK, HALF]);
    measure(
        [
            ("control", Mode::Fast, base),
            ("packed", Mode::Fast, &packed),
            ("integer", Mode::Fast, &integer),
            ("half", Mode::Fast, &half),
            ("both", Mode::Fast, &both),
            ("control", Mode::Verified, base),
            ("packed", Mode::Verified, &packed),
            ("half", Mode::Verified, &half),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, preview timing on the dense face"]
fn dense() {
    dense_variants(&[
        ("control", "width256", &[]),
        ("packed", "width256", &[PACK]),
        ("integer", "width256", &[INT]),
        ("half", "width256", &[HALF]),
        ("both", "width256", &[PACK, HALF]),
        ("turns", "width256", &["bench_path_counts"]),
        ("audit_integer", "width256", &[INT, AUDIT]),
        ("audit_half", "width256", &[HALF, AUDIT]),
    ]);
}

#[test]
#[ignore = "strict Metal, compare all coarse rejections with closed integer boxes"]
fn batches() {
    let base = ["width128", "packed_split", "path_split"];
    let variant = |features: &[&'static str]| [&base[..], features].concat();
    parallel::measure_batches(
        &[
            &base as &[&str],
            &variant(&[PACK]),
            &variant(&[INT]),
            &variant(&[HALF]),
            &variant(&[PACK, HALF]),
            &variant(&[INT, "bench_gap_check"]),
            &variant(&[HALF, "bench_gap_check"]),
        ],
        Mode::Fast,
    );
}

#[test]
#[ignore = "strict Metal, exact packed cell and coarse-gap boundaries"]
fn limits() {
    let (d, q) = test_device(&[&[HALF]]);
    for filter in [INT, HALF] {
        let src = app::shader_features(
            concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
            "flat_preview",
            &[PACK, filter, "bench_gap_check"],
        );
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(filter),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let kernel = app::Kernel::new(&d, &module, "limits", None);
        let results = app::storage(&d, "preview checks", &vec![u32::MAX; 32768]);
        let mut e = d.create_command_encoder(&Default::default());
        kernel.bind(&[(0, &results)]).encode(&mut e, 512u32);
        let words = app::finish(&d, &q, e, &[&results]);
        for (i, w) in words.iter().enumerate() {
            assert_eq!(*w, 0, "{filter} {i}");
        }
    }
}
