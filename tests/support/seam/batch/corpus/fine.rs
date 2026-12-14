//! Compare 15-bit and pre-shift grids with the same path walker and repairs.
use super::*;

const FINE: &str = "bench_fine_turns";
const BOTH: &str = "bench_mixed_turns";
const AUDIT: &str = "bench_fine_audit";
const COUNTS: &str = "bench_path_counts";

#[test]
#[ignore = "strict Metal, orientation precision against the whole pipeline"]
fn compare() {
    let base = &["width256", "packed_split", "path_split"][..];
    let variant = |extra: &[&'static str]| [base, extra].concat();
    let fine = variant(&[FINE]);
    let both = variant(&[BOTH]);
    measure(
        [
            ("control", Mode::Fast, base),
            ("fine", Mode::Fast, &fine),
            ("both", Mode::Fast, &both),
            ("control", Mode::Verified, base),
            ("fine", Mode::Verified, &fine),
            ("both", Mode::Verified, &both),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, uncertainty and timings on the dense face"]
fn dense() {
    dense_variants(&[
        ("control", "width256", &[]),
        ("fine", "width256", &[FINE]),
        ("both", "width256", &[BOTH]),
        ("control_calls", "width256", &[COUNTS]),
        ("fine_calls", "width256", &[COUNTS, FINE]),
        ("both_calls", "width256", &[COUNTS, BOTH]),
    ]);
}

#[test]
#[ignore = "strict Metal, recompute every filtered sign from the rational triple"]
fn batches() {
    let base = ["width128", "packed_split", "path_split"];
    let variant = |features: &[&'static str]| [&base[..], features].concat();
    parallel::measure_batches(
        &[
            &base as &[&str],
            &variant(&[FINE]),
            &variant(&[BOTH]),
            &variant(&[FINE, AUDIT]),
            &variant(&[BOTH, AUDIT]),
        ],
        Mode::Fast,
    );
}
