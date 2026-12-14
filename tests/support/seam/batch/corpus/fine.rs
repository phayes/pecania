//! Compare 15-bit and pre-shift grids with the same path walker and repairs.
use super::*;

const SHORT: &str = "bench_short_turns";
const ZEROS: &str = "bench_count_zeros";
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
    let short = variant(&[SHORT]);
    measure(
        [
            ("control", Mode::Fast, base),
            ("fine", Mode::Fast, &fine),
            ("both", Mode::Fast, &both),
            ("short", Mode::Fast, &short),
            ("control", Mode::Verified, base),
            ("fine", Mode::Verified, &fine),
            ("both", Mode::Verified, &both),
            ("short", Mode::Verified, &short),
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
        ("zeros", "width256", &[COUNTS, ZEROS]),
        ("short", "width256", &[SHORT]),
        ("remaining", "width256", &[COUNTS, ZEROS, SHORT]),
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
            &variant(&[SHORT]),
            &variant(&[SHORT, AUDIT]),
        ],
        Mode::Fast,
    );
}

#[test]
#[ignore = "strict Metal, large single jobs at fixed width across all placements"]
fn single_jobs() {
    use super::super::super::differences::corpus_cases;
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let (d, q) = test_device(&[]);
    let timer = Timer::new(&d);
    let cases = corpus_cases();
    let jobs = [PairJob::new(0, 1, 1, 1)];
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        let flags = &["width256", "packed_split", "path_split"][..];
        let labs = [flags.to_vec(), [flags, &[SHORT]].concat()].map(|f| Lab {
            runtime: control(&d, layout, Mode::Fast, &f),
            d: d.clone(),
            q: q.clone(),
        });
        for (id, (tag, shapes, cap)) in cases.iter().enumerate() {
            let inputs = labs.each_ref().map(|lab| {
                let mut src = prepare(lab, shapes, &jobs);
                src.candidates = *cap;
                src
            });
            let records: [_; 2] = std::array::from_fn(|i| {
                parallel::batch(&labs[i], &timer, &inputs[i], &jobs, layout, true).1
            });
            assert!(records[0] == records[1], "{tag} {layout:?} live rows");
            for round in 0..4 {
                for j in 0..2 {
                    let i = (id + round + j) % 2;
                    let (sample, terminal) =
                        parallel::batch(&labs[i], &timer, &inputs[i], &jobs, layout, false);
                    assert_eq!(terminal, records[0][..16], "{tag} {layout:?} trial {round}");
                    println!(
                        "SINGLE,{layout:?},{id},{round},{i},{},{:.6},{:.6},{tag}",
                        inputs[i].slots, sample.wall, sample.split
                    );
                }
            }
        }
    }
}
