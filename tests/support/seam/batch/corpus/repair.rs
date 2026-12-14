//! Compare alternate repair indexes at identical widths. The paths-only
//! control drops the full sign table and refuses other cut types.
use super::*;

const MASKS: &str = "bench_membership";
const IDS: &str = "bench_packed_ids";
const LINKS: &str = "bench_packed_links";
const NATIVE: &str = "bench_native_links";
const HALF: &str = "bench_half_links";
const TRIAL: &str = "bench_trial_index";
const ONLY: &str = "bench_paths_only";
const AUDIT: &str = "bench_index_audit";

// Only the pinned Naga fork understands wgpu_int16. Preserve the
// linked module, specializing exactly the marked scalar alias.
pub(super) fn specialize(mut source: String, flags: &[&str]) -> String {
    if flags.contains(&TRIAL) {
        let names = [MASKS, IDS, LINKS, NATIVE, HALF, "bench_word_links"];
        assert_eq!(
            names.iter().filter(|f| flags.contains(f)).count(),
            1,
            "{flags:?}"
        );
    }
    if flags.contains(&NATIVE) {
        let mut aliases = source
            .lines()
            .filter(|s| s.trim_start().starts_with("alias ") && s.contains("NativeRepairWord"));
        let alias = aliases.next().expect("missing WESL repair alias");
        assert!(
            aliases.next().is_none() && alias.trim_end().ends_with("u32;"),
            "{alias}"
        );
        let native = alias.replace("u32;", "u16;");
        source = format!("enable wgpu_int16;\n{}", source.replacen(alias, &native, 1));
    }
    source
}

#[test]
#[ignore = "strict Metal, trial incidence tables and full graph"]
fn layouts() {
    let base = &["width256", "packed_split", "path_split"][..];
    let variant = |name| [base, &[TRIAL, name]].concat();
    let masks = variant(MASKS);
    let ids = variant(IDS);
    let links = variant(LINKS);
    let native = variant(NATIVE);
    let half = variant(HALF);
    measure(
        [
            ("original", Mode::Fast, base),
            ("masks", Mode::Fast, &masks),
            ("ids", Mode::Fast, &ids),
            ("packed", Mode::Fast, &links),
            ("native", Mode::Fast, &native),
            ("half", Mode::Fast, &half),
            ("original", Mode::Verified, base),
            ("masks", Mode::Verified, &masks),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, trial indexes on the single dense face"]
fn dense() {
    dense_variants(&[
        ("control", "width256", &[]),
        ("masks", "width256", &[TRIAL, MASKS]),
        ("paths", "width256", &[ONLY]),
        ("paths_masks", "width256", &[TRIAL, MASKS, ONLY]),
        ("paths_ids", "width256", &[TRIAL, IDS, ONLY]),
        ("paths_packed", "width256", &[TRIAL, LINKS, ONLY]),
        ("paths_native", "width256", &[TRIAL, NATIVE, ONLY]),
        ("paths_half", "width256", &[TRIAL, HALF, ONLY]),
    ]);
}

#[test]
#[ignore = "strict Metal, compare every incidence entry after each flip"]
fn audit_indexes() {
    dense_variants(&[
        ("control", "width256", &[]),
        ("masks", "width256", &[TRIAL, MASKS, AUDIT]),
        ("ids", "width256", &[TRIAL, IDS, AUDIT]),
        ("packed", "width256", &[TRIAL, LINKS, AUDIT]),
        ("native", "width256", &[TRIAL, NATIVE, AUDIT]),
        ("half", "width256", &[TRIAL, HALF, AUDIT]),
        (
            "force_masks",
            "width256",
            &[TRIAL, MASKS, "bench_force_index"],
        ),
        ("force_ids", "width256", &[TRIAL, IDS, "bench_force_index"]),
    ]);
}

#[test]
#[ignore = "strict Metal, trial repair index reports and live rows"]
fn batches() {
    let base = ["width128", "packed_split", "path_split", TRIAL];
    let variant = |name| [&base[..], &[name]].concat();
    parallel::measure_batches(
        &[
            &[] as &[&str],
            &variant(MASKS),
            &variant(IDS),
            &variant(LINKS),
            &variant(NATIVE),
            &variant(HALF),
        ],
        Mode::Fast,
    );
}

#[test]
#[ignore = "strict Metal, packing limits, replacements, and broken incidence"]
fn access() {
    let (d, q) = test_device(&[&[NATIVE, HALF]]);
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        for name in [MASKS, IDS, LINKS, NATIVE, HALF] {
            let mut flags = vec![TRIAL, name];
            if layout == SplitLayout::Wide {
                flags.push("wide_split");
            }
            let src = app::shader_features(
                concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
                "flat_repair",
                &flags,
            );
            let src = specialize(src, &flags);
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let kernel = app::Kernel::new(&d, &module, "check", None);
            let results = app::storage(
                &d,
                "access checks",
                &vec![u32::MAX; layout.pieces() as usize],
            );
            let mut e = d.create_command_encoder(&Default::default());
            kernel.bind(&[(0, &results)]).encode(&mut e, 1u32);
            let data = app::finish(&d, &q, e, &[&results]);
            for (i, r) in data.iter().enumerate() {
                assert_eq!(*r, 0, "{layout:?} {name} piece {i}");
            }
        }
    }
}

// Differential microbenchmark. No synthetic schedule authorizes geometry.
#[test]
#[ignore = "strict Metal, private index access cost on 53 real children"]
fn access_times() {
    use super::super::super::super::super::fragment::sample;
    let row = dense_variants(&[("original", "width256", &[])]);
    if row.is_empty() {
        return;
    }
    let layout = SplitLayout::Wide;
    let n = row[row.len() - 3];
    assert_eq!(n, 53);
    let start = layout.corners() as usize * 8;
    let mut rows = vec![n, 0u32, 16, 0];
    rows.extend_from_slice(&row[start..start + 4 * n as usize]);
    let lab = fusion::device_with(wgpu::Features::SHADER_F16 | wgpu::Features::SHADER_I16);
    let (d, q) = (&lab.d, &lab.q);
    let timer = Timer::new(d);
    let triangles = app::storage(d, "dense rows", &rows);
    let result = app::storage(d, "index checksums", &[0u32; 32]);
    let passes = ["bench_word_links", MASKS, IDS, LINKS, NATIVE, HALF].map(|name| {
        let flags = [TRIAL, name, "wide_split"];
        let code = app::shader_features(
            concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
            "flat_repair",
            &flags,
        );
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl(specialize(code, &flags).into()),
        });
        let kernel = app::Kernel::new(d, &module, "replay", None);
        (name, kernel.bind(&[(0, &result), (1, &triangles)]))
    });
    let mut expected: [Option<Vec<u32>>; 4] = Default::default();
    for round in 0..20 {
        for j in 0..passes.len() {
            let k = (j + round) % passes.len();
            let (name, pass) = &passes[if round < 10 { k } else { passes.len() - 1 - k }];
            for offset in 0..4 {
                let mode = (offset + round) % 4;
                q.write_buffer(&triangles, 4, bytemuck::bytes_of(&(mode as u32)));
                let (ms, hash) = sample(&lab, &timer, pass, &[&result]);
                assert_eq!(
                    expected[mode].get_or_insert_with(|| hash.clone()),
                    &hash,
                    "{name} {mode}"
                );
                if round % 10 >= 2 {
                    println!("ACCESS,{name},{mode},{round},{ms:.6}");
                }
            }
        }
    }
}
