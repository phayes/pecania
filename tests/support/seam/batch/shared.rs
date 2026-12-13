//! First try ordinary full cuts and residual cuts together. Only a
//! rejected partial may activate the second cut / split / verify pass.
use super::super::benchmark;
use super::{
    Attempt, Lab, PairReport, PairStatus, R, RefinementReport, Row, S, Schedule, SeamPair,
    SeamStatus, app, rounds, wgpu,
};
use crate::trials::Operands;

pub(super) struct Passes {
    filter: app::Kernel,
    merge: app::Kernel,
    commit: app::Kernel,
    restore: app::Kernel,
}
impl Passes {
    pub(super) fn new(d: &wgpu::Device) -> Self {
        let kernel = |name| rounds::loop_kernel(d, name, &["bench_shared"]);
        Self {
            filter: kernel("seam_filter"),
            merge: kernel("seam_merge"),
            commit: kernel("seam_commit"),
            restore: kernel("seam_restore"),
        }
    }
}

pub(super) struct Shared<'a> {
    passes: &'a Passes,
    jobs: u32,
    header: wgpu::Buffer,
    ids: wgpu::Buffer,
    cuts: wgpu::Buffer,
    verified: wgpu::Buffer,
    retry: wgpu::Buffer,
}
impl<'a> Shared<'a> {
    pub(super) fn new(lab: &Lab, jobs: u32, candidates: u32, passes: &'a Passes) -> Self {
        let reserve = |label, stride: u64| {
            lab.d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: u64::from(jobs) * stride,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        Self {
            passes,
            jobs,
            header: reserve("original headers", 64),
            ids: reserve("original candidates", u64::from(candidates) * 8),
            cuts: reserve("first cut reports", 64),
            verified: reserve("first verifier reports", 64),
            retry: reserve("retry cut reports", 64),
        }
    }

    pub(super) fn encode(&self, e: &mut wgpu::CommandEncoder, plan: &SeamPair) {
        let copy = |e: &mut wgpu::CommandEncoder, src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            assert_eq!(src.size(), dst.size());
            e.copy_buffer_to_buffer(src, 0, dst, 0, src.size());
        };
        let jobs = self.jobs;
        let kernels = self.passes;
        let reports = plan.reports();
        assert_eq!(reports.size(), self.header.size());
        plan.benchmark_shared(e, |e, cuts, split, workspace| {
            // Zip is finished. Borrow the dead seam workspace for the
            // compact proposed rows, leaving welded output slots intact.
            let faces = split.faces();
            assert_eq!(
                workspace.size(),
                672 * (faces.size() / super::Refinement::FACE_BYTES)
            );
            assert!(workspace.size() <= u64::from(u32::MAX));
            cuts.benchmark_residual(e, |e, header, ids| {
                copy(e, header, &self.header);
                copy(e, ids, &self.ids);
                kernels
                    .filter
                    .bind(&[
                        (0, &self.header),
                        (1, &self.ids),
                        (2, reports),
                        (3, faces),
                        (4, header),
                        (5, ids),
                        (6, workspace),
                    ])
                    .dispatch(&mut benchmark::pass(e, "seam_filter"), jobs);
            });
            let prior = split.benchmark_split(e);
            kernels
                .merge
                .bind(&[(0, reports), (1, workspace), (2, prior), (3, faces)])
                .dispatch(&mut benchmark::pass(e, "seam_merge"), jobs);
            split.benchmark_verify(e);

            // Masking still writes reports. Keep the first verdict apart
            // and retain candidate counts for the untimed routing audit.
            copy(e, cuts.reports(), &self.cuts);
            copy(e, split.reports(), &self.verified);
            cuts.benchmark_residual(e, |e, header, ids| {
                kernels
                    .commit
                    .bind(&[
                        (0, header),
                        (1, reports),
                        (2, faces),
                        (3, &self.header),
                        (4, &self.verified),
                        (5, &self.ids),
                        (6, ids),
                    ])
                    .dispatch(&mut benchmark::pass(e, "seam_commit"), jobs);
            });
            split.encode(e);
            copy(e, cuts.reports(), &self.retry);
            kernels
                .restore
                .bind(&[(0, reports), (1, &self.verified), (2, split.reports())])
                .dispatch(&mut benchmark::pass(e, "seam_restore"), jobs);
        });
    }
}

impl Shared<'_> {
    pub(super) fn diagnostics(&self, lab: &Lab) -> Vec<(PairReport, RefinementReport, PairReport)> {
        let e = lab.d.create_command_encoder(&Default::default());
        let raw = app::finish(
            &lab.d,
            &lab.q,
            e,
            &[&self.cuts, &self.verified, &self.retry],
        );
        let n = self.jobs as usize;
        (0..n)
            .map(|i| {
                let at = |k: usize| bytemuck::cast_slice::<u32, u8>(&raw[16 * (k * n + i)..][..16]);
                (
                    PairReport::from_bytes(at(0)).unwrap(),
                    RefinementReport::from_bytes(at(1)).unwrap(),
                    PairReport::from_bytes(at(2)).unwrap(),
                )
            })
            .collect()
    }
}

impl Attempt<'_> {
    // Compare both routes to the separate residual schedule. Raw cut
    // reports identify the jobs that actually entered the second pass.
    pub(super) fn check_shared(
        &self,
        lab: &Lab,
        src: &Operands,
        rows: &[Row],
        separate: &[(PairReport, RefinementReport)],
    ) -> u64 {
        let mut failed_checks = 0;
        let Schedule::Shared(work) = &self.extra else {
            unreachable!()
        };
        let diagnostics = work.diagnostics(lab);
        assert_eq!(rows.len(), work.jobs as usize);
        assert_eq!(rows.len(), separate.len());
        for (i, (row, (c, v))) in rows.iter().zip(separate).enumerate() {
            let (first, mut verdict, retry) = diagnostics[i];
            for r in [first, retry] {
                assert_eq!(r.job, row.output.job);
                assert_eq!(
                    (r.base, r.capacity),
                    (i as u32 * src.candidates, src.candidates)
                );
            }
            assert_eq!(verdict.job, row.output.job);
            assert_eq!(
                (verdict.base, verdict.capacity),
                (i as u32 * src.slots, src.slots)
            );
            if v.status == R::NoPair {
                // For a full weld the first cut was masked. Otherwise
                // the first verdict must already be the exact fallback.
                assert_eq!(retry.status, PairStatus::Resource);
                verdict.base = 0;
                assert_eq!(verdict, row.fallback);
                if row.seam.status == SeamStatus::Matched {
                    assert_eq!(first.status, PairStatus::Resource);
                } else if row.fallback.status == R::Verified {
                    assert_eq!(
                        (first.status, first.count),
                        (PairStatus::Intersections, row.seam.candidates)
                    );
                }
            } else {
                assert_eq!(first, *c);
                assert_eq!(verdict.status, v.status);
                if v.status == R::Verified {
                    assert_eq!(verdict, *v);
                    assert_eq!(retry.status, PairStatus::Resource);
                } else {
                    // A failing verifier can stop early. Use the measured
                    // count for this schedule instead of assuming equality.
                    failed_checks += u64::from(verdict.checks);
                    assert_eq!(verdict.failure, v.failure);
                    assert_eq!(verdict.second, v.second);
                    assert_eq!(
                        (retry.status, retry.count),
                        (PairStatus::Intersections, row.seam.candidates)
                    );
                    assert_eq!(row.fallback.status, R::Verified);
                }
            }
        }
        failed_checks
    }
}

// Compare only live data. Capacity padding, dead rows and unused slots
// can contain different bytes after a retry or a reordered batch.
pub(super) fn compare_rows(lab: &Lab, a: &SeamPair, b: &SeamPair, rows: &[Row]) {
    let read = |p: &SeamPair| {
        let e = lab.d.create_command_encoder(&Default::default());
        app::finish(&lab.d, &lab.q, e, &[p.pair().faces(), p.pair().links()])
    };
    let left = read(a);
    let right = read(b);
    let n = a.pair().faces().size() as usize / 4;
    assert_eq!(left.len(), right.len());
    for (i, row) in rows.iter().enumerate() {
        if row.output.status != S::Valid {
            continue;
        }
        let base = i * row.labels.capacity as usize;
        let mut pieces = 0;
        for j in 0..row.labels.faces.iter().sum::<u32>() as usize {
            let offset = 368 * (base + j);
            let x = &left[offset..][..368];
            let y = &right[offset..][..368];
            assert_eq!(x[365], y[365], "piece count {i} {j}");
            if x[365] == 0 {
                continue;
            }
            assert_eq!(x[364..367], y[364..367], "header {i} {j}");
            let corners = 8 * x[364] as usize;
            let words = 4 * x[365] as usize;
            pieces += x[365];
            assert_eq!(x[..corners], y[..corners], "corners {i} {j}");
            assert_eq!(x[192..][..words], y[192..][..words], "pieces {i} {j}");
            let link = n + 172 * (base + j);
            assert_eq!(
                left[link..][..words],
                right[link..][..words],
                "links {i} {j}"
            );
        }
        assert_eq!(pieces, row.labels.pieces);
    }
}
