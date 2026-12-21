# Boolean experiments retired in December 2026

The [current measurements](boolean_performance.md) cover the public dispatches.
This record explains what was removed, what survived and which results justify revisiting a decision.
The starting tree was [9e2edb9](https://github.com/phayes/pecania/tree/9e2edb9c68b98a39a6c7b3d1c0e66fe348ac01a6).
The [historical performance log](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_performance.md)
contains the earlier trials and [the Phase 3.8 plan](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/roadmap_boolean_corefinement.md)
records their promotion criteria. Different runs changed both the controls and the workload.

## Decisions from the new comparisons

All timings here are warm medians on an Apple M1 Max with strict Metal math.
Each isolated shader variant had four warmups and 28 timed calls each with
fresh storage and a reused workspace unless indicated. The work measured
runs from the prepared operands through blocking report readback.
Timings in the GPU column cover the compute pass alone.
Compare against the controls in the same group. Small differences varied
between runs. Two changes earned promotion. They share classification on uncut
triangles and convert each transverse crossing once. The other removals
simplify the existing schedules.

| Change | Fresh ms | GPU ms | Decision |
|---|---:|---:|---|
| Control after removing the old branches | 5.63 | 4.64 | Reference for this group. |
| Remove the isolated-loop bit and its scan | 5.62 | 4.72 | Remove the redundant diagnosis. Both values allowed the same attempt. Preserve the invalid-vote and oversized-row decisions. |
| Project all rays along +Z | 5.78 | 4.90 | Cut. Keep the nearest side of the bounding box and the symbolic tie rule. |
| Precheck each source face against the other root | 5.52 | 4.63 | Cut. Workspace time increased and the traversal already does this test. |
| Pack a vertex hint into fan links | 5.58 | 4.56 | Cut. Reversed order gave 5.67 versus 5.55 ms for the control. The full key still has to be checked. |
| Cache seam and operand bits in fan links | 5.53 | 4.64 | Cut. Extra work at insertion bought no clear GPU gain. |
| Only write active fields of a split row | 5.63 | 4.69 | Cut. The extra loops cost as much as the whole-row write. |
| Cache preview coordinates in ring order | 5.59 | 4.69 | Cut. No gain on the compute pass. |
| Eight spatial bins per axis for ear blockers | 5.76 | 4.69 | Cut. Building and querying the index cost more than the avoided checks. |
| Four-wide vector blocker bounds | 5.87 | 4.67 | Cut. Fixed work across 32 positions was expensive on small rings. |
| Exclude strictly convex blockers | 5.57 | 4.62 | Cut. The extra sign tests did not pay consistently and complicate the proof for collinear chains. |
| Search tied priorities with a full mask | 5.96 | 4.69 | Cut. Keep the first matching vector and component. |
| Binary search of the priority maxima | 5.52 | 4.66 | Cut. No consistent GPU win. |
| Classify from an uncut-face representative | 5.38 | 4.50 | Keep a bounded walk with independent classification for long paths. See the repeat below. |

In a 42-sample repeat, representative sharing took 5.41 ms fresh and
4.45 ms GPU versus 5.58 and 4.67 ms. The second control also tested a
strict gap with an x translation of −3.25. Skipping disjoint trees and
grid writes reduced GPU time from 0.718 to 0.691 ms but increased fresh
time from 1.49 to 1.52 ms. The intersecting case took 5.71 ms. Cut the
shortcut. Representative sharing itself cost 1.55 ms on separated
operands. An empty set of crossings still permits containment.

### Crossing conversion and recovery costs

The control in this group includes vertex sharing. For each trial, the
indexed geometry and active donor rows matched the original on the
target. The last row is a diagnostic upper bound on the value of
removing cold code. It cannot recover a failed job.

| Variant | Fresh ms | Workspace ms | GPU ms, fresh | Decision |
|---|---:|---:|---:|---|
| Convert both endpoints in each segment | 5.47 | 5.30 | 4.43 | Control |
| Convert only departing endpoints and share the matched result | 5.22 | 4.99 | 4.33 | Promote for the direct path. Complete splits recompute from exact constraints. |
| Convert both endpoints after compacting the segments | 5.27 | 5.05 | 4.42 | Cut. The extra storage reads offset the reduction in inactive lanes. |
| Convert departing endpoints after compacting | 5.58 | 5.18 | 4.36 | Cut. Combining the two changes cost more than sharing alone. |
| Omit holes and complete recovery | 5.30 | 5.20 | 4.34 | Cut. The small saving would lose supported cases. |

With variant and schedule order reversed, 48 samples gave 5.26 ms
fresh and 4.34 ms GPU for the departing endpoint versus 5.63 and
4.50 ms for the control. Sharing requires the exact same edge and
opposing face. Do not generalize this to arbitrary coincident positions.
The [forced recovery trials](boolean_performance.md#recovery-and-batches)
include the cost of recomputing conversions.

## Ideas closed by the profile

- **Extra precision tiers.** The original direct subtraction requested
  zero full rational projected turns. Forced complete recovery requested
  six. A two-component float expansion, another expansion tier or a
  wider integer preview cannot save work in a stage with zero calls.
  Keep the certified filter and the exact integer decision. No new
  floating-point assumptions or Nibe types are required.
- **A pool of one, four or eight repair tables.** The direct subtraction
  reached neither the general arrangement nor hole triangulation and made
  zero repair calls. The proposed pool reserves 4, 16 or 32 KiB per pair
  and needs a queue and uniform handoffs. The earlier shared and device
  trials lost. There are no measured compiler spill or occupancy counters
  establishing a benefit. Close the pool proposal for this workload.
- **Captured opposites and additional edge tables.** The profile charges
  about 0.88 ms to candidate generation and 0.62 ms to the entire cut
  stage. Capturing adjacency adds work and storage for both operands.
  The existing immutable feature IDs already suffice to pair crossings.
  Keep them until a repeatable traversal saving pays the capture cost.
- **Direct sparse construction.** A sparse retained snapshot is available
  when retention matters. Reuse reduces allocation overhead, but the
  one-shot dispatch still needs space to rebuild both sides after a late
  failure. A directory that only represents surviving rows cannot serve
  this purpose. No new storage contract is justified by the latency data.
- **Constrained insertion and quality flips.** Only three of 187 touched
  rows exceeded 16 corners, the largest had 31 and none needed repair on
  the target. Keep bounded ranked clipping. A new constrained insertion
  order would need independent rational in-circle and degeneracy checks
  before using Delaunay flips. No speed claim is made for an unbuilt path.
- **Automatic repair.** A one-step overlap survived at zero tolerance.
  Explicit cleanup changed its face count and volume. Preserve the
  caller's choice of motion budget and protection. A successful Fast
  status alone cannot authorize extra motion.
- **Eager grid caching, implicit unchanged geometry and persistent
  eight-tip winners.** The [one-shot trials](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/roadmap_boolean_corefinement.md#one-shot-changes)
  found less than 0.5% aggregate change for the grid cache, a slowdown
  from 4.542 to 4.608 ms for implicit geometry and no clear win from
  maintaining maxima. Two inlined copies also exceeded Metal's stack.
  Keep the compact arena, explicit positions and a single call site.

## Removed switches and their production counterparts

The table accounts for all 201 distinct `bench_` names in the former
WESL sources and fixtures. Each name omits that common prefix. Timing
hooks, audit counters and injected failures are grouped with the idea
they exercised. They were never 201 independent timing comparisons.

For seam evidence see the [insertion trials](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_rounds.md),
[whole loops](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_whole.md),
[per-strip choices](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_strips.md),
[shared verification](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_shared.md)
and [corpus results](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_corpus.md).
The [failed-face study](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_retile.md)
and [direct construction study](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_boundary_selection.md)
cover triangulation and the earlier promotion.

| Family | Removed controls | Evidence and retained behavior |
|---|---|---|
| Candidate search | `walk_stack` `walk_8` `walk_16` `walk_32` `walk_audit` `walk_empty` `walk_overflow` `walk_replay` `walk_required` `walk_small` | A 16-slot pending-sibling stack avoided replay on the target but slowed the fused call. The staged benefit did not repeat. Keep the bounded short-walk output cache and the ordinary cursor. |
| Intersection construction | `cross_table` `keep_planes` `general_events` `strict_only` `survivors` | Sharing strict edge tests saved little outside the cut stage. A separate strict-only pipeline still needs coplanar, endpoint and unresolved handling. Keep both directed passes and the exact fallback. |
| Rounding and interpolation | `cache_audit` `cache_projection` `cache_rounding` `long_division` `poor_estimate` `round_corrections` | Extra conversion caches did not improve the complete operation consistently. Keep the direct path's shared endpoint rounding, per-corner interpolation and exact quotient correction. |
| Local integer span | `narrow` `narrow19` `narrow_guard` `narrow_pair` `narrow_stats` `segment_contacts` | Keep the proven local span guard where selected by production contact verification. Other thresholds, guard-only runs and the older segment decomposition have no separate deployment case. |
| Cut enumeration | `face_bands` `force_band_layout` `band_ballot` `band_count` `linear_scan` `width_hint` `insertion_order` `linear_keys` | The active face bitmap, fine candidate ranges and indexed key lookup shipped. More scheduling by face count or range lost to the ordinary split or competed for the same bitmap. |
| Split profiling | `split_cost` `ranked_cost` `split_subset` `split_trace` `path_counts` `paths_trace` `paths_only` `thin_trace` `child_audit` `first_only` | These controls time subsets or skip work. They cannot replace a construction that handles all input rows. Keep full construction as the control. |
| Turn filters | `exact_turns` `fine_audit` `fine_turns` `mixed_turns` `short_turns` `turn_audit` `count_zeros` `packed_preview` `half_visibility` `integer_visibility` `gap_check` `gap_audit` | Packing cells halved preview bytes but added conversion. A finer or scaled determinant tier failed to improve normal calls consistently. Keep 15-bit certification with exact fallback and the existing fine grid on overflow pages. |
| Visibility and chords | `chord_capture` `all_diagonals` `full_visibility` `break` `queue` `sign_audit` `shared_branches` `shared_force` `shared_trace` | A replay of 596 diagonals took 1.026 ms inline versus 1.421 ms with a separate exact queue. It omitted face work and repair. Keep uncertain tests inline. |
| Ear selection | `cell_ears` `first_ear` `ear_both` `ear_retry` `ear_exhaust` `ear_witness` `four_finish` `four_scores` `four_fault` `four_audit` `lex_split` | Keep ranked ears, both diagonals for quads, the deterministic tie rule and the public lexicographic option. The retired variants either replaced a safety net or measured intermediate choices with no repeatable end-to-end win. |
| Edge ordering | `edge_lists` `edge_audit` `edge_fault` `edge_retry_fault` | Separate per-edge lists and cached rounding added branching. Keep the common boundary order and exact tie resolution. |
| Repair and retessellation | `retile` `retile_tiny` `retile_undo` `full_repair` `repair_capture` `old_graph` | The more complete search repaired seven individual faces without rescuing a placement. Keep bounded flips, the general arrangement and the separate direct-path repair. |
| Private repair index | `trial_index` `index_audit` `force_index` `half_links` `membership` `native_links` `packed_ids` `packed_links` `word_links` | Narrow records saved logical bytes. Neither packed records nor incidence scans reliably improved the whole call. Keep the private word table. |
| Shared and device tables | `device_table` `table_borrow` `table_force` `table_general` `table_single` `table_striped` `table_trace` `owner_audit` `owner_table` `shared_masks` | Private lookup won the shared-owner replays. A complete device table added 1 MiB per 256-lane pair without a clear win. Borrowed rows had mixed results. |
| Subgroup scheduling | `team_ears` `team_claim` `team_medium` `team_one` `team_retry` `team_rounds` `team_small` `team_trace` `team_wrong` | Dynamic assignment lost all 34 ordinary full-split batch comparisons. It also failed strict uniformity validation. Keep lane-owned small rings and the specialized, bounded oversized-ring path. |
| Verification and witnesses | `contact_limits` `contact_reuse` `counts_only` `corner_scan` `directed_contact` `floor` `fragment_probe` `fragment_trace` `full_partner` `legacy_index_budget` `link_limits` `links` `piece_prefix` `proof_probe` | Count-only and link-only controls cannot certify contact freedom. Keep explicit Fast, Verified, the active spatial index, certified unchanged-contact reuse and exhaustive recovery. Retire the row-prefix trial and the separate schedule overrides. |
| Incident heads | `packed_heads` `head_probe` | The smaller unpacked heads saved the same workgroup bytes without packing overhead. Keep compact link heads. |
| Crossing reservations | `group_counts` `group_disabled` `group_empty` `group_lost` `group_mixed` `group_probe` `group_reject` `group_requests` `group_single` | Subgroup ballots reduced atomics but slowed Fast and Verified. Keep individual reservations and inline exact checks when the queue fills. |
| Component classification | `dense_labels` `full_ray` `serial_rays` `seed_audit` `seed_conflict` `seed_counts` `seed_inline` `seed_touch` `seeds` `unseeded` | Keep live-piece contraction and cooperative rays for a reusable split. Seam votes gave small savings and could change numerical refusals. Direct sharing across untouched faces has a separate geometric justification. |
| Indexing | `chain_index` `direct_index` `index_collision` `probe_retry` `short_index` | The bounded open table already handles the common case. Keep the full-key chain fallback on exhaustion. Extra direct-index ranges depend on sparse IDs and compete with scratch. |
| Single-selection cell construction | `cells` `direct_cells` `gap_labels` `no_queries` `no_tests` `one_frame` `one_marks` `one_seams` `one_fault` `one_fans` `row_sides` `row_sizes` `short_clearance` `fan_fault` `fan_pinch` | Selected boundary construction superseded the cell schedule. Keep exact seam order, final link cycles and failure handling. No unvalidated output or intermediate classification is published. |
| Recovery and diagnostics | `force_recovery` `mixed_recovery` `recovery_control` `route_count` `route_edges` `route_events` `stream_recovery` | Forced routes belong in isolated comparisons. Always rebuild an unsupported selection once from the same cuts. A ring without an original edge can be an island, so its presence cannot justify early rejection. |
| Caller scratch and retention | `arena_caller` `arena_one` `retained_check` | Keep shared scratch, the caller-owned API and sparse retained pairs. Remove the duplicate caller instrumentation and the special readback entry point. Repeated calls require a uniform loop on the tested Metal compiler. |
| Matching policy | `band` `boundary` `curve` `global` `inner` `keep_fraction` `match_trace` `narrow_snap` `no_bridge` `no_ring` `no_turn` `reach` `ring_probe` `single` `static_band` `strip` `strip_one` `strip_trace` | Broader discovery and a consistent choice per contact strip covered the gains from competing whole-loop proposals. Retain the public per-strip matcher, motion and protection checks and complete fallback. |
| Matching rounds | `rounds` | Direct insertion handled the same three- and seven-sample fixtures as repeated subdivision. Measure each point in the original bracket once and keep the existing monotonicity check. |
| Partial welding | `loops` `shared` | Partial proposals helped selected pockets, but ordinary cuts in mixed batches and a second pass on failed verification consumed the savings. No partial weld was accepted in the original 134 intersecting corpus placements. Keep complete welds only. |

### Checking the retained seam matcher

Replayed the [dyadic slab and cutter](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/tests/support/seam/fixture.rs)
with eight intervals per side and five wall levels. On every fourth
seam interval, added zero, three or seven evenly spaced points to the
slab. With a 0.1 motion budget the public matcher inserted 0, 24 and 56
counterparts respectively, both without attributes and with compatible
attributes. The maximum displacement was 0.088389 or less. Distinct
attribute groups per face returned `Protected`. Reducing the budget to
0.01 returned `Incomplete`. In both cases the resulting active positions,
indices and origins matched the exact control. All 15 results passed
the seven output checks and had signed volume 11.537109375.

### Caller changes

The Rust Boolean options and report layouts are unchanged. For custom
WESL callers, remove the retired feature names above. Use
`boolean::verify::verify` in place of `verify_scheduled`. Calls to
`verify_faces` no longer take the two scheduling booleans. Omit pipeline
overrides 1002 (`STRIPED`) and 1003 (`EARLY_BOXES`) for
`kernels::boolean::verify`. Both former defaults are always enabled. Use the
mesh status and live counts to inspect results. The reserved word on a
split face is private and no longer marks the selected construction path.
