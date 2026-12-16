// Application-owned analysis. One group per mesh, mesh_read_only,
// and at least WORKGROUP_SIZE free ordinary scratch words.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import pecania::workgroup::layout::mesh_desc_checked_rows;
import pecania::workgroup::positions::{VertexReport, POSITIONS_READY};
import pecania::workgroup::analysis::{
    AnalysisReport, analyze_mesh, analysis_matches, frozen_locks_ready,
    begin_analysis, measure_faces, classify_vertex, finish_analysis,
};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> source: array<vec4f>;
@group(0) @binding(2) var<storage, read> positions: array<VertexReport>;
@group(0) @binding(3) var<storage, read> locks: array<u32>;
@group(0) @binding(4) var<storage, read> limit: u32;
@group(0) @binding(5) var<storage, read_write> faces: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> marks: array<u32>;
@group(0) @binding(7) var<storage, read_write> reports: array<AnalysisReport>;

const CREASE_COS = 0.5; // 60 degrees
const LOW_QUALITY = 16u; // application bit

@compute @workgroup_size(WORKGROUP_SIZE)
fn classify(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    analyze_mesh(&mesh, group.x, &source, &positions, &locks, CREASE_COS, limit,
        &faces, &marks, &reports, ctx);
}

// Additionally freeze the vertices of every triangle below 0.75 quality.
// Reuse the library's face measurements, classification and reporting.
@compute @workgroup_size(WORKGROUP_SIZE)
fn protect_thin(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let step = begin_analysis(&mesh, group.x, &source, &positions, &locks,
        CREASE_COS, &faces, &marks, &reports);
    var failed = measure_faces(&mesh, step, &source, &faces, ctx);
    let d = step.vertices.desc;
    if step.vertices.status == POSITIONS_READY {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let row = classify_vertex(&mesh, step, &faces, &locks, v, limit);
            if !row.ok {
                failed += 1u;
                continue;
            }
            marks[d.vertex_base + v] = row.flags | select(0u, LOW_QUALITY, row.min_quality < 0.75);
        }
    }
    finish_analysis(step, failed, &reports, ctx);
}

// Rebind slot 6 to a separate draw-decision buffer, one u32 per mesh.
// Bit 0 permits frozen locks and bit 1 permits current measurements.
@compute @workgroup_size(WORKGROUP_SIZE)
fn check_surface(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if ctx.index != 0u || m >= arrayLength(&marks) { return; }
    marks[m] = 0u;
    let checked = mesh_desc_checked_rows(&mesh, m);
    if !checked.ok || m >= arrayLength(&reports) || m >= arrayLength(&positions) { return; }
    let frozen = frozen_locks_ready(checked.desc, reports[m]);
    let current = analysis_matches(checked.desc, positions[m], reports[m]);
    marks[m] = select(0u, 1u, frozen) | select(0u, 2u, current);
}
