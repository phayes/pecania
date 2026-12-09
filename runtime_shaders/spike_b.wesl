// Spike, variant B, stage 1: one workgroup flips edges of one whole mesh,
// each of its LANES invocations working alone on its own group of vertices.
// A lane walks the edges whose two ends are in its group, one after
// another, and flips those the rule wants whose other two corners are in
// its group as well. No lane waits for another: there are no claims, no
// rounds and no barriers between flips.
//
// This is safe because every row a flip reads or writes belongs to an edge
// or face touching one of its four corners, and only a flip with that
// vertex as a corner ever rewrites such a row. Edges with a corner in
// another group are left alone.
//
// Dispatch one workgroup per mesh along x.

import package::runtime_shaders::spike_flat::{
    INVALID, DESC_WORDS, MeshDesc, Quad, mesh_desc, quad_of, connected, flip_quad, delaunay_wants,
};
import constants::LANES;

requires unrestricted_pointer_parameters;

struct Params {
    mesh_count: u32,
    // 0 requests every edge, 1 applies the Delaunay rule.
    rule: u32,
    // Times each lane walks its edges, stopping early after a walk that
    // flips nothing.
    sweeps: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> desc: array<u32>;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ev: array<u32>;
@group(0) @binding(3) var<storage, read_write> fe: array<u32>;
@group(0) @binding(4) var<storage, read_write> ef: array<u32>;
// Each vertex's group, which is also the lane that owns it.
@group(0) @binding(5) var<storage, read> labels: array<u32>;
// Per mesh, starting at the word its descriptor gives at LANE_TABLE: a begin
// and end index for each lane, one word per edge that this kernel doesn't
// use, then the list of edges those index.
@group(0) @binding(6) var<storage, read> lanes: array<u32>;
// STAT_WORDS words per mesh, written at the end of each batch.
@group(0) @binding(7) var<storage, read_write> stats: array<u32>;
@group(0) @binding(8) var<uniform> params: Params;

// The descriptor word holding the mesh's lane table offset.
const LANE_TABLE: u32 = 6u;

// Per-mesh results: flips, wanted edges left because c and d were joined,
// and the largest number of sweeps any lane ran.
const STAT_WORDS: u32 = 8u;

var<workgroup> flips: atomic<u32>;
var<workgroup> joined: atomic<u32>;
var<workgroup> sweeps: atomic<u32>;

fn wanted(d: MeshDesc, q: Quad) -> bool {
    if (params.rule == 0u) { return true; }
    return delaunay_wants(
        positions[d.vertex_base + q.a].xyz, positions[d.vertex_base + q.b].xyz,
        positions[d.vertex_base + q.c].xyz, positions[d.vertex_base + q.d].xyz,
    );
}

@compute @workgroup_size(LANES)
fn flip(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let m = group.x;
    if (m >= params.mesh_count) { return; }
    let d = mesh_desc(&desc, m);
    if (lane == 0u) {
        atomicStore(&flips, 0u);
        atomicStore(&joined, 0u);
        atomicStore(&sweeps, 0u);
    }
    workgroupBarrier();

    // Walk this lane's edges, flipping as it goes.
    let table = desc[m * DESC_WORDS + LANE_TABLE];
    let begin = lanes[table + 2u * lane];
    let end = lanes[table + 2u * lane + 1u];
    let list = table + 2u * LANES + d.edge_count;
    var flipped = 0u;
    var blocked = 0u;
    var sweep = 0u;
    while (sweep < params.sweeps) {
        sweep++;
        var changed = 0u;
        blocked = 0u;
        for (var i = begin; i < end; i++) {
            let q = quad_of(&ev, &fe, &ef, d, lanes[list + i]);
            if (!q.ok) { continue; }
            if (labels[d.vertex_base + q.c] != lane || labels[d.vertex_base + q.d] != lane) { continue; }
            if (!wanted(d, q)) { continue; }
            if (connected(&ev, &fe, &ef, d, q)) {
                blocked++;
                continue;
            }
            flip_quad(&ev, &fe, &ef, d, q);
            changed++;
        }
        flipped += changed;
        if (changed == 0u) { break; }
    }
    atomicAdd(&flips, flipped);
    atomicAdd(&joined, blocked);
    atomicMax(&sweeps, sweep);
    workgroupBarrier();
    if (lane == 0u) {
        let at = m * STAT_WORDS;
        stats[at] = atomicLoad(&flips);
        stats[at + 1u] = atomicLoad(&joined);
        stats[at + 2u] = atomicLoad(&sweeps);
    }
}
