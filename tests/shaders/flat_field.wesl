// A downstream caller can use the same exact face decisions and cell
// contours without binding a topology builder.
import mopmesh::workgroup::contours::{Cell,contours,CUBES,compare_products};

@group(0) @binding(0) var<storage,read> cells: array<Cell>;
@group(0) @binding(1) var<storage,read_write> results: array<vec4u>;

@compute @workgroup_size(64)
fn topology(@builtin(global_invocation_id) id: vec3u) {
    if id.x>=min(arrayLength(&cells),arrayLength(&results)) { return; }
    let sample=cells[id.x];
    let c=contours(sample,CUBES);
    let v=sample.values;
    let sign=compare_products(v[0],v[1],v[2],v[3]);
    results[id.x]=vec4u(c.status,c.edges,c.loops,u32(sign+1i));
}
