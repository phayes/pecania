import pecania::workgroup::retire::{
    retire_rows, source_row, remaining_row, handle_table, retire_handles,
};
struct Case {
    request: vec4u,
    ids: array<u32, 12>,
}
@group(0) @binding(0) var<storage, read> cases: array<Case>;
@group(0) @binding(1) var<storage, read_write> words: array<u32>;

@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&cases) { return; }
    let at = id.x * 64u;
    let base = at + 1u;
    let table = handle_table(&words, base, 12u);
    for (var i = 0u; i < 12u; i++) {
        let key = cases[id.x].ids[i];
        words[base + 3u * i] = key;
        words[base + 3u * key + 1u] = i;
        words[base + 3u * key + 2u] = 11u + key;
    }
    let request = cases[id.x].request;
    let p = retire_rows(request.x, request.yzw);
    words[at + 38u] = u32(retire_handles(&words, table, p));
    words[at + 39u] = p.after;
    for (var i = 0u; i < 12u; i++) {
        words[at + 40u + i] = remaining_row(p, i);
        words[at + 52u + i] = source_row(p, i);
    }
}
