requires unrestricted_pointer_parameters;

// Spike, step 0: functions that take storage pointers, which need WGSL's
// `unrestricted_pointer_parameters`. Each invocation doubles-plus-ones its own
// word through a pointer to the whole array, raises one of four shared maxima
// through a pointer to an atomic array, and counts itself through a pointer
// to a single atomic element.

@group(0) @binding(0) var<storage, read_write> words: array<u32>;
@group(0) @binding(1) var<storage, read_write> maxima: array<atomic<u32>>;

fn bump(table: ptr<storage, array<u32>, read_write>, i: u32) {
    (*table)[i] = (*table)[i] * 2u + 1u;
}

fn raise(table: ptr<storage, array<atomic<u32>>, read_write>, i: u32, value: u32) -> u32 {
    return atomicMax(&(*table)[i], value);
}

fn count(cell: ptr<storage, atomic<u32>, read_write>) {
    atomicAdd(cell, 1u);
}

// Returns the length the callee sees through the pointer.
fn length_of(table: ptr<storage, array<u32>, read_write>) -> u32 {
    return arrayLength(table);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= length_of(&words)) { return; }
    bump(&words, id.x);
    raise(&maxima, id.x % 4u, id.x + 1u);
    count(&maxima[4]);
}
