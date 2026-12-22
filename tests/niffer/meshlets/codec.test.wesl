// Each lane encodes one meshlet and checks its bytes against meshoptimizer's
// output. The decoder also reads the reference bytes directly. See
// tests/fixtures/README.md for the layout.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import pecania::meshlets::layout::{Meshlet, unpack_triangle};
import pecania::meshlets::encode::{encode_meshlet, encoded_bytes};
import pecania::meshlets::decode::{EncodedMeshlet, decode_meshlet};

@group(1) @binding(0) var<storage,read> rows: array<array<u32, 6>>;
@group(1) @binding(1) var<storage,read> vertices: array<u32>;
@group(1) @binding(2) var<storage,read> triangles: array<u32>;
@group(1) @binding(3) var<storage,read> expected: array<u32>;
@group(1) @binding(4) var<storage,read_write> stream: array<u32>;
@group(1) @binding(5) var<storage,read_write> lists: array<u32>;
@group(1) @binding(6) var<storage,read_write> packed: array<u32>;
@group(1) @binding(7) var<storage,read_write> results: array<u32>;
@group(1) @binding(8) var<storage,read_write> small_out: array<u32>;
@group(1) @binding(9) var<storage,read> small: array<u32>;

fn meshlet_at(m: u32) -> Meshlet {
    return Meshlet(rows[m][0], rows[m][1], rows[m][2], rows[m][3], 0u, 0u);
}

fn encoded_at(m: u32) -> EncodedMeshlet {
    return EncodedMeshlet(rows[m][4], rows[m][5], rows[m][1], rows[m][3]);
}

fn same_triangle(a: u32, b: u32) -> bool {
    let x = unpack_triangle(a);
    let y = unpack_triangle(b);
    return all(x == y) || all(x == y.yzx) || all(x == y.zxy);
}

fn encode(ctx: WorkgroupContext) {
    for (var m = ctx.index; m < arrayLength(&rows); m += WORKGROUP_SIZE) {
        results[m] = encode_meshlet(meshlet_at(m), &vertices, &triangles, &stream, rows[m][4]);
    }
}

// Report the total meshlet count, the number with incorrect sizes and the
// number of mismatched words in the encoded data.
@buffer(rows, fixture(codec.rows))
@buffer(vertices, fixture(codec.vertices))
@buffer(triangles, fixture(codec.triangles))
@buffer(expected, fixture(codec.stream))
@buffer(stream, 2312u, 4294967295u)
@buffer(results, 26u, 0u)
@setup(encode)
@expects(vec3u(26u, 0u, 0u))
fn test_encoded_bytes_match_meshoptimizer(ctx: WorkgroupContext) -> vec3u {
    var wrong = vec2u();
    for (var m = ctx.index; m < arrayLength(&rows); m += WORKGROUP_SIZE) {
        let size = encoded_bytes(meshlet_at(m), &vertices, &triangles);
        wrong.x += u32(size != rows[m][5] || results[m] != rows[m][5]);
    }
    for (var i = ctx.index; i < arrayLength(&expected); i += WORKGROUP_SIZE) {
        wrong.y += u32(stream[i] != expected[i]);
    }
    return vec3u(arrayLength(&rows), reduce_sum_u32(wrong.x, ctx), reduce_sum_u32(wrong.y, ctx));
}

// Using meshoptimizer's bytes exposes errors that a matching encoder bug could
// hide.
fn decode(ctx: WorkgroupContext) {
    for (var m = ctx.index; m < arrayLength(&rows); m += WORKGROUP_SIZE) {
        let ok = decode_meshlet(encoded_at(m), &expected, &lists, rows[m][0], &packed, rows[m][2]);
        results[m] = u32(ok);
    }
}

@buffer(rows, fixture(codec.rows))
@buffer(vertices, fixture(codec.vertices))
@buffer(triangles, fixture(codec.triangles))
@buffer(expected, fixture(codec.stream))
@buffer(lists, 2219u, 4294967295u)
@buffer(packed, 2793u, 4294967295u)
@buffer(results, 26u, 7u)
@setup(decode)
@expects(vec3u(0u))
fn test_decoding_restores_the_meshlets(ctx: WorkgroupContext) -> vec3u {
    var wrong = vec3u();
    for (var m = ctx.index; m < arrayLength(&rows); m += WORKGROUP_SIZE) { wrong.x += u32(results[m] != 1u); }
    for (var i = ctx.index; i < arrayLength(&vertices); i += WORKGROUP_SIZE) { wrong.y += u32(lists[i] != vertices[i]); }
    for (var i = ctx.index; i < arrayLength(&triangles); i += WORKGROUP_SIZE) {
        wrong.z += u32(!same_triangle(packed[i], triangles[i]));
    }
    return vec3u(reduce_sum_u32(wrong.x, ctx), reduce_sum_u32(wrong.y, ctx), reduce_sum_u32(wrong.z, ctx));
}

// Starting at word 1, vertices 5, 6 and 7 form one triangle in 17 bytes. The
// first vertex step takes one byte, followed by 14 padding bytes, a control
// byte and a triangle code. Unused bits after the stream are set to one.
fn fill_small(ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    small_out[0] = 4294967295u;
    small_out[1] = 10u;
    small_out[2] = 0u;
    small_out[3] = 0u;
    small_out[4] = 1u << 24u;
    small_out[5] = 4294967052u;
    // Corrupt the copy by setting a bit in the unused half of the final byte.
    for (var i = 1u; i < 5u; i++) { small_out[i + 5u] = small_out[i]; }
    small_out[10] = 28u;
}

// An all-zero stream encodes vertex steps with no extra bytes and triangles
// that reuse an edge. This isolates the count limits of 256 vertices and 256
// triangles.
@buffer(small_out, 40u, 0u)
@buffer_view(small, small_out)
@buffer(lists, 300u, 99u)
@buffer(packed, 300u, 99u)
@dispatch(1, 1, 1)
@expects(vec4u(1u, 0u, 1u, 0u))
fn test_the_largest_counts_are_accepted_and_no_larger_ones(ctx: WorkgroupContext) -> vec4u {
    if ctx.index != 0u { return vec4u(1u, 0u, 1u, 0u); }
    let vertices = try_small(EncodedMeshlet(0u, 65u, 256u, 1u), 0u, 0u);
    let more_vertices = try_small(EncodedMeshlet(0u, 66u, 257u, 1u), 0u, 0u);
    let triangles = try_small(EncodedMeshlet(0u, 129u, 3u, 256u), 0u, 0u);
    let more_triangles = try_small(EncodedMeshlet(0u, 130u, 3u, 257u), 0u, 0u);
    return vec4u(vertices, more_vertices, triangles, more_triangles);
}

fn try_small(encoded: EncodedMeshlet, first_vertex: u32, first_triangle: u32) -> u32 {
    return u32(decode_meshlet(encoded, &small, &lists, first_vertex, &packed, first_triangle));
}

// Decode a valid meshlet last to check that earlier failures leave the decoder
// usable.
@buffer(small_out, 11u, 0u)
@buffer_view(small, small_out)
@buffer(lists, 4u, 99u)
@buffer(packed, 1u, 99u)
@setup(fill_small)
@dispatch(1, 1, 1)
@expects(vec4u(0u, 1u, 0u, 0u))
fn test_a_wrong_description_is_refused(ctx: WorkgroupContext) -> vec4u {
    if ctx.index != 0u { return vec4u(0u, 1u, 0u, 0u); }
    var accepted = 0u;
    // Invalid sizes and buffer ranges must leave the output untouched.
    accepted |= try_small(EncodedMeshlet(7u, 17u, 3u, 1u), 0u, 0u);
    accepted |= try_small(EncodedMeshlet(4294967295u, 17u, 3u, 1u), 0u, 0u) << 1u;
    accepted |= try_small(EncodedMeshlet(1u, 4294967295u, 3u, 1u), 0u, 0u) << 2u;
    accepted |= try_small(EncodedMeshlet(1u, 0u, 3u, 1u), 0u, 0u) << 3u;
    accepted |= try_small(EncodedMeshlet(1u, 17u, 3u, 1u), 2u, 0u) << 4u;
    accepted |= try_small(EncodedMeshlet(1u, 17u, 3u, 1u), 0u, 1u) << 5u;
    let written = u32(lists[0] != 99u || lists[2] != 99u || packed[0] != 99u);
    // Reject lengths of 16 and 18 bytes and a nonzero padding bit in the
    // 17-byte copy.
    accepted |= try_small(EncodedMeshlet(1u, 16u, 3u, 1u), 0u, 0u) << 6u;
    // The missing corner in the 16-byte stream should read as zero.
    let beyond = packed[0] >> 16u;
    accepted |= try_small(EncodedMeshlet(1u, 18u, 3u, 1u), 0u, 0u) << 7u;
    accepted |= try_small(EncodedMeshlet(6u, 17u, 3u, 1u), 0u, 0u) << 8u;

    let good = try_small(EncodedMeshlet(1u, 17u, 3u, 1u), 0u, 0u);
    let restored = lists[0] == 5u && lists[1] == 6u && lists[2] == 7u && lists[3] == 99u && packed[0] == 0x020100u;
    return vec4u(accepted, good, written | beyond, u32(!restored));
}
