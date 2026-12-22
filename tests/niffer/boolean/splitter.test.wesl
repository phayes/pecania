import pecania::boolean::internal::splitter::side_key;

@group(1) @binding(0) var<storage, read> ids: array<u32>;

// A corner of the first mesh uses the first half, and a corner of the second mesh the second.
@buffer(ids, 1u, 7u)
@expects(vec4u(7u, 0xffffffffu, 0xffffffffu, 7u))
fn test_side_key_uses_the_half_of_its_own_mesh() -> vec4u {
    return vec4u(side_key(0u, ids[0]), side_key(1u, ids[0]));
}
