// Check that read_fan separates neighbor indices from edge flags.
import pecania::topology::vertex_fans::read_fan;

@group(1) @binding(0) var<storage, read> fans: array<u32>;

// Pair each of the first five words with the word five places later. The high two bits encode an
// ordinary edge (0), three or more faces (1), a border (2) or inconsistent face orientation (3).
// Each expected row lists next, previous, border count, crowded, flipped and usable.
@buffer(fans, array(7u, 0x80000007u, 0x80000000u, 5u, 0xfffffffeu,
                    9u, 9u, 0xbffffffeu, 0x40000006u, 0x80000006u))
@expects(array<u32, 30>(7u, 9u, 0u, 0u, 0u, 1u,
                        7u, 9u, 1u, 0u, 0u, 1u,
                        0u, 0x3ffffffeu, 2u, 0u, 0u, 1u,
                        5u, 6u, 0u, 1u, 0u, 1u,
                        0x3ffffffeu, 6u, 1u, 0u, 1u, 1u))
fn test_rows_unpack() -> array<u32, 30> {
    var words: array<u32, 30>;
    for (var k = 0u; k < 5u; k++) {
        let face = read_fan(&fans, k);
        words[6u * k] = face.next;
        words[6u * k + 1u] = face.previous;
        words[6u * k + 2u] = face.borders;
        words[6u * k + 3u] = u32(face.crowded);
        words[6u * k + 4u] = u32(face.flipped);
        words[6u * k + 5u] = u32(face.usable);
    }
    return words;
}

// Both the unused row and the triangle with a repeated vertex encode equal neighbors. Skip both.
@buffer(fans, array(0xffffffffu, 0xc0000004u, 0xffffffffu, 0xc0000004u))
@expects(vec2<bool>(false, false))
fn test_repeated_indices_are_not_usable() -> vec2<bool> {
    return vec2(read_fan(&fans, 0u).usable, read_fan(&fans, 1u).usable);
}
