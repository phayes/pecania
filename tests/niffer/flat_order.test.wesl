import pecania::workgroup::layout::INVALID;
import pecania::workgroup::order::{
    edit_keys, set_edit_key, sort_edits, edit_slot, edit_item,
};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

@group(1) @binding(0) var<storage, read_write> words: array<u32>;

@buffer(words, 2110u, 0xdeadbeefu)
@expects(1u)
fn test_order_is_dense_invertible_and_total_on_equal_keys(ctx: WorkgroupContext) -> u32 {
    let raw = edit_keys(&words, 1u, 527u, true);
    for (var i = ctx.index; i < 527u; i += WORKGROUP_SIZE) {
        set_edit_key(&words, raw, i, vec2u(i%7u, INVALID - i%5u));
    }
    let order = sort_edits(&words, raw, ctx);
    if !order.ok || words[0] != 0xdeadbeefu || words[2109] != 0xdeadbeefu { return 0u; }
    var last = INVALID;
    for (var slot = 0u; slot < 527u; slot++) {
        let i = edit_item(&words, order, slot);
        if i >= 527u || edit_slot(&words, order, i) != slot { return 0u; }
        let packed = ((i%7u)*5u + (4u-i%5u))*527u + i;
        if packed >= last { return 0u; }
        last = packed;
    }
    return select(0u, 1u, edit_item(&words, order, 527u) == INVALID
        && edit_slot(&words, order, INVALID) == INVALID);
}

@buffer(words, 5u, 7u)
@expects(1u)
fn test_order_refusal_identity_empty_and_singleton(ctx: WorkgroupContext) -> u32 {
    let short = edit_keys(&words, 2u, 1u, true);
    let huge = edit_keys(&words, 0u, INVALID, true);
    let bad_base = edit_keys(&words, INVALID, 1u, true);
    set_edit_key(&words, short, 0u, vec2u(1u));
    let refused = sort_edits(&words, short, ctx);
    let empty = sort_edits(&words, edit_keys(&words, 5u, 0u, true), ctx);
    let id = sort_edits(&words, edit_keys(&words, INVALID, 87u, false), ctx);
    let fault = refused.ok || huge.ok || bad_base.ok || !empty.ok || !id.ok
        || edit_item(&words, empty, 0u) != INVALID || edit_slot(&words, refused, 0u) != INVALID
        || edit_item(&words, id, 86u) != 86u || edit_slot(&words, id, 86u) != 86u
        || words[2] != 7u;
    storageBarrier();
    let one = edit_keys(&words, 1u, 1u, true);
    if ctx.index == 0u { set_edit_key(&words, one, 0u, vec2u(0u)); }
    let sorted = sort_edits(&words, one, ctx);
    return select(0u, 1u, !fault && sorted.ok && edit_item(&words, sorted, 0u) == 0u
        && edit_slot(&words, sorted, 0u) == 0u && words[0] == 7u);
}

@buffer(words, 37u, 0xdeadbeefu)
@expects(1u)
fn test_odd_and_even_merge_levels_with_all_keys_equal(ctx: WorkgroupContext) -> u32 {
    var ok = true;
    for (var n = 2u; n <= 9u; n++) {
        let raw = edit_keys(&words, 37u - 4u * n, n, true);
        for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
            set_edit_key(&words, raw, i, vec2u(INVALID));
        }
        let order = sort_edits(&words, raw, ctx);
        for (var k = 0u; k < n; k++) {
            let other = n - 1u - k;
            ok = ok && edit_item(&words, order, k) == other && edit_slot(&words, order, other) == k;
        }
        // The next test may reuse all words from this one.
        storageBarrier();
    }
    return select(0u, 1u, ok && words[0] == 0xdeadbeefu);
}
