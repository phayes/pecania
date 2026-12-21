// Optional two 16-bit incident-chain heads per atomic word. Only
// a bucket head is compressed. Its predecessor in the live chain
// is the ordinary full-width link into a neighboring row.
private const EMPTY_HALF = 65535u;

// The highest real handle is 0xfffe. The low bits are a corner
// number 0..2, so 0xffff cannot name a valid entry.
private fn fits(count:u32) -> bool { return count <= 16384u; }

private fn head_half(word:u32, h:u32) -> u32 {
    return (word >> (16u*(h&1u))) & EMPTY_HALF;
}

// A weak compare-exchange failure (even if spurious) uses one
// attempt. Never publish an unpaired update after exhaustion.
// The caller discards the incomplete index across the whole group.
private fn replace_half(word:ptr<workgroup,atomic<u32>>, h:u32, ordinal:u32,
        corner:u32, bound:u32, failed:ptr<function,u32>) -> u32 {
    let shift = 16u*(h&1u);
    let bits = ((ordinal<<2u) | corner) << shift;
    var old = atomicLoad(word);
    for (var attempt=0u;attempt<bound;attempt++) {
        let next = (old & ~(EMPTY_HALF<<shift)) | bits;
        let result = atomicCompareExchangeWeak(word,old,next);
        if result.exchanged { return head_half(old,h); }
        old = result.old_value;
    }
    *failed = 1u;
    return EMPTY_HALF;
}
