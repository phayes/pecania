// Split a 64-lane cyclic sequence into adjacent subranges. A prefix
// sum of lane counts must still emit items in the original order.
// This matters both for cut numbering and for indexed vertex IDs.
import workgroup::context::WORKGROUP_SIZE;

private struct Stripe {
    first: u32,
    end: u32,
    step: u32,
}

public fn stripe(lane: u32, n: u32) -> Stripe {
    if WORKGROUP_SIZE <= 64u || WORKGROUP_SIZE%64u != 0u {
        return Stripe(lane,n,WORKGROUP_SIZE);
    }
    let parts = max(1u,WORKGROUP_SIZE/64u);
    let base = lane/parts;
    let part = lane%parts;
    // n is at most 65,536 faces or three times the face capacity
    // of a materialized output. Don't form an end past n by rounding
    // n up to a multiple of 64.
    let size = n/64u + u32(base < n%64u);
    let chunk = size/parts;
    let extra = size%parts;
    let start = part*chunk+min(extra,part);
    let count = chunk + u32(part < extra);
    if count == 0u { return Stripe(0u,0u,64u); }
    let first = base+64u*start;
    return Stripe(first,first+64u*(count-1u)+1u,64u);
}
