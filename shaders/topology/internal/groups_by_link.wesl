//! Group numbered items by connecting pairs and use each group's smallest index as its ID.
//!
//! Initialize `parents[i]` to `i` for every item. In a separate dispatch, call [`join`] for
//! each pair across as many workgroups as needed. If all joins succeed, run three more
//! dispatches, calling [`shorten`] once per item in each. Then [`climb`] returns the group ID.
import package::mesh::layout::INVALID;

private alias Parents = ptr<storage, array<atomic<u32>>, read_write>;

// One join shares this budget across searches and retries. Each step follows up to two links.
private const MAX_STEPS = 8388608u;
// Each shortening round can replace 256 links with one. Three rounds followed by a climb
// cover up to 256^4 links, enough for any chain of u32 indices.
private const CLIMB = 256u;

// Find the group's smallest index or return INVALID if the search runs out of steps.
// Save shortcuts to each grandparent so later searches can skip the same links.
private fn find_root(parents: Parents, item: u32, budget: ptr<function, u32>) -> u32 {
    var at = item;
    while *budget > 0u {
        *budget -= 1u;
        let parent = atomicLoad(&(*parents)[at]);
        if parent == at { return at; }
        let above = atomicLoad(&(*parents)[parent]);
        if above != parent { atomicMin(&(*parents)[at], above); }
        at = above;
    }
    return INVALID;
}

// Return the item reached after at most 256 links, stopping early at a self-link.
public fn climb(parents: Parents, item: u32) -> u32 {
    var at = item;
    for (var i = 0u; i < CLIMB; i++) {
        let parent = atomicLoad(&(*parents)[at]);
        if parent == at { break; }
        at = parent;
    }
    return at;
}

// Point this item at the ancestor reached by one climb.
public fn shorten(parents: Parents, item: u32) {
    atomicMin(&(*parents)[item], climb(parents, item));
}

// Merge the two groups. Return false if the search budget expires before the join succeeds.
public fn join(parents: Parents, a: u32, b: u32) -> bool {
    var x = a;
    var y = b;
    var budget = MAX_STEPS;
    while budget > 0u {
        x = find_root(parents, x, &budget);
        y = find_root(parents, y, &budget);
        if x == INVALID || y == INVALID { return false; }
        if x == y { return true; }
        // Point the larger root at the smaller one. Search again if another lane changed
        // the larger root or the weak exchange failed without a change.
        let high = max(x, y);
        if atomicCompareExchangeWeak(&(*parents)[high], high, min(x, y)).exchanged { return true; }
    }
    return false;
}
