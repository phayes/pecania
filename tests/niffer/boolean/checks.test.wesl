// Compare 19 meshes with the answers from tools/check_fixture.py. Cases
// include cavities, touching and intersecting surfaces, shuffled faces,
// an empty mesh, zero-area triangles and invalid coordinates.
import workgroup::context::WorkgroupContext;
import pecania::boolean::construction::BooleanReport;
import pecania::boolean::checks::{
    CheckOptions, MeshCheckReport, validate, passed, SELF_INTERSECTION, ORIENTATION, MANIFOLD, CLOSED, WINDING, UNAVAILABLE,
};
import pecania::spatial::box_tree::box_tree_words;

@group(1) @binding(0) var<storage,read> sizes: array<vec2u>;
@group(1) @binding(1) var<storage,read> points: array<vec4f>;
@group(1) @binding(2) var<storage,read> corners: array<u32>;
@group(1) @binding(3) var<storage,read> expected: array<array<u32,9>>;
@group(1) @binding(4) var<storage,read> prior: array<BooleanReport>;
@group(1) @binding(5) var<storage,read_write> lists: array<atomic<u32>>;
@group(1) @binding(6) var<storage,read_write> words: array<u32>;

const VERTICES = 408u;
const FACES = 832u;

fn check(slot: u32, flags: u32, ctx: WorkgroupContext) -> MeshCheckReport {
    return validate(slot,CheckOptions(flags,VERTICES,FACES,0u,9u),&sizes,&points,&corners,&prior,&lists,&words,ctx);
}

// Each slot needs 2,904 words for corner lists and 9,988 for the tree.
// Sorting 832 faces takes 3,328 words. The 1,110 boxes take another 6,660.
// Slots 8, 9, 12 and 15 have more than 768 faces, so they use the tree.
// Slot 7 has 600 and needs the tree only when run on a single lane.
@buffer(sizes,fixture(checks.sizes))
@buffer(points,fixture(checks.points))
@buffer(corners,fixture(checks.corners))
@buffer(expected,fixture(checks.expected))
@buffer(prior,16u,0u)
@buffer(lists,55176u,0xdeadbeefu)
@buffer(words,189772u,0xdeadbeefu)
@dispatch(19,1,1)
@expects(vec4u(0u))
fn test_contacts_and_facing_match_exact_answers(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) -> vec4u {
    let row = expected[group.x];
    let r = check(group.x,row[0],ctx);
    if box_tree_words(FACES) != 9988u { return vec4u(99u); }
    if r.requested != row[0] || r.failed != row[1] || r.unresolved != row[2] || r.issues != row[3] {
        return vec4u(group.x+1u,r.failed,r.unresolved,r.issues);
    }
    if r.witnesses[3] != row[4] || r.other_face != row[5] || r.violations[3] != row[6] {
        return vec4u(group.x+1u,r.witnesses[3],r.other_face,r.violations[3]);
    }
    if r.witnesses[5] != row[7] || r.violations[5] != row[8] {
        return vec4u(group.x+1u,r.witnesses[5],r.violations[5],5u);
    }
    return vec4u();
}

// Slot 8 falls one word short of the required tree storage. Orientation
// needs the tree, but a separate call can still check connectivity.
@buffer(sizes,fixture(checks.sizes))
@buffer(points,fixture(checks.points))
@buffer(corners,fixture(checks.corners))
@buffer(expected,fixture(checks.expected))
@buffer(prior,16u,0u)
@buffer(lists,55176u,0xdeadbeefu)
@buffer(words,89891u,0xdeadbeefu)
@expects(vec4u(1u))
fn test_short_tree_storage_leaves_only_its_checks_unresolved(ctx: WorkgroupContext) -> vec4u {
    let fits = check(6u,SELF_INTERSECTION,ctx);
    storageBarrier();
    let short = check(8u,ORIENTATION,ctx);
    storageBarrier();
    let topology = check(8u,MANIFOLD | CLOSED | WINDING,ctx);
    storageBarrier();
    return vec4u(
        u32(fits.failed == SELF_INTERSECTION && fits.issues == 0u),
        u32(short.unresolved == ORIENTATION && short.issues == UNAVAILABLE),
        u32(passed(topology,MANIFOLD | CLOSED | WINDING)),
        // A refused call must leave the first key and first box untouched.
        // The box data starts after four sort words per live face (780 faces).
        u32(words[79904] == 0xdeadbeefu && words[79904u+4u*780u] == 0xdeadbeefu),
    );
}
