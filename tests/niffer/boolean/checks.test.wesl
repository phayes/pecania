// Check 19 small meshes whose exact answers come from tools/check_fixture.py.
// They include cavities, solids that touch, colliding surfaces, a shuffled copy,
// and triangles that are flat, out of range or not a number.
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

const VERTICES = 384u;
const FACES = 448u;

fn check(slot: u32, flags: u32, ctx: WorkgroupContext) -> MeshCheckReport {
    return validate(slot,CheckOptions(flags,VERTICES,FACES,0u,9u),&sizes,&points,&corners,&prior,&lists,&words,ctx);
}

// Each mesh reserves 1,728 list words. Its tree takes 1,792 words to sort 448
// faces and 3,588 for 448 + 112 + 28 + 7 + 2 + 1 boxes.
@buffer(sizes,fixture(checks.sizes))
@buffer(points,fixture(checks.points))
@buffer(corners,fixture(checks.corners))
@buffer(expected,fixture(checks.expected))
@buffer(prior,16u,0u)
@buffer(lists,32832u,0xdeadbeefu)
@buffer(words,102220u,0xdeadbeefu)
@dispatch(19,1,1)
@expects(vec4u(0u))
fn test_contacts_and_facing_match_exact_answers(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) -> vec4u {
    let row = expected[group.x];
    let r = check(group.x,row[0],ctx);
    if box_tree_words(FACES) != 5380u { return vec4u(99u); }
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

// The search tree is one word too small for the eighth mesh. Only the checks that
// need the tree become unavailable.
@buffer(sizes,fixture(checks.sizes))
@buffer(points,fixture(checks.points))
@buffer(corners,fixture(checks.corners))
@buffer(expected,fixture(checks.expected))
@buffer(prior,16u,0u)
@buffer(lists,31104u,0xdeadbeefu)
@buffer(words,43039u,0xdeadbeefu)
@expects(vec4u(1u))
fn test_short_tree_storage_leaves_only_its_checks_unresolved(ctx: WorkgroupContext) -> vec4u {
    let fits = check(6u,SELF_INTERSECTION,ctx);
    storageBarrier();
    let short = check(7u,ORIENTATION,ctx);
    storageBarrier();
    let topology = check(7u,MANIFOLD | CLOSED | WINDING,ctx);
    storageBarrier();
    return vec4u(
        u32(fits.failed == SELF_INTERSECTION && fits.issues == 0u),
        u32(short.unresolved == ORIENTATION && short.issues == UNAVAILABLE),
        u32(passed(topology,MANIFOLD | CLOSED | WINDING)),
        // The first sort key and the first box of the eighth mesh's tree, which
        // has 396 faces.
        u32(words[37660] == 0xdeadbeefu && words[37660u+4u*396u] == 0xdeadbeefu),
    );
}
