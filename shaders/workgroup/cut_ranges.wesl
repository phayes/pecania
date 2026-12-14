@if(shared_boolean_scratch)
import workgroup::scratch::atomic_scratch as buckets;

// Optional extra candidate masks in the unused upper bitmap words.
// The first 512 words still name the same 32 coarse candidate blocks.
// For <=4096 faces the exact active bitmap ends by word 640. Leave
// the alternate face-band bitmap to its separate scheduling trial.
@if(fine_cut_ranges && (!packed_split || bench_face_bands))
const_assert false;

@if(!shared_boolean_scratch)
public var<workgroup> buckets: array<atomic<u32>,1024>;

@if(fine_cut_ranges)
public fn bank(base:u32, row:u32) -> u32 {
    return base+640u+32u*(row%12u);
}

// Positive only while a particular indexed split_blocks call is
// using this arena. Other split_face calls use the complete walk.
@if(fine_cut_ranges)
public var<private> detail:u32;

@if(fine_cut_ranges)
public fn mark(base:u32, row:u32, k:u32, stride:u32) {
    atomicOr(&buckets[bank(base,row)+k/stride],1u<<(k%stride));
}

@if(fine_cut_ranges)
public fn offsets(block:u32) -> u32 {
    return atomicLoad(&buckets[detail+block]);
}
