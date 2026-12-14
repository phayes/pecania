import workgroup::context::WORKGROUP_SIZE;
import pecania::workgroup::verify_split::head_probe;
@group(0) @binding(0) var<storage,read_write> links: array<vec4u>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn test_heads(@builtin(local_invocation_index) lane:u32) {
    head_probe(lane,arrayLength(&links),&links);
}
