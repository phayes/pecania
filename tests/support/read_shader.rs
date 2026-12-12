use mopmesh::wgpu;
pub fn read_shader(device: &wgpu::Device, name: &str) -> wgpu::ShaderModule {
    let mut resolver = wesl::resolver::StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/shaders"
    ));
    for package in mopmesh::shader_packages() {
        resolver.add_package(package);
    }
    let mut compiler = wesl::Compiler::default();
    compiler.options.features.set("mesh_read_only", true);
    let wgsl = compiler
        .with_resolver(resolver)
        .compile_module(&format!("package::{name}").parse().unwrap())
        .unwrap()
        .to_string();
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    })
}
