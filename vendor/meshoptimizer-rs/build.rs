fn main() {
    #[cfg(feature = "gpu")]
    sort_shader();
}

#[cfg(feature = "gpu")]
fn sort_shader() {
    use std::{env, fs, path::PathBuf};
    use wesl::{mangler::EscapeMangler, resolver::StandardResolver, Compiler};
    use workgroup::config::WorkgroupConfig;
    println!("cargo:rerun-if-changed=shaders");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut resolver = StandardResolver::new("shaders");
    let package = &nibe_gpu::nibe_gpu::PACKAGE;
    resolver.add_package(package);
    for dependency in package.dependencies {
        resolver.add_package(dependency);
    }
    let compiler = Compiler::new(Default::default()).with_resolver(resolver);
    let shader = compiler
        .compile_module(&"package::sort".parse().unwrap())
        .unwrap_or_else(|e| panic!("{e}"));
    fs::write(out.join("sort.wgsl"), shader.to_string()).unwrap();
    let constants = WorkgroupConfig::linear(256)
        .with_scratch_words(256)
        .with_atomic_scratch_words(128)
        .pipeline_constants(&EscapeMangler)
        .unwrap();
    fs::write(out.join("constants.rs"), format!("&{constants:?}")).unwrap();
}
