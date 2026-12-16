use cargo_gpu_install::install::{Install, InstalledBackend};
use cargo_gpu_install::spirv_builder::{Capability, ShaderPanicStrategy, SpirvMetadata};
use std::path::{Path, PathBuf};

fn build_shader_module(install: &InstalledBackend, crate_path: &Path, target: &str, features: &[&str], ray_query: bool) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let mut builder = install.to_spirv_builder(crate_path, target);
    builder.capabilities.push(Capability::RuntimeDescriptorArray);
    builder.build_script.defaults = true;
    builder.shader_panic_strategy = ShaderPanicStrategy::SilentExit;
    builder.spirv_metadata = SpirvMetadata::Full;
    builder = builder.shader_crate_features(features.iter().map(|feature| (*feature).to_string()));

    if ray_query {
        builder = builder.capability(Capability::RayQueryKHR).extension("SPV_KHR_ray_query");
        builder = builder.capability(Capability::StorageImageWriteWithoutFormat);
    }

    let compile_result = builder.build()?;
    Ok(compile_result.module.unwrap_single().to_path_buf())
}

fn publish(module: PathBuf, name: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let out_dir = std::env::var("OUT_DIR")?;
    let published = PathBuf::from(out_dir).join(name);
    std::fs::copy(&module, &published)?;
    Ok(published)
}

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let crate_path = [
        manifest_dir,
        "shaders",
    ]
    .iter()
    .copied()
    .collect::<PathBuf>();

    let target = "spirv-unknown-vulkan1.3";
    let install = Install::from_shader_crate(crate_path.clone()).within_build_script().run()?;

    let default_module = build_shader_module(&install, &crate_path, target, &[], false)?;
    let default_module = publish(default_module, "shaders.spv")?;

    let rayquery_module = build_shader_module(&install, &crate_path, target, &["rayquery"], true)?;
    let rayquery_module = publish(rayquery_module, "shaders_rayquery.spv")?;

    println!("cargo::rustc-env=SHADERS_SPV={}", default_module.display());
    println!("cargo::rustc-env=SHADERS_SPV_RAYQUERY={}", rayquery_module.display());
    Ok(())
}
