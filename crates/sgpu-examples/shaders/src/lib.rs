#![no_std]
//#![cfg_attr(target_arch = "spirv")]

pub mod cube;
pub mod post;
// Always present when compiled for the host, so Rust code can name the
// push constant struct; inside a SPIR-V build it needs the `rayquery`
// feature, because the default module must stay free of `VK_KHR_ray_query`
// (the build script compiles one module with and one without it).
#[cfg(any(feature = "rayquery", not(target_arch = "spirv")))]
pub mod rayquery;
pub mod triangle;
