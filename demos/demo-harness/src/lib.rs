//! Shared offscreen rendering harness for the wgpu-passes demos.
//!
//! The demo crates share one scene, camera, G-buffer layout, readback and
//! image-writing utilities. Nothing in this crate is published.

mod fullscreen;
mod gpu;
mod image;
mod math;
mod scene;

pub use fullscreen::{create_fullscreen_pipeline, draw_fullscreen};
pub use gpu::{HeadlessGpu, headless_gpu};
pub use image::{RgbaImage, aligned_bytes_per_row, read_texture_rgba8};
pub use math::{Camera, Mat4, look_at, mat4_inverse, mat4_mul, perspective, view_rotation};
pub use scene::{GbufferTargets, NormalOutput, SceneRenderer, create_2d_texture, default_camera};
