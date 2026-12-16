//! Shared offscreen rendering harness for the wgpu-passes demos.
//!
//! The demo crates share one scene, camera, G-buffer layout, readback and
//! image-writing utilities. Nothing in this crate is published.

mod camera;
mod fullscreen;
mod gpu;
mod image;
mod scene;

pub use camera::Camera;
pub use fullscreen::{create_fullscreen_pipeline, draw_fullscreen};
pub use glam::{Mat3, Mat4, Vec3};
pub use gpu::{HeadlessGpu, headless_gpu};
pub use image::{RgbaImage, aligned_bytes_per_row, read_texture_rgba8};
pub use scene::{GbufferTargets, NormalOutput, SceneRenderer, create_2d_texture, default_camera};

/// Shared directory under `target/` for all demo output.
pub const DEMO_OUTPUT_ROOT: &str = "target/demos";
