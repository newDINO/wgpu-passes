//! Panini projection post-processing for [`wgpu`].
//!
//! Panini projection is a cylindrical-perspective family for wide field-of-view
//! images. Compared with a rectilinear perspective projection it compresses the
//! stretched sides of the image while keeping vertical lines straight.
//!
//! This crate applies the projection as an inverse-mapped fullscreen pass: the
//! shader takes each destination pixel, reconstructs the matching perspective
//! source coordinate, and samples the source texture. The input is expected to
//! be a normal perspective render; the output keeps the same resolution and
//! aspect ratio. The projection strength is controlled by [`PaniniConfig`].
//!
//! # Example
//!
//! ```no_run
//! # use panini_pass_wgpu::{PaniniConfig, PaniniRenderer};
//! # fn example(
//! #     device: &wgpu::Device,
//! #     queue: &wgpu::Queue,
//! #     encoder: &mut wgpu::CommandEncoder,
//! #     source: &wgpu::TextureView,
//! #     destination: &wgpu::TextureView,
//! #     fov_y_radians: f32,
//! # ) {
//! let mut panini = PaniniRenderer::with_config(
//!     device,
//!     wgpu::TextureFormat::Rgba8UnormSrgb,
//!     PaniniConfig::default()
//!         .with_distance(1.0)
//!         .with_crop_to_fit(1.0)
//!         .with_fov_y(fov_y_radians),
//! );
//!
//! panini.render(device, queue, encoder, source, destination);
//! # }
//! ```

#![forbid(unsafe_code)]

mod config;
mod renderer;

pub use config::{DEFAULT_FOV_Y, PaniniConfig};
pub use renderer::PaniniRenderer;
