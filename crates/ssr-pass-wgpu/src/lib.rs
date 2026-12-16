//! Stochastic screen space reflections (SSR) with temporal reprojection and
//! recurrent denoising for [`wgpu`].
//!
//! This is a WGSL port of three.js' stochastic SSR pipeline, i.e. the one used
//! by `examples/webgpu_postprocessing_ssr_denoise.html` (renamed to
//! `webgpu_postprocessing_ssr_stochastic.html` in newer three.js versions):
//!
//! 1. [`SSRNode`](https://github.com/mrdoob/three.js/blob/dev/examples/jsm/tsl/display/SSRNode.js)
//!    stochastic GGX/VNDF ray sampling with roughness, linear screen-space
//!    ray marching and optional binary hit refinement. It outputs premultiplied
//!    reflected radiance + coverage and a world-space hit distance texture.
//! 2. `TemporalReprojectNode` in specular mode: geometrically weighted 4-tap
//!    bilinear history sampling with surface-velocity and parallax hit-point
//!    reprojection, YCoCg variance clipping and frame-weight accumulation.
//! 3. `RecurrentDenoiseNode` in specular mode: 8-sample Vogel-disk spatial
//!    edge-stopping filter with lobe-adaptive normal weighting, rough/depth/
//!    roughness/ray-length/luminance terms and a Karis-style temporal blend.
//!
//! three.js is MIT licensed; see `LICENSE-THREEJS`.
//!
//! # Coordinate conventions
//!
//! * Depth is the standard WebGPU `[0, 1]` depth range (not reversed).
//! * Perspective cameras only.
//! * Matrices are column-major, like three.js / `glam`.
//! * `camera_view_matrix` is world-to-view and `camera_world_matrix` is
//!   view-to-world. The previous frame's matrices are tracked internally.
//! * Textures use a top-left UV origin.
//! * Normals can be plain (`vec3`) or signed octahedral (`vec2`) and in view
//!   or world space; see [`NormalInput`].
//! * Roughness is perceptual roughness in `[0, 1]`; see [`RoughnessInput`].
//! * Color is HDR scene radiance and its alpha is treated as history support
//!   (`1.0` for an opaque beauty buffer).
//!
//! # WebGL2 / OpenGL backend
//!
//! The library deliberately uses only fragment-shader render passes (no compute
//! shaders, no storage buffers/textures), samples depth through a nearest
//! sampler instead of `textureLoad`, and performs bilinear filtering manually.
//! It therefore works on the wgpu GL backend (WebGL2 / OpenGL ES 3.0) as well
//! as Vulkan, Metal and DX12, provided the GL implementation can render to
//! half-float targets (WebGL2: `EXT_color_buffer_float`; desktop GL 4.3+).
//! The output format defaults to `Rgba16Float` in the example.
//!
//! # Example
//!
//! ```no_run
//! # use ssr_pass_wgpu::*;
//! # fn example(
//! #     device: &wgpu::Device,
//! #     queue: &wgpu::Queue,
//! #     color: &wgpu::TextureView,
//! #     depth: &wgpu::TextureView,
//! #     normal: &wgpu::TextureView,
//! #     roughness: &wgpu::TextureView,
//! #     projection: Mat4,
//! #     inv_projection: Mat4,
//! #     view: Mat4,
//! #     world: Mat4,
//! # ) {
//! let mut ssr = SsrRenderer::new(
//!     device,
//!     &SsrDescriptor {
//!         color_input: color,
//!         depth_input: depth,
//!         normal_input: NormalInput {
//!             view: normal,
//!             encoding: NormalEncoding::Plain,
//!             space: NormalSpace::CameraLocalSpace,
//!         },
//!         roughness_input: Some(RoughnessInput {
//!             view: roughness,
//!             channel: RoughnessChannel::Red,
//!         }),
//!         velocity_input: None,
//!         output_format: wgpu::TextureFormat::Rgba16Float,
//!         resolution_scale: 1.0,
//!         params: SsrParams::default(),
//!         temporal: TemporalParams::default(),
//!         denoise: Some(DenoiseParams::default()),
//!     },
//! );
//!
//! ssr.uniforms.camera_projection = projection;
//! ssr.uniforms.inv_camera_projection = inv_projection;
//! ssr.uniforms.camera_view_matrix = view;
//! ssr.uniforms.camera_world_matrix = world;
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! // ... render scene color, depth, normals and roughness first ...
//! ssr.render(queue, &mut encoder);
//! // Sample ssr.ssr_view(): RGB is premultiplied reflection radiance, alpha is coverage.
//! queue.submit([encoder.finish()]);
//! # }
//! ```

mod input;
mod params;
mod pipeline;
mod renderer;
mod uniforms;
mod util;

pub use input::{NormalEncoding, NormalInput, NormalSpace, RoughnessChannel, RoughnessInput};
pub use params::{DenoiseParams, SsrParams, TemporalParams};
pub use renderer::{SsrDescriptor, SsrRenderer};
pub use uniforms::{Mat4, SsrUniforms};
pub use util::scale_resolution;
