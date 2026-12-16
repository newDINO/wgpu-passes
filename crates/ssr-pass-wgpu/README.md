# ssr-pass-wgpu

Stochastic screen space reflections (SSR) with temporal reprojection and
recurrent denoising for [`wgpu`], ported from three.js' SSR pipeline.

This is the pipeline used by three.js'
`examples/webgpu_postprocessing_ssr_denoise.html` (renamed to
`webgpu_postprocessing_ssr_stochastic.html` in newer three.js revisions; the
same nodes are also used by `webgpu_postprocessing_ssr_animation.html`):

1. **SSR trace** — `SSRNode` (stochastic path) + `SpecularHelpers.js` +
   `traceLinear.js`: per-pixel GGX/VNDF importance sampling with perceptual
   roughness, linear screen-space depth ray marching, thickness/normal/backface
   tests, optional binary-search hit refinement, screen-edge fade, and
   premultiplied radiance + coverage output with a separate world-space hit
   distance buffer.
2. **Temporal reprojection** — `TemporalReprojectNode` (specular mode):
   geometrically weighted 4-tap bilinear history sampling, surface-velocity and
   parallax hit-point reprojection, reprojection-stretch confidence, YCoCg +
   coverage variance clipping, and frame-weight accumulation.
3. **Recurrent denoise** — `RecurrentDenoiseNode` (specular mode): 8-sample
   Vogel-disk spatial filter with lobe-adaptive normal weighting, luminance,
   depth, normal, roughness and ray-length edge stopping, radius/polar
   adaptation, firefly suppression for new samples, disocclusion frame-weight
   smoothing, and a Karis-style temporal blend.

The temporal history is chained through the denoiser output exactly like the
three.js example: temporal reprojection reads the previous frame's denoised
color + frame weight, and the denoiser reads the current temporal resolve and
raw SSR output.

## Features

- Roughness-aware stochastic GGX reflections with denoising.
- Optional temporal reprojection + recurrent denoise (`denoise: Option<DenoiseParams>`).
- Plain `vec3` or signed octahedral normals, in view or world space.
- Optional roughness texture with selectable channel (`R`/`G`/`B`/`A`); `None`
  means perfectly smooth.
- Optional velocity texture, or camera-only reprojection reconstructed from
  depth and the previous/current camera matrices.
- Scaled SSR trace resolution (`resolution_scale`), with temporal reprojection
  and denoising at full source resolution.
- Internal ping-pong temporal history, automatic previous-camera and
  previous-depth/normal tracking, plus `reset()` and `resize()`.
- Raw SSR, hit-distance, temporal and denoised texture views for debugging.
- Fragment-only implementation compatible with the wgpu GL / WebGL2 backend.

## Installation

```sh
cargo add ssr-pass-wgpu
```

## Usage

```rust
use ssr_pass_wgpu::*;

let mut ssr = SsrRenderer::new(
    &device,
    &SsrDescriptor {
        color_input: &color_view,            // HDR scene radiance; alpha = support (normally 1)
        depth_input: &depth_view,            // single-sample depth, [0, 1]
        normal_input: NormalInput {
            view: &normal_view,
            encoding: NormalEncoding::Plain, // or OctahedralSigned
            space: NormalSpace::CameraLocalSpace, // or WorldSpace
        },
        roughness_input: Some(RoughnessInput {
            view: &roughness_view,
            channel: RoughnessChannel::Red,
        }),
        velocity_input: None,                // or Some(&velocity_view)
        output_format: wgpu::TextureFormat::Rgba16Float,
        resolution_scale: 1.0,
        params: SsrParams::default(),
        temporal: TemporalParams::default(),
        denoise: Some(DenoiseParams::default()),
    },
);

// Per frame:
ssr.uniforms.camera_projection = camera_projection;
ssr.uniforms.inv_camera_projection = inv_camera_projection;
ssr.uniforms.camera_view_matrix = world_to_view;
ssr.uniforms.camera_world_matrix = view_to_world;

let mut encoder = device.create_command_encoder(&Default::default());
// ... render the scene color/depth/normal/roughness (+ optional velocity) first ...
ssr.render(&queue, &mut encoder);
queue.submit([encoder.finish()]);

// Sample `ssr.ssr_view()` in a composite pass. RGB is reflected radiance
// premultiplied by coverage in alpha. Apply the material BRDF and blend the
// environment by `1 - coverage` (like three.js' indirectSpecular context).
```

`ssr.render` records all passes into the supplied encoder and uploads
`ssr.uniforms` before recording. Previous camera matrices, previous depth/normal
and history are captured automatically for the next frame.

### Outputs

| Method | Description |
| --- | --- |
| `ssr_view()` | Final reflection: denoised when enabled, otherwise raw SSR. |
| `raw_view()` | Raw SSR trace output (premultiplied radiance + coverage). |
| `hit_distance_view()` | World-space SSR hit distance (`1e4` = environment miss). |
| `temporal_view()` | Temporal resolve output when denoising is enabled. |
| `denoised_view()` | Recurrent denoise output when denoising is enabled. |

When denoising is disabled, final output has the scaled SSR resolution
(`ssr_size()`). With denoising enabled, temporal resolve and denoise run at the
full source resolution (`output_size()`), while `raw_view()` and
`hit_distance_view()` stay at `ssr_size()`.

### Color/coverage convention

The SSR buffer stores reflected radiance in RGB and coverage in alpha, both
premultiplied by coverage (and by `SsrParams::intensity`). This matches
three.js' `builtinIndirectSpecularContext`: a material adds the reflection,
applies its BRDF, and scales its own environment radiance by `1 - coverage`.
`SsrParams::max_luminance` caps HDR hit radiance, and `screen_edge_fade` fades
coverage near screen borders so the environment takes over there.

## Conventions

- Standard WebGPU depth range `[0, 1]`, not reversed; perspective cameras only.
- Column-major matrices, like three.js / `glam`.
- `camera_view_matrix` is world-to-view; `camera_world_matrix` is view-to-world.
  Near/far planes and `tan(fov_y / 2)` are derived from the projection matrix.
- Textures use a top-left UV origin.
- `color_input` is HDR scene radiance sampled before SSR compositing; alpha is
  treated as history support (`1.0` for an opaque beauty buffer).
- `normal_input` is plain signed `vec3` or signed octahedral `vec2`, optionally
  transformed from world space. The supplied normal texture should use
  nearest/point filtering for octahedral encoding.
- `roughness_input` stores perceptual roughness in `[0, 1]` in the selected
  channel. Three.js' `metalRoughness.g` layout corresponds to
  `RoughnessChannel::Green`; packing roughness into normal alpha corresponds to
  `RoughnessChannel::Alpha`.
- Optional `velocity_input.xy` is the NDC motion vector
  `current_ndc - previous_ndc` (Y up), matching three.js' velocity MRT. Without
  it, camera motion is reconstructed from depth and previous matrices, so
  moving objects need a velocity texture for correct reprojection.
- `depth_input` must be single-sample; for combined depth-stencil formats use
  `TextureAspect::DepthOnly` on the view.
- `output_format` must be a four-channel float format with render-attachment
  support; `Rgba16Float` is recommended and is what the examples use.

## WebGL2 / GL backend

The crate runs on the wgpu GL backend (OpenGL ES 3.0 / WebGL2 class hardware)
without compute shaders or storage textures. The implementation deliberately:

- uses only fullscreen fragment render passes (no compute, no storage
  buffers/textures),
- samples depth through a nearest sampler rather than `textureLoad` (which
  returns zero for depth on the GL/WebGL2 backend),
- does all bilinear filtering manually with 4 nearest `textureSampleLevel`
  taps, so no float texture filtering extension is needed,
- uses at most 2 MRT color attachments per pass,
- copies previous depth into a `Depth32Float` target via `@builtin(frag_depth)`
  instead of requiring `COPY_SRC` on the caller's depth texture.

`Cargo.toml` enables `wgpu`'s `webgl` feature for `wasm32` targets, so the
WebGL2 fallback is available in browsers. The only hard requirements beyond
WebGL2 core / OpenGL ES 3.0 are:

- renderable half-float color targets (`R16Float` internal hit-distance/frame
  weight targets and `Rgba16Float` for `output_format`); in WebGL2 this requires
  `EXT_color_buffer_float` (or half-float color-buffer support), which is widely
  available. There is no 8-bit fallback because HDR reflections and hit
  distances require floating-point storage.
- `dpdx`/`dpdy` fragment derivatives (core in GLSL ES 3.00).

When tested headlessly with Mesa llvmpipe on both `WGPU_BACKEND=vulkan` and
`WGPU_BACKEND=gl`, the `ssr-demo` crate's `ssr_demo` binary produced matching
output statistics and `ssr_smoke` (all normal/roughness/velocity/scale/denoise
specializations, reset and resize) ran cleanly on both backends.

## Demos

The offscreen demos live in the workspace under `demos/ssr-demo`:

```sh
# Offscreen scene -> target/demos/ssr/{combined,denoised,compare,coverage}.png
cargo run -p ssr-demo
WGPU_BACKEND=gl cargo run -p ssr-demo

# All pipeline specializations + reset/resize, both backends:
cargo run -p ssr-demo --bin ssr_smoke
WGPU_BACKEND=gl cargo run -p ssr-demo --bin ssr_smoke
```

`ssr_demo` renders the shared reflective-floor scene for 8 frames (testing
temporal accumulation), using plain view-space normals, a roughness texture, no
velocity texture (camera-only reprojection), and binary hit refinement.
`compare.png` shows denoised output on the left and raw stochastic SSR on the
right.

## Limitations / differences from three.js example

- Only the stochastic GGX SSR path is ported; the mirror/blur path
  (`stochastic: false`) is not included (that is the separate
  `webgpu_postprocessing_ssr_mirror.html` example).
- Environment importance sampling (`environmentNode` / `envImportanceSampling`
  from older revisions of the example) and multi-bounce `setHistory` feedback
  are not sampled inside the shader. Like current three.js, the SSR pass
  outputs radiance + coverage and the consumer blends the environment/BRDF.
- Set `resolution_scale` in `SsrDescriptor`; changing it requires `resize` or a
  new renderer. Pipeline-time settings (normal encoding/space, roughness
  presence/channel, velocity presence, output format, denoise presence) are
  fixed at construction; recreate the renderer to change them.
- Perspective cameras only; depth range `[0, 1]`, not reversed.
- Denoise radius/edge stopping is tuned for specular/reflection input (the
  `mode: 'specular'` path).

## License

Licensed under either of Apache License, Version 2.0
([`LICENSE-APACHE`](LICENSE-APACHE)) or MIT license
([`LICENSE-MIT`](LICENSE-MIT)), at your option.

The SSR trace, temporal reprojection and recurrent denoise algorithms and WGSL
ports are derived from [three.js], which is MIT licensed. See
[`LICENSE-THREEJS`](LICENSE-THREEJS).

[`wgpu`]: https://wgpu.rs
[three.js]: https://github.com/mrdoob/three.js
