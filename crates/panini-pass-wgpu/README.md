# panini-pass-wgpu

A reusable Panini projection post-processing pass for [`wgpu`].

Panini projection is a cylindrical-perspective family for wide field-of-view
images. It compresses the stretched sides of a rectilinear perspective render
while keeping vertical lines straight and leaving radial lines through the image
center straight (when vertical compression is zero).

The pass performs inverse mapping: each destination pixel is transformed from
Panini screen space back into the source perspective camera's tangent plane,
then samples the source texture. It is a single fullscreen fragment pass with
no compute shaders, storage buffers, or extra render targets.

## Features

- `distance` controls the Panini projection strength (`0` is identity, `1` is
  the classic Panini projection).
- Optional `vertical_compression` fade toward hard vertical compression.
- `crop_to_fit` scales the projection so the full source image fits the output
  screen.
- `fov_y` matches the projection to the source camera's vertical field of view.
- Works on the wgpu GL / WebGL2 backend as well as Vulkan, Metal, and DX12.

## Installation

```sh
cargo add panini-pass-wgpu
```

## Usage

```rust
use panini_pass_wgpu::{PaniniConfig, PaniniRenderer};

let panini = PaniniRenderer::with_config(
    &device,
    wgpu::TextureFormat::Rgba8UnormSrgb,
    PaniniConfig::default()
        .with_distance(1.0)
        .with_crop_to_fit(1.0)
        .with_fov_y(camera_fov_y_radians),
);

let mut encoder = device.create_command_encoder(&Default::default());
// ... render your perspective scene into `source_view` ...
panini.render(&device, &queue, &mut encoder, &source_view, &destination_view);
queue.submit([encoder.finish()]);
```

The destination texture should have the same resolution and aspect ratio as the
source. The sampler uses clamp-to-edge; with `crop_to_fit < 1` the projected
image no longer fills the screen and border texels are clamped.

## Conventions

- Input is a standard perspective render.
- Textures use a top-left UV origin.
- `distance`: `0.0` is identity, `1.0` is classic Panini, larger values approach
  a cylindrical orthographic projection.
- `vertical_compression`: `0.0` is the general Panini projection; `1.0` applies
  hard vertical compression to the sides.
- `crop_to_fit`: `1.0` fits the full projected source into the output viewport;
  `0.0` leaves the projected extents unscaled.
- `fov_y`: vertical field of view of the source camera in radians. The default is
  `90°`, which lets normalized device coordinates line up with the Panini tangent
  plane, but passing the actual camera FOV gives the physically consistent
  projection. Values are clamped to a valid range before upload, so invalid input
  cannot produce NaN uniforms.

## Demo

The offscreen demo lives in the workspace at `demos/panini-demo`:

```sh
cargo run -p panini-demo
```

It renders the shared demo scene with a 55° vertical FOV and writes
`target/demos/panini/scene.png` (perspective source) and
`target/demos/panini/panini.png` (distance `1.0`, fitted to the screen).

The interactive window demo also exposes the pass as the `Panini` mode with
controls for distance, vertical compression, and crop-to-fit; it uses the
current orbit camera FOV automatically.

## Limitations

- Perspective source render only; the effect is a 2D post-process and does not
  change scene rendering or depth/lighting passes.
- `distance == 0` and `vertical_compression == 0` is an exact identity mapping.

## License

Licensed under either of Apache License, Version 2.0
([`LICENSE-APACHE`](LICENSE-APACHE)) or MIT license
([`LICENSE-MIT`](LICENSE-MIT)), at your option.

The parameterization follows the general Panini projection described by
T. K. Sharpless, Bruno Postle, and Daniel M. German and the Panini projection
implementations in Unreal Engine and Unity's Universal Render Pipeline.
