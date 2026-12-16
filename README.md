# wgpu-passes

A workspace of reusable screen-space render passes for [`wgpu`], plus the
offscreen demos used to exercise them.

| path | crate | published | what it does |
| --- | --- | --- | --- |
| `crates/gtao-pass-wgpu` | `gtao-pass-wgpu` | yes | Ground truth ambient occlusion (GTAO) pass. Intended to run after the depth/normal prepass and before the forward/lighting pass; it is not tied to a post-processing pipeline. |
| `crates/ssr-pass-wgpu` | `ssr-pass-wgpu` | yes | Stochastic screen-space reflections with temporal reprojection and recurrent denoise. |
| `crates/fxaa-pass-wgpu` | `fxaa-pass-wgpu` | yes | Small FXAA post-processing pass. |
| `demos/demo-harness` | `demo-harness` | no | Shared offscreen device, camera, scene G-buffer, readback and image output for the demos. |
| `demos/gtao-demo` | `gtao-demo` | no | Offscreen GTAO demo covering every supported normal mode. |
| `demos/ssr-demo` | `ssr-demo` | no | Offscreen SSR demo plus the `ssr_smoke` specialization smoke test. |
| `demos/fxaa-demo` | `fxaa-demo` | no | Offscreen FXAA demo. |

The three published pass crates remain independent crates with their original
names and public APIs. They share the demo scene and demo plumbing through
`demo-harness`; there is currently no shared published runtime crate.

## Demos

All demos are headless/offscreen and render the same shared scene from
`demo-harness` (a reflective floor, walls, colored blockers and a bright box)
with the same default camera. All outputs go under `target/demos/`, with one
subdirectory per demo:

```sh
# GTAO: target/demos/gtao/{depth,plain_view,plain_world,octa_view,octa_world}_{lit,ao}.png
cargo run -p gtao-demo

# SSR: target/demos/ssr/{combined,denoised,compare,coverage}.png
cargo run -p ssr-demo

# SSR pipeline specializations, reset and resize:
cargo run -p ssr-demo --bin ssr_smoke

# FXAA: target/demos/fxaa/scene.png and target/demos/fxaa/fxaa.png
cargo run -p fxaa-demo
```

Run from the workspace root. The demos need a working wgpu adapter
(Vulkan/Metal/DX12/GL or a software adapter), but no window or display server.

`demo-harness` currently contains only offscreen rendering infrastructure
(headless device, camera math, shared scene, G-buffer targets, readback and
PNG saving). Interactive window demos are not added yet.

## Development

```sh
cargo test --workspace
cargo check --workspace --all-targets
```

Only the crates under `crates/` are meant to be published:

```sh
cargo publish -p gtao-pass-wgpu
cargo publish -p ssr-pass-wgpu
cargo publish -p fxaa-pass-wgpu
```

Workspace dependency entries use `version` + `path`, so publishing strips the
path and resolves the published wgpu/bytemuck versions from crates.io.

### History

The three pass crates were moved from their previous standalone repositories
(`gtao-pass-wgpu`, `ssr-pass-wgpu`, `fxaa-pass-wgpu`) into this workspace. The
old git history was not imported; the previous repositories remain available
if you need their early commit history. No release-blocking migration issues
were identified for the current `0.1.0` versions.

## License

All crates in this workspace are licensed under either of Apache License,
Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE)) or MIT license
([`LICENSE-MIT`](LICENSE-MIT)), at your option.

The GTAO and SSR shaders and algorithms are ported from [three.js], which is
MIT licensed. Their original copyright and license notices are preserved in
`crates/gtao-pass-wgpu/LICENSE-THREEJS` and
`crates/ssr-pass-wgpu/LICENSE-THREEJS`.

[`wgpu`]: https://wgpu.rs
[three.js]: https://github.com/mrdoob/three.js
