# wgpu-passes

A workspace of reusable screen-space render passes for [`wgpu`], plus the
offscreen and interactive window demos used to exercise them.

| path | crate | published | what it does |
| --- | --- | --- | --- |
| `crates/gtao-pass-wgpu` | `gtao-pass-wgpu` | yes | Ground truth ambient occlusion (GTAO) pass. Intended to run after the depth/normal prepass and before the forward/lighting pass; it is not tied to a post-processing pipeline. |
| `crates/ssr-pass-wgpu` | `ssr-pass-wgpu` | yes | Stochastic screen-space reflections with temporal reprojection and recurrent denoise. |
| `crates/fxaa-pass-wgpu` | `fxaa-pass-wgpu` | yes | Small FXAA post-processing pass. |
| `crates/panini-pass-wgpu` | `panini-pass-wgpu` | yes | Panini projection post-processing pass for wide field-of-view perspective renders. |
| `demos/demo-harness` | `demo-harness` | no | Shared offscreen device, camera, scene G-buffer, readback and image output for the demos. |
| `demos/gtao-demo` | `gtao-demo` | no | Offscreen GTAO demo covering every supported normal mode. |
| `demos/ssr-demo` | `ssr-demo` | no | Offscreen SSR demo plus the `ssr_smoke` specialization smoke test. |
| `demos/fxaa-demo` | `fxaa-demo` | no | Offscreen FXAA demo. |
| `demos/panini-demo` | `panini-demo` | no | Offscreen Panini projection demo. |
| `demos/window-demo` | `window-demo` | no | Shared `rlib` for the interactive window demo: winit + wgpu application loop, screen-space pass renderer and tinim-gui controls. |
| `demos/window-demo-native` | `window-demo-native` | no | Native executable for the interactive window demo. |
| `demos/window-demo-web` | `window-demo-web` | no | WebAssembly `cdylib` entry point and page for the interactive window demo. |

The published pass crates remain independent crates with their original names
and public APIs. They share the demo scene and demo plumbing through
`demo-harness`; there is currently no shared published runtime crate.

## Demos

### Interactive window demo

`window-demo` renders the shared scene to a live window using `winit`, draws
the selected pass (`FXAA`, `GTAO`, `SSR` or `Panini`) and overlays `tinim-gui`
controls.
Drag the scene with the mouse or one touch pointer to orbit the camera, use
the wheel to zoom, or use two touch pointers to pinch-zoom and pan the camera.
Adjust the 3D render resolution scale, and pick the effect plus
its parameters from the panel. The panel also shows the window resolution,
internal render resolution and smoothed FPS, and can be collapsed with its
Hide/Show button; the UI always stays at the native window resolution.

The demo is split into three crates like the tinim-gui demo workspace:

| crate | role |
| --- | --- |
| `demos/window-demo` | `rlib` with the shared application, renderer and UI logic |
| `demos/window-demo-native` | native executable |
| `demos/window-demo-web` | `cdylib` for the browser (WebGPU, with WebGL2 fallback) |

Run the native executable:

```sh
cargo run -p window-demo-native
```

Run the web demo with [wasm-pack](https://rustwasm.github.io/wasm-pack/):

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-pack
cd demos/window-demo-web
wasm-pack build --target web
python3 -m http.server 8080
```

Then open <http://localhost:8080>. `index.html` loads the generated
`pkg/window_demo_web.js` and renders into `#wgpu-passes-canvas`.

### Offscreen demos

The offscreen demos are headless and render the same shared scene from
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

# Panini projection: target/demos/panini/scene.png and target/demos/panini/panini.png
cargo run -p panini-demo
```

Run from the workspace root. The offscreen demos need a working wgpu adapter
(Vulkan/Metal/DX12/GL or a software adapter), but no window or display server.
The interactive demo additionally needs a window system (or a browser for the
web build).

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
cargo publish -p panini-pass-wgpu
```

## License

All crates in this workspace are licensed under either of Apache License,
Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE)) or MIT license
([`LICENSE-MIT`](LICENSE-MIT)), at your option.

The GTAO and SSR shaders and algorithms are ported from [three.js], which is
MIT licensed. Their original copyright and license notices are preserved in
`crates/gtao-pass-wgpu/LICENSE-THREEJS` and
`crates/ssr-pass-wgpu/LICENSE-THREEJS`. The interactive demo embeds the Comic
Mono font from the `tinim-gui` demo workspace for its UI text.

[three.js]: https://github.com/mrdoob/three.js
