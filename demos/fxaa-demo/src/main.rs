//! Basic headless/offscreen FXAA demo.
//!
//! The demo renders the shared scene into an offscreen `Rgba8UnormSrgb`
//! texture, runs [`FxaaRenderer`] from that texture into a second offscreen
//! texture, then reads both results back to CPU memory and writes two PNG
//! images:
//!
//! * `target/offscreen-scene.png` - the raw scene
//! * `target/offscreen-fxaa.png`  - the FXAA-filtered result
//!
//! No window or surface is created, so this works on headless machines as long
//! as wgpu can find an adapter (Vulkan, Metal, DX12, or a software adapter).
//!
//! Run with:
//!
//! ```text
//! cargo run -p fxaa-demo
//! ```

use demo_harness::{
    GbufferTargets, NormalOutput, SceneRenderer, create_2d_texture, default_camera, headless_gpu,
    read_texture_rgba8,
};
use fxaa_pass_wgpu::{FxaaConfig, FxaaQuality, FxaaRenderer};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn main() {
    let gpu = headless_gpu("fxaa offscreen device");
    let device = &gpu.device;
    let queue = &gpu.queue;

    let scene_targets = GbufferTargets::new(device, WIDTH, HEIGHT, FORMAT);
    let scene = SceneRenderer::new(device, FORMAT);
    let camera = default_camera(WIDTH, HEIGHT);

    let fxaa_texture = create_2d_texture(
        device,
        "offscreen fxaa texture",
        WIDTH,
        HEIGHT,
        FORMAT,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let fxaa_view = fxaa_texture.create_view(&Default::default());

    // FXAA is a normal render pass: sample the offscreen scene texture and
    // render into another texture with the same target format.
    let fxaa =
        FxaaRenderer::with_config(device, FORMAT, FxaaConfig::for_quality(FxaaQuality::High));

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("offscreen demo encoder"),
    });

    // 1. Render the shared scene into the first offscreen texture.
    scene.render(
        queue,
        &mut encoder,
        &camera,
        &scene_targets,
        NormalOutput::PlainView,
    );

    // 2. Run FXAA from the scene texture into the second offscreen texture.
    fxaa.render(
        device,
        queue,
        &mut encoder,
        &scene_targets.color_view,
        &fxaa_view,
    );

    queue.submit(Some(encoder.finish()));

    let scene_image = read_texture_rgba8(device, queue, &scene_targets.color);
    let fxaa_image = read_texture_rgba8(device, queue, &fxaa_texture);

    scene_image
        .save_png("target/offscreen-scene.png")
        .expect("failed to write target/offscreen-scene.png");
    fxaa_image
        .save_png("target/offscreen-fxaa.png")
        .expect("failed to write target/offscreen-fxaa.png");

    println!("wrote target/offscreen-scene.png (aliased scene)");
    println!("wrote target/offscreen-fxaa.png (FXAA result)");
}
