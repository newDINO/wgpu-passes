//! Basic headless/offscreen Panini projection demo.
//!
//! The demo renders the shared scene into an offscreen `Rgba8UnormSrgb`
//! texture, runs [`PaniniRenderer`] from that texture into a second offscreen
//! texture, then reads both results back to CPU memory and writes two PNG
//! images:
//!
//! * `target/demos/panini/scene.png`  - the raw perspective scene
//! * `target/demos/panini/panini.png` - the Panini-projected result
//!
//! No window or surface is created, so this works on headless machines as long
//! as wgpu can find an adapter (Vulkan, Metal, DX12, or a software adapter).
//!
//! Run with:
//!
//! ```text
//! cargo run -p panini-demo
//! ```

use demo_harness::{
    DEMO_OUTPUT_ROOT, GbufferTargets, NormalOutput, SceneRenderer, create_2d_texture,
    default_camera, headless_gpu, read_texture_rgba8,
};
use panini_pass_wgpu::{PaniniConfig, PaniniRenderer};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn main() {
    let gpu = headless_gpu("panini offscreen device");
    let device = &gpu.device;
    let queue = &gpu.queue;

    let scene_targets = GbufferTargets::new(device, WIDTH, HEIGHT, FORMAT);
    let scene = SceneRenderer::new(device, FORMAT);
    let camera = default_camera(WIDTH, HEIGHT);

    let panini_texture = create_2d_texture(
        device,
        "offscreen panini texture",
        WIDTH,
        HEIGHT,
        FORMAT,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let panini_view = panini_texture.create_view(&Default::default());

    // The shared demo camera uses a 55 degree vertical field of view. Passing
    // it to the pass makes the Panini distance physically consistent with the
    // perspective projection used to render the scene.
    let panini = PaniniRenderer::with_config(
        device,
        FORMAT,
        PaniniConfig::default()
            .with_distance(1.0)
            .with_vertical_compression(0.0)
            .with_crop_to_fit(1.0)
            .with_fov_y(55.0f32.to_radians()),
    );

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("panini offscreen demo encoder"),
    });

    // 1. Render the shared scene into the first offscreen texture.
    scene.render(
        queue,
        &mut encoder,
        &camera,
        &scene_targets,
        NormalOutput::PlainView,
    );

    // 2. Run the Panini projection from the scene texture into the second
    //    offscreen texture.
    panini.render(
        device,
        queue,
        &mut encoder,
        &scene_targets.color_view,
        &panini_view,
    );

    queue.submit(Some(encoder.finish()));

    let scene_image = read_texture_rgba8(device, queue, &scene_targets.color);
    let panini_image = read_texture_rgba8(device, queue, &panini_texture);

    let output_dir = format!("{DEMO_OUTPUT_ROOT}/panini");
    let scene_path = format!("{output_dir}/scene.png");
    let panini_path = format!("{output_dir}/panini.png");
    scene_image
        .save_png(&scene_path)
        .unwrap_or_else(|error| panic!("failed to write {scene_path}: {error}"));
    panini_image
        .save_png(&panini_path)
        .unwrap_or_else(|error| panic!("failed to write {panini_path}: {error}"));

    println!("wrote {scene_path} (perspective scene)");
    println!("wrote {panini_path} (Panini projection result)");
}
