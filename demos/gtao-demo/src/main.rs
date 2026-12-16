// Offscreen GTAO demo.
//
// Run with:
//     cargo run -p gtao-demo
//
// It renders every supported normal mode and writes two PNG files per mode
// into target/demos/gtao/:
//     <mode>_lit.png  - lit scene with AO applied
//     <mode>_ao.png   - the final AO buffer (white = unoccluded)
//
// Modes: depth, plain_view, plain_world, octa_view, octa_world.

use demo_harness::{
    DEMO_OUTPUT_ROOT, GbufferTargets, NormalOutput, SceneRenderer, create_2d_texture,
    create_fullscreen_pipeline, default_camera, draw_fullscreen, headless_gpu, read_texture_rgba8,
};
use gtao_pass_wgpu::{
    DenoiseParams, GtaoDescriptor, GtaoParams, GtaoRenderer, NormalEncoding, NormalInput,
    NormalSpace,
};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;

/// A normal representation rendered by the demo.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NormalMode {
    Depth,
    PlainView,
    PlainWorld,
    OctaView,
    OctaWorld,
}

impl NormalMode {
    const ALL: [NormalMode; 5] = [
        NormalMode::Depth,
        NormalMode::PlainView,
        NormalMode::PlainWorld,
        NormalMode::OctaView,
        NormalMode::OctaWorld,
    ];

    fn name(self) -> &'static str {
        match self {
            NormalMode::Depth => "depth",
            NormalMode::PlainView => "plain_view",
            NormalMode::PlainWorld => "plain_world",
            NormalMode::OctaView => "octa_view",
            NormalMode::OctaWorld => "octa_world",
        }
    }

    /// The scene G-buffer representation used for this mode.
    ///
    /// The depth mode does not consume the normal texture, so it can reuse the
    /// plain view-space output.
    fn normal_output(self) -> NormalOutput {
        match self {
            NormalMode::Depth | NormalMode::PlainView => NormalOutput::PlainView,
            NormalMode::PlainWorld => NormalOutput::PlainWorld,
            NormalMode::OctaView => NormalOutput::OctaView,
            NormalMode::OctaWorld => NormalOutput::OctaWorld,
        }
    }

    fn normal_input<'a>(self, view: &'a wgpu::TextureView) -> Option<NormalInput<'a>> {
        let (encoding, space) = match self {
            NormalMode::Depth => return None,
            NormalMode::PlainView => (NormalEncoding::Plain, NormalSpace::CameraLocalSpace),
            NormalMode::PlainWorld => (NormalEncoding::Plain, NormalSpace::WorldSpace),
            NormalMode::OctaView => (
                NormalEncoding::OctahedralSigned,
                NormalSpace::CameraLocalSpace,
            ),
            NormalMode::OctaWorld => (NormalEncoding::OctahedralSigned, NormalSpace::WorldSpace),
        };
        Some(NormalInput {
            view,
            encoding,
            space,
        })
    }
}

fn main() {
    let gpu = headless_gpu("gtao demo device");
    let device = &gpu.device;
    let queue = &gpu.queue;

    let targets = GbufferTargets::new(device, WIDTH, HEIGHT, wgpu::TextureFormat::Rgba8Unorm);
    let scene = SceneRenderer::new(device, wgpu::TextureFormat::Rgba8Unorm);
    let camera = default_camera(WIDTH, HEIGHT);

    let readback_usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
    let final_texture = create_2d_texture(
        device,
        "final",
        WIDTH,
        HEIGHT,
        wgpu::TextureFormat::Rgba8Unorm,
        readback_usage,
    );
    let final_view = final_texture.create_view(&Default::default());
    let ao_debug_texture = create_2d_texture(
        device,
        "ao debug",
        WIDTH,
        HEIGHT,
        wgpu::TextureFormat::Rgba8Unorm,
        readback_usage,
    );
    let ao_debug_view = ao_debug_texture.create_view(&Default::default());

    let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("composite shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("composite.wgsl").into()),
    });
    let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("composite layout"),
        entries: &[
            texture_entry(0, wgpu::TextureSampleType::Float { filterable: true }),
            texture_entry(1, wgpu::TextureSampleType::Float { filterable: true }),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let composite_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("composite sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let composite_pipeline_layout =
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("composite pipeline layout"),
            bind_group_layouts: &[Some(&composite_layout)],
            immediate_size: 0,
        });
    let composite_pipeline = create_fullscreen_pipeline(
        device,
        &composite_pipeline_layout,
        &composite_shader,
        "fs_main",
        wgpu::TextureFormat::Rgba8Unorm,
    );
    let ao_pipeline = create_fullscreen_pipeline(
        device,
        &composite_pipeline_layout,
        &composite_shader,
        "fs_ao",
        wgpu::TextureFormat::Rgba8Unorm,
    );

    let output_dir = format!("{DEMO_OUTPUT_ROOT}/gtao");
    std::fs::create_dir_all(&output_dir).expect("failed to create output directory");

    let mut mode_ao_pixels: Vec<(NormalMode, Vec<u8>)> = Vec::new();

    for mode in NormalMode::ALL {
        let mut gtao = GtaoRenderer::new(
            device,
            &GtaoDescriptor {
                depth_input: &targets.depth_view,
                normal_input: mode.normal_input(&targets.normal_view),
                ao_format: wgpu::TextureFormat::R8Unorm,
                resolution_scale: 1.0,
                params: GtaoParams::default(),
                denoise: Some(DenoiseParams::default()),
            },
        );
        gtao.uniforms.camera_projection = camera.projection.to_cols_array_2d();
        gtao.uniforms.inv_camera_projection = camera.inv_projection.to_cols_array_2d();
        gtao.uniforms.camera_view_rotation = camera.view_rotation();

        let composite_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("composite bind group"),
            layout: &composite_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&targets.color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(gtao.ao_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&composite_sampler),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&Default::default());
        scene.render(queue, &mut encoder, &camera, &targets, mode.normal_output());
        gtao.render(queue, &mut encoder);

        draw_fullscreen(
            &mut encoder,
            &composite_pipeline,
            &composite_bind_group,
            &final_view,
        );
        draw_fullscreen(
            &mut encoder,
            &ao_pipeline,
            &composite_bind_group,
            &ao_debug_view,
        );
        queue.submit([encoder.finish()]);

        let final_image = read_texture_rgba8(device, queue, &final_texture);
        let ao_image = read_texture_rgba8(device, queue, &ao_debug_texture);

        let lit_path = format!("{output_dir}/{}_lit.png", mode.name());
        let ao_path = format!("{output_dir}/{}_ao.png", mode.name());
        final_image
            .save_png(&lit_path)
            .unwrap_or_else(|error| panic!("failed to write {lit_path}: {error}"));
        ao_image
            .save_png(&ao_path)
            .unwrap_or_else(|error| panic!("failed to write {ao_path}: {error}"));
        println!("Writing {lit_path}");
        println!("Writing {ao_path}");

        mode_ao_pixels.push((mode, ao_image.pixels));
    }

    report_ao_differences(&mode_ao_pixels, WIDTH as usize, HEIGHT as usize);
}

/// Statistics of the per-pixel difference between two AO buffers.
struct AoDiffStats {
    /// Standard deviation of `other - reference`, in AO units (0..1).
    std_dev: f32,
    /// Mean absolute difference, in AO units.
    mean_abs: f32,
    /// Largest absolute difference, in AO units.
    max_abs: f32,
    /// Percentage of pixels whose 8-bit value differs at all.
    differing_percent: f32,
}

fn report_ao_differences(mode_ao_pixels: &[(NormalMode, Vec<u8>)], width: usize, height: usize) {
    let reference = mode_ao_pixels
        .iter()
        .find(|(mode, _)| *mode == NormalMode::PlainView)
        .map(|(_, pixels)| pixels.as_slice())
        .expect("plain_view mode should have run");

    println!("\nAO difference vs plain_view (view-space reference):");
    println!(
        "{:<12} {:>10} {:>10} {:>10} {:>10}",
        "mode", "std_dev", "mean_abs", "max_abs", "diff_px%"
    );
    for (mode, pixels) in mode_ao_pixels {
        let stats = compare_ao(reference, pixels, width, height);
        println!(
            "{:<12} {:>10.6} {:>10.6} {:>10.6} {:>9.3}%",
            mode.name(),
            stats.std_dev,
            stats.mean_abs,
            stats.max_abs,
            stats.differing_percent,
        );
    }
}

fn compare_ao(reference: &[u8], other: &[u8], width: usize, height: usize) -> AoDiffStats {
    const TO_UNIT: f32 = 1.0 / 255.0;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut differing = 0usize;

    for y in 0..height {
        for x in 0..width {
            // The AO debug texture is RGBA8 and stores AO in every channel.
            let index = (y * width + x) * 4;
            let reference_value = reference[index] as f32 * TO_UNIT;
            let other_value = other[index] as f32 * TO_UNIT;
            let difference = other_value - reference_value;

            sum += difference as f64;
            sum_sq += (difference * difference) as f64;
            sum_abs += difference.abs() as f64;
            max_abs = max_abs.max(difference.abs());
            if difference != 0.0 {
                differing += 1;
            }
        }
    }

    let count = (width * height) as f64;
    let mean = sum / count;
    let variance = (sum_sq / count) - mean * mean;

    AoDiffStats {
        std_dev: variance.max(0.0).sqrt() as f32,
        mean_abs: (sum_abs / count) as f32,
        max_abs,
        differing_percent: differing as f32 / count as f32 * 100.0,
    }
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_shader_is_valid_wgsl() {
        let source = include_str!("composite.wgsl");
        let module = wgpu::naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("invalid WGSL: {error}"));
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|error| panic!("invalid WGSL module: {error}"));
    }

    #[test]
    fn ao_diff_stats_match_a_single_differing_pixel() {
        // 2x2 RGBA8 image, all AO values zero.
        let reference = [0u8; 16];
        let mut other = reference;
        // Make the third pixel fully white (AO = 1).
        other[8..12].fill(255);

        let stats = compare_ao(&reference, &other, 2, 2);
        assert_eq!(stats.differing_percent, 25.0);
        assert!((stats.mean_abs - 0.25).abs() < 1e-6);
        assert!((stats.max_abs - 1.0).abs() < 1e-6);
        assert!((stats.std_dev - 0.1875f32.sqrt()).abs() < 1e-6);
    }
}
