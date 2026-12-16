// Offscreen SSR + temporal reprojection + recurrent denoise demo.
//
// Run with:
//     cargo run -p ssr-demo
//     WGPU_BACKEND=gl cargo run -p ssr-demo
//
// Renders the shared scene for several frames and writes PNG files into
// target/demos/ssr/:
//     combined.png   - scene lit + denoised reflections
//     denoised.png   - denoised reflection buffer only
//     compare.png    - left: denoised, right: raw
//     coverage.png   - denoised coverage (alpha)
//
// The demo uses the plain view-space normal path and no velocity texture, so it
// exercises camera-only reprojection from depth + previous matrices.

use demo_harness::{
    DEMO_OUTPUT_ROOT, GbufferTargets, NormalOutput, SceneRenderer, create_2d_texture,
    create_fullscreen_pipeline, default_camera, draw_fullscreen, headless_gpu, read_texture_rgba8,
};
use ssr_pass_wgpu::{
    DenoiseParams, NormalEncoding, NormalInput, NormalSpace, RoughnessChannel, RoughnessInput,
    SsrDescriptor, SsrParams, SsrRenderer, TemporalParams,
};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const FRAMES: u32 = 8;

fn main() {
    let gpu = headless_gpu("ssr demo device");
    let device = &gpu.device;
    let queue = &gpu.queue;

    let targets = GbufferTargets::new(device, WIDTH, HEIGHT, wgpu::TextureFormat::Rgba16Float);
    let scene = SceneRenderer::new(device, wgpu::TextureFormat::Rgba16Float);
    let camera = default_camera(WIDTH, HEIGHT);

    // Render the G-buffer (scene color, normals, roughness, depth) once.
    {
        let mut encoder = device.create_command_encoder(&Default::default());
        scene.render(
            queue,
            &mut encoder,
            &camera,
            &targets,
            NormalOutput::PlainView,
        );
        queue.submit([encoder.finish()]);
    }

    let mut ssr = SsrRenderer::new(
        device,
        &SsrDescriptor {
            color_input: &targets.color_view,
            depth_input: &targets.depth_view,
            normal_input: NormalInput {
                view: &targets.normal_view,
                encoding: NormalEncoding::Plain,
                space: NormalSpace::CameraLocalSpace,
            },
            roughness_input: Some(RoughnessInput {
                view: &targets.roughness_view,
                channel: RoughnessChannel::Red,
            }),
            velocity_input: None,
            output_format: wgpu::TextureFormat::Rgba16Float,
            resolution_scale: 1.0,
            params: SsrParams {
                quality: 0.5,
                mirror_bias: 0.0,
                max_distance: 10.0,
                thickness: 0.08,
                intensity: 1.0,
                max_luminance: 35.0,
                screen_edge_fade: 0.15,
                step_exponent: 2.0,
                binary_refine: true,
            },
            temporal: TemporalParams::default(),
            denoise: Some(DenoiseParams::default()),
        },
    );
    ssr.uniforms.camera_projection = camera.projection.to_cols_array_2d();
    ssr.uniforms.inv_camera_projection = camera.inv_projection.to_cols_array_2d();
    ssr.uniforms.camera_view_matrix = camera.view.to_cols_array_2d();
    ssr.uniforms.camera_world_matrix = camera.world.to_cols_array_2d();

    for _ in 0..FRAMES {
        let mut encoder = device.create_command_encoder(&Default::default());
        ssr.render(queue, &mut encoder);
        queue.submit([encoder.finish()]);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("failed to wait for GPU");
    }

    // Composite debug views.
    let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("composite shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("composite.wgsl").into()),
    });
    let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("composite layout"),
        entries: &[
            texture_entry(0),
            texture_entry(1),
            texture_entry(2),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                count: None,
            },
        ],
    });
    let composite_pipeline_layout =
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("composite pipeline layout"),
            bind_group_layouts: &[Some(&composite_layout)],
            immediate_size: 0,
        });
    let composite_sampler = create_nearest_sampler(device);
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
                resource: wgpu::BindingResource::TextureView(ssr.ssr_view()),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(ssr.raw_view()),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(&composite_sampler),
            },
        ],
    });

    let final_texture = create_2d_texture(
        device,
        "final",
        WIDTH,
        HEIGHT,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let final_view = final_texture.create_view(&Default::default());

    let output_dir = format!("{DEMO_OUTPUT_ROOT}/ssr");
    std::fs::create_dir_all(&output_dir).expect("failed to create output directory");

    for (entry, filename) in [
        ("fs_combined", "combined.png"),
        ("fs_reflection", "denoised.png"),
        ("fs_compare", "compare.png"),
        ("fs_coverage", "coverage.png"),
    ] {
        let pipeline = create_fullscreen_pipeline(
            device,
            &composite_pipeline_layout,
            &composite_shader,
            entry,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        draw_fullscreen(&mut encoder, &pipeline, &composite_bind_group, &final_view);
        queue.submit([encoder.finish()]);

        let image = read_texture_rgba8(device, queue, &final_texture);
        let path = format!("{output_dir}/{filename}");
        image
            .save_png(&path)
            .unwrap_or_else(|error| panic!("failed to write {path}: {error}"));

        let mean = image
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[0] as u64 + p[1] as u64 + p[2] as u64)
            .sum::<u64>() as f32
            / (image.pixels.len() / 4) as f32
            / 3.0;
        let non_black = image
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[0] != 0 || p[1] != 0 || p[2] != 0)
            .count();
        println!(
            "Writing {} (mean={:.2}, non-black={:.1}%)",
            path,
            mean,
            non_black as f32 / (image.pixels.len() / 4) as f32 * 100.0
        );
    }

    println!(
        "SSR output size {:?}, raw size {:?}",
        ssr.output_size(),
        ssr.ssr_size()
    );
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn create_nearest_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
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
}
