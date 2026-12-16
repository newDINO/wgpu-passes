// Headless smoke test for all pipeline specializations (normals, roughness,
// velocity, resolution scale, denoise on/off, reset and resize).
//
// Run with:
//     cargo run -p ssr-demo --bin ssr_smoke
//     WGPU_BACKEND=gl cargo run -p ssr-demo --bin ssr_smoke

use demo_harness::{Camera, Vec3, create_2d_texture, headless_gpu};
use ssr_pass_wgpu::{
    DenoiseParams, NormalEncoding, NormalInput, NormalSpace, RoughnessChannel, RoughnessInput,
    SsrDescriptor, SsrParams, SsrRenderer, TemporalParams,
};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;

fn main() {
    let gpu = headless_gpu("ssr smoke device");
    let device = &gpu.device;
    let queue = &gpu.queue;

    let color_tex = create_texture(device, "color", wgpu::TextureFormat::Rgba16Float);
    let color_view = color_tex.create_view(&Default::default());
    let normal_tex = create_texture(device, "normal", wgpu::TextureFormat::Rgba16Float);
    let normal_view = normal_tex.create_view(&Default::default());
    let rough_tex = create_texture(device, "roughness", wgpu::TextureFormat::Rgba8Unorm);
    let rough_view = rough_tex.create_view(&Default::default());
    let vel_tex = create_texture(device, "velocity", wgpu::TextureFormat::Rgba16Float);
    let vel_view = vel_tex.create_view(&Default::default());
    let depth_tex = create_texture(device, "depth", wgpu::TextureFormat::Depth32Float);
    let depth_view = depth_tex.create_view(&Default::default());

    let camera = Camera::new(
        Vec3::new(0.0, 2.0, 5.0),
        Vec3::ZERO,
        Vec3::Y,
        60.0f32.to_radians(),
        WIDTH as f32 / HEIGHT as f32,
        0.1,
        100.0,
    );
    let projection = camera.projection.to_cols_array_2d();
    let inv_projection = camera.inv_projection.to_cols_array_2d();
    let view = camera.view.to_cols_array_2d();
    let world = camera.world.to_cols_array_2d();

    // Clear the G-buffer to a foreground surface so all shader paths execute.
    fill_gbuffer(
        device,
        queue,
        &color_view,
        &normal_view,
        Some(&rough_view),
        Some(&vel_view),
        &depth_view,
        false,
    );

    let modes = [
        (
            "plain_view_denoise",
            NormalInput {
                view: &normal_view,
                encoding: NormalEncoding::Plain,
                space: NormalSpace::CameraLocalSpace,
            },
            Some(RoughnessInput {
                view: &rough_view,
                channel: RoughnessChannel::Red,
            }),
            None,
            Some(DenoiseParams::default()),
            1.0,
        ),
        (
            "octa_view_velocity_halfres",
            NormalInput {
                view: &normal_view,
                encoding: NormalEncoding::OctahedralSigned,
                space: NormalSpace::CameraLocalSpace,
            },
            Some(RoughnessInput {
                view: &rough_view,
                channel: RoughnessChannel::Green,
            }),
            Some(&vel_view),
            Some(DenoiseParams {
                radius: 2.0,
                adaptive_trust: 0.0,
                ..Default::default()
            }),
            0.5,
        ),
        (
            "plain_world_no_roughness",
            NormalInput {
                view: &normal_view,
                encoding: NormalEncoding::Plain,
                space: NormalSpace::WorldSpace,
            },
            None,
            None,
            Some(DenoiseParams::default()),
            1.0,
        ),
        (
            "octa_world_raw_only",
            NormalInput {
                view: &normal_view,
                encoding: NormalEncoding::OctahedralSigned,
                space: NormalSpace::WorldSpace,
            },
            Some(RoughnessInput {
                view: &rough_view,
                channel: RoughnessChannel::Alpha,
            }),
            Some(&vel_view),
            None,
            0.75,
        ),
    ];

    // Clear normal/color appropriately for octa tests (rg=0 decodes to +Z).
    for (name, normal_input, roughness_input, velocity_input, denoise, scale) in modes {
        fill_gbuffer(
            device,
            queue,
            &color_view,
            &normal_view,
            Some(&rough_view),
            Some(&vel_view),
            &depth_view,
            normal_input.encoding == NormalEncoding::OctahedralSigned,
        );

        let descriptor = SsrDescriptor {
            color_input: &color_view,
            depth_input: &depth_view,
            normal_input,
            roughness_input,
            velocity_input,
            output_format: wgpu::TextureFormat::Rgba16Float,
            resolution_scale: scale,
            params: SsrParams {
                quality: 0.5,
                max_distance: 10.0,
                binary_refine: true,
                ..Default::default()
            },
            temporal: TemporalParams::default(),
            denoise,
        };

        let mut ssr = SsrRenderer::new(device, &descriptor);
        ssr.uniforms.camera_projection = projection;
        ssr.uniforms.inv_camera_projection = inv_projection;
        ssr.uniforms.camera_view_matrix = view;
        ssr.uniforms.camera_world_matrix = world;

        for _ in 0..3 {
            render_frame(device, queue, &mut ssr);
        }
        assert_eq!(
            ssr.ssr_size(),
            (
                (WIDTH as f32 * scale) as u32,
                (HEIGHT as f32 * scale) as u32
            )
        );

        // Exercise reset and resize paths.
        ssr.reset();
        render_frame(device, queue, &mut ssr);
        ssr.resize(device, &descriptor);
        render_frame(device, queue, &mut ssr);
        render_frame(device, queue, &mut ssr);

        println!(
            "ok {name}: ssr={:?} output={:?}",
            ssr.ssr_size(),
            ssr.output_size()
        );
    }

    println!("all SSR specializations rendered cleanly");
}

fn render_frame(device: &wgpu::Device, queue: &wgpu::Queue, ssr: &mut SsrRenderer) {
    let mut encoder = device.create_command_encoder(&Default::default());
    ssr.render(queue, &mut encoder);
    queue.submit([encoder.finish()]);
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("failed to wait for GPU");
}

#[allow(clippy::too_many_arguments)]
fn fill_gbuffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    color: &wgpu::TextureView,
    normal: &wgpu::TextureView,
    roughness: Option<&wgpu::TextureView>,
    velocity: Option<&wgpu::TextureView>,
    depth: &wgpu::TextureView,
    octa: bool,
) {
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let normal_clear = if octa {
            wgpu::Color {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 1.0,
            }
        } else {
            wgpu::Color {
                r: 0.0,
                g: 0.0,
                b: 1.0,
                a: 1.0,
            }
        };
        let mut attachments = vec![
            color_attachment(
                color,
                wgpu::Color {
                    r: 0.4,
                    g: 0.6,
                    b: 0.8,
                    a: 1.0,
                },
            ),
            color_attachment(normal, normal_clear),
        ];
        if let Some(view) = roughness {
            attachments.push(color_attachment(
                view,
                wgpu::Color {
                    r: 0.3,
                    g: 0.3,
                    b: 0.3,
                    a: 0.3,
                },
            ));
        }
        if let Some(view) = velocity {
            attachments.push(color_attachment(view, wgpu::Color::TRANSPARENT));
        }
        let attachments = attachments.into_iter().map(Some).collect::<Vec<_>>();

        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fill gbuffer"),
            color_attachments: &attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.5),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    queue.submit([encoder.finish()]);
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("failed to wait for GPU");
}

fn color_attachment(
    view: &wgpu::TextureView,
    color: wgpu::Color,
) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(color),
            store: wgpu::StoreOp::Store,
        },
    }
}

fn create_texture(
    device: &wgpu::Device,
    label: &str,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    create_2d_texture(
        device,
        label,
        WIDTH,
        HEIGHT,
        format,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    )
}
