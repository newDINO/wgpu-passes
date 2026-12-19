use demo_harness::{Camera, GbufferTargets, create_fullscreen_pipeline, draw_fullscreen};
use ssr_pass_wgpu::{
    DenoiseParams, NormalEncoding, NormalInput, NormalSpace, RoughnessChannel, RoughnessInput,
    SsrDescriptor, SsrParams, SsrRenderer, TemporalParams,
};

use super::SsrRenderSettings;
use crate::passes::{create_sampler, sampler_entry, texture_entry};
use crate::renderer::FINAL_FORMAT;

/// SSR demo pass: format-level pipelines plus size-dependent pass resources.
pub(crate) struct SsrPass {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    resources: Option<SsrResources>,
}

struct SsrResources {
    renderer: SsrRenderer,
    bind_group: wgpu::BindGroup,
}

impl SsrPass {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("window demo ssr composite shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("composite.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("window demo ssr composite layout"),
            entries: &[
                texture_entry(0, false),
                texture_entry(1, false),
                texture_entry(2, false),
                sampler_entry(3, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("window demo ssr composite pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline =
            create_fullscreen_pipeline(device, &pipeline_layout, &shader, "fs_main", FINAL_FORMAT);
        let sampler = create_sampler(device, "window demo ssr composite sampler", false);

        Self {
            layout,
            pipeline,
            sampler,
            resources: None,
        }
    }

    pub(crate) fn resize(&mut self, device: &wgpu::Device, gbuffer: &GbufferTargets) {
        let renderer = SsrRenderer::new(
            device,
            &SsrDescriptor {
                color_input: &gbuffer.color_view,
                depth_input: &gbuffer.depth_view,
                normal_input: NormalInput {
                    view: &gbuffer.normal_view,
                    encoding: NormalEncoding::Plain,
                    space: NormalSpace::CameraLocalSpace,
                },
                roughness_input: Some(RoughnessInput {
                    view: &gbuffer.roughness_view,
                    channel: RoughnessChannel::Red,
                }),
                velocity_input: None,
                output_format: wgpu::TextureFormat::Rgba16Float,
                resolution_scale: 1.0,
                params: SsrParams::default(),
                temporal: TemporalParams::default(),
                denoise: Some(DenoiseParams::default()),
            },
        );
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("window demo ssr composite bind group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&gbuffer.color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(renderer.ssr_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(renderer.raw_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        self.resources = Some(SsrResources {
            renderer,
            bind_group,
        });
    }

    pub(crate) fn reset(&mut self) {
        if let Some(resources) = &mut self.resources {
            resources.renderer.reset();
        }
    }

    pub(crate) fn render(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        settings: &SsrRenderSettings,
        final_view: &wgpu::TextureView,
    ) {
        let Self {
            pipeline,
            resources,
            ..
        } = self;
        let resources = resources
            .as_mut()
            .expect("SSR resources must be resized before rendering");

        let ssr = &mut resources.renderer;
        ssr.uniforms.camera_projection = camera.projection.to_cols_array_2d();
        ssr.uniforms.inv_camera_projection = camera.inv_projection.to_cols_array_2d();
        ssr.uniforms.camera_view_matrix = camera.view.to_cols_array_2d();
        ssr.uniforms.camera_world_matrix = camera.world.to_cols_array_2d();
        ssr.uniforms.params = settings.params;
        ssr.uniforms.temporal = settings.temporal;
        ssr.render(queue, encoder);

        draw_fullscreen(encoder, pipeline, &resources.bind_group, final_view);
    }
}
