use demo_harness::{Camera, GbufferTargets, create_fullscreen_pipeline, draw_fullscreen};
use gtao_pass_wgpu::{
    DenoiseParams, GtaoDescriptor, GtaoParams, GtaoRenderer, NormalEncoding, NormalInput,
    NormalSpace,
};

use crate::passes::{create_sampler, sampler_entry, texture_entry};
use crate::renderer::FINAL_FORMAT;

/// GTAO demo pass: format-level pipelines plus size-dependent pass resources.
pub(crate) struct GtaoPass {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    resources: Option<GtaoResources>,
}

struct GtaoResources {
    renderer: GtaoRenderer,
    bind_group: wgpu::BindGroup,
}

impl GtaoPass {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("window demo gtao composite shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("composite.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("window demo gtao composite layout"),
            entries: &[
                texture_entry(0, true),
                texture_entry(1, true),
                sampler_entry(2, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("window demo gtao composite pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline =
            create_fullscreen_pipeline(device, &pipeline_layout, &shader, "fs_main", FINAL_FORMAT);
        let sampler = create_sampler(device, "window demo gtao composite sampler", true);

        Self {
            layout,
            pipeline,
            sampler,
            resources: None,
        }
    }

    pub(crate) fn resize(&mut self, device: &wgpu::Device, gbuffer: &GbufferTargets) {
        let renderer = GtaoRenderer::new(
            device,
            &GtaoDescriptor {
                depth_input: &gbuffer.depth_view,
                normal_input: Some(NormalInput {
                    view: &gbuffer.normal_view,
                    encoding: NormalEncoding::Plain,
                    space: NormalSpace::CameraLocalSpace,
                }),
                ao_format: wgpu::TextureFormat::R8Unorm,
                resolution_scale: 1.0,
                params: GtaoParams::default(),
                denoise: Some(DenoiseParams::default()),
            },
        );
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("window demo gtao composite bind group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&gbuffer.color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(renderer.ao_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        self.resources = Some(GtaoResources {
            renderer,
            bind_group,
        });
    }

    pub(crate) fn render(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        params: &GtaoParams,
        final_view: &wgpu::TextureView,
    ) {
        let Self {
            pipeline,
            resources,
            ..
        } = self;
        let resources = resources
            .as_mut()
            .expect("GTAO resources must be resized before rendering");

        let gtao = &mut resources.renderer;
        gtao.uniforms.camera_projection = camera.projection.to_cols_array_2d();
        gtao.uniforms.inv_camera_projection = camera.inv_projection.to_cols_array_2d();
        gtao.uniforms.camera_view_rotation = camera.view_rotation();
        gtao.uniforms.params = *params;
        gtao.render(queue, encoder);

        draw_fullscreen(encoder, pipeline, &resources.bind_group, final_view);
    }
}
