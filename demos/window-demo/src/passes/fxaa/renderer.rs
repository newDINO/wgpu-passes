use demo_harness::GbufferTargets;
use fxaa_pass_wgpu::{FxaaConfig, FxaaRenderer};

use crate::renderer::FINAL_FORMAT;

/// FXAA pass resources and its fullscreen render step.
pub(crate) struct FxaaPass {
    renderer: FxaaRenderer,
}

impl FxaaPass {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self {
            renderer: FxaaRenderer::new(device, FINAL_FORMAT),
        }
    }

    pub(crate) fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        gbuffer: &GbufferTargets,
        final_view: &wgpu::TextureView,
        config: FxaaConfig,
    ) {
        self.renderer.set_config(config);
        self.renderer
            .render(device, queue, encoder, &gbuffer.color_view, final_view);
    }
}
