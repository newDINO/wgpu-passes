use demo_harness::GbufferTargets;
use panini_pass_wgpu::{PaniniConfig, PaniniRenderer};

use crate::renderer::FINAL_FORMAT;

/// Panini projection pass resources and its fullscreen render step.
pub(crate) struct PaniniPass {
    renderer: PaniniRenderer,
}

impl PaniniPass {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self {
            renderer: PaniniRenderer::new(device, FINAL_FORMAT),
        }
    }

    pub(crate) fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        gbuffer: &GbufferTargets,
        final_view: &wgpu::TextureView,
        config: PaniniConfig,
    ) {
        self.renderer.set_config(config);
        self.renderer
            .render(device, queue, encoder, &gbuffer.color_view, final_view);
    }
}
