//! Shared scene rendering, screen-space pass dispatch and surface presentation.

use demo_harness::{
    Camera, GbufferTargets, NormalOutput, SceneRenderer, create_2d_texture,
    create_fullscreen_pipeline, default_camera, draw_fullscreen,
};

use crate::passes::{
    DemoMode, FxaaPass, GtaoPass, PaniniPass, PassParams, SsrPass, create_sampler, sampler_entry,
    texture_entry,
};

/// Format of the scene G-buffer and HDR SSR inputs.
pub(crate) const SCENE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Format of the final 3D image that the UI pass is composited over.
pub(crate) const FINAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Smallest supported render resolution scale.
pub(crate) const MIN_RENDER_SCALE: f32 = 0.25;
/// Largest supported render resolution scale.
pub(crate) const MAX_RENDER_SCALE: f32 = 1.0;

pub(crate) fn sanitize_render_scale(scale: f32) -> f32 {
    if scale.is_finite() {
        scale.clamp(MIN_RENDER_SCALE, MAX_RENDER_SCALE)
    } else {
        1.0
    }
}

/// Computes the offscreen 3D render resolution from the native output size.
pub(crate) fn scaled_render_size(width: u32, height: u32, scale: f32) -> (u32, u32) {
    let scale = sanitize_render_scale(scale);
    let width = ((width as f32 * scale).round() as u32).max(1);
    let height = ((height as f32 * scale).round() as u32).max(1);
    (width, height)
}

/// Everything the GPU renderer needs for one frame, filled by the demo UI.
#[derive(Clone, Copy, Debug)]
pub struct RenderParams {
    pub camera: Camera,
    /// Scalar applied to the native output size to obtain the 3D render
    /// resolution. UI rendering always stays at the native output size.
    pub render_scale: f32,
    pub pass: PassParams,
}

impl Default for RenderParams {
    fn default() -> Self {
        Self {
            camera: default_camera(16, 9),
            render_scale: 1.0,
            pass: PassParams::default(),
        }
    }
}

/// Formats the final image onto the surface target.
struct Presenter {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
}

impl Presenter {
    fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("window demo present shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/present.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("window demo present layout"),
            entries: &[texture_entry(0, true), sampler_entry(1, true)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("window demo present pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline =
            create_fullscreen_pipeline(device, &pipeline_layout, &shader, "fs_main", target_format);
        let sampler = create_sampler(device, "window demo present sampler", true);

        Self {
            layout,
            pipeline,
            sampler,
        }
    }

    fn bind_group(&self, device: &wgpu::Device, source: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("window demo present bind group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }
}

/// Renders the shared scene into an offscreen G-buffer, applies the selected
/// screen-space pass, then presents the result to the swapchain target.
pub struct DemoRenderer {
    scene: SceneRenderer,
    presenter: Presenter,
    gbuffer: GbufferTargets,
    _final_texture: wgpu::Texture,
    final_view: wgpu::TextureView,
    present_bind_group: wgpu::BindGroup,
    fxaa: FxaaPass,
    gtao: GtaoPass,
    ssr: SsrPass,
    panini: PaniniPass,
    output_width: u32,
    output_height: u32,
    render_width: u32,
    render_height: u32,
    render_scale: f32,
    last_mode: Option<DemoMode>,
}

impl DemoRenderer {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let output_width = width.max(1);
        let output_height = height.max(1);
        let render_scale = 1.0;
        let (render_width, render_height) =
            scaled_render_size(output_width, output_height, render_scale);
        let scene = SceneRenderer::new(device, SCENE_FORMAT);
        let presenter = Presenter::new(device, target_format);
        let gbuffer = GbufferTargets::new(device, render_width, render_height, SCENE_FORMAT);
        let final_texture = create_2d_texture(
            device,
            "window demo final",
            render_width,
            render_height,
            FINAL_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let final_view = final_texture.create_view(&Default::default());
        let present_bind_group = presenter.bind_group(device, &final_view);
        let fxaa = FxaaPass::new(device);
        let mut gtao = GtaoPass::new(device);
        gtao.resize(device, &gbuffer);
        let mut ssr = SsrPass::new(device);
        ssr.resize(device, &gbuffer);
        let panini = PaniniPass::new(device);
        Self {
            scene,
            presenter,
            gbuffer,
            _final_texture: final_texture,
            final_view,
            present_bind_group,
            fxaa,
            gtao,
            ssr,
            panini,
            output_width,
            output_height,
            render_width,
            render_height,
            render_scale,
            last_mode: None,
        }
    }

    /// The current offscreen 3D render resolution in pixels.
    pub fn render_size(&self) -> (u32, u32) {
        (self.render_width, self.render_height)
    }

    /// Recreates the offscreen 3D resources for a new native window size.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let output_width = width.max(1);
        let output_height = height.max(1);
        if output_width == self.output_width && output_height == self.output_height {
            return;
        }
        self.output_width = output_width;
        self.output_height = output_height;
        self.sync_render_size(device);
    }

    fn sync_render_size(&mut self, device: &wgpu::Device) {
        let (render_width, render_height) =
            scaled_render_size(self.output_width, self.output_height, self.render_scale);
        if render_width == self.render_width && render_height == self.render_height {
            return;
        }
        self.render_width = render_width;
        self.render_height = render_height;

        let gbuffer = GbufferTargets::new(device, render_width, render_height, SCENE_FORMAT);
        let final_texture = create_2d_texture(
            device,
            "window demo final",
            render_width,
            render_height,
            FINAL_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let final_view = final_texture.create_view(&Default::default());
        let present_bind_group = self.presenter.bind_group(device, &final_view);

        self.gbuffer = gbuffer;
        self._final_texture = final_texture;
        self.final_view = final_view;
        self.present_bind_group = present_bind_group;
        self.gtao.resize(device, &self.gbuffer);
        self.ssr.resize(device, &self.gbuffer);
        self.last_mode = None;
    }

    /// Records the scene, the selected screen-space pass, the composite and
    /// finally the present pass into `surface_view`.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        surface_view: &wgpu::TextureView,
        params: &RenderParams,
    ) {
        self.render_scale = sanitize_render_scale(params.render_scale);
        self.sync_render_size(device);

        self.scene.render(
            queue,
            encoder,
            &params.camera,
            &self.gbuffer,
            NormalOutput::PlainView,
        );

        match &params.pass {
            PassParams::Fxaa(config) => {
                self.fxaa.render(
                    device,
                    queue,
                    encoder,
                    &self.gbuffer,
                    &self.final_view,
                    *config,
                );
            }
            PassParams::Gtao(gtao) => {
                self.gtao
                    .render(queue, encoder, &params.camera, gtao, &self.final_view);
            }
            PassParams::Ssr(ssr) => {
                if self.last_mode != Some(DemoMode::Ssr) {
                    // Drop any history from an earlier visit so re-entering SSR starts clean.
                    self.ssr.reset();
                }
                self.ssr
                    .render(queue, encoder, &params.camera, ssr, &self.final_view);
            }
            PassParams::Panini(config) => {
                self.panini.render(
                    device,
                    queue,
                    encoder,
                    &self.gbuffer,
                    &self.final_view,
                    *config,
                );
            }
        }
        self.last_mode = Some(params.pass.mode());

        draw_fullscreen(
            encoder,
            &self.presenter.pipeline,
            &self.present_bind_group,
            surface_view,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_shader(source: &str) {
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
    fn demo_shaders_are_valid_wgsl() {
        validate_shader(include_str!("shaders/present.wgsl"));
        validate_shader(include_str!("passes/gtao/composite.wgsl"));
        validate_shader(include_str!("passes/ssr/composite.wgsl"));
    }

    #[test]
    fn render_size_scales_and_clamps() {
        assert_eq!(scaled_render_size(1280, 800, 1.0), (1280, 800));
        assert_eq!(scaled_render_size(1280, 800, 0.75), (960, 600));
        assert_eq!(scaled_render_size(1280, 800, 0.25), (320, 200));
        assert_eq!(scaled_render_size(1, 1, 0.25), (1, 1));
        assert_eq!(scaled_render_size(1280, 800, 0.0), (320, 200));
        assert_eq!(scaled_render_size(1280, 800, 4.0), (1280, 800));
        assert_eq!(scaled_render_size(1280, 800, f32::NAN), (1280, 800));
    }
}
