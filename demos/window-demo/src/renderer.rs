//! Offscreen scene rendering, screen-space pass dispatch and surface presentation.

use demo_harness::{
    Camera, GbufferTargets, NormalOutput, SceneRenderer, create_2d_texture,
    create_fullscreen_pipeline, default_camera, draw_fullscreen,
};
use fxaa_pass_wgpu::{FxaaConfig, FxaaRenderer};
use gtao_pass_wgpu::{
    DenoiseParams as GtaoDenoiseParams, GtaoDescriptor, GtaoParams, GtaoRenderer, NormalEncoding,
    NormalInput, NormalSpace,
};
use ssr_pass_wgpu::{
    DenoiseParams as SsrDenoiseParams, NormalEncoding as SsrNormalEncoding,
    NormalInput as SsrNormalInput, NormalSpace as SsrNormalSpace, RoughnessChannel, RoughnessInput,
    SsrDescriptor, SsrParams, SsrRenderer, TemporalParams,
};

/// Format of the scene G-buffer and HDR SSR inputs.
const SCENE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Format of the final 3D image that the UI pass is composited over.
const FINAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Which screen-space effect the interactive demo runs on the shared scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DemoMode {
    Fxaa,
    Gtao,
    Ssr,
}

impl DemoMode {
    pub const ALL: [DemoMode; 3] = [DemoMode::Fxaa, DemoMode::Gtao, DemoMode::Ssr];

    pub fn label(self) -> &'static str {
        match self {
            DemoMode::Fxaa => "FXAA",
            DemoMode::Gtao => "GTAO",
            DemoMode::Ssr => "SSR",
        }
    }
}

/// Per-frame SSR pass parameters.
#[derive(Clone, Copy, Debug)]
pub struct SsrRenderSettings {
    pub params: SsrParams,
    pub temporal: TemporalParams,
}

impl Default for SsrRenderSettings {
    fn default() -> Self {
        Self {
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
        }
    }
}

/// Everything the GPU renderer needs for one frame, filled by the demo UI.
#[derive(Clone, Copy, Debug)]
pub struct RenderParams {
    pub camera: Camera,
    pub mode: DemoMode,
    pub fxaa: FxaaConfig,
    pub gtao: GtaoParams,
    pub ssr: SsrRenderSettings,
}

impl Default for RenderParams {
    fn default() -> Self {
        Self {
            camera: default_camera(16, 9),
            mode: DemoMode::Fxaa,
            fxaa: FxaaConfig::default(),
            gtao: GtaoParams::default(),
            ssr: SsrRenderSettings::default(),
        }
    }
}

/// Pipelines and layouts that only depend on the surface target format.
struct Pipelines {
    fxaa: FxaaRenderer,
    present_layout: wgpu::BindGroupLayout,
    present_pipeline: wgpu::RenderPipeline,
    present_sampler: wgpu::Sampler,
    gtao_layout: wgpu::BindGroupLayout,
    gtao_pipeline: wgpu::RenderPipeline,
    gtao_sampler: wgpu::Sampler,
    ssr_layout: wgpu::BindGroupLayout,
    ssr_pipeline: wgpu::RenderPipeline,
    ssr_sampler: wgpu::Sampler,
}

fn texture_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32, filtering: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(if filtering {
            wgpu::SamplerBindingType::Filtering
        } else {
            wgpu::SamplerBindingType::NonFiltering
        }),
        count: None,
    }
}

impl Pipelines {
    fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let fxaa = FxaaRenderer::new(device, FINAL_FORMAT);

        let present_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("window demo present shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/present.wgsl").into()),
        });
        let present_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("window demo present layout"),
            entries: &[texture_entry(0, true), sampler_entry(1, true)],
        });
        let present_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("window demo present pipeline layout"),
                bind_group_layouts: &[Some(&present_layout)],
                immediate_size: 0,
            });
        let present_pipeline = create_fullscreen_pipeline(
            device,
            &present_pipeline_layout,
            &present_shader,
            "fs_main",
            target_format,
        );
        let present_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("window demo present sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let gtao_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("window demo gtao composite shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gtao_composite.wgsl").into()),
        });
        let gtao_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("window demo gtao composite layout"),
            entries: &[
                texture_entry(0, true),
                texture_entry(1, true),
                sampler_entry(2, true),
            ],
        });
        let gtao_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("window demo gtao composite pipeline layout"),
            bind_group_layouts: &[Some(&gtao_layout)],
            immediate_size: 0,
        });
        let gtao_pipeline = create_fullscreen_pipeline(
            device,
            &gtao_pipeline_layout,
            &gtao_shader,
            "fs_main",
            FINAL_FORMAT,
        );
        let gtao_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("window demo gtao composite sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let ssr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("window demo ssr composite shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/ssr_composite.wgsl").into()),
        });
        let ssr_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("window demo ssr composite layout"),
            entries: &[
                texture_entry(0, false),
                texture_entry(1, false),
                texture_entry(2, false),
                sampler_entry(3, false),
            ],
        });
        let ssr_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("window demo ssr composite pipeline layout"),
            bind_group_layouts: &[Some(&ssr_layout)],
            immediate_size: 0,
        });
        let ssr_pipeline = create_fullscreen_pipeline(
            device,
            &ssr_pipeline_layout,
            &ssr_shader,
            "fs_main",
            FINAL_FORMAT,
        );
        let ssr_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("window demo ssr composite sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        Self {
            fxaa,
            present_layout,
            present_pipeline,
            present_sampler,
            gtao_layout,
            gtao_pipeline,
            gtao_sampler,
            ssr_layout,
            ssr_pipeline,
            ssr_sampler,
        }
    }
}

/// Targets and pass bind groups sized to the current window.
struct SizeResources {
    gbuffer: GbufferTargets,
    _final_texture: wgpu::Texture,
    final_view: wgpu::TextureView,
    present_bind_group: wgpu::BindGroup,
    gtao: GtaoRenderer,
    gtao_bind_group: wgpu::BindGroup,
    ssr: SsrRenderer,
    ssr_bind_group: wgpu::BindGroup,
}

impl SizeResources {
    fn new(device: &wgpu::Device, pipelines: &Pipelines, width: u32, height: u32) -> Self {
        let gbuffer = GbufferTargets::new(device, width, height, SCENE_FORMAT);
        let final_texture = create_2d_texture(
            device,
            "window demo final",
            width,
            height,
            FINAL_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let final_view = final_texture.create_view(&Default::default());

        let present_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("window demo present bind group"),
            layout: &pipelines.present_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&final_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&pipelines.present_sampler),
                },
            ],
        });

        let gtao = GtaoRenderer::new(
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
                denoise: Some(GtaoDenoiseParams::default()),
            },
        );
        let gtao_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("window demo gtao composite bind group"),
            layout: &pipelines.gtao_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&gbuffer.color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(gtao.ao_view()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&pipelines.gtao_sampler),
                },
            ],
        });

        let ssr = SsrRenderer::new(
            device,
            &SsrDescriptor {
                color_input: &gbuffer.color_view,
                depth_input: &gbuffer.depth_view,
                normal_input: SsrNormalInput {
                    view: &gbuffer.normal_view,
                    encoding: SsrNormalEncoding::Plain,
                    space: SsrNormalSpace::CameraLocalSpace,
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
                denoise: Some(SsrDenoiseParams::default()),
            },
        );
        let ssr_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("window demo ssr composite bind group"),
            layout: &pipelines.ssr_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&gbuffer.color_view),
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
                    resource: wgpu::BindingResource::Sampler(&pipelines.ssr_sampler),
                },
            ],
        });

        Self {
            gbuffer,
            _final_texture: final_texture,
            final_view,
            present_bind_group,
            gtao,
            gtao_bind_group,
            ssr,
            ssr_bind_group,
        }
    }
}

/// Renders the shared scene into an offscreen G-buffer, applies the selected
/// screen-space pass, then presents the result to the swapchain target.
pub struct DemoRenderer {
    scene: SceneRenderer,
    pipelines: Pipelines,
    size: SizeResources,
    width: u32,
    height: u32,
    last_mode: Option<DemoMode>,
}

impl DemoRenderer {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let scene = SceneRenderer::new(device, SCENE_FORMAT);
        let pipelines = Pipelines::new(device, target_format);
        let size = SizeResources::new(device, &pipelines, width, height);
        Self {
            scene,
            pipelines,
            size,
            width,
            height,
            last_mode: None,
        }
    }

    /// Recreates the offscreen G-buffer and pass renderers for a new window size.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if width == self.width && height == self.height {
            return;
        }
        self.width = width;
        self.height = height;
        self.size = SizeResources::new(device, &self.pipelines, width, height);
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
        self.scene.render(
            queue,
            encoder,
            &params.camera,
            &self.size.gbuffer,
            NormalOutput::PlainView,
        );

        let camera = &params.camera;
        match params.mode {
            DemoMode::Fxaa => {
                self.pipelines.fxaa.set_config(params.fxaa);
                self.pipelines.fxaa.render(
                    device,
                    queue,
                    encoder,
                    &self.size.gbuffer.color_view,
                    &self.size.final_view,
                );
            }
            DemoMode::Gtao => {
                let gtao = &mut self.size.gtao;
                gtao.uniforms.camera_projection = camera.projection.to_cols_array_2d();
                gtao.uniforms.inv_camera_projection = camera.inv_projection.to_cols_array_2d();
                gtao.uniforms.camera_view_rotation = camera.view_rotation();
                gtao.uniforms.params = params.gtao;
                gtao.render(queue, encoder);

                draw_fullscreen(
                    encoder,
                    &self.pipelines.gtao_pipeline,
                    &self.size.gtao_bind_group,
                    &self.size.final_view,
                );
            }
            DemoMode::Ssr => {
                if self.last_mode != Some(DemoMode::Ssr) {
                    // Drop any history from an earlier visit so re-entering SSR starts clean.
                    self.size.ssr.reset();
                }
                let ssr = &mut self.size.ssr;
                ssr.uniforms.camera_projection = camera.projection.to_cols_array_2d();
                ssr.uniforms.inv_camera_projection = camera.inv_projection.to_cols_array_2d();
                ssr.uniforms.camera_view_matrix = camera.view.to_cols_array_2d();
                ssr.uniforms.camera_world_matrix = camera.world.to_cols_array_2d();
                ssr.uniforms.params = params.ssr.params;
                ssr.uniforms.temporal = params.ssr.temporal;
                ssr.render(queue, encoder);

                draw_fullscreen(
                    encoder,
                    &self.pipelines.ssr_pipeline,
                    &self.size.ssr_bind_group,
                    &self.size.final_view,
                );
            }
        }
        self.last_mode = Some(params.mode);

        draw_fullscreen(
            encoder,
            &self.pipelines.present_pipeline,
            &self.size.present_bind_group,
            surface_view,
        );
    }
}

#[cfg(test)]
mod tests {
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
        validate_shader(include_str!("shaders/gtao_composite.wgsl"));
        validate_shader(include_str!("shaders/ssr_composite.wgsl"));
    }
}
