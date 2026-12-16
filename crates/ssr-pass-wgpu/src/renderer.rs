//! The SSR renderer: stochastic trace, optional temporal reprojection and
//! recurrent denoise.

use wgpu::util::DeviceExt;

use crate::input::{NormalConfig, NormalInput, RoughnessConfig, RoughnessInput};
use crate::params::{DenoiseParams, SsrParams, TemporalParams};
use crate::pipeline::{
    HIT_FORMAT, TEMPORAL_FORMAT, create_color_target, create_copy_bind_group,
    create_copy_bind_group_layout, create_copy_pipeline, create_denoise_bind_group,
    create_denoise_bind_group_layout, create_denoise_pipeline, create_dummy_roughness,
    create_dummy_velocity, create_previous_depth, create_previous_normal, create_sampler,
    create_ssr_bind_group, create_ssr_bind_group_layout, create_ssr_pipeline,
    create_temporal_bind_group, create_temporal_bind_group_layout, create_temporal_pipeline,
    shader_constants,
};
use crate::uniforms::{CameraMatrices, GpuUniforms, SsrUniforms};
use crate::util::{scale_resolution, texture_size};

/// Description of a [`SsrRenderer`].
///
/// The caller's textures use a top-left UV origin and standard WebGPU `[0, 1]`
/// depth. Color is expected to be HDR scene radiance; its alpha is treated as
/// history support (use `1.0` for an opaque beauty buffer), matching three.js'
/// reprojected-beauty convention. Depth should be a single-sample depth view;
/// for combined depth-stencil formats create the view with
/// [`wgpu::TextureAspect::DepthOnly`].
pub struct SsrDescriptor<'a> {
    /// HDR scene radiance texture whose alpha is history support (normally 1).
    pub color_input: &'a wgpu::TextureView,
    /// Single-sample depth texture view.
    pub depth_input: &'a wgpu::TextureView,
    /// Unit view-space or world-space normals, plain or octahedral encoded.
    pub normal_input: NormalInput<'a>,
    /// Per-pixel perceptual roughness. If `None`, surfaces are treated as
    /// perfectly smooth (roughness 0).
    pub roughness_input: Option<RoughnessInput<'a>>,
    /// Optional screen-space velocity texture (`.xy` = current NDC minus
    /// previous NDC, Y up, matching three.js' velocity MRT). When `None`,
    /// camera-only motion is reconstructed from depth and the previous/current
    /// camera matrices, which does not capture moving objects.
    pub velocity_input: Option<&'a wgpu::TextureView>,
    /// Format of the raw and denoised reflection targets. Must be a
    /// four-channel float format with render-attachment support. Use
    /// [`wgpu::TextureFormat::Rgba16Float`] (default of the example) unless
    /// extra precision is required.
    pub output_format: wgpu::TextureFormat,
    /// SSR trace resolution scale relative to the depth texture size. Temporal
    /// reprojection and denoising run at the full source resolution. Values in
    /// `(0, 1]`.
    pub resolution_scale: f32,
    /// Initial SSR trace parameters.
    pub params: SsrParams,
    /// Initial temporal reprojection parameters.
    pub temporal: TemporalParams,
    /// Recurrent specular denoise parameters. Use `None` to skip temporal
    /// reprojection and denoising; in that case [`SsrRenderer::ssr_view`]
    /// returns the raw SSR output.
    pub denoise: Option<DenoiseParams>,
}

struct DenoiseTargets {
    color: [wgpu::TextureView; 2],
    frame_weight: [wgpu::TextureView; 2],
    prev_depth: [wgpu::TextureView; 2],
    prev_normal: [wgpu::TextureView; 2],
}

struct Targets {
    raw_color: wgpu::TextureView,
    hit_distance: wgpu::TextureView,
    temporal_color: Option<wgpu::TextureView>,
    temporal_frame_weight: Option<wgpu::TextureView>,
    denoise: Option<DenoiseTargets>,
}

fn allocate_targets(
    device: &wgpu::Device,
    source_size: (u32, u32),
    ssr_size: (u32, u32),
    output_format: wgpu::TextureFormat,
    denoise: bool,
) -> Targets {
    let raw_color = create_color_target(device, ssr_size, output_format, "ssr raw color");
    let hit_distance = create_color_target(device, ssr_size, HIT_FORMAT, "ssr hit distance");

    if denoise {
        let temporal_color = create_color_target(
            device,
            source_size,
            TEMPORAL_FORMAT,
            "ssr temporal resolved color",
        );
        let temporal_frame_weight =
            create_color_target(device, source_size, HIT_FORMAT, "ssr temporal frame weight");

        let denoise_color = [
            create_color_target(device, source_size, output_format, "ssr denoise color a"),
            create_color_target(device, source_size, output_format, "ssr denoise color b"),
        ];
        let denoise_frame_weight = [
            create_color_target(device, source_size, HIT_FORMAT, "ssr denoise weight a"),
            create_color_target(device, source_size, HIT_FORMAT, "ssr denoise weight b"),
        ];
        let prev_depth = [
            create_previous_depth(device, source_size, "ssr previous depth a"),
            create_previous_depth(device, source_size, "ssr previous depth b"),
        ];
        let prev_normal = [
            create_previous_normal(device, source_size, "ssr previous normal a"),
            create_previous_normal(device, source_size, "ssr previous normal b"),
        ];

        Targets {
            raw_color,
            hit_distance,
            temporal_color: Some(temporal_color),
            temporal_frame_weight: Some(temporal_frame_weight),
            denoise: Some(DenoiseTargets {
                color: denoise_color,
                frame_weight: denoise_frame_weight,
                prev_depth,
                prev_normal,
            }),
        }
    } else {
        Targets {
            raw_color,
            hit_distance,
            temporal_color: None,
            temporal_frame_weight: None,
            denoise: None,
        }
    }
}

fn validate_output_format(format: wgpu::TextureFormat) {
    let is_float = matches!(
        format.sample_type(None, None),
        Some(wgpu::TextureSampleType::Float { .. })
    );
    assert!(
        format.components() == 4 && is_float,
        "SSR output_format must be a four-channel float format with render-attachment support, got {format:?}",
    );
}

struct BindGroups {
    ssr: wgpu::BindGroup,
    temporal: Option<[wgpu::BindGroup; 2]>,
    denoise: Option<wgpu::BindGroup>,
    copy: Option<wgpu::BindGroup>,
}

struct Layouts {
    ssr: wgpu::BindGroupLayout,
    temporal: Option<wgpu::BindGroupLayout>,
    denoise: Option<wgpu::BindGroupLayout>,
    copy: Option<wgpu::BindGroupLayout>,
}

#[allow(clippy::too_many_arguments)]
fn build_bind_groups(
    device: &wgpu::Device,
    layouts: &Layouts,
    uniform_buffer: &wgpu::Buffer,
    sampler: &wgpu::Sampler,
    descriptor: &SsrDescriptor<'_>,
    roughness_view: &wgpu::TextureView,
    velocity_view: &wgpu::TextureView,
    targets: &Targets,
) -> BindGroups {
    let ssr = create_ssr_bind_group(
        device,
        &layouts.ssr,
        uniform_buffer,
        descriptor.color_input,
        descriptor.depth_input,
        descriptor.normal_input.view,
        roughness_view,
        velocity_view,
        sampler,
    );

    let (temporal, denoise, copy) = if let (
        Some(temporal_layout),
        Some(denoise_layout),
        Some(copy_layout),
        Some(temporal_color),
        Some(temporal_fw),
        Some(den),
    ) = (
        layouts.temporal.as_ref(),
        layouts.denoise.as_ref(),
        layouts.copy.as_ref(),
        targets.temporal_color.as_ref(),
        targets.temporal_frame_weight.as_ref(),
        targets.denoise.as_ref(),
    ) {
        // temporal_bind_groups[w] reads history at parity 1 - w.
        let make_temporal = |read: usize| {
            create_temporal_bind_group(
                device,
                temporal_layout,
                uniform_buffer,
                &targets.raw_color,
                &targets.hit_distance,
                descriptor.depth_input,
                descriptor.normal_input.view,
                velocity_view,
                &den.prev_depth[read],
                &den.prev_normal[read],
                &den.color[read],
                &den.frame_weight[read],
                sampler,
            )
        };
        let temporal = [make_temporal(1), make_temporal(0)];

        let denoise = create_denoise_bind_group(
            device,
            denoise_layout,
            uniform_buffer,
            temporal_color,
            temporal_fw,
            &targets.raw_color,
            &targets.hit_distance,
            descriptor.depth_input,
            descriptor.normal_input.view,
            roughness_view,
            sampler,
        );
        let copy = create_copy_bind_group(
            device,
            copy_layout,
            uniform_buffer,
            descriptor.depth_input,
            descriptor.normal_input.view,
            sampler,
        );
        (Some(temporal), Some(denoise), Some(copy))
    } else {
        (None, None, None)
    };

    BindGroups {
        ssr,
        temporal,
        denoise,
        copy,
    }
}

fn draw_ssr_pass(
    encoder: &mut wgpu::CommandEncoder,
    color_target: &wgpu::TextureView,
    hit_target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("ssr trace pass"),
        color_attachments: &[
            Some(wgpu::RenderPassColorAttachment {
                view: color_target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            }),
            Some(wgpu::RenderPassColorAttachment {
                view: hit_target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            }),
        ],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

fn draw_color2_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    target0: &wgpu::TextureView,
    target1: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[
            Some(wgpu::RenderPassColorAttachment {
                view: target0,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            }),
            Some(wgpu::RenderPassColorAttachment {
                view: target1,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            }),
        ],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

fn draw_copy_pass(
    encoder: &mut wgpu::CommandEncoder,
    normal_target: &wgpu::TextureView,
    depth_target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("ssr history copy pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: normal_target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_target,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

/// A stochastic GGX SSR renderer with temporal reprojection and recurrent
/// denoising.
///
/// Set [`SsrRenderer::uniforms`] each frame (camera matrices and parameters)
/// and call [`SsrRenderer::render`]. Temporal history is maintained internally
/// across frames; the previous camera matrices are captured automatically.
pub struct SsrRenderer {
    ssr_pipeline: wgpu::RenderPipeline,
    temporal_pipeline: Option<wgpu::RenderPipeline>,
    denoise_pipeline: Option<wgpu::RenderPipeline>,
    copy_pipeline: Option<wgpu::RenderPipeline>,

    layouts: Layouts,
    bind_groups: BindGroups,
    uniform_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    dummy_roughness: wgpu::TextureView,
    dummy_velocity: wgpu::TextureView,

    targets: Targets,
    output_format: wgpu::TextureFormat,
    resolution_scale: f32,
    ssr_size: (u32, u32),
    source_size: (u32, u32),

    normal_config: NormalConfig,
    roughness_config: RoughnessConfig,
    has_velocity: bool,
    denoise_params: Option<DenoiseParams>,

    prev_camera: Option<CameraMatrices>,
    frame_count: u64,
    noise_index: u32,
    history_valid: bool,
    current_output_index: usize,

    /// Per-frame uniform data. Mutate this before [`SsrRenderer::render`].
    pub uniforms: SsrUniforms,
}

impl SsrRenderer {
    pub fn new(device: &wgpu::Device, descriptor: &SsrDescriptor) -> Self {
        validate_output_format(descriptor.output_format);
        assert!(
            descriptor.resolution_scale > 0.0,
            "SSR resolution_scale must be positive"
        );

        let source_size = texture_size(descriptor.depth_input);
        let ssr_size = scale_resolution(source_size.0, source_size.1, descriptor.resolution_scale);
        let normal_config = NormalConfig::from_input(&descriptor.normal_input);
        let roughness_config = RoughnessConfig::from_input(descriptor.roughness_input.as_ref());
        let has_velocity = descriptor.velocity_input.is_some();
        let denoise_params = descriptor.denoise;

        let uniforms = SsrUniforms {
            params: descriptor.params,
            temporal: descriptor.temporal,
            ..Default::default()
        };

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ssr uniforms"),
            contents: bytemuck::bytes_of(&GpuUniforms::new(
                &uniforms,
                CameraMatrices::from_uniforms(&uniforms),
                ssr_size,
                source_size,
                false,
                0,
                denoise_params.unwrap_or_default(),
            )),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let sampler = create_sampler(device);
        let dummy_roughness = create_dummy_roughness(device);
        let dummy_velocity = create_dummy_velocity(device);

        let layouts = Layouts {
            ssr: create_ssr_bind_group_layout(device),
            temporal: denoise_params
                .is_some()
                .then(|| create_temporal_bind_group_layout(device)),
            denoise: denoise_params
                .is_some()
                .then(|| create_denoise_bind_group_layout(device)),
            copy: denoise_params
                .is_some()
                .then(|| create_copy_bind_group_layout(device)),
        };

        let constants = shader_constants(normal_config, roughness_config, has_velocity);
        let ssr_pipeline =
            create_ssr_pipeline(device, &layouts.ssr, descriptor.output_format, constants);
        let temporal_pipeline = layouts
            .temporal
            .as_ref()
            .map(|layout| create_temporal_pipeline(device, layout, constants));
        let denoise_pipeline = layouts.denoise.as_ref().map(|layout| {
            create_denoise_pipeline(device, layout, descriptor.output_format, constants)
        });
        let copy_pipeline = layouts
            .copy
            .as_ref()
            .map(|layout| create_copy_pipeline(device, layout, constants));

        let targets = allocate_targets(
            device,
            source_size,
            ssr_size,
            descriptor.output_format,
            denoise_params.is_some(),
        );

        let roughness_view = descriptor
            .roughness_input
            .as_ref()
            .map(|input| input.view)
            .unwrap_or(&dummy_roughness);
        let velocity_view = descriptor.velocity_input.unwrap_or(&dummy_velocity);
        let bind_groups = build_bind_groups(
            device,
            &layouts,
            &uniform_buffer,
            &sampler,
            descriptor,
            roughness_view,
            velocity_view,
            &targets,
        );

        Self {
            ssr_pipeline,
            temporal_pipeline,
            denoise_pipeline,
            copy_pipeline,
            layouts,
            bind_groups,
            uniform_buffer,
            sampler,
            dummy_roughness,
            dummy_velocity,
            targets,
            output_format: descriptor.output_format,
            resolution_scale: descriptor.resolution_scale,
            ssr_size,
            source_size,
            normal_config,
            roughness_config,
            has_velocity,
            denoise_params,
            prev_camera: None,
            frame_count: 0,
            noise_index: 0,
            history_valid: false,
            current_output_index: 0,
            uniforms,
        }
    }

    /// Record the SSR trace (and optional temporal reprojection, recurrent
    /// denoise and history copy) passes into `encoder`.
    ///
    /// Uploads [`SsrRenderer::uniforms`] and the current internal state before
    /// recording. The previous camera matrices are captured automatically at
    /// the end of each call.
    pub fn render(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder) {
        let current_camera = CameraMatrices::from_uniforms(&self.uniforms);
        let prev_camera = self.prev_camera.unwrap_or(current_camera);
        let gpu_uniforms = GpuUniforms::new(
            &self.uniforms,
            prev_camera,
            self.ssr_size,
            self.source_size,
            self.history_valid,
            self.noise_index,
            self.denoise_params.unwrap_or_default(),
        );
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&gpu_uniforms));

        let write_idx = (self.frame_count % 2) as usize;

        draw_ssr_pass(
            encoder,
            &self.targets.raw_color,
            &self.targets.hit_distance,
            &self.ssr_pipeline,
            &self.bind_groups.ssr,
        );

        if let (
            Some(temporal_pipeline),
            Some(temporal_bind_groups),
            Some(denoise_pipeline),
            Some(denoise_bind_group),
            Some(copy_pipeline),
            Some(copy_bind_group),
            Some(temporal_color),
            Some(temporal_fw),
            Some(denoise_targets),
        ) = (
            self.temporal_pipeline.as_ref(),
            self.bind_groups.temporal.as_ref(),
            self.denoise_pipeline.as_ref(),
            self.bind_groups.denoise.as_ref(),
            self.copy_pipeline.as_ref(),
            self.bind_groups.copy.as_ref(),
            self.targets.temporal_color.as_ref(),
            self.targets.temporal_frame_weight.as_ref(),
            self.targets.denoise.as_ref(),
        ) {
            draw_color2_pass(
                encoder,
                "ssr temporal reproject pass",
                temporal_color,
                temporal_fw,
                temporal_pipeline,
                &temporal_bind_groups[write_idx],
            );

            draw_color2_pass(
                encoder,
                "ssr recurrent denoise pass",
                &denoise_targets.color[write_idx],
                &denoise_targets.frame_weight[write_idx],
                denoise_pipeline,
                denoise_bind_group,
            );

            // Copy current depth/normal into the parity slot that will be read
            // as history on the next frame, after all passes that use them.
            draw_copy_pass(
                encoder,
                &denoise_targets.prev_normal[write_idx],
                &denoise_targets.prev_depth[write_idx],
                copy_pipeline,
                copy_bind_group,
            );
        }

        self.current_output_index = write_idx;
        self.prev_camera = Some(current_camera);
        self.frame_count = self.frame_count.wrapping_add(1);
        self.noise_index = (self.noise_index + 1) & 0x7fff_ffff;
        if self.denoise_params.is_some() {
            self.history_valid = true;
        }
    }

    /// Forget temporal history and start accumulation again from the next
    /// frame.
    pub fn reset(&mut self) {
        self.prev_camera = None;
        self.frame_count = 0;
        self.noise_index = 0;
        self.history_valid = false;
        self.current_output_index = 0;
    }

    /// The final reflection texture view: the denoised output when denoising
    /// is enabled, otherwise the raw SSR output.
    ///
    /// RGB is reflected radiance premultiplied by coverage in alpha. The
    /// material is expected to apply its BRDF and fade its own environment
    /// term by `1 - coverage`.
    pub fn ssr_view(&self) -> &wgpu::TextureView {
        if let (Some(denoise), true) =
            (self.targets.denoise.as_ref(), self.denoise_params.is_some())
        {
            &denoise.color[self.current_output_index]
        } else {
            &self.targets.raw_color
        }
    }

    /// Raw SSR trace output (pre-temporal, pre-denoise): radiance premultiplied
    /// by coverage.
    pub fn raw_view(&self) -> &wgpu::TextureView {
        &self.targets.raw_color
    }

    /// Raw SSR hit distance in world units; `1e4` (`ENV_RAY_LENGTH`) marks a
    /// miss / environment ray.
    pub fn hit_distance_view(&self) -> &wgpu::TextureView {
        &self.targets.hit_distance
    }

    /// Temporally reprojected reflection buffer, when denoising is enabled.
    pub fn temporal_view(&self) -> Option<&wgpu::TextureView> {
        self.targets.temporal_color.as_ref()
    }

    /// Recurrently denoised reflection buffer, when denoising is enabled.
    pub fn denoised_view(&self) -> Option<&wgpu::TextureView> {
        self.targets
            .denoise
            .as_ref()
            .map(|denoise| &denoise.color[self.current_output_index])
    }

    /// The SSR trace resolution in pixels (after `resolution_scale`).
    pub fn ssr_size(&self) -> (u32, u32) {
        self.ssr_size
    }

    /// The final output resolution in pixels. This is the full source
    /// resolution when denoising is enabled, otherwise [`Self::ssr_size`].
    pub fn output_size(&self) -> (u32, u32) {
        if self.denoise_params.is_some() {
            self.source_size
        } else {
            self.ssr_size
        }
    }

    /// Current resolution scale.
    pub fn resolution_scale(&self) -> f32 {
        self.resolution_scale
    }

    /// Recreate internal targets and bind groups for resized or replaced input
    /// textures.
    ///
    /// Pipeline-time settings (`normal_input` encoding/space,
    /// `roughness_input` presence/channel, `velocity_input` presence,
    /// `output_format` and whether `denoise` is enabled) must match those used
    /// at construction; create a new renderer to change them. Parameters
    /// (`params`, `temporal`, `denoise`) and `resolution_scale` are taken from
    /// `descriptor`, and temporal history is reset. Camera uniforms are kept.
    pub fn resize(&mut self, device: &wgpu::Device, descriptor: &SsrDescriptor<'_>) {
        validate_output_format(descriptor.output_format);
        assert_eq!(
            self.output_format, descriptor.output_format,
            "resize: output_format must match the value used at construction",
        );
        assert_eq!(
            self.normal_config,
            NormalConfig::from_input(&descriptor.normal_input),
            "resize: normal_input encoding/space must match the value used at construction",
        );
        assert_eq!(
            self.roughness_config,
            RoughnessConfig::from_input(descriptor.roughness_input.as_ref()),
            "resize: roughness_input presence/channel must match the value used at construction",
        );
        assert_eq!(
            self.has_velocity,
            descriptor.velocity_input.is_some(),
            "resize: velocity_input presence must match the value used at construction",
        );
        assert_eq!(
            self.denoise_params.is_some(),
            descriptor.denoise.is_some(),
            "resize: denoise presence must match the value used at construction",
        );
        assert!(
            descriptor.resolution_scale > 0.0,
            "SSR resolution_scale must be positive"
        );

        let source_size = texture_size(descriptor.depth_input);
        let ssr_size = scale_resolution(source_size.0, source_size.1, descriptor.resolution_scale);
        let targets = allocate_targets(
            device,
            source_size,
            ssr_size,
            descriptor.output_format,
            descriptor.denoise.is_some(),
        );

        let roughness_view = descriptor
            .roughness_input
            .as_ref()
            .map(|input| input.view)
            .unwrap_or(&self.dummy_roughness);
        let velocity_view = descriptor.velocity_input.unwrap_or(&self.dummy_velocity);
        let bind_groups = build_bind_groups(
            device,
            &self.layouts,
            &self.uniform_buffer,
            &self.sampler,
            descriptor,
            roughness_view,
            velocity_view,
            &targets,
        );

        self.targets = targets;
        self.bind_groups = bind_groups;
        self.resolution_scale = descriptor.resolution_scale;
        self.ssr_size = ssr_size;
        self.source_size = source_size;
        self.denoise_params = descriptor.denoise;
        self.uniforms.params = descriptor.params;
        self.uniforms.temporal = descriptor.temporal;
        self.reset();
    }
}
