//! Pipeline, bind group, texture and sampler creation.

use crate::input::{NormalConfig, RoughnessConfig};

#[cfg(test)]
pub(crate) const COMMON_SHADER: &str = include_str!("wgsl/common.wgsl");
pub(crate) const SSR_SHADER: &str = concat!(
    include_str!("wgsl/common.wgsl"),
    include_str!("wgsl/ssr.wgsl"),
);
pub(crate) const TEMPORAL_SHADER: &str = concat!(
    include_str!("wgsl/common.wgsl"),
    include_str!("wgsl/temporal.wgsl"),
);
pub(crate) const DENOISE_SHADER: &str = concat!(
    include_str!("wgsl/common.wgsl"),
    include_str!("wgsl/denoise.wgsl"),
);
pub(crate) const COPY_SHADER: &str = concat!(
    include_str!("wgsl/common.wgsl"),
    include_str!("wgsl/copy.wgsl"),
);

pub(crate) const HIT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
pub(crate) const TEMPORAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub(crate) const PREV_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub(crate) const PREV_NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub(crate) type ShaderConstants = [(&'static str, f64); 5];

pub(crate) fn shader_constants(
    normal: NormalConfig,
    roughness: RoughnessConfig,
    has_velocity: bool,
) -> ShaderConstants {
    [
        ("NORMAL_MODE", normal.mode() as f64),
        ("NORMAL_SPACE", normal.space_override() as f64),
        ("ROUGHNESS_MODE", roughness.mode() as f64),
        ("ROUGHNESS_CHANNEL", roughness.channel_override() as f64),
        ("HAS_VELOCITY", has_velocity as i32 as f64),
    ]
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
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

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
        count: None,
    }
}

pub(crate) fn create_ssr_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ssr bind group layout"),
        entries: &[
            uniform_entry(0),
            texture_entry(1), // color
            texture_entry(2), // depth
            texture_entry(3), // normal
            texture_entry(4), // roughness
            texture_entry(5), // velocity (reserved for layout parity)
            sampler_entry(6),
        ],
    })
}

pub(crate) fn create_temporal_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ssr temporal bind group layout"),
        entries: &[
            uniform_entry(0),
            texture_entry(1), // raw color
            texture_entry(2), // hit distance
            texture_entry(3), // depth
            texture_entry(4), // normal
            texture_entry(5), // velocity
            texture_entry(6), // previous depth
            texture_entry(7), // previous normal
            texture_entry(8), // history color
            texture_entry(9), // history frame weight
            sampler_entry(10),
        ],
    })
}

pub(crate) fn create_denoise_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ssr denoise bind group layout"),
        entries: &[
            uniform_entry(0),
            texture_entry(1), // temporal color
            texture_entry(2), // temporal frame weight
            texture_entry(3), // raw color
            texture_entry(4), // hit distance
            texture_entry(5), // depth
            texture_entry(6), // normal
            texture_entry(7), // roughness
            sampler_entry(8),
        ],
    })
}

pub(crate) fn create_copy_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ssr copy bind group layout"),
        entries: &[
            uniform_entry(0),
            texture_entry(1), // depth
            texture_entry(2), // normal
            sampler_entry(3),
        ],
    })
}

pub(crate) fn create_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("ssr nearest sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    })
}

pub(crate) fn create_render_texture(
    device: &wgpu::Device,
    size: (u32, u32),
    format: wgpu::TextureFormat,
    label: &str,
    usage: wgpu::TextureUsages,
) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

pub(crate) fn create_color_target(
    device: &wgpu::Device,
    size: (u32, u32),
    format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::TextureView {
    create_render_texture(
        device,
        size,
        format,
        label,
        wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
    )
}

pub(crate) fn create_previous_depth(
    device: &wgpu::Device,
    size: (u32, u32),
    label: &str,
) -> wgpu::TextureView {
    create_render_texture(
        device,
        size,
        PREV_DEPTH_FORMAT,
        label,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    )
}

pub(crate) fn create_previous_normal(
    device: &wgpu::Device,
    size: (u32, u32),
    label: &str,
) -> wgpu::TextureView {
    create_render_texture(
        device,
        size,
        PREV_NORMAL_FORMAT,
        label,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    )
}

fn create_dummy_texture(device: &wgpu::Device, label: &str) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

pub(crate) fn create_dummy_roughness(device: &wgpu::Device) -> wgpu::TextureView {
    create_dummy_texture(device, "ssr dummy roughness")
}

pub(crate) fn create_dummy_velocity(device: &wgpu::Device) -> wgpu::TextureView {
    create_dummy_texture(device, "ssr dummy velocity")
}

fn fullscreen_vertex(shader: &wgpu::ShaderModule) -> wgpu::VertexState<'_> {
    wgpu::VertexState {
        module: shader,
        entry_point: Some("vs_main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        buffers: &[],
    }
}

pub(crate) fn create_ssr_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    output_format: wgpu::TextureFormat,
    constants: ShaderConstants,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ssr trace shader"),
        source: wgpu::ShaderSource::Wgsl(SSR_SHADER.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ssr trace pipeline layout"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ssr trace pipeline"),
        layout: Some(&pipeline_layout),
        vertex: fullscreen_vertex(&shader),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: output_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: HIT_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
        }),
        multiview_mask: None,
        cache: None,
    })
}

pub(crate) fn create_temporal_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    constants: ShaderConstants,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ssr temporal shader"),
        source: wgpu::ShaderSource::Wgsl(TEMPORAL_SHADER.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ssr temporal pipeline layout"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ssr temporal pipeline"),
        layout: Some(&pipeline_layout),
        vertex: fullscreen_vertex(&shader),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: TEMPORAL_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: HIT_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
        }),
        multiview_mask: None,
        cache: None,
    })
}

pub(crate) fn create_denoise_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    output_format: wgpu::TextureFormat,
    constants: ShaderConstants,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ssr denoise shader"),
        source: wgpu::ShaderSource::Wgsl(DENOISE_SHADER.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ssr denoise pipeline layout"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ssr denoise pipeline"),
        layout: Some(&pipeline_layout),
        vertex: fullscreen_vertex(&shader),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: output_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: HIT_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
        }),
        multiview_mask: None,
        cache: None,
    })
}

pub(crate) fn create_copy_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    constants: ShaderConstants,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ssr history copy shader"),
        source: wgpu::ShaderSource::Wgsl(COPY_SHADER.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ssr history copy pipeline layout"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ssr history copy pipeline"),
        layout: Some(&pipeline_layout),
        vertex: fullscreen_vertex(&shader),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: PREV_DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_copy"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            targets: &[Some(wgpu::ColorTargetState {
                format: PREV_NORMAL_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn create_ssr_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    color: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    normal: &wgpu::TextureView,
    roughness: &wgpu::TextureView,
    velocity: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ssr bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(color),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(depth),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(normal),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(roughness),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(velocity),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn create_temporal_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    raw: &wgpu::TextureView,
    hit: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    normal: &wgpu::TextureView,
    velocity: &wgpu::TextureView,
    prev_depth: &wgpu::TextureView,
    prev_normal: &wgpu::TextureView,
    history_color: &wgpu::TextureView,
    history_fw: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ssr temporal bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(raw),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(hit),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(depth),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(normal),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(velocity),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(prev_depth),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(prev_normal),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(history_color),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(history_fw),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn create_denoise_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    temporal: &wgpu::TextureView,
    temporal_fw: &wgpu::TextureView,
    raw: &wgpu::TextureView,
    hit: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    normal: &wgpu::TextureView,
    roughness: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ssr denoise bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(temporal),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(temporal_fw),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(raw),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(hit),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(depth),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(normal),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(roughness),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

pub(crate) fn create_copy_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    depth: &wgpu::TextureView,
    normal: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ssr history copy bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(depth),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(normal),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaders_are_valid_wgsl() {
        for (name, source) in [
            ("ssr", SSR_SHADER),
            ("temporal", TEMPORAL_SHADER),
            ("denoise", DENOISE_SHADER),
            ("copy", COPY_SHADER),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(source).unwrap_or_else(|error| {
                panic!("invalid {name} WGSL:\n{}", error.emit_to_string(source))
            });
            let mut validator = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|error| panic!("invalid {name} WGSL module: {error}"));
        }
    }

    #[test]
    fn shaders_translate_to_webgl2_glsl() {
        use wgpu::naga::back::glsl;

        let constants: wgpu::naga::back::PipelineConstants = [
            ("NORMAL_MODE", 2.0),
            ("NORMAL_SPACE", 1.0),
            ("ROUGHNESS_MODE", 1.0),
            ("ROUGHNESS_CHANNEL", 3.0),
            ("HAS_VELOCITY", 1.0),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();

        let policies = wgpu::naga::proc::BoundsCheckPolicies {
            index: wgpu::naga::proc::BoundsCheckPolicy::Unchecked,
            buffer: wgpu::naga::proc::BoundsCheckPolicy::Unchecked,
            image_load: wgpu::naga::proc::BoundsCheckPolicy::Unchecked,
            binding_array: wgpu::naga::proc::BoundsCheckPolicy::Unchecked,
        };
        let options = glsl::Options {
            version: glsl::Version::Embedded {
                version: 300,
                is_webgl: true,
            },
            ..Default::default()
        };

        for (name, source, fragment_entry) in [
            ("ssr", SSR_SHADER, "fs_main"),
            ("temporal", TEMPORAL_SHADER, "fs_main"),
            ("denoise", DENOISE_SHADER, "fs_main"),
            ("copy", COPY_SHADER, "fs_copy"),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|error| panic!("invalid {name} WGSL: {error}"));
            let mut validator = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            );
            let info = validator
                .validate(&module)
                .unwrap_or_else(|error| panic!("invalid {name} WGSL module: {error}"));

            for (stage, entry) in [
                (wgpu::naga::ShaderStage::Vertex, "vs_main"),
                (wgpu::naga::ShaderStage::Fragment, fragment_entry),
            ] {
                let (module, info) = wgpu::naga::back::pipeline_constants::process_overrides(
                    &module,
                    &info,
                    Some((stage, entry)),
                    &constants,
                )
                .unwrap_or_else(|error| panic!("failed to specialize {name}/{entry}: {error}"));

                let mut output = String::new();
                let pipeline_options = glsl::PipelineOptions {
                    shader_stage: stage,
                    entry_point: entry.to_string(),
                    multiview: None,
                };
                let mut writer = glsl::Writer::new(
                    &mut output,
                    &module,
                    &info,
                    &options,
                    &pipeline_options,
                    policies,
                )
                .unwrap_or_else(|error| {
                    panic!("failed to create GLSL writer for {name}/{entry}: {error}")
                });
                writer.write().unwrap_or_else(|error| {
                    panic!("failed to emit WebGL2 GLSL for {name}/{entry}: {error}")
                });
                assert!(
                    output.contains("#version 300 es"),
                    "expected GLSL ES 3.00 output for {name}/{entry}"
                );
            }
        }
    }
}
