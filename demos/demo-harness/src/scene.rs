//! Shared scene, camera and G-buffer targets for every demo.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::util::DeviceExt;

use crate::camera::Camera;

/// Default camera used by all demos for the shared scene.
pub fn default_camera(width: u32, height: u32) -> Camera {
    Camera::new(
        Vec3::new(0.0, 2.6, 7.2),
        Vec3::new(0.0, 0.8, -1.0),
        Vec3::Y,
        55.0f32.to_radians(),
        width as f32 / height as f32,
        0.1,
        100.0,
    )
}

/// Normal representation written to the scene G-buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormalOutput {
    PlainView,
    PlainWorld,
    OctaView,
    OctaWorld,
}

impl NormalOutput {
    pub const ALL: [NormalOutput; 4] = [
        NormalOutput::PlainView,
        NormalOutput::PlainWorld,
        NormalOutput::OctaView,
        NormalOutput::OctaWorld,
    ];

    pub fn name(self) -> &'static str {
        match self {
            NormalOutput::PlainView => "plain_view",
            NormalOutput::PlainWorld => "plain_world",
            NormalOutput::OctaView => "octa_view",
            NormalOutput::OctaWorld => "octa_world",
        }
    }

    /// Value of the `NORMAL_OUTPUT` override in `scene.wgsl`.
    pub fn gbuffer_override(self) -> i32 {
        match self {
            NormalOutput::PlainView => 0,
            NormalOutput::PlainWorld => 1,
            NormalOutput::OctaView => 2,
            NormalOutput::OctaWorld => 3,
        }
    }

    fn index(self) -> usize {
        match self {
            NormalOutput::PlainView => 0,
            NormalOutput::PlainWorld => 1,
            NormalOutput::OctaView => 2,
            NormalOutput::OctaWorld => 3,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
    roughness: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_projection: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
}

/// Create a 2D texture with a single mip and sample.
pub fn create_2d_texture(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// G-buffer textures rendered by [`SceneRenderer`].
pub struct GbufferTargets {
    pub color: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    pub normal: wgpu::Texture,
    pub normal_view: wgpu::TextureView,
    pub roughness: wgpu::Texture,
    pub roughness_view: wgpu::TextureView,
    pub depth: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
}

impl GbufferTargets {
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let color = create_2d_texture(
            device,
            "scene color",
            width,
            height,
            color_format,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let normal = create_2d_texture(
            device,
            "scene normal",
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let roughness = create_2d_texture(
            device,
            "scene roughness",
            width,
            height,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let depth = create_2d_texture(
            device,
            "scene depth",
            width,
            height,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );

        let color_view = color.create_view(&Default::default());
        let normal_view = normal.create_view(&Default::default());
        let roughness_view = roughness.create_view(&Default::default());
        let depth_view = depth.create_view(&Default::default());

        Self {
            color,
            color_view,
            normal,
            normal_view,
            roughness,
            roughness_view,
            depth,
            depth_view,
        }
    }
}

/// Renders the shared scene into a color / normal / roughness / depth G-buffer.
pub struct SceneRenderer {
    camera_layout: wgpu::BindGroupLayout,
    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    vertex_buffer: wgpu::Buffer,
    vertex_count: u32,
    pipelines: [wgpu::RenderPipeline; 4],
}

impl SceneRenderer {
    pub fn new(device: &wgpu::Device, color_format: wgpu::TextureFormat) -> Self {
        let camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene camera layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scene camera uniform"),
            contents: bytemuck::bytes_of(&CameraUniform {
                view_projection: [[0.0; 4]; 4],
                view: [[0.0; 4]; 4],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene camera bind group"),
            layout: &camera_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let mut vertices = Vec::new();
        build_scene(&mut vertices);
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scene vertices"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scene.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene pipeline layout"),
            bind_group_layouts: &[Some(&camera_layout)],
            immediate_size: 0,
        });

        let make_pipeline = |normal_output: NormalOutput| {
            let constants = [("NORMAL_OUTPUT", normal_output.gbuffer_override() as f64)];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(normal_output.name()),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 0,
                                shader_location: 0,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 12,
                                shader_location: 1,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 24,
                                shader_location: 2,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32,
                                offset: 36,
                                shader_location: 3,
                            },
                        ],
                    })],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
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
                            format: color_format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let pipelines = [
            make_pipeline(NormalOutput::PlainView),
            make_pipeline(NormalOutput::PlainWorld),
            make_pipeline(NormalOutput::OctaView),
            make_pipeline(NormalOutput::OctaWorld),
        ];

        Self {
            camera_layout,
            camera_buffer,
            camera_bind_group,
            vertex_buffer,
            vertex_count: vertices.len() as u32,
            pipelines,
        }
    }

    pub fn camera_layout(&self) -> &wgpu::BindGroupLayout {
        &self.camera_layout
    }

    pub fn render(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        targets: &GbufferTargets,
        normal_output: NormalOutput,
    ) {
        let camera_uniform = CameraUniform {
            view_projection: camera.view_projection.to_cols_array_2d(),
            view: camera.view.to_cols_array_2d(),
        };
        queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&camera_uniform));

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scene gbuffer pass"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: &targets.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.02,
                            g: 0.02,
                            b: 0.03,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &targets.normal_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &targets.roughness_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.depth_view,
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
        pass.set_pipeline(&self.pipelines[normal_output.index()]);
        pass.set_bind_group(0, &self.camera_bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.draw(0..self.vertex_count, 0..1);
    }
}

fn build_scene(vertices: &mut Vec<Vertex>) {
    // Reflective floor, split in half: the left half is fully smooth and the
    // right half is rough so the same scene shows SSR at contrasting roughness.
    add_box(
        vertices,
        [-5.0, -0.3, -5.0],
        [0.0, 0.0, 5.0],
        [0.38, 0.42, 0.48],
        0.0,
    );
    add_box(
        vertices,
        [0.0, -0.3, -5.0],
        [5.0, 0.0, 5.0],
        [0.38, 0.42, 0.48],
        0.5,
    );
    // Back wall and side walls.
    add_box(
        vertices,
        [-5.0, 0.0, -5.5],
        [5.0, 4.0, -5.1],
        [0.55, 0.5, 0.45],
        0.8,
    );
    add_box(
        vertices,
        [-5.3, 0.0, -5.0],
        [-4.9, 4.0, 5.0],
        [0.5, 0.55, 0.62],
        0.8,
    );
    add_box(
        vertices,
        [4.9, 0.0, -5.0],
        [5.3, 4.0, 5.0],
        [0.58, 0.52, 0.5],
        0.8,
    );

    // Colored reflective blockers / objects.
    add_box(
        vertices,
        [-2.8, 0.0, -2.6],
        [-1.4, 1.7, -1.2],
        [1.15, 0.28, 0.22],
        0.3,
    );
    add_box(
        vertices,
        [0.5, 0.0, -3.0],
        [1.7, 1.2, -1.8],
        [0.22, 0.85, 0.32],
        0.25,
    );
    add_box(
        vertices,
        [2.1, 0.0, -1.4],
        [3.3, 2.3, -0.2],
        [0.22, 0.48, 1.05],
        0.35,
    );
    add_box(
        vertices,
        [-2.0, 0.0, 0.6],
        [-0.7, 0.9, 1.9],
        [1.0, 0.72, 0.16],
        0.3,
    );
    // Bright box for visible bright reflections.
    add_box(
        vertices,
        [1.5, 0.0, 0.8],
        [2.4, 1.5, 1.7],
        [2.6, 1.8, 0.8],
        0.18,
    );

    // Foreground close-proximity props: the narrow gaps between these boxes
    // are smaller than the default GTAO radius (0.25), making contact
    // occlusion and grazing-angle behavior easy to inspect.
    add_box(
        vertices,
        [-3.65, 0.0, 2.45],
        [-2.95, 0.8, 3.85],
        [0.34, 0.44, 0.55],
        0.7,
    );
    add_box(
        vertices,
        [-2.83, 0.0, 2.45],
        [-2.13, 0.8, 3.85],
        [0.5, 0.34, 0.42],
        0.7,
    );
    add_box(
        vertices,
        [2.55, 0.0, 2.25],
        [3.1, 1.0, 3.75],
        [0.42, 0.5, 0.36],
        0.65,
    );
    add_box(
        vertices,
        [3.22, 0.0, 2.25],
        [3.77, 1.0, 3.75],
        [0.52, 0.42, 0.3],
        0.65,
    );
    // Three thin slabs packed closely together.
    add_box(
        vertices,
        [0.25, 0.0, 2.35],
        [0.55, 0.65, 3.45],
        [0.46, 0.46, 0.54],
        0.75,
    );
    add_box(
        vertices,
        [0.64, 0.0, 2.35],
        [0.94, 0.65, 3.45],
        [0.38, 0.5, 0.5],
        0.75,
    );
    add_box(
        vertices,
        [1.03, 0.0, 2.35],
        [1.33, 0.65, 3.45],
        [0.5, 0.38, 0.48],
        0.75,
    );
    // Thin slab close to the right wall to show occlusion on a grazing wall.
    add_box(
        vertices,
        [4.38, 0.0, 1.2],
        [4.74, 1.3, 4.3],
        [0.4, 0.45, 0.48],
        0.7,
    );
}

fn add_box(
    vertices: &mut Vec<Vertex>,
    min: [f32; 3],
    max: [f32; 3],
    color: [f32; 3],
    roughness: f32,
) {
    let p = [
        [min[0], min[1], min[2]],
        [max[0], min[1], min[2]],
        [max[0], max[1], min[2]],
        [min[0], max[1], min[2]],
        [min[0], min[1], max[2]],
        [max[0], min[1], max[2]],
        [max[0], max[1], max[2]],
        [min[0], max[1], max[2]],
    ];

    let faces = [
        ([4, 5, 6, 7], [0.0, 0.0, 1.0]),
        ([1, 0, 3, 2], [0.0, 0.0, -1.0]),
        ([0, 4, 7, 3], [-1.0, 0.0, 0.0]),
        ([5, 1, 2, 6], [1.0, 0.0, 0.0]),
        ([0, 1, 5, 4], [0.0, -1.0, 0.0]),
        ([3, 7, 6, 2], [0.0, 1.0, 0.0]),
    ];

    for (indices, normal) in faces {
        push_vertex(vertices, p[indices[0]], normal, color, roughness);
        push_vertex(vertices, p[indices[1]], normal, color, roughness);
        push_vertex(vertices, p[indices[2]], normal, color, roughness);
        push_vertex(vertices, p[indices[0]], normal, color, roughness);
        push_vertex(vertices, p[indices[2]], normal, color, roughness);
        push_vertex(vertices, p[indices[3]], normal, color, roughness);
    }
}

fn push_vertex(
    vertices: &mut Vec<Vertex>,
    position: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
    roughness: f32,
) {
    vertices.push(Vertex {
        position,
        normal,
        color,
        roughness,
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn scene_shader_is_valid_wgsl() {
        let source = include_str!("scene.wgsl");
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
