//! Per-frame uniform data and its GPU layout.

use bytemuck::{Pod, Zeroable};

use crate::params::{DenoiseParams, SsrParams, TemporalParams};

/// Column-major 4x4 matrix, as used by three.js and `glam`.
pub type Mat4 = [[f32; 4]; 4];

/// Per-frame uniform data supplied by the caller.
///
/// The renderer stores this in [`crate::SsrRenderer::uniforms`]. Camera
/// matrices use the standard WebGPU convention:
///
/// * projection maps view space to clip space with depth in `[0, 1]`,
/// * `camera_view_matrix` is world-to-view,
/// * `camera_world_matrix` is view-to-world (the inverse of the rigid view
///   matrix, i.e. the camera transform),
/// * all matrices are column-major.
///
/// The near plane, far plane, vertical FOV tangent and camera world position
/// are derived from the matrices, so they do not need to be supplied
/// separately. Only perspective cameras with a standard `[0, 1]` depth range
/// are supported.
#[derive(Clone, Copy, Debug)]
pub struct SsrUniforms {
    /// Projection matrix: view space to clip space.
    pub camera_projection: Mat4,
    /// Inverse projection matrix: clip space to view space.
    pub inv_camera_projection: Mat4,
    /// World-to-view matrix.
    pub camera_view_matrix: Mat4,
    /// View-to-world matrix.
    pub camera_world_matrix: Mat4,
    /// Parameters of the SSR trace pass, mutable per frame.
    pub params: SsrParams,
    /// Parameters of the temporal reprojection pass, mutable per frame.
    pub temporal: TemporalParams,
}

impl Default for SsrUniforms {
    fn default() -> Self {
        Self {
            camera_projection: IDENTITY,
            inv_camera_projection: IDENTITY,
            camera_view_matrix: IDENTITY,
            camera_world_matrix: IDENTITY,
            params: SsrParams::default(),
            temporal: TemporalParams::default(),
        }
    }
}

const IDENTITY: Mat4 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Camera matrices retained between frames for temporal reprojection.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CameraMatrices {
    pub(crate) projection: Mat4,
    pub(crate) inv_projection: Mat4,
    pub(crate) view: Mat4,
    pub(crate) world: Mat4,
}

impl CameraMatrices {
    pub(crate) fn from_uniforms(uniforms: &SsrUniforms) -> Self {
        Self {
            projection: uniforms.camera_projection,
            inv_projection: uniforms.inv_camera_projection,
            view: uniforms.camera_view_matrix,
            world: uniforms.camera_world_matrix,
        }
    }
}

/// Derive near/far and `tan(fov_y / 2)` from a standard WebGPU perspective
/// projection matrix. Falls back to conservative values for degenerate
/// matrices so the library keeps producing valid uniforms.
pub(crate) fn projection_planes(projection: Mat4) -> (f32, f32, f32) {
    let m22 = projection[2][2];
    let m32 = projection[3][2];

    let near = if m22.abs() > 1e-6 {
        let n = m32 / m22;
        if n.is_finite() && n > 0.0 { n } else { 0.1 }
    } else {
        0.1
    };

    let far = if (1.0 + m22).abs() > 1e-6 {
        let f = m22 * near / (1.0 + m22);
        if f.is_finite() && f > near { f } else { 1.0e6 }
    } else {
        1.0e6
    };

    let f = projection[1][1];
    let tan_half_fov_y = if f.abs() > 1e-6 { (1.0 / f).abs() } else { 0.5 };

    (near, far, tan_half_fov_y)
}

/// Exact GPU layout shared by all SSR shaders.
///
/// Every field is a `mat4x4f` or `vec4f`/`vec4u`, so there is no implicit
/// padding to guess. The WGSL `Uniforms` struct mirrors this definition.
#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuUniforms {
    pub camera_projection: Mat4,
    pub inv_camera_projection: Mat4,
    pub camera_view_matrix: Mat4,
    pub camera_world_matrix: Mat4,
    pub prev_camera_projection: Mat4,
    pub prev_inv_camera_projection: Mat4,
    pub prev_camera_view_matrix: Mat4,
    pub prev_camera_world_matrix: Mat4,
    /// xyz = current camera world position.
    pub camera_position: [f32; 4],
    /// x = near, y = far, z = tan(fov_y / 2).
    pub camera_plane: [f32; 4],
    /// x = SSR width, y = SSR height, z = source width, w = source height.
    pub sizes: [f32; 4],
    /// quality, mirror_bias, max_distance, thickness.
    pub ssr0: [f32; 4],
    /// intensity, max_luminance, screen_edge_fade, step_exponent.
    pub ssr1: [f32; 4],
    /// x = binary_refine (0/1), y = history_valid (0/1), z = noise_index.
    pub flags: [u32; 4],
    /// max_frames, clamp_intensity, flicker_suppression, hit_point_reprojection.
    pub temporal_params: [f32; 4],
    /// luma_phi, depth_phi, normal_phi, roughness_phi.
    pub denoise0: [f32; 4],
    /// radius, alpha_phi, strength, adapt.
    pub denoise1: [f32; 4],
    /// smooth_disocclusions, flicker_suppression, adaptive_trust, unused.
    pub denoise2: [f32; 4],
}

impl GpuUniforms {
    pub(crate) fn new(
        uniforms: &SsrUniforms,
        prev: CameraMatrices,
        ssr_size: (u32, u32),
        source_size: (u32, u32),
        history_valid: bool,
        noise_index: u32,
        denoise: DenoiseParams,
    ) -> Self {
        let (near, far, tan_half_fov_y) = projection_planes(uniforms.camera_projection);
        let world = uniforms.camera_world_matrix;
        let params = uniforms.params;
        let temporal = uniforms.temporal;

        Self {
            camera_projection: uniforms.camera_projection,
            inv_camera_projection: uniforms.inv_camera_projection,
            camera_view_matrix: uniforms.camera_view_matrix,
            camera_world_matrix: uniforms.camera_world_matrix,
            prev_camera_projection: prev.projection,
            prev_inv_camera_projection: prev.inv_projection,
            prev_camera_view_matrix: prev.view,
            prev_camera_world_matrix: prev.world,
            camera_position: [world[3][0], world[3][1], world[3][2], 0.0],
            camera_plane: [near, far, tan_half_fov_y, 0.0],
            sizes: [
                ssr_size.0 as f32,
                ssr_size.1 as f32,
                source_size.0 as f32,
                source_size.1 as f32,
            ],
            ssr0: [
                params.quality,
                params.mirror_bias,
                params.max_distance,
                params.thickness,
            ],
            ssr1: [
                params.intensity,
                params.max_luminance,
                params.screen_edge_fade,
                params.step_exponent,
            ],
            flags: [
                params.binary_refine as u32,
                history_valid as u32,
                noise_index,
                0,
            ],
            temporal_params: [
                temporal.max_frames,
                temporal.clamp_intensity,
                temporal.flicker_suppression,
                temporal.hit_point_reprojection as u32 as f32,
            ],
            denoise0: [
                denoise.luma_phi,
                denoise.depth_phi,
                denoise.normal_phi,
                denoise.roughness_phi,
            ],
            denoise1: [
                denoise.radius,
                denoise.alpha_phi,
                denoise.strength,
                denoise.adapt,
            ],
            denoise2: [
                denoise.smooth_disocclusions as u32 as f32,
                denoise.flicker_suppression,
                denoise.adaptive_trust,
                0.0,
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::COMMON_SHADER;

    #[test]
    fn wgsl_uniform_layout_matches_rust() {
        let module =
            wgpu::naga::front::wgsl::parse_str(COMMON_SHADER).expect("common shader should parse");
        let (span, members) = module
            .types
            .iter()
            .find_map(|(_, ty)| {
                if ty.name.as_deref() == Some("Uniforms")
                    && let wgpu::naga::TypeInner::Struct { span, members, .. } = &ty.inner
                {
                    return Some((*span, members));
                }
                None
            })
            .expect("Uniforms struct should exist");

        for member in members {
            let name = member.name.as_deref().unwrap_or("");
            let offset = member.offset as usize;
            let rust_offset = match name {
                "camera_projection" => std::mem::offset_of!(GpuUniforms, camera_projection),
                "inv_camera_projection" => std::mem::offset_of!(GpuUniforms, inv_camera_projection),
                "camera_view_matrix" => std::mem::offset_of!(GpuUniforms, camera_view_matrix),
                "camera_world_matrix" => std::mem::offset_of!(GpuUniforms, camera_world_matrix),
                "prev_camera_projection" => {
                    std::mem::offset_of!(GpuUniforms, prev_camera_projection)
                }
                "prev_inv_camera_projection" => {
                    std::mem::offset_of!(GpuUniforms, prev_inv_camera_projection)
                }
                "prev_camera_view_matrix" => {
                    std::mem::offset_of!(GpuUniforms, prev_camera_view_matrix)
                }
                "prev_camera_world_matrix" => {
                    std::mem::offset_of!(GpuUniforms, prev_camera_world_matrix)
                }
                "camera_position" => std::mem::offset_of!(GpuUniforms, camera_position),
                "camera_plane" => std::mem::offset_of!(GpuUniforms, camera_plane),
                "sizes" => std::mem::offset_of!(GpuUniforms, sizes),
                "ssr0" => std::mem::offset_of!(GpuUniforms, ssr0),
                "ssr1" => std::mem::offset_of!(GpuUniforms, ssr1),
                "flags" => std::mem::offset_of!(GpuUniforms, flags),
                "temporal_params" => std::mem::offset_of!(GpuUniforms, temporal_params),
                "denoise0" => std::mem::offset_of!(GpuUniforms, denoise0),
                "denoise1" => std::mem::offset_of!(GpuUniforms, denoise1),
                "denoise2" => std::mem::offset_of!(GpuUniforms, denoise2),
                other => panic!("unexpected member {other}"),
            };
            assert_eq!(offset, rust_offset, "offset mismatch for {name}");
        }

        assert_eq!(span as usize, std::mem::size_of::<GpuUniforms>());
    }

    #[test]
    fn projection_planes_are_derived() {
        let near = 0.1f32;
        let far = 100.0f32;
        let fov = 60.0f32.to_radians();
        let f = 1.0 / (fov * 0.5).tan();
        let projection = [
            [f, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, far / (near - far), -1.0],
            [0.0, 0.0, near * far / (near - far), 0.0],
        ];
        let (n, fa, tan) = projection_planes(projection);
        assert!((n - near).abs() < 1e-4);
        assert!((fa - far).abs() < 1e-2);
        assert!((tan - (fov * 0.5).tan()).abs() < 1e-4);
    }
}
