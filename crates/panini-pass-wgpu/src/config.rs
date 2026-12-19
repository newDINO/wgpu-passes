/// Default vertical field of view used by [`PaniniConfig::default`].
///
/// This is 90 degrees. It makes the normalized device coordinates line up with
/// the Panini tangent plane without requiring camera information, but setting
/// [`PaniniConfig::fov_y`] to the actual camera field of view gives the
/// physically correct mapping for any other perspective projection.
pub const DEFAULT_FOV_Y: f32 = std::f32::consts::FRAC_PI_2;

/// Tunable parameters for the Panini projection pass.
///
/// Use the builder methods to start from the identity configuration
/// ([`PaniniConfig::default`]) and enable the effect. Values are sanitized and
/// clamped when uploaded to the GPU, so invalid input will not produce NaN
/// uniforms.
///
/// # Typical ranges
///
/// | Field | Typical value | Effect |
/// | --- | --- | --- |
/// | [`distance`](Self::distance) | `0.0 ..= 1.0` | Projection strength. `0.0` is the identity perspective result, `1.0` is the classic Panini projection, and larger values approach a cylindrical orthographic projection. |
/// | [`vertical_compression`](Self::vertical_compression) | `0.0 ..= 1.0` | Blends toward hard vertical compression at the sides. `0.0` keeps lines through the image center straight. |
/// | [`crop_to_fit`](Self::crop_to_fit) | `0.0 ..= 1.0` | `1.0` rescales the projection so the source image fills the output; `0.0` leaves the projected extents unscaled. |
/// | [`fov_y`](Self::fov_y) | `25° ..= 100°` in radians | Vertical field of view of the source perspective render. |
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PaniniConfig {
    /// Panini projection distance. `0.0` is identity, `1.0` is classic Panini.
    pub distance: f32,
    /// Vertical compression fade in `0.0..=1.0`.
    ///
    /// `0.0` is the general Panini projection (radial lines through the center
    /// stay straight); `1.0` applies hard vertical compression to the sides.
    pub vertical_compression: f32,
    /// Blend toward scaling the projection so it fits the output screen.
    ///
    /// When `1.0`, the full source image is fitted inside the output viewport.
    /// Lower values zoom the projected image out and may sample clamped border
    /// texels at the edges.
    pub crop_to_fit: f32,
    /// Vertical field of view of the source perspective camera, in radians.
    pub fov_y: f32,
}

impl PaniniConfig {
    /// Overrides [`Self::distance`].
    #[must_use]
    pub const fn with_distance(mut self, value: f32) -> Self {
        self.distance = value;
        self
    }

    /// Overrides [`Self::vertical_compression`].
    #[must_use]
    pub const fn with_vertical_compression(mut self, value: f32) -> Self {
        self.vertical_compression = value;
        self
    }

    /// Overrides [`Self::crop_to_fit`].
    #[must_use]
    pub const fn with_crop_to_fit(mut self, value: f32) -> Self {
        self.crop_to_fit = value;
        self
    }

    /// Overrides [`Self::fov_y`].
    #[must_use]
    pub const fn with_fov_y(mut self, value: f32) -> Self {
        self.fov_y = value;
        self
    }

    fn sanitized(self) -> Self {
        let distance = if self.distance.is_finite() {
            self.distance.clamp(0.0, 1_000.0)
        } else {
            0.0
        };
        let vertical_compression = if self.vertical_compression.is_finite() {
            self.vertical_compression.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let crop_to_fit = if self.crop_to_fit.is_finite() {
            self.crop_to_fit.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let fov_y = if self.fov_y.is_finite() {
            self.fov_y.clamp(0.01, std::f32::consts::PI - 0.01)
        } else {
            DEFAULT_FOV_Y
        };

        Self {
            distance,
            vertical_compression,
            crop_to_fit,
            fov_y,
        }
    }

    /// Packs this configuration and the source size into the GPU uniform block.
    ///
    /// The layout must stay in sync with `PaniniUniforms` in `panini.wgsl`.
    pub(crate) fn uniforms(self, source_size: [u32; 2]) -> PaniniUniforms {
        let config = self.sanitized();
        let width = source_size[0].max(1) as f32;
        let height = source_size[1].max(1) as f32;
        let aspect = width / height;

        // Work in the camera tangent plane measured in units of the source
        // camera's half-height extent. This is the same parameterization used
        // by the forward Panini mapping in Unreal's PaniniProjection.ush and
        // Unity's PaniniProjection shader.
        let tan_half_fov = (config.fov_y * 0.5).tan().max(1.0e-4);
        let view_extent_y = tan_half_fov;
        let view_extent_x = aspect * view_extent_y;

        // Forward Panini projection of the horizontal source edge (at
        // `view_extent_x`). The inverse mapping is exercised in `panini.wgsl`.
        // At `distance == 0` this factor is exactly 1 (identity).
        let d = config.distance;
        let inv = 1.0 / (1.0 + view_extent_x * view_extent_x).sqrt();
        let forward_scale_x = inv * (d + 1.0) / (d + inv);
        let fit_scale = forward_scale_x.clamp(0.0, 1.0);

        // `crop_to_fit == 1` scales the inverse-mapped output coordinate so the
        // forward-projected source extent lands exactly on the screen edge.
        let crop_scale = 1.0 + (fit_scale - 1.0) * config.crop_to_fit;

        PaniniUniforms {
            view_extents: [view_extent_x, view_extent_y],
            distance: d,
            vertical_compression: config.vertical_compression,
            crop_scale,
            _padding0: 0.0,
            _padding1: 0.0,
            _padding2: 0.0,
        }
    }
}

impl Default for PaniniConfig {
    fn default() -> Self {
        Self {
            distance: 0.0,
            vertical_compression: 0.0,
            crop_to_fit: 1.0,
            fov_y: DEFAULT_FOV_Y,
        }
    }
}

/// Uniform block shared with `panini.wgsl`.
///
/// Keep this `repr(C)` layout in sync with the WGSL `PaniniUniforms` struct:
/// 8 bytes for `view_extents`, four 4-byte scalars, and three 4-byte pads
/// (32 bytes total, a multiple of 16 as required when a device does not
/// support `DownlevelFlags::BUFFER_BINDINGS_NOT_16_BYTE_ALIGNED`).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct PaniniUniforms {
    pub view_extents: [f32; 2],
    pub distance: f32,
    pub vertical_compression: f32,
    pub crop_scale: f32,
    pub _padding0: f32,
    pub _padding1: f32,
    pub _padding2: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn forward_panini(pos: [f32; 2], d: f32, s: f32) -> [f32; 2] {
        let inv = 1.0 / (1.0 + pos[0] * pos[0]).sqrt();
        let sin_phi = pos[0] * inv;
        let tan_theta = pos[1] * inv;
        let cos_phi = (1.0 - sin_phi * sin_phi).sqrt();
        let scale = (d + 1.0) / (d + cos_phi);
        [
            scale * sin_phi,
            scale * tan_theta * (1.0 + s * (1.0 / cos_phi - 1.0)),
        ]
    }

    fn inverse_panini(pos: [f32; 2], d: f32, s: f32) -> [f32; 2] {
        let view_dist = 1.0 + d;
        let hyp_sq = pos[0] * pos[0] + view_dist * view_dist;
        let isect_d = pos[0] * d;
        let discrim = (hyp_sq - isect_d * isect_d).max(0.0);
        let cyl_minus_d = (-isect_d * pos[0] + view_dist * discrim.sqrt()) / hyp_sq;
        let cyl_dist = cyl_minus_d.max(1.0e-6) + d;
        let scale = cyl_dist / (view_dist * cyl_minus_d.max(1.0e-6));
        let x = pos[0] * scale;
        let inv = 1.0 / (1.0 + x * x).sqrt();
        let vertical = 1.0 + s * (1.0 / inv - 1.0);
        [x, pos[1] * scale / vertical]
    }

    #[test]
    fn uniform_layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<PaniniUniforms>(), 32);
        assert_eq!(std::mem::size_of::<PaniniUniforms>() % 16, 0);
    }

    #[test]
    fn default_config_is_identity() {
        let uniforms = PaniniConfig::default().uniforms([800, 400]);

        assert_eq!(uniforms.distance, 0.0);
        assert_eq!(uniforms.vertical_compression, 0.0);
        assert_eq!(uniforms.crop_scale, 1.0);
        assert!((uniforms.view_extents[0] - 2.0).abs() < 1.0e-6);
        assert!((uniforms.view_extents[1] - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn zero_sized_source_does_not_divide_by_zero() {
        let uniforms = PaniniConfig::default().uniforms([0, 0]);

        assert!(uniforms.view_extents.iter().all(|value| value.is_finite()));
        assert!(uniforms.crop_scale.is_finite());
    }

    #[test]
    fn crop_to_fit_blends_scale() {
        let uncropped = PaniniConfig::default()
            .with_distance(1.0)
            .with_crop_to_fit(0.0)
            .uniforms([1600, 900]);
        let fitted = PaniniConfig::default()
            .with_distance(1.0)
            .with_crop_to_fit(1.0)
            .uniforms([1600, 900]);

        assert_eq!(uncropped.crop_scale, 1.0);
        assert!(fitted.crop_scale > 0.0 && fitted.crop_scale < 1.0);

        let half = PaniniConfig::default()
            .with_distance(1.0)
            .with_crop_to_fit(0.5)
            .uniforms([1600, 900]);
        assert!((half.crop_scale - (1.0 + fitted.crop_scale) * 0.5).abs() < 1.0e-6);
    }

    #[test]
    fn fitted_projection_maps_screen_edges_back_to_source_edges() {
        let size = [1600u32, 900];
        for (distance, vertical_compression) in [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (1.0, 0.7)] {
            let config = PaniniConfig::default()
                .with_distance(distance)
                .with_vertical_compression(vertical_compression)
                .with_crop_to_fit(1.0)
                .with_fov_y(70.0f32.to_radians());
            let uniforms = config.uniforms(size);
            let edge = uniforms.view_extents;

            let source = inverse_panini(
                [edge[0] * uniforms.crop_scale, 0.0],
                uniforms.distance,
                uniforms.vertical_compression,
            );
            assert!(
                (source[0] - edge[0]).abs() < 1.0e-4 * edge[0].max(1.0),
                "distance={distance} s={vertical_compression}: source x {} vs edge {}",
                source[0],
                edge[0]
            );

            let projected =
                forward_panini(source, uniforms.distance, uniforms.vertical_compression);
            assert!(
                (projected[0] - edge[0] * uniforms.crop_scale).abs() < 1.0e-4,
                "forward/inverse round trip failed for distance={distance} s={vertical_compression}"
            );
        }
    }

    #[test]
    fn config_values_are_clamped_when_uploaded() {
        let config = PaniniConfig {
            distance: -1.0,
            vertical_compression: 2.0,
            crop_to_fit: -1.0,
            fov_y: f32::NAN,
        };

        let uniforms = config.uniforms([1, 1]);

        assert_eq!(uniforms.distance, 0.0);
        assert_eq!(uniforms.vertical_compression, 1.0);
        assert_eq!(uniforms._padding0, 0.0);
        assert_eq!(uniforms._padding1, 0.0);
        assert_eq!(uniforms._padding2, 0.0);
        assert_eq!(uniforms.view_extents[1], (DEFAULT_FOV_Y * 0.5).tan());
    }
}
