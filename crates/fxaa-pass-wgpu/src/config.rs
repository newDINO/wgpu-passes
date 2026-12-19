#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FxaaQuality {
    /// Cheapest setting. Good for low-end GPUs or high-resolution displays.
    Low,
    /// A balanced setting for most applications.
    Medium,
    /// The default setting; a good quality/performance trade-off.
    #[default]
    High,
    /// Highest quality, with the most expensive edge search.
    Ultra,
}

impl FxaaQuality {
    /// Returns the edge-search step count used by this preset.
    #[must_use]
    pub const fn search_steps(self) -> u32 {
        FxaaConfig::for_quality(self).search_steps
    }

    /// Returns the edge-search step-size multiplier used by this preset.
    #[must_use]
    pub const fn search_acceleration(self) -> f32 {
        FxaaConfig::for_quality(self).search_acceleration
    }
}

/// Tunable parameters for the FXAA pass.
///
/// Use [`FxaaConfig::for_quality`] to start from a preset, then override
/// individual values with the builder methods. Values are clamped when they are
/// uploaded to the GPU, so invalid input will not produce NaN uniforms.
///
/// # Typical ranges
///
/// | Field | Typical value | Effect |
/// | --- | --- | --- |
/// | [`edge_threshold`](Self::edge_threshold) | `1.0 / 4.0 ..= 1.0 / 12.0` | Lower values detect more edges (and cost more). |
/// | [`edge_threshold_min`](Self::edge_threshold_min) | `1.0 / 12.0 ..= 1.0 / 32.0` | Absolute floor for edge detection in dark areas. |
/// | [`subpixel_quality`](Self::subpixel_quality) | `0.0 ..= 1.0` | Amount of sub-pixel aliasing removal. `0.0` disables it. |
/// | [`search_steps`](Self::search_steps) | `2 ..= 32` | Maximum number of samples taken along an edge. |
/// | [`search_acceleration`](Self::search_acceleration) | `1.0 ..= 4.0` | Search-offset growth; `1.0` is fine linear stepping, higher values are cheaper but less accurate. |
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxaaConfig {
    /// Relative luma threshold used to reject low-contrast edges.
    pub edge_threshold: f32,
    /// Absolute luma threshold used to reject edges in very dark regions.
    pub edge_threshold_min: f32,
    /// Strength of the sub-pixel aliasing removal term, in `0.0..=1.0`.
    pub subpixel_quality: f32,
    /// Maximum number of edge-search steps per direction.
    pub search_steps: u32,
    /// Search-offset growth per step. A value of `1.0` advances by one texel
    /// per step (`1, 2, 3, ...`); larger values multiply the offset each step
    /// (`1, a, a^2, ...`), which is cheaper but coarser.
    pub search_acceleration: f32,
}

impl FxaaConfig {
    /// Returns the preset configuration for `quality`.
    ///
    /// The values are a sensible starting point; applications are free to tune
    /// them with the builder methods.
    #[must_use]
    pub const fn for_quality(quality: FxaaQuality) -> Self {
        match quality {
            FxaaQuality::Low => Self {
                edge_threshold: 1.0 / 4.0,
                edge_threshold_min: 1.0 / 12.0,
                subpixel_quality: 0.50,
                search_steps: 4,
                search_acceleration: 3.0,
            },
            FxaaQuality::Medium => Self {
                edge_threshold: 1.0 / 6.0,
                edge_threshold_min: 1.0 / 12.0,
                subpixel_quality: 0.75,
                search_steps: 8,
                search_acceleration: 2.0,
            },
            FxaaQuality::High => Self {
                edge_threshold: 1.0 / 8.0,
                edge_threshold_min: 1.0 / 24.0,
                subpixel_quality: 0.75,
                search_steps: 12,
                search_acceleration: 1.0,
            },
            FxaaQuality::Ultra => Self {
                edge_threshold: 1.0 / 12.0,
                edge_threshold_min: 1.0 / 32.0,
                subpixel_quality: 0.75,
                search_steps: 16,
                search_acceleration: 1.0,
            },
        }
    }

    /// Overrides [`Self::edge_threshold`].
    #[must_use]
    pub const fn with_edge_threshold(mut self, value: f32) -> Self {
        self.edge_threshold = value;
        self
    }

    /// Overrides [`Self::edge_threshold_min`].
    #[must_use]
    pub const fn with_edge_threshold_min(mut self, value: f32) -> Self {
        self.edge_threshold_min = value;
        self
    }

    /// Overrides [`Self::subpixel_quality`].
    #[must_use]
    pub const fn with_subpixel_quality(mut self, value: f32) -> Self {
        self.subpixel_quality = value;
        self
    }

    /// Overrides [`Self::search_steps`].
    #[must_use]
    pub const fn with_search_steps(mut self, value: u32) -> Self {
        self.search_steps = value;
        self
    }

    /// Overrides [`Self::search_acceleration`].
    #[must_use]
    pub const fn with_search_acceleration(mut self, value: f32) -> Self {
        self.search_acceleration = value;
        self
    }

    /// Packs this configuration and the source size into the GPU uniform block.
    ///
    /// The layout must stay in sync with `FxaaUniforms` in `fxaa.wgsl`.
    pub(crate) fn uniforms(self, source_size: [u32; 2]) -> FxaaUniforms {
        let width = source_size[0].max(1) as f32;
        let height = source_size[1].max(1) as f32;

        FxaaUniforms {
            inv_screen_size: [1.0 / width, 1.0 / height],
            edge_threshold: self.edge_threshold.max(0.0),
            edge_threshold_min: self.edge_threshold_min.max(0.0),
            subpixel_quality: self.subpixel_quality.clamp(0.0, 1.0),
            search_steps: self.search_steps.max(1),
            search_acceleration: self.search_acceleration.max(1.0),
            _padding: 0.0,
        }
    }
}

impl Default for FxaaConfig {
    fn default() -> Self {
        Self::for_quality(FxaaQuality::default())
    }
}

/// Uniform block shared with `fxaa.wgsl`.
///
/// Keep this `repr(C)` layout in sync with the WGSL `FxaaUniforms` struct:
/// 8 bytes for `inv_screen_size`, followed by five 4-byte scalars and one
/// 4-byte pad (32 bytes total).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct FxaaUniforms {
    pub inv_screen_size: [f32; 2],
    pub edge_threshold: f32,
    pub edge_threshold_min: f32,
    pub subpixel_quality: f32,
    pub search_steps: u32,
    pub search_acceleration: f32,
    pub _padding: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<FxaaUniforms>(), 32);
    }

    #[test]
    fn uniforms_store_inverse_source_size() {
        let uniforms = FxaaConfig::default().uniforms([800, 400]);

        assert_eq!(uniforms.inv_screen_size, [1.0 / 800.0, 1.0 / 400.0]);
    }

    #[test]
    fn zero_sized_source_does_not_divide_by_zero() {
        let uniforms = FxaaConfig::default().uniforms([0, 0]);

        assert_eq!(uniforms.inv_screen_size, [1.0, 1.0]);
    }

    #[test]
    fn config_values_are_clamped_when_uploaded() {
        let config = FxaaConfig {
            edge_threshold: -1.0,
            edge_threshold_min: -1.0,
            subpixel_quality: 2.0,
            search_steps: 0,
            search_acceleration: 0.0,
        };

        let uniforms = config.uniforms([1, 1]);

        assert_eq!(uniforms.edge_threshold, 0.0);
        assert_eq!(uniforms.edge_threshold_min, 0.0);
        assert_eq!(uniforms.subpixel_quality, 1.0);
        assert_eq!(uniforms.search_steps, 1);
        assert_eq!(uniforms.search_acceleration, 1.0);
    }
}
