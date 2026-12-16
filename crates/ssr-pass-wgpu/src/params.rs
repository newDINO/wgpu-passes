//! Tunable parameters of the SSR, temporal reprojection and denoise passes.
//!
//! Defaults match the three.js example `webgpu_postprocessing_ssr_denoise.html`
//! (the stochastic GGX SSR path with temporal reprojection and recurrent
//! denoising).

/// Tunable parameters of the stochastic GGX SSR trace pass.
#[derive(Clone, Copy, Debug)]
pub struct SsrParams {
    /// Ray-march quality in `[0, 1]`. Scales the maximum of 64 trace steps.
    pub quality: f32,
    /// Mirror bias for GGX sampling in `[0, 1]`. `0` samples the full VNDF
    /// lobe; values toward `1` concentrate rays toward the mirror direction.
    pub mirror_bias: f32,
    /// Maximum reflection ray length in world units (the value is scaled by
    /// `1 / max(N·V, 1e-4)`, matching three.js).
    pub max_distance: f32,
    /// Thickness used to reject depth-buffer hits, in view-space units.
    pub thickness: f32,
    /// Multiplier applied to the reflected radiance and its coverage.
    pub intensity: f32,
    /// Luminance cap applied to reflected radiance before intensity scaling.
    pub max_luminance: f32,
    /// Screen-edge fade width in UV units. Hits fade out toward screen borders
    /// so the material's environment can take over.
    pub screen_edge_fade: f32,
    /// Non-linear step distribution exponent. `1` is uniform; larger values
    /// concentrate samples near the ray origin.
    pub step_exponent: f32,
    /// Enables 8-step sub-pixel binary search refinement of detected hits.
    pub binary_refine: bool,
}

impl Default for SsrParams {
    fn default() -> Self {
        Self {
            quality: 0.25,
            mirror_bias: 0.0,
            max_distance: 0.4,
            thickness: 0.1,
            intensity: 1.0,
            max_luminance: 35.0,
            screen_edge_fade: 0.2,
            step_exponent: 3.0,
            binary_refine: false,
        }
    }
}

/// Tunable parameters of the temporal reprojection / accumulation pass.
#[derive(Clone, Copy, Debug)]
pub struct TemporalParams {
    /// Maximum number of accumulated frames (history clamp).
    pub max_frames: f32,
    /// Strength in `[0, 1]` of YCoCg variance clipping toward the current
    /// neighbourhood.
    pub clamp_intensity: f32,
    /// Inverse-luminance flicker suppression during variance clipping.
    pub flicker_suppression: f32,
    /// Use parallax-corrected hit-point reprojection in addition to surface
    /// velocity reprojection (specular mode).
    pub hit_point_reprojection: bool,
}

impl Default for TemporalParams {
    fn default() -> Self {
        Self {
            max_frames: 16.0,
            clamp_intensity: 0.25,
            flicker_suppression: 1.0,
            hit_point_reprojection: true,
        }
    }
}

/// Tunable parameters of the recurrent specular denoise pass.
#[derive(Clone, Copy, Debug)]
pub struct DenoiseParams {
    /// Luminance edge-stopping strength.
    pub luma_phi: f32,
    /// Depth (view-space plane distance) edge-stopping strength.
    pub depth_phi: f32,
    /// Normal lobe similarity strength (`1 - normal_phi` is the lobe percentile).
    pub normal_phi: f32,
    /// Roughness edge-stopping strength.
    pub roughness_phi: f32,
    /// Spatial filter radius multiplier.
    pub radius: f32,
    /// Hit-distance (ray-length) edge-stopping strength.
    pub alpha_phi: f32,
    /// Temporal accumulation strength in `[0, 1]`.
    pub strength: f32,
    /// Adaptive radius/polar-bias/aggressivity blend in `[0, 1]`.
    pub adapt: f32,
    /// Smooth disocclusion transitions by filtering the frame weight.
    pub smooth_disocclusions: bool,
    /// Inverse-luminance flicker suppression in the temporal blend.
    pub flicker_suppression: f32,
    /// Adaptive trust (firefly gating) in `[0, 1]`.
    pub adaptive_trust: f32,
}

impl Default for DenoiseParams {
    fn default() -> Self {
        Self {
            luma_phi: 0.75,
            depth_phi: 20.0,
            normal_phi: 0.3,
            roughness_phi: 100.0,
            radius: 1.5,
            alpha_phi: 5.0,
            strength: 0.725,
            adapt: 0.5,
            smooth_disocclusions: true,
            flicker_suppression: 1.0,
            adaptive_trust: 1.0,
        }
    }
}
