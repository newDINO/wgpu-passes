//! SSR demo pass: pipelines, composite shader, settings and its own UI controls.

mod renderer;
mod ui;

use ssr_pass_wgpu::{SsrParams, TemporalParams};

pub(crate) use renderer::SsrPass;
pub(crate) use ui::SsrControls;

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
