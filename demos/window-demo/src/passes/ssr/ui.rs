use ssr_pass_wgpu::{SsrParams, TemporalParams};
use tinim_gui::{SliderState, Ui};

use super::SsrRenderSettings;
use crate::ui::slider_row;

/// Parameter state and control panel section for the SSR demo.
pub(crate) struct SsrControls {
    params: SsrParams,
    temporal: TemporalParams,
    quality: SliderState,
    mirror_bias: SliderState,
    max_distance: SliderState,
    thickness: SliderState,
    intensity: SliderState,
    max_luminance: SliderState,
    screen_edge_fade: SliderState,
    step_exponent: SliderState,
    max_frames: SliderState,
    clamp_intensity: SliderState,
    flicker_suppression: SliderState,
}

impl Default for SsrControls {
    fn default() -> Self {
        let settings = SsrRenderSettings::default();
        Self {
            params: settings.params,
            temporal: settings.temporal,
            quality: SliderState::new(),
            mirror_bias: SliderState::new(),
            max_distance: SliderState::new(),
            thickness: SliderState::new(),
            intensity: SliderState::new(),
            max_luminance: SliderState::new(),
            screen_edge_fade: SliderState::new(),
            step_exponent: SliderState::new(),
            max_frames: SliderState::new(),
            clamp_intensity: SliderState::new(),
            flicker_suppression: SliderState::new(),
        }
    }
}

impl SsrControls {
    pub(crate) fn settings(&self) -> SsrRenderSettings {
        SsrRenderSettings {
            params: self.params,
            temporal: self.temporal,
        }
    }

    pub(crate) fn draw(&mut self, ui: &mut Ui<'_>) {
        let Self {
            params: ssr,
            temporal,
            quality,
            mirror_bias,
            max_distance,
            thickness,
            intensity,
            max_luminance,
            screen_edge_fade,
            step_exponent,
            max_frames,
            clamp_intensity,
            flicker_suppression,
        } = self;

        ui.label("SSR trace parameters");
        slider_row(ui, "Quality", &mut ssr.quality, 0.05..=1.0, quality);
        slider_row(
            ui,
            "Mirror bias",
            &mut ssr.mirror_bias,
            0.0..=1.0,
            mirror_bias,
        );
        slider_row(
            ui,
            "Max distance",
            &mut ssr.max_distance,
            0.5..=20.0,
            max_distance,
        );
        slider_row(ui, "Thickness", &mut ssr.thickness, 0.01..=0.5, thickness);
        slider_row(ui, "Intensity", &mut ssr.intensity, 0.0..=4.0, intensity);
        slider_row(
            ui,
            "Max luminance",
            &mut ssr.max_luminance,
            1.0..=100.0,
            max_luminance,
        );
        slider_row(
            ui,
            "Screen edge fade",
            &mut ssr.screen_edge_fade,
            0.0..=1.0,
            screen_edge_fade,
        );
        slider_row(
            ui,
            "Step exponent",
            &mut ssr.step_exponent,
            1.0..=6.0,
            step_exponent,
        );
        ui.horizontal(|ui| {
            ui.checkbox(&mut ssr.binary_refine);
            ui.label("Binary refine");
        });

        ui.separator();
        ui.label("Temporal parameters");
        slider_row(
            ui,
            "Max frames",
            &mut temporal.max_frames,
            1.0..=64.0,
            max_frames,
        );
        slider_row(
            ui,
            "Clamp intensity",
            &mut temporal.clamp_intensity,
            0.0..=1.0,
            clamp_intensity,
        );
        slider_row(
            ui,
            "Flicker suppression",
            &mut temporal.flicker_suppression,
            0.0..=2.0,
            flicker_suppression,
        );
        ui.horizontal(|ui| {
            ui.checkbox(&mut temporal.hit_point_reprojection);
            ui.label("Hit-point reprojection");
        });
    }
}
