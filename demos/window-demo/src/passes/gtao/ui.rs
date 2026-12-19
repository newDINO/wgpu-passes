use gtao_pass_wgpu::GtaoParams;
use tinim_gui::{SliderState, Ui};

use crate::ui::slider_row;

/// Parameter state and control panel section for the GTAO demo.
pub(crate) struct GtaoControls {
    params: GtaoParams,
    radius: SliderState,
    distance_exponent: SliderState,
    thickness: SliderState,
    distance_falloff: SliderState,
    scale: SliderState,
}

impl Default for GtaoControls {
    fn default() -> Self {
        Self {
            params: GtaoParams::default(),
            radius: SliderState::new(),
            distance_exponent: SliderState::new(),
            thickness: SliderState::new(),
            distance_falloff: SliderState::new(),
            scale: SliderState::new(),
        }
    }
}

impl GtaoControls {
    pub(crate) fn params(&self) -> GtaoParams {
        self.params
    }

    pub(crate) fn draw(&mut self, ui: &mut Ui<'_>) {
        let Self {
            params: gtao,
            radius,
            distance_exponent,
            thickness,
            distance_falloff,
            scale,
        } = self;

        ui.label("GTAO parameters");
        slider_row(ui, "Radius", &mut gtao.radius, 0.02..=1.5, radius);
        slider_row(
            ui,
            "Distance exponent",
            &mut gtao.distance_exponent,
            0.1..=4.0,
            distance_exponent,
        );
        slider_row(ui, "Thickness", &mut gtao.thickness, 0.01..=4.0, thickness);
        slider_row(
            ui,
            "Distance falloff",
            &mut gtao.distance_falloff,
            0.1..=4.0,
            distance_falloff,
        );
        slider_row(ui, "Scale", &mut gtao.scale, 0.25..=4.0, scale);
    }
}
