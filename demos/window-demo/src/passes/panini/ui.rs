use panini_pass_wgpu::PaniniConfig;
use tinim_gui::{SliderState, Ui};

use crate::ui::slider_row;

/// Parameter state and control panel section for the Panini projection demo.
pub(crate) struct PaniniControls {
    config: PaniniConfig,
    distance: SliderState,
    vertical_compression: SliderState,
    crop_to_fit: SliderState,
}

impl Default for PaniniControls {
    fn default() -> Self {
        Self {
            config: PaniniConfig::default().with_distance(1.0),
            distance: SliderState::new(),
            vertical_compression: SliderState::new(),
            crop_to_fit: SliderState::new(),
        }
    }
}

impl PaniniControls {
    pub(crate) fn config(&self) -> PaniniConfig {
        self.config
    }

    pub(crate) fn draw(&mut self, ui: &mut Ui<'_>) {
        let Self {
            config,
            distance,
            vertical_compression,
            crop_to_fit,
        } = self;

        ui.label("Panini projection");
        slider_row(ui, "Distance", &mut config.distance, 0.0..=2.0, distance);
        slider_row(
            ui,
            "Vertical compression",
            &mut config.vertical_compression,
            0.0..=1.0,
            vertical_compression,
        );
        slider_row(
            ui,
            "Crop to fit",
            &mut config.crop_to_fit,
            0.0..=1.0,
            crop_to_fit,
        );
        ui.label("Uses the camera FOV");
    }
}
