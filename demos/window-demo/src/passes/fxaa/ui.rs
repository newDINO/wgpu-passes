use fxaa_pass_wgpu::{FxaaConfig, FxaaQuality};
use tinim_gui::{SliderState, Ui};

use crate::ui::slider_row;

/// Parameter state and control panel section for the FXAA demo.
pub(crate) struct FxaaControls {
    config: FxaaConfig,
    edge_threshold: SliderState,
    edge_threshold_min: SliderState,
    subpixel_quality: SliderState,
    search_steps: SliderState,
    search_acceleration: SliderState,
}

impl Default for FxaaControls {
    fn default() -> Self {
        Self {
            config: FxaaConfig::default(),
            edge_threshold: SliderState::new(),
            edge_threshold_min: SliderState::new(),
            subpixel_quality: SliderState::new(),
            search_steps: SliderState::new(),
            search_acceleration: SliderState::new(),
        }
    }
}

impl FxaaControls {
    pub(crate) fn config(&self) -> FxaaConfig {
        self.config
    }

    pub(crate) fn draw(&mut self, ui: &mut Ui<'_>) {
        let Self {
            config: fxaa,
            edge_threshold,
            edge_threshold_min,
            subpixel_quality,
            search_steps,
            search_acceleration,
        } = self;

        ui.label("FXAA quality preset");
        ui.horizontal(|ui| {
            for (quality, label) in [
                (FxaaQuality::Low, "Low"),
                (FxaaQuality::Medium, "Medium"),
                (FxaaQuality::High, "High"),
                (FxaaQuality::Ultra, "Ultra"),
            ] {
                let selected = *fxaa == FxaaConfig::for_quality(quality);
                if ui.selectable_label(selected, label).pressed {
                    *fxaa = FxaaConfig::for_quality(quality);
                }
            }
        });

        slider_row(
            ui,
            "Edge threshold",
            &mut fxaa.edge_threshold,
            0.01..=0.5,
            edge_threshold,
        );
        slider_row(
            ui,
            "Edge threshold min",
            &mut fxaa.edge_threshold_min,
            0.005..=0.25,
            edge_threshold_min,
        );
        slider_row(
            ui,
            "Subpixel quality",
            &mut fxaa.subpixel_quality,
            0.0..=1.0,
            subpixel_quality,
        );
        ui.label(&format!("Search steps: {}", fxaa.search_steps));
        let mut steps = fxaa.search_steps as f32;
        let _ = ui.slider(&mut steps, 1.0..=32.0, search_steps);
        fxaa.search_steps = steps.round().clamp(1.0, 32.0) as u32;
        slider_row(
            ui,
            "Search acceleration",
            &mut fxaa.search_acceleration,
            1.0..=4.0,
            search_acceleration,
        );
    }
}
