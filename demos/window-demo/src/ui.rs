//! UI, camera interaction and tunable pass parameters for the window demo.

use std::ops::RangeInclusive;

use tinim_gui::{
    Color32, Context, Edges, FrameStyle, FullOutput, PointerId, PointerInput, PointerKind, Pos2,
    RawInput, Rect, ScrollBars, ScrollState, SliderState, Stroke, Style, TextureId, Ui, Vec2, pos2,
    vec2,
};

use crate::camera::OrbitCamera;
use crate::passes::{DemoMode, FxaaControls, GtaoControls, PaniniControls, SsrControls};
use crate::renderer::{MAX_RENDER_SCALE, MIN_RENDER_SCALE, RenderParams, scaled_render_size};

/// Comic Mono is embedded so the demo renders identically on native and web.
const FONT: &[u8] = include_bytes!("../assets/ComicMono.ttf");

const PANEL_MARGIN: f32 = 12.0;
const PANEL_MAX_WIDTH: f32 = 324.0;
/// Height of the collapsed panel bar, including frame border and padding.
const PANEL_COLLAPSED_HEIGHT: f32 = 50.0;

/// Caller-owned state for the demo UI.
pub struct Demo {
    context: Context,
    camera: OrbitCamera,
    mode: DemoMode,
    fxaa: FxaaControls,
    gtao: GtaoControls,
    ssr: SsrControls,
    panini: PaniniControls,
    render_scale: f32,
    smoothed_frame_seconds: f32,
    panel_collapsed: bool,
    ui_state: UiState,
}

struct UiState {
    scroll: ScrollState,
    camera_input: CameraInputState,
    panel: PanelState,
}

/// Tracks active scene pointers so mouse drags orbit and one- or two-finger
/// touch gestures can orbit, pinch-zoom and pan without interfering with the UI.
#[derive(Default)]
struct CameraInputState {
    mouse_drag: Option<PointerId>,
    touch_ids: Vec<PointerId>,
    last_touches: Vec<(PointerId, Vec2)>,
}

impl CameraInputState {
    fn update(
        &mut self,
        input: &RawInput,
        panel_rect: Rect,
        viewport_height: f32,
        camera: &mut OrbitCamera,
    ) {
        self.update_mouse(&input.pointers, panel_rect, camera);
        self.update_touches(&input.pointers, panel_rect, viewport_height, camera);
    }

    fn update_mouse(
        &mut self,
        pointers: &[PointerInput],
        panel_rect: Rect,
        camera: &mut OrbitCamera,
    ) {
        if let Some(id) = self.mouse_drag {
            match pointers
                .iter()
                .find(|pointer| pointer.id == id && pointer.kind != PointerKind::Touch)
            {
                Some(pointer) if pointer.down => {
                    if !pointer.pressed && (pointer.delta.x != 0.0 || pointer.delta.y != 0.0) {
                        camera.orbit(pointer.delta.x, pointer.delta.y);
                    }
                }
                _ => self.mouse_drag = None,
            }
        }

        if self.mouse_drag.is_none() {
            let candidate = pointers.iter().find(|pointer| {
                pointer.kind != PointerKind::Touch
                    && pointer.down
                    && pointer.pressed
                    && pointer.pos.is_some_and(|pos| !panel_rect.contains(pos))
            });
            if let Some(pointer) = candidate {
                self.mouse_drag = Some(pointer.id);
            }
        }
    }

    fn update_touches(
        &mut self,
        pointers: &[PointerInput],
        panel_rect: Rect,
        viewport_height: f32,
        camera: &mut OrbitCamera,
    ) {
        // Keep previously tracked contacts while they remain down and positioned.
        self.touch_ids.retain(|id| {
            pointers.iter().any(|pointer| {
                pointer.id == *id
                    && pointer.kind == PointerKind::Touch
                    && pointer.down
                    && pointer.pos.is_some()
            })
        });

        // Add new scene contacts, ignoring touches that start on the UI panel.
        if self.touch_ids.len() < 2 {
            for pointer in pointers {
                if self.touch_ids.len() == 2 {
                    break;
                }
                if pointer.kind == PointerKind::Touch
                    && pointer.down
                    && pointer.pressed
                    && !self.touch_ids.contains(&pointer.id)
                    && pointer.pos.is_some_and(|pos| !panel_rect.contains(pos))
                {
                    self.touch_ids.push(pointer.id);
                }
            }
        }

        let current: Vec<(PointerId, Vec2)> = self
            .touch_ids
            .iter()
            .filter_map(|id| {
                let pointer = pointers.iter().find(|pointer| {
                    pointer.id == *id && pointer.kind == PointerKind::Touch && pointer.down
                })?;
                let pos = pointer.pos?;
                Some((*id, vec2(pos.x, pos.y)))
            })
            .collect();

        let same_set = current.len() == self.last_touches.len()
            && current
                .iter()
                .all(|(id, _)| self.last_touches.iter().any(|(old, _)| old == id));

        if same_set {
            match current.as_slice() {
                [(_, current)] => {
                    let last = self.last_touches[0].1;
                    let delta = *current - last;
                    if delta.x != 0.0 || delta.y != 0.0 {
                        camera.orbit(delta.x, delta.y);
                    }
                }
                [(id_a, current_a), (id_b, current_b)] => {
                    let last_a = self
                        .last_touches
                        .iter()
                        .find(|(id, _)| id == id_a)
                        .map(|(_, pos)| *pos)
                        .expect("touch set matches previous frame");
                    let last_b = self
                        .last_touches
                        .iter()
                        .find(|(id, _)| id == id_b)
                        .map(|(_, pos)| *pos)
                        .expect("touch set matches previous frame");

                    let current_centroid = (*current_a + *current_b) * 0.5;
                    let last_centroid = (last_a + last_b) * 0.5;
                    let pan_delta = current_centroid - last_centroid;

                    let current_distance = (*current_a - *current_b).length();
                    let last_distance = (last_a - last_b).length();
                    if last_distance > 0.5 && current_distance > 0.5 {
                        camera.zoom_by_factor(current_distance / last_distance);
                    }
                    if pan_delta.x != 0.0 || pan_delta.y != 0.0 {
                        camera.pan(pan_delta.x, pan_delta.y, viewport_height);
                    }
                }
                _ => {}
            }
        }

        self.last_touches = current;
    }
}

struct PanelState {
    render_scale: SliderState,
    camera_fov: SliderState,
}

impl Default for PanelState {
    fn default() -> Self {
        Self {
            render_scale: SliderState::new(),
            camera_fov: SliderState::new(),
        }
    }
}

impl Default for Demo {
    fn default() -> Self {
        Self::new()
    }
}

impl Demo {
    pub fn new() -> Self {
        let mut context = Context::new(TextureId(1));
        context
            .text_system_mut()
            .add_font(FONT)
            .expect("the embedded Comic Mono font must be valid");

        let mut style = Style::default();
        style.text_color = Color32::from_rgb(230, 230, 236);
        style.spacing = 6.0;
        style.button.min_size = vec2(58.0, 26.0);
        style.button.padding = vec2(9.0, 5.0);
        style.slider.min_size = vec2(284.0, 22.0);
        *context.style_mut() = style;

        Self {
            context,
            camera: OrbitCamera::default(),
            mode: DemoMode::Fxaa,
            fxaa: FxaaControls::default(),
            gtao: GtaoControls::default(),
            ssr: SsrControls::default(),
            panini: PaniniControls::default(),
            render_scale: 1.0,
            smoothed_frame_seconds: 0.0,
            panel_collapsed: false,
            ui_state: UiState {
                scroll: ScrollState::new(),
                camera_input: CameraInputState::default(),
                panel: PanelState::default(),
            },
        }
    }

    /// Builds one UI frame, updates the camera and pass parameters, and
    /// returns the platform/paint output together with the frame's render
    /// parameters in `out`.
    pub fn run<'a>(
        &'a mut self,
        viewport: Vec2,
        pixels_per_point: f32,
        input: RawInput,
        out: &mut RenderParams,
    ) -> FullOutput<'a> {
        let mut panel_rect = Rect::from_min_size(Pos2::ZERO, Vec2::ZERO);

        let dt = input.dt;
        let physical_width = (viewport.x * pixels_per_point).round().max(0.0) as u32;
        let physical_height = (viewport.y * pixels_per_point).round().max(0.0) as u32;

        let Demo {
            context,
            camera,
            mode,
            fxaa,
            gtao,
            ssr,
            panini,
            render_scale,
            smoothed_frame_seconds,
            panel_collapsed,
            ui_state,
        } = self;
        let UiState {
            scroll,
            camera_input,
            panel,
        } = ui_state;

        let display_render_scale = *render_scale;
        let (display_render_width, display_render_height) =
            scaled_render_size(physical_width, physical_height, display_render_scale);

        if dt.is_finite() && dt > 0.0 {
            if *smoothed_frame_seconds > 0.0 {
                *smoothed_frame_seconds += (dt - *smoothed_frame_seconds) * 0.1;
            } else {
                *smoothed_frame_seconds = dt;
            }
        }
        let fps = if *smoothed_frame_seconds > 0.0 {
            1.0 / *smoothed_frame_seconds
        } else {
            0.0
        };

        let frame = context.run(viewport, pixels_per_point, input, |ui| {
            let panel_width = (viewport.x - PANEL_MARGIN * 2.0).clamp(0.0, PANEL_MAX_WIDTH);
            let panel_height = (viewport.y - PANEL_MARGIN * 2.0).max(0.0);

            if panel_width > 0.0 && panel_height > 0.0 {
                let frame_height = if *panel_collapsed {
                    PANEL_COLLAPSED_HEIGHT.min(panel_height)
                } else {
                    panel_height
                };
                ui.place_at(pos2(PANEL_MARGIN, PANEL_MARGIN), |ui| {
                    let (_, response) = ui.sized_frame(
                        vec2(panel_width, frame_height),
                        panel_frame_style(),
                        |ui| {
                            if *panel_collapsed {
                                ui.horizontal(|ui| {
                                    ui.label("wgpu-passes");
                                    if ui.button("Show").pressed {
                                        *panel_collapsed = false;
                                    }
                                });
                                return;
                            }

                            ui.horizontal(|ui| {
                                ui.label("wgpu-passes");
                                if ui.button("Hide").pressed {
                                    *panel_collapsed = true;
                                }
                            });
                            ui.label(&format!("Window: {physical_width} x {physical_height}"));
                            ui.label(&format!(
                                "Render: {display_render_width} x {display_render_height} ({:.0}%)",
                                display_render_scale * 100.0
                            ));
                            if fps > 0.0 {
                                ui.label(&format!("FPS: {fps:.1}"));
                            } else {
                                ui.label("FPS: --");
                            }
                            let size = ui.available_size();
                            let _ =
                                ui.scrollable_with_bars(size, ScrollBars::VERTICAL, scroll, |ui| {
                                    draw_panel(
                                        ui,
                                        panel,
                                        mode,
                                        camera,
                                        fxaa,
                                        gtao,
                                        ssr,
                                        panini,
                                        render_scale,
                                    );
                                });
                        },
                    );
                    panel_rect = response.rect;
                });
            }

            // Widgets inside the panel claim their pointers first. Claim the remaining panel
            // background so dragging on empty panel space does not orbit the camera.
            if panel_rect.is_positive() {
                let _ = ui.interact(panel_rect);
            }

            // Scene pointers orbit, pinch-zoom and pan the camera. UI pointers that
            // started inside the panel are ignored by the camera input tracker.
            camera_input.update(ui.input(), panel_rect, viewport.y, camera);

            // The wheel zooms the camera unless the pointer is over the panel.
            let scroll_delta = ui.input().scroll;
            if scroll_delta.y != 0.0 {
                let pointer_over_panel = ui
                    .input()
                    .pointers
                    .iter()
                    .any(|pointer| pointer.pos.is_some_and(|pos| panel_rect.contains(pos)));
                if !pointer_over_panel {
                    camera.zoom(scroll_delta.y);
                }
            }

            let render_scale = *render_scale;
            let (render_width, render_height) =
                scaled_render_size(physical_width, physical_height, render_scale);
            let aspect = if render_width > 0 && render_height > 0 {
                render_width as f32 / render_height as f32
            } else {
                1.0
            };
            let camera_fov_y = camera.fov_y;
            *out = RenderParams {
                camera: camera.camera(aspect),
                render_scale,
                pass: mode.render_pass(fxaa, gtao, ssr, panini, camera_fov_y),
            };
        });

        frame
    }
}

fn panel_frame_style() -> FrameStyle {
    FrameStyle {
        background: Color32::from_rgb(20, 20, 27),
        border: Stroke::new(1.0, Color32::from_rgb(78, 78, 94)),
        padding: Edges::all(10.0),
        corner_radius: 6,
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_panel(
    ui: &mut Ui<'_>,
    panel: &mut PanelState,
    mode: &mut DemoMode,
    camera: &mut OrbitCamera,
    fxaa: &mut FxaaControls,
    gtao: &mut GtaoControls,
    ssr: &mut SsrControls,
    panini: &mut PaniniControls,
    render_scale: &mut f32,
) {
    ui.label("Drag to orbit, wheel to zoom");
    ui.label("Display");
    let min_percent = MIN_RENDER_SCALE * 100.0;
    let max_percent = MAX_RENDER_SCALE * 100.0;
    let mut scale_percent = *render_scale * 100.0;
    ui.label(&format!("Render scale: {scale_percent:.0}%"));
    let _ = ui.slider(
        &mut scale_percent,
        min_percent..=max_percent,
        &mut panel.render_scale,
    );
    *render_scale = (scale_percent / 100.0).clamp(MIN_RENDER_SCALE, MAX_RENDER_SCALE);
    ui.separator();

    ui.horizontal(|ui| {
        for value in DemoMode::ALL {
            ui.selectable_value(mode, value, value.label());
        }
    });
    ui.separator();

    mode.draw_controls(ui, fxaa, gtao, ssr, panini);

    ui.separator();
    ui.label("Camera");
    ui.horizontal(|ui| {
        if ui.button("Reset").pressed {
            *camera = OrbitCamera::default();
        }
    });
    let mut fov_deg = camera.fov_y.to_degrees();
    ui.label(&format!("FOV: {fov_deg:.0} deg"));
    let _ = ui.slider(&mut fov_deg, 25.0..=100.0, &mut panel.camera_fov);
    camera.fov_y = fov_deg.to_radians();
}

pub(crate) fn slider_row(
    ui: &mut Ui<'_>,
    label: &str,
    value: &mut f32,
    range: RangeInclusive<f32>,
    state: &mut SliderState,
) {
    ui.label(&format!("{label}: {value:.3}"));
    let _ = ui.slider(value, range, state);
}

#[cfg(test)]
mod tests {
    use super::*;
    use tinim_gui::PointerInput;

    #[test]
    fn drag_in_scene_orbits_and_wheel_in_scene_zooms() {
        let mut demo = Demo::new();
        let viewport = vec2(800.0, 600.0);
        let mut out = RenderParams::default();

        let _ = demo.run(viewport, 1.0, RawInput::default(), &mut out);
        let initial_yaw = demo.camera.yaw;
        let initial_pitch = demo.camera.pitch;
        let initial_distance = demo.camera.distance;

        let press = RawInput {
            pointers: vec![
                PointerInput::mouse(pos2(600.0, 300.0))
                    .with_down(true)
                    .with_pressed(true),
            ],
            ..Default::default()
        };
        let _ = demo.run(viewport, 1.0, press, &mut out);

        let drag = RawInput {
            pointers: vec![
                PointerInput::mouse(pos2(620.0, 310.0))
                    .with_down(true)
                    .with_delta(vec2(20.0, 10.0)),
            ],
            ..Default::default()
        };
        let _ = demo.run(viewport, 1.0, drag, &mut out);
        assert_ne!(demo.camera.yaw, initial_yaw);
        assert_ne!(demo.camera.pitch, initial_pitch);

        let wheel = RawInput {
            pointers: vec![PointerInput::mouse(pos2(600.0, 300.0))],
            scroll: vec2(0.0, 50.0),
            ..Default::default()
        };
        let _ = demo.run(viewport, 1.0, wheel, &mut out);
        assert!(demo.camera.distance < initial_distance);
        assert!(out.camera.view_projection != Default::default());
    }

    #[test]
    fn two_finger_touch_pinches_and_pans_the_camera() {
        let mut demo = Demo::new();
        let viewport = vec2(800.0, 600.0);
        let mut out = RenderParams::default();
        let initial_distance = demo.camera.distance;
        let initial_target = demo.camera.target;

        let start = RawInput {
            pointers: vec![
                PointerInput::touch(PointerId(1), pos2(400.0, 300.0))
                    .with_down(true)
                    .with_pressed(true),
                PointerInput::touch(PointerId(2), pos2(440.0, 300.0))
                    .with_down(true)
                    .with_pressed(true),
            ],
            ..Default::default()
        };
        let _ = demo.run(viewport, 1.0, start, &mut out);

        let gesture = RawInput {
            pointers: vec![
                PointerInput::touch(PointerId(1), pos2(390.0, 290.0))
                    .with_down(true)
                    .with_delta(vec2(-10.0, -10.0)),
                PointerInput::touch(PointerId(2), pos2(470.0, 330.0))
                    .with_down(true)
                    .with_delta(vec2(30.0, 30.0)),
            ],
            ..Default::default()
        };
        let _ = demo.run(viewport, 1.0, gesture, &mut out);

        assert!(demo.camera.distance < initial_distance);
        assert_ne!(demo.camera.target, initial_target);
    }

    #[test]
    fn touch_starting_on_panel_does_not_move_the_camera() {
        let mut demo = Demo::new();
        let viewport = vec2(800.0, 600.0);
        let mut out = RenderParams::default();
        let initial_yaw = demo.camera.yaw;
        let initial_target = demo.camera.target;
        let initial_distance = demo.camera.distance;

        let start = RawInput {
            pointers: vec![
                PointerInput::touch(PointerId(1), pos2(60.0, 60.0))
                    .with_down(true)
                    .with_pressed(true),
            ],
            ..Default::default()
        };
        let _ = demo.run(viewport, 1.0, start, &mut out);
        let drag = RawInput {
            pointers: vec![
                PointerInput::touch(PointerId(1), pos2(100.0, 100.0))
                    .with_down(true)
                    .with_delta(vec2(40.0, 40.0)),
            ],
            ..Default::default()
        };
        let _ = demo.run(viewport, 1.0, drag, &mut out);

        assert_eq!(demo.camera.yaw, initial_yaw);
        assert_eq!(demo.camera.target, initial_target);
        assert_eq!(demo.camera.distance, initial_distance);
    }

    #[test]
    fn wheel_over_panel_does_not_zoom_the_camera() {
        let mut demo = Demo::new();
        let viewport = vec2(800.0, 600.0);
        let mut out = RenderParams::default();
        let initial_distance = demo.camera.distance;

        let wheel = RawInput {
            pointers: vec![PointerInput::mouse(pos2(60.0, 60.0))],
            scroll: vec2(0.0, 50.0),
            ..Default::default()
        };
        let _ = demo.run(viewport, 1.0, wheel, &mut out);
        assert_eq!(demo.camera.distance, initial_distance);
    }
}
