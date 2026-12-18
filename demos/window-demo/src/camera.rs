//! Orbit camera controlled by pointer drags and the mouse wheel.

use demo_harness::{Camera, Vec3};

/// Default camera target shared with the offscreen demos.
const DEFAULT_TARGET: Vec3 = Vec3::new(0.0, 0.8, -1.0);
/// Default camera eye shared with the offscreen demos.
const DEFAULT_EYE: Vec3 = Vec3::new(0.0, 2.6, 7.2);
const DEFAULT_FOV_Y: f32 = 55.0;
const DEFAULT_NEAR: f32 = 0.1;
const DEFAULT_FAR: f32 = 100.0;
const MIN_DISTANCE: f32 = 1.5;
const MAX_DISTANCE: f32 = 25.0;
const MIN_PITCH: f32 = -1.45;
const MAX_PITCH: f32 = 1.45;
const ORBIT_SENSITIVITY: f32 = 0.008;
const ZOOM_SENSITIVITY: f32 = 0.0015;

/// A spherical orbit camera around [`DEFAULT_TARGET`].
#[derive(Clone, Copy, Debug)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        let offset = DEFAULT_EYE - DEFAULT_TARGET;
        let distance = offset.length();
        Self {
            target: DEFAULT_TARGET,
            yaw: offset.x.atan2(offset.z),
            pitch: (offset.y / distance).asin(),
            distance,
            fov_y: DEFAULT_FOV_Y.to_radians(),
            near: DEFAULT_NEAR,
            far: DEFAULT_FAR,
        }
    }
}

impl OrbitCamera {
    /// Rotates the camera around its target from a pointer drag in logical points.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * ORBIT_SENSITIVITY;
        self.pitch = (self.pitch + dy * ORBIT_SENSITIVITY).clamp(MIN_PITCH, MAX_PITCH);
    }

    /// Zooms the camera from a wheel delta in logical points.
    pub fn zoom(&mut self, scroll_y: f32) {
        let factor = (-scroll_y * ZOOM_SENSITIVITY).exp();
        self.distance = (self.distance * factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    /// Camera eye position derived from the orbit parameters.
    pub fn eye(&self) -> Vec3 {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch.sin_cos();
        self.target
            + Vec3::new(
                self.distance * cos_pitch * sin_yaw,
                self.distance * sin_pitch,
                self.distance * cos_pitch * cos_yaw,
            )
    }

    /// Builds the matrices used by the scene and screen-space passes.
    pub fn camera(&self, aspect: f32) -> Camera {
        Camera::new(
            self.eye(),
            self.target,
            Vec3::Y,
            self.fov_y,
            aspect.max(0.01),
            self.near,
            self.far,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_camera_matches_the_offscreen_demo_view() {
        let camera = OrbitCamera::default();
        let eye = camera.eye();
        assert!((eye - DEFAULT_EYE).length() < 1e-4);
        assert!(camera.pitch >= MIN_PITCH && camera.pitch <= MAX_PITCH);
    }

    #[test]
    fn orbit_and_zoom_clamp_to_safe_ranges() {
        let mut camera = OrbitCamera::default();
        let default_distance = camera.distance;

        camera.zoom(1_000_000.0);
        assert_eq!(camera.distance, MIN_DISTANCE);
        camera.zoom(-1_000_000.0);
        assert_eq!(camera.distance, MAX_DISTANCE);

        camera.distance = default_distance;
        camera.orbit(10.0, 1_000_000.0);
        assert_eq!(camera.pitch, MAX_PITCH);
        camera.orbit(0.0, -1_000_000.0);
        assert_eq!(camera.pitch, MIN_PITCH);
    }
}
