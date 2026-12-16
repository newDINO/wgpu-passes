//! Camera math shared by the demos, backed by `glam`.

use glam::camera::rh::{proj::directx::perspective, view::look_at_mat4};
use glam::{Mat3, Mat4, Vec3};

/// A perspective camera with the matrices used by the shared scene and passes.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    /// World-to-view matrix.
    pub view: Mat4,
    /// View-to-world matrix.
    pub world: Mat4,
    /// Projection matrix.
    pub projection: Mat4,
    /// Inverse projection matrix.
    pub inv_projection: Mat4,
    /// `projection * view`.
    pub view_projection: Mat4,
}

impl Camera {
    pub fn new(
        eye: Vec3,
        target: Vec3,
        up: Vec3,
        fov_y: f32,
        aspect: f32,
        near: f32,
        far: f32,
    ) -> Self {
        let view = look_at_mat4(eye, target, up);
        let projection = perspective(fov_y, aspect, near, far);
        Self {
            view,
            world: view.inverse(),
            projection,
            inv_projection: projection.inverse(),
            view_projection: projection * view,
        }
    }

    /// Column-major world-to-view rotation (the upper-left 3x3 block of `view`).
    pub fn view_rotation(&self) -> [[f32; 3]; 3] {
        Mat3::from_mat4(self.view).to_cols_array_2d()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec4;

    #[test]
    fn camera_projection_uses_webgpu_depth_range() {
        let (near, far) = (0.1, 100.0);
        let camera = Camera::new(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::ZERO,
            Vec3::Y,
            60.0f32.to_radians(),
            1.5,
            near,
            far,
        );

        let near_clip = camera.projection * Vec4::new(0.0, 0.0, -near, 1.0);
        let far_clip = camera.projection * Vec4::new(0.0, 0.0, -far, 1.0);
        assert!((near_clip.z / near_clip.w).abs() < 1e-6);
        assert!((far_clip.z / far_clip.w - 1.0).abs() < 1e-6);
    }

    #[test]
    fn view_projection_multiplies_projection_and_view() {
        let camera = Camera::new(
            Vec3::new(7.0, 5.0, 9.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::Y,
            60.0f32.to_radians(),
            16.0 / 9.0,
            0.1,
            100.0,
        );
        assert_eq!(camera.view_projection, camera.projection * camera.view);
        assert_eq!(camera.world, camera.view.inverse());
        assert_eq!(camera.inv_projection, camera.projection.inverse());
    }

    #[test]
    fn view_rotation_extracts_the_upper_left_3x3_block() {
        let view = look_at_mat4(Vec3::new(7.0, 5.0, 9.0), Vec3::new(0.0, 1.0, 0.0), Vec3::Y);
        let rotation = Mat3::from_mat4(view).to_cols_array_2d();

        for col in 0..3 {
            for row in 0..3 {
                assert_eq!(rotation[col][row], view.col(col)[row]);
            }
        }
    }
}
