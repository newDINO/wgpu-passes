//! Minimal matrix math shared by the demos.

pub type Mat4 = [[f32; 4]; 4];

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
        eye: [f32; 3],
        target: [f32; 3],
        up: [f32; 3],
        fov_y: f32,
        aspect: f32,
        near: f32,
        far: f32,
    ) -> Self {
        let view = look_at(eye, target, up);
        let projection = perspective(fov_y, aspect, near, far);
        Self {
            view,
            world: mat4_inverse(view),
            projection,
            inv_projection: mat4_inverse(projection),
            view_projection: mat4_mul(projection, view),
        }
    }

    /// Column-major world-to-view rotation (the upper-left 3x3 block of `view`).
    pub fn view_rotation(&self) -> [[f32; 3]; 3] {
        view_rotation(self.view)
    }
}

pub fn perspective(fov_y: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (fov_y * 0.5).tan();
    [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, far / (near - far), -1.0],
        [0.0, 0.0, near * far / (near - far), 0.0],
    ]
}

pub fn look_at(eye: [f32; 3], center: [f32; 3], up: [f32; 3]) -> Mat4 {
    let f = normalize(sub(center, eye));
    let s = normalize(cross(f, up));
    let u = cross(s, f);
    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot(s, eye), -dot(u, eye), dot(f, eye), 1.0],
    ]
}

/// Column-major world-to-view rotation (the upper-left 3x3 block of `view`).
pub fn view_rotation(view: Mat4) -> [[f32; 3]; 3] {
    [
        [view[0][0], view[0][1], view[0][2]],
        [view[1][0], view[1][1], view[1][2]],
        [view[2][0], view[2][1], view[2][2]],
    ]
}

pub fn mat4_mul(a: Mat4, b: Mat4) -> Mat4 {
    let mut out = [[0.0; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = (0..4).map(|k| a[k][r] * b[c][k]).sum::<f32>();
        }
    }
    out
}

#[allow(clippy::needless_range_loop)]
pub fn mat4_inverse(m: Mat4) -> Mat4 {
    // Gauss-Jordan inversion on row-major scratch storage.
    let mut a = [[0.0f32; 8]; 4];
    for r in 0..4 {
        for c in 0..4 {
            a[r][c] = m[c][r];
        }
        a[r][4 + r] = 1.0;
    }

    for col in 0..4 {
        let mut pivot = col;
        for r in (col + 1)..4 {
            if a[r][col].abs() > a[pivot][col].abs() {
                pivot = r;
            }
        }
        a.swap(col, pivot);
        let scale = a[col][col];
        for c in 0..8 {
            a[col][c] /= scale;
        }
        for r in 0..4 {
            if r != col {
                let factor = a[r][col];
                for c in 0..8 {
                    a[r][c] -= factor * a[col][c];
                }
            }
        }
    }

    let mut out = [[0.0; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[c][r] = a[r][4 + c];
        }
    }
    out
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = dot(v, v).sqrt();
    [v[0] / len, v[1] / len, v[2] / len]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_rotation_extracts_the_upper_left_3x3_block() {
        let view = look_at([7.0, 5.0, 9.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
        let rotation = view_rotation(view);

        // A world-space normal, transformed by the extracted rotation, must
        // match the full view transform used by the G-buffer shader.
        let normal = normalize([0.3, 0.8, -0.5]);
        let transformed = [
            dot([rotation[0][0], rotation[1][0], rotation[2][0]], normal),
            dot([rotation[0][1], rotation[1][1], rotation[2][1]], normal),
            dot([rotation[0][2], rotation[1][2], rotation[2][2]], normal),
        ];
        let expected = [
            view[0][0] * normal[0] + view[1][0] * normal[1] + view[2][0] * normal[2],
            view[0][1] * normal[0] + view[1][1] * normal[1] + view[2][1] * normal[2],
            view[0][2] * normal[0] + view[1][2] * normal[1] + view[2][2] * normal[2],
        ];

        for i in 0..3 {
            assert!((transformed[i] - expected[i]).abs() < 1e-6);
        }
    }
}
