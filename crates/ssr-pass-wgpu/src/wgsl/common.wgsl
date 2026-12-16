// Shared declarations and helpers for all SSR passes.
// Ported from three.js; see LICENSE-THREEJS.

struct Uniforms {
    camera_projection: mat4x4f,
    inv_camera_projection: mat4x4f,
    camera_view_matrix: mat4x4f,
    camera_world_matrix: mat4x4f,
    prev_camera_projection: mat4x4f,
    prev_inv_camera_projection: mat4x4f,
    prev_camera_view_matrix: mat4x4f,
    prev_camera_world_matrix: mat4x4f,
    // xyz = current camera world position.
    camera_position: vec4f,
    // x = near, y = far, z = tan(fov_y / 2).
    camera_plane: vec4f,
    // x = SSR width, y = SSR height, z = source width, w = source height.
    sizes: vec4f,
    // quality, mirror_bias, max_distance, thickness.
    ssr0: vec4f,
    // intensity, max_luminance, screen_edge_fade, step_exponent.
    ssr1: vec4f,
    // x = binary_refine (0/1), y = history_valid (0/1), z = noise_index.
    flags: vec4u,
    // max_frames, clamp_intensity, flicker_suppression, hit_point_reprojection.
    temporal_params: vec4f,
    // luma_phi, depth_phi, normal_phi, roughness_phi.
    denoise0: vec4f,
    // radius, alpha_phi, strength, adapt.
    denoise1: vec4f,
    // smooth_disocclusions, flicker_suppression, adaptive_trust, unused.
    denoise2: vec4f,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

// Specialized at pipeline creation.
// 1 = plain signed vec3 normal, 2 = signed octahedral vec2 normal.
override NORMAL_MODE: i32 = 1;
// 0 = camera local (view) space, 1 = world space.
override NORMAL_SPACE: i32 = 0;
// 0 = no roughness texture (roughness 0), 1 = sample ROUGHNESS_CHANNEL.
override ROUGHNESS_MODE: i32 = 0;
// 0 = r, 1 = g, 2 = b, 3 = a.
override ROUGHNESS_CHANNEL: i32 = 0;
// 0 = velocity computed from depth + previous camera matrices, 1 = velocity texture.
override HAS_VELOCITY: i32 = 0;

const PI: f32 = 3.141592653589793;
const EPSILON: f32 = 1.0e-6;
const ENV_RAY_LENGTH: f32 = 1.0e4;
const ENV_RAY_LENGTH_THRESHOLD: f32 = 1.0e3;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var positions = array<vec2f, 3>(
        vec2f(-1.0, -1.0),
        vec2f(3.0, -1.0),
        vec2f(-1.0, 3.0),
    );
    let p = positions[vertex_index];
    var out: VertexOutput;
    out.position = vec4f(p, 0.0, 1.0);
    // WebGPU texture space has its origin in the top-left corner.
    out.uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn safe_normalize(v: vec3f) -> vec3f {
    let len = length(v);
    if (len > 1.0e-8) {
        return v / len;
    }
    return vec3f(0.0);
}

fn decode_octahedral(p_in: vec2f) -> vec3f {
    var n = vec3f(p_in, 1.0 - abs(p_in.x) - abs(p_in.y));
    if (n.z < 0.0) {
        n = vec3f(
            (1.0 - abs(n.yx)) * select(vec2f(-1.0), vec2f(1.0), n.xy >= vec2f(0.0)),
            n.z,
        );
    }
    return safe_normalize(n);
}

fn decode_normal(texel: vec4f) -> vec3f {
    if (NORMAL_MODE == 2) {
        return decode_octahedral(texel.xy);
    }
    return safe_normalize(texel.xyz);
}

// World normal -> view normal: R * n, where R is the upper-left 3x3 of the
// column-major world-to-view matrix.
fn world_to_view_normal(n: vec3f, view_matrix: mat4x4f) -> vec3f {
    let rot = mat3x3f(view_matrix[0].xyz, view_matrix[1].xyz, view_matrix[2].xyz);
    return safe_normalize(rot * n);
}

// View normal -> world normal: R^T * n (inverse rotation of a rigid view matrix).
fn view_to_world_normal(n: vec3f, view_matrix: mat4x4f) -> vec3f {
    return safe_normalize(vec3f(
        dot(view_matrix[0].xyz, n),
        dot(view_matrix[1].xyz, n),
        dot(view_matrix[2].xyz, n),
    ));
}

fn luminance(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn get_view_position(uv: vec2f, depth: f32, inv_projection: mat4x4f) -> vec3f {
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let clip = vec4f(ndc, depth, 1.0);
    let view = inv_projection * clip;
    return view.xyz / view.w;
}

fn get_screen_position(view_position: vec3f, projection: mat4x4f) -> vec2f {
    let clip = projection * vec4f(view_position, 1.0);
    let ndc = clip.xy / clip.w;
    let uv = ndc * 0.5 + 0.5;
    return vec2f(uv.x, 1.0 - uv.y);
}

fn get_screen_position_and_depth(view_position: vec3f, projection: mat4x4f) -> vec3f {
    let clip = projection * vec4f(view_position, 1.0);
    let ndc = clip.xy / clip.w;
    let uv = vec2f(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));
    return vec3f(uv, clip.z / clip.w);
}

fn is_background_depth(depth: f32) -> bool {
    return depth >= 1.0;
}

fn is_depth_in_front(ray_depth: f32, surface_depth: f32) -> bool {
    return ray_depth < surface_depth;
}

// Duff et al. (2017), Building an Orthonormal Basis, Revisited.
fn orthonormal_basis(normal: vec3f) -> mat3x3f {
    let sign_z: f32 = select(-1.0, 1.0, normal.z >= 0.0);
    let a = -1.0 / (sign_z + normal.z);
    let b = normal.x * normal.y * a;

    let tangent = vec3f(
        normal.x * normal.x * a * sign_z + 1.0,
        b * sign_z,
        -normal.x * sign_z,
    );
    let bitangent = vec3f(
        b,
        normal.y * normal.y * a + sign_z,
        -normal.y,
    );
    return mat3x3f(tangent, bitangent, normal);
}

fn point_to_line_distance(point: vec3f, line_a: vec3f, line_b: vec3f) -> f32 {
    let denom = max(length(line_b - line_a), 1.0e-8);
    return length(cross(point - line_a, point - line_b)) / denom;
}

fn analytic_noise(uv: vec2f, sample_index: u32, seed: u32) -> vec4f {
    let index = sample_index + seed;
    let resolution = u.sizes.xy;
    let tile_size = 32.0;

    // R2 low-discrepancy sequence, 0.32 fixed point.
    let s1 = 3242174889u;
    let s2 = 2447445414u;
    let shift = 8u;
    let offset_raw = vec2u(s1 * index, s2 * index) >> vec2u(shift);
    let offset = floor(vec2f(offset_raw) * 5.9604644775390625e-8 * tile_size);

    let screen_pixel = floor(uv * resolution);
    let coords = (screen_pixel + offset) % tile_size;

    let p = 1.32471795724474602596;
    let t = coords.x * (1.0 / p) + coords.y * (1.0 / (p * p)) + f32(seed);
    let f = fract(vec4f(
        t * p * (1.0 / p),
        t * (p * 2.0) * (1.0 / (p * p)),
        t * (p * 3.0) * 0.4198754210,
        t * (p * 4.0) * (1.0 / (p * p * p)),
    ));
    return f;
}

fn texel_center(p: vec2i, size: vec2f) -> vec2f {
    let c = clamp(p, vec2i(0), vec2i(size) - vec2i(1));
    return (vec2f(c) + vec2f(0.5)) / size;
}

fn nearest_texel_coord(uv: vec2f, size: vec2f) -> vec2i {
    return clamp(vec2i(floor(uv * size)), vec2i(0), vec2i(size) - vec2i(1));
}

fn roughness_from_texel(t: vec4f) -> f32 {
    if (ROUGHNESS_MODE == 0) {
        return 0.0;
    }
    var v: f32;
    if (ROUGHNESS_CHANNEL == 0) {
        v = t.r;
    } else if (ROUGHNESS_CHANNEL == 1) {
        v = t.g;
    } else if (ROUGHNESS_CHANNEL == 2) {
        v = t.b;
    } else {
        v = t.a;
    }
    return clamp(v, 0.0, 1.0);
}
