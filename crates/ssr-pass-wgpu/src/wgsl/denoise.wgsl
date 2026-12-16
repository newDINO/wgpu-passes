// Recurrent specular denoise pass (8-sample Vogel disk + adaptive edge stopping
// + Karis temporal blend). Ported from three.js' RecurrentDenoiseNode (specular mode),
// RNoise.js and SpecularHelpers.js.
// three.js is MIT licensed; see LICENSE-THREEJS.

@group(0) @binding(1) var t_temporal: texture_2d<f32>;
@group(0) @binding(2) var t_frame_weight: texture_2d<f32>;
@group(0) @binding(3) var t_raw: texture_2d<f32>;
@group(0) @binding(4) var t_hit: texture_2d<f32>;
@group(0) @binding(5) var t_depth: texture_2d<f32>;
@group(0) @binding(6) var t_normal: texture_2d<f32>;
@group(0) @binding(7) var t_roughness: texture_2d<f32>;
@group(0) @binding(8) var s_nearest: sampler;

const KERNEL_SAMPLES: i32 = 8;
const NOISE_ROTATION_SEED: u32 = 83u;
const WORLD_RADIUS_SCALE: f32 = 0.1;
const AGGRESSIVITY_RADIUS_MIN: f32 = 0.001;
const EXP_WEIGHT_SCALE: f32 = 4.0;
const NORMAL_ENCODING_ERROR: f32 = 1.5 / 255.0;
const FLICKER_COV_GATE_MIN: f32 = 0.1;
const FLICKER_COV_GATE_MAX: f32 = 2.0;

// ---------------------------------------------------------------- sampling

fn sample_bilinear_raw(uv: vec2f) -> vec4f {
    let size = vec2f(textureDimensions(t_raw));
    let p = clamp(uv * size - vec2f(0.5), vec2f(0.0), size - vec2f(1.0));
    let base = vec2i(floor(p));
    let f = fract(p);
    let c00 = textureSampleLevel(t_raw, s_nearest, texel_center(base, size), 0.0);
    let c10 = textureSampleLevel(t_raw, s_nearest, texel_center(base + vec2i(1, 0), size), 0.0);
    let c01 = textureSampleLevel(t_raw, s_nearest, texel_center(base + vec2i(0, 1), size), 0.0);
    let c11 = textureSampleLevel(t_raw, s_nearest, texel_center(base + vec2i(1, 1), size), 0.0);
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn sample_bilinear_temporal(uv: vec2f) -> vec4f {
    let size = vec2f(textureDimensions(t_temporal));
    let p = clamp(uv * size - vec2f(0.5), vec2f(0.0), size - vec2f(1.0));
    let base = vec2i(floor(p));
    let f = fract(p);
    let c00 = textureSampleLevel(t_temporal, s_nearest, texel_center(base, size), 0.0);
    let c10 = textureSampleLevel(t_temporal, s_nearest, texel_center(base + vec2i(1, 0), size), 0.0);
    let c01 = textureSampleLevel(t_temporal, s_nearest, texel_center(base + vec2i(0, 1), size), 0.0);
    let c11 = textureSampleLevel(t_temporal, s_nearest, texel_center(base + vec2i(1, 1), size), 0.0);
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn sample_bilinear_hit(uv: vec2f) -> f32 {
    let size = vec2f(textureDimensions(t_hit));
    let p = clamp(uv * size - vec2f(0.5), vec2f(0.0), size - vec2f(1.0));
    let base = vec2i(floor(p));
    let f = fract(p);
    let c00 = textureSampleLevel(t_hit, s_nearest, texel_center(base, size), 0.0).r;
    let c10 = textureSampleLevel(t_hit, s_nearest, texel_center(base + vec2i(1, 0), size), 0.0).r;
    let c01 = textureSampleLevel(t_hit, s_nearest, texel_center(base + vec2i(0, 1), size), 0.0).r;
    let c11 = textureSampleLevel(t_hit, s_nearest, texel_center(base + vec2i(1, 1), size), 0.0).r;
    return max(mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y), 0.0);
}

fn sample_bilinear_frame_weight(uv: vec2f) -> f32 {
    let size = vec2f(textureDimensions(t_frame_weight));
    let p = clamp(uv * size - vec2f(0.5), vec2f(0.0), size - vec2f(1.0));
    let base = vec2i(floor(p));
    let f = fract(p);
    let c00 = textureSampleLevel(t_frame_weight, s_nearest, texel_center(base, size), 0.0).r;
    let c10 = textureSampleLevel(t_frame_weight, s_nearest, texel_center(base + vec2i(1, 0), size), 0.0).r;
    let c01 = textureSampleLevel(t_frame_weight, s_nearest, texel_center(base + vec2i(0, 1), size), 0.0).r;
    let c11 = textureSampleLevel(t_frame_weight, s_nearest, texel_center(base + vec2i(1, 1), size), 0.0).r;
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn sample_bilinear_roughness(uv: vec2f) -> f32 {
    if (ROUGHNESS_MODE == 0) {
        return 0.0;
    }
    let size = vec2f(textureDimensions(t_roughness));
    let p = clamp(uv * size - vec2f(0.5), vec2f(0.0), size - vec2f(1.0));
    let base = vec2i(floor(p));
    let f = fract(p);
    let c00 = roughness_from_texel(textureSampleLevel(t_roughness, s_nearest, texel_center(base, size), 0.0));
    let c10 = roughness_from_texel(textureSampleLevel(t_roughness, s_nearest, texel_center(base + vec2i(1, 0), size), 0.0));
    let c01 = roughness_from_texel(textureSampleLevel(t_roughness, s_nearest, texel_center(base + vec2i(0, 1), size), 0.0));
    let c11 = roughness_from_texel(textureSampleLevel(t_roughness, s_nearest, texel_center(base + vec2i(1, 1), size), 0.0));
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn sample_depth_uv(uv: vec2f) -> f32 {
    let size = vec2f(textureDimensions(t_depth));
    let p = texel_center(nearest_texel_coord(uv, size), size);
    return textureSampleLevel(t_depth, s_nearest, p, 0.0).r;
}

fn sample_normal_view_uv(uv: vec2f) -> vec3f {
    let size = vec2f(textureDimensions(t_normal));
    let p = texel_center(nearest_texel_coord(uv, size), size);
    let raw = textureSampleLevel(t_normal, s_nearest, p, 0.0);
    var n = decode_normal(raw);
    if (NORMAL_SPACE == 1) {
        n = world_to_view_normal(n, u.camera_view_matrix);
    }
    return safe_normalize(n);
}

// ---------------------------------------------------------------- denoise helpers

fn vogel_disk(i: f32, radius: f32) -> vec2f {
    let theta = (i + 0.5) * 2.399827721492203;
    let r = radius * sqrt((i + 0.5) / f32(KERNEL_SAMPLES));
    return vec2f(cos(theta), sin(theta)) * r;
}

fn rotate2d(v: vec2f, angle: f32) -> vec2f {
    let c = cos(angle);
    let s = sin(angle);
    return vec2f(c * v.x - s * v.y, s * v.x + c * v.y);
}

fn compute_frustum_size(view_z: f32, tan_half_fov_y: f32) -> f32 {
    return 2.0 * view_z * tan_half_fov_y;
}

fn compute_hit_dist_factor(world_ray_length: f32, view_z: f32, tan_half_fov_y: f32) -> f32 {
    let frustum_size = compute_frustum_size(view_z, tan_half_fov_y);
    return clamp(world_ray_length / max(frustum_size, EPSILON), 0.0, 1.0);
}

fn specular_dominant_direction(n: vec3f, v: vec3f, roughness: f32) -> vec3f {
    return safe_normalize(mix(n, reflect(-v, n), 1.0 - roughness));
}

fn specular_lobe_tan_half_angle(roughness: f32, percent: f32) -> f32 {
    let alpha = roughness * roughness;
    return alpha * sqrt(percent / max(1.0 - percent, EPSILON));
}

fn lobe_normal_falloff(roughness: f32, aggressivity: f32, inv_normal_phi: f32) -> f32 {
    let percent = clamp(
        mix(inv_normal_phi * inv_normal_phi, 0.0, sqrt(aggressivity)),
        0.1,
        0.99,
    );
    let tan_half_angle = specular_lobe_tan_half_angle(roughness, percent);
    let lobe_half_angle = max(atan(tan_half_angle), NORMAL_ENCODING_ERROR);
    let inv_half_angle = 1.0 / lobe_half_angle;
    return inv_half_angle * inv_half_angle * (2.0 * EXP_WEIGHT_SCALE);
}

fn get_temporal_variance_factor(frame_num: f32, strength: f32) -> f32 {
    return max(1.0 / pow(frame_num, strength), 0.05);
}

fn karis_temporal_blend(
    denoised_rgb: vec3f,
    denoised_raw: vec3f,
    a: f32,
    flicker_suppression: f32,
    adaptive_trust: f32,
    nbhd_mean_luma: f32,
    nbhd_stddev_luma: f32,
) -> f32 {
    let local_cov = nbhd_stddev_luma / max(nbhd_mean_luma, 1.0e-4);
    let trust_suppress = clamp(local_cov * adaptive_trust * (1.0 - a), 0.0, 0.9);
    let a_trust = a * (1.0 - trust_suppress);

    let noisy = smoothstep(FLICKER_COV_GATE_MIN, FLICKER_COV_GATE_MAX, local_cov);
    let eff_flicker = flicker_suppression * mix(1.0 - adaptive_trust, 1.0, noisy);

    let w_hist = (1.0 - a_trust) / (luminance(denoised_rgb) * eff_flicker * 10.0 + 1.0);
    let w_raw = a_trust / (luminance(denoised_raw) * eff_flicker * 10.0 + 1.0);
    return w_raw / max(w_hist + w_raw, EPSILON);
}

struct NeighborhoodStats {
    avg_ray_length: f32,
    mean_luma: f32,
    stddev_luma: f32,
    has_env_ray: f32,
};

fn get_neighborhood_stats(uv_coord: vec2f, center_raw: vec4f) -> NeighborhoodStats {
    let resolution = u.sizes.zw;
    var rl_sum = 0.0;
    var rl_sum_w = 0.0;
    var mean_luma = 0.0;
    var m2_luma = 0.0;
    var luma_count = 0.0;
    var has_env_ray = 0.0;

    let offsets = array<vec2f, 5>(
        vec2f(0.0, 0.0),
        vec2f(-1.0, 0.0),
        vec2f(1.0, 0.0),
        vec2f(0.0, -1.0),
        vec2f(0.0, 1.0),
    );

    for (var i: i32 = 0; i < 5; i = i + 1) {
        let sample_uv = uv_coord + offsets[i] / resolution;
        var neighbor = sample_bilinear_raw(sample_uv);
        if (i == 0) {
            neighbor = center_raw;
        }
        neighbor = max(neighbor, vec4f(0.0));

        var sample_rl = sample_bilinear_hit(sample_uv);
        if (sample_rl > ENV_RAY_LENGTH_THRESHOLD) {
            sample_rl = 0.25;
            has_env_ray = 1.0;
        }
        let w = 1.0 / (sample_rl + 0.001);
        rl_sum = rl_sum + sample_rl * w;
        rl_sum_w = rl_sum_w + w;

        let n_luma = luminance(neighbor.rgb);
        luma_count = luma_count + 1.0;
        let delta = n_luma - mean_luma;
        mean_luma = mean_luma + delta / luma_count;
        m2_luma = m2_luma + delta * (n_luma - mean_luma);
    }

    let avg_ray_length = rl_sum / max(rl_sum_w, EPSILON);
    let stddev_luma = sqrt(m2_luma / max(luma_count, 1.0));
    return NeighborhoodStats(avg_ray_length, mean_luma, stddev_luma, has_env_ray);
}

struct DenoiseOutput {
    @location(0) color: vec4f,
    @location(1) frame_weight: f32,
};

@fragment
fn fs_main(in: VertexOutput) -> DenoiseOutput {
    var out: DenoiseOutput;
    out.color = vec4f(0.0);
    out.frame_weight = 0.0;

    let uv_coord = in.uv;
    let depth = sample_depth_uv(uv_coord);
    if (is_background_depth(depth)) {
        discard;
    }

    let view_normal = sample_normal_view_uv(uv_coord);
    var world_normal = view_normal;
    if (NORMAL_SPACE == 0) {
        world_normal = view_to_world_normal(view_normal, u.camera_view_matrix);
    }
    world_normal = safe_normalize(world_normal);

    let texel = max(sample_bilinear_temporal(uv_coord), vec4f(0.0));
    let view_position = get_view_position(uv_coord, depth, u.inv_camera_projection);
    let roughness = sample_bilinear_roughness(uv_coord);
    let noise_index = u.flags.z;
    let noise = analytic_noise(uv_coord, noise_index, NOISE_ROTATION_SEED);
    let rotation_angle = noise.r * 2.0 * PI;

    let texel_frame_weight = sample_bilinear_frame_weight(uv_coord);
    let frame_num = 1.0 / max(texel_frame_weight, EPSILON);
    let strength = clamp(u.denoise1.z, 0.0, 1.0);
    let variance_factor = get_temporal_variance_factor(frame_num, 1.0 - strength);
    let aggressivity = 1.0 - variance_factor;

    let raw = max(sample_bilinear_raw(uv_coord), vec4f(0.0));
    let view_z = abs(view_position.z);

    let stats = get_neighborhood_stats(uv_coord, raw);
    let rl = stats.avg_ray_length;
    let nbhd_mean_luma = stats.mean_luma;
    let nbhd_stddev_luma = stats.stddev_luma;
    let has_env_ray = stats.has_env_ray > 0.5;

    let tan_half_fov_y = u.camera_plane.z;
    let hit_dist_factor = compute_hit_dist_factor(rl, view_z, tan_half_fov_y);

    var denoised = texel;
    var total_weight = 1.0;
    var denoised_frame = frame_num;
    var total_frame_weight = 1.0;
    var denoised_raw = raw;
    var total_weight_raw = 1.0;

    let luma_phi = u.denoise0.x;
    let depth_phi = u.denoise0.y;
    let normal_phi = u.denoise0.z;
    let roughness_phi = u.denoise0.w;
    let radius = u.denoise1.x;
    let alpha_phi = u.denoise1.y;
    let adapt = u.denoise1.w;
    let smooth_disocclusions = u.denoise2.x > 0.5;
    let flicker_suppression = u.denoise2.y;
    let adaptive_trust = u.denoise2.z;
    let normal_phi_inv = 1.0 - normal_phi;

    var world_radius = radius * WORLD_RADIUS_SCALE;
    world_radius = world_radius * rl * view_z;
    world_radius = world_radius * max(sqrt(roughness), 0.01);
    world_radius = world_radius * mix(1.0, AGGRESSIVITY_RADIUS_MIN, aggressivity);

    let v_dir = -normalize(view_position);
    let d_dir = specular_dominant_direction(view_normal, v_dir, roughness);
    let r_vec = reflect(-d_dir, view_normal);
    var tv = cross(view_normal, r_vec);
    var bv = cross(r_vec, safe_normalize(tv));
    if (length(tv) < 1.0e-5) {
        let tbn = orthonormal_basis(view_normal);
        tv = tbn[0];
        bv = tbn[1];
    }
    let tv_norm = safe_normalize(tv);
    let view_angle = clamp(acos(abs(view_normal.z)) / (PI * 0.5), 0.0, 1.0);
    let skew_factor = mix(1.0, roughness, view_angle);
    let t_vec = tv_norm * skew_factor * world_radius;
    let b_vec = bv * world_radius;

    var radius_shrink = 1.0;
    var polar_bias = vec2f(0.0);

    let depth_weight_scale = depth_phi * 500.0 * abs(view_normal.z) / max(view_z, EPSILON);
    let lobe_falloff = lobe_normal_falloff(roughness, aggressivity, normal_phi_inv);

    for (var i: i32 = 0; i < KERNEL_SAMPLES; i = i + 1) {
        let base_offset = vogel_disk(f32(i), 1.0);
        let sample_dir = normalize(base_offset);

        let polar_has = select(0.0, 1.0, dot(polar_bias, polar_bias) > 0.001);
        let skew_mix = adapt * aggressivity * polar_has;
        let polar_dir = normalize(max(polar_bias, vec2f(EPSILON)));
        let skewed_dir = mix(sample_dir, polar_dir, skew_mix);
        let offset = rotate2d(skewed_dir * (length(base_offset) * radius_shrink), rotation_angle);

        let sample_view_pos = view_position + b_vec * offset.x + t_vec * offset.y;
        var sample_uv = get_screen_position(sample_view_pos, u.camera_projection);
        sample_uv = clamp(1.0 - abs(1.0 - abs(sample_uv)), vec2f(0.0), vec2f(1.0));

        let neighbor_color = max(sample_bilinear_temporal(sample_uv), vec4f(0.0));
        let raw_neighbor_color = max(sample_bilinear_raw(sample_uv), vec4f(0.0));

        let n_depth = sample_depth_uv(sample_uv);
        let n_view_position = get_view_position(sample_uv, n_depth, u.inv_camera_projection);
        let n_view_z = abs(n_view_position.z);

        var kernel_diff = 0.0;
        kernel_diff = kernel_diff
            + abs(luminance(raw_neighbor_color.rgb) - luminance(raw.rgb)) * luma_phi * 10.0;

        let neighbor_hit_distance = sample_bilinear_hit(sample_uv);
        let neighbor_hit_dist_factor = compute_hit_dist_factor(neighbor_hit_distance, n_view_z, tan_half_fov_y);
        let hdf_diff = abs(hit_dist_factor - neighbor_hit_dist_factor);
        let ray_length_factor = hdf_diff * alpha_phi / max(view_z, EPSILON);
        kernel_diff = kernel_diff + select(
            ray_length_factor,
            1.0,
            neighbor_hit_distance > ENV_RAY_LENGTH_THRESHOLD && has_env_ray,
        );

        kernel_diff = kernel_diff
            + abs(roughness - sample_bilinear_roughness(sample_uv)) * roughness_phi;

        let n_view_normal = sample_normal_view_uv(sample_uv);
        var n_world_normal = n_view_normal;
        if (NORMAL_SPACE == 0) {
            n_world_normal = view_to_world_normal(n_view_normal, u.camera_view_matrix);
        }
        n_world_normal = safe_normalize(n_world_normal);

        let dist_to_plane = abs(dot(view_position - n_view_position, view_normal));
        let depth_diff = dist_to_plane * depth_weight_scale;
        let normal_w = exp((dot(world_normal, n_world_normal) - 1.0) * lobe_falloff);

        var w = exp(-(kernel_diff * aggressivity + depth_diff)) * normal_w;

        radius_shrink = mix(radius_shrink, w, adapt);
        polar_bias = mix(polar_bias, sample_dir * (w - 0.5), 0.5);

        let inv_lum = 1.0 / (luminance(raw_neighbor_color.rgb) * luminance(raw_neighbor_color.rgb) + 0.01);
        w = w * mix(inv_lum, 1.0, min(frame_num / 5.0, 1.0));

        denoised_raw = denoised_raw + raw_neighbor_color * w;
        total_weight_raw = total_weight_raw + w;
        denoised = denoised + neighbor_color * w;
        total_weight = total_weight + w;

        if (smooth_disocclusions) {
            let neighbor_frame_weight = max(sample_bilinear_frame_weight(sample_uv), EPSILON);
            let neighbor_a_weight = select(
                0.0,
                w * 0.33,
                neighbor_frame_weight > texel_frame_weight,
            );
            denoised_frame = denoised_frame + (1.0 / neighbor_frame_weight) * neighbor_a_weight;
            total_frame_weight = total_frame_weight + neighbor_a_weight;
        }
    }

    denoised = denoised / max(total_weight, EPSILON);
    denoised = max(denoised, vec4f(EPSILON));
    denoised_raw = denoised_raw / max(total_weight_raw, EPSILON);

    let computed_frame = denoised_frame / max(total_frame_weight, EPSILON);
    let a = 1.0 / max(computed_frame, EPSILON);

    let raw_weight = karis_temporal_blend(
        denoised.rgb,
        denoised_raw.rgb,
        a,
        flicker_suppression,
        adaptive_trust,
        nbhd_mean_luma,
        nbhd_stddev_luma,
    );

    out.color = mix(denoised, denoised_raw, raw_weight);
    out.frame_weight = a;
    return out;
}
