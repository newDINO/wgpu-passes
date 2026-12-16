// Specular temporal reprojection / accumulation pass.
// Ported from three.js' TemporalReprojectNode (specular mode) and Reprojection.js.
// three.js is MIT licensed; see LICENSE-THREEJS.

@group(0) @binding(1) var t_raw: texture_2d<f32>;
@group(0) @binding(2) var t_hit: texture_2d<f32>;
@group(0) @binding(3) var t_depth: texture_2d<f32>;
@group(0) @binding(4) var t_normal: texture_2d<f32>;
@group(0) @binding(5) var t_velocity: texture_2d<f32>;
@group(0) @binding(6) var t_prev_depth: texture_2d<f32>;
@group(0) @binding(7) var t_prev_normal: texture_2d<f32>;
@group(0) @binding(8) var t_history: texture_2d<f32>;
@group(0) @binding(9) var t_history_fw: texture_2d<f32>;
@group(0) @binding(10) var s_nearest: sampler;

// ---------------------------------------------------------------- sampling

fn safe_clamp(c: vec4f) -> vec4f {
    return clamp(c, vec4f(0.0), vec4f(65504.0));
}

fn sample_raw_texel(texel: vec2i) -> vec4f {
    let size = vec2f(textureDimensions(t_raw));
    let uv = texel_center(texel, size);
    return textureSampleLevel(t_raw, s_nearest, uv, 0.0);
}

fn sample_hit_texel(texel: vec2i) -> f32 {
    let size = vec2f(textureDimensions(t_hit));
    let uv = texel_center(texel, size);
    return max(textureSampleLevel(t_hit, s_nearest, uv, 0.0).r, 0.0);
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

// ---------------------------------------------------------------- YCoCg / clipping

fn rgb_to_ycocg(c: vec3f) -> vec3f {
    return vec3f(
        dot(c, vec3f(0.25, 0.5, 0.25)),
        dot(c, vec3f(0.5, 0.0, -0.5)),
        dot(c, vec3f(-0.25, 0.5, -0.25)),
    );
}

fn ycocg_to_rgb(c: vec3f) -> vec3f {
    return vec3f(
        c.x + c.y - c.z,
        c.x + c.z,
        c.x - c.y - c.z,
    );
}

fn dampen_for_variance_clip(rgb: vec3f, flicker_suppression: f32) -> vec3f {
    let scale = luminance(rgb) * flicker_suppression * 10.0 + 1.0;
    return rgb / scale;
}

fn clip_to_aabb(history: vec4f, box_min: vec4f, box_max: vec4f) -> vec4f {
    let p_clip = (box_max + box_min) * 0.5;
    let e_clip = (box_max - box_min) * 0.5 + vec4f(1.0e-7);
    let v_clip = history - p_clip;
    let v_unit = v_clip / e_clip;
    let abs_unit = abs(v_unit);
    let max_unit = max(max(abs_unit.x, abs_unit.y), max(abs_unit.z, abs_unit.w));
    return select(history, p_clip + v_clip / max_unit, max_unit > 1.0);
}

fn apply_variance_clipping(
    history_color: vec4f,
    mean: vec4f,
    std_color: vec4f,
    gamma_value: f32,
    flicker_suppression: f32,
) -> vec4f {
    let stddev = std_color * gamma_value;
    let box_min = mean - stddev;
    let box_max = mean + stddev;

    let history_rgb = history_color.rgb;
    let history_scale = luminance(history_rgb) * flicker_suppression * 10.0 + 1.0;
    let clipped = clip_to_aabb(
        vec4f(rgb_to_ycocg(history_rgb / history_scale), history_color.a),
        box_min,
        box_max,
    );
    return vec4f(ycocg_to_rgb(clipped.xyz) * history_scale, clipped.w);
}

// ---------------------------------------------------------------- neighborhood

struct Neighborhood {
    mean: vec4f,
    std_color: vec4f,
    ray_length: f32,
    env_probability: f32,
    std_dev_ray_length: f32,
};

struct RayStats {
    sum: f32,
    count: f32,
    mean: f32,
    m2: f32,
};

fn add_ray_length(stats_in: RayStats, x_in: f32) -> RayStats {
    var stats = stats_in;
    let x = max(x_in, 0.0);
    if (x < ENV_RAY_LENGTH_THRESHOLD) {
        stats.sum = stats.sum + x;
        stats.count = stats.count + 1.0;
        let delta = x - stats.mean;
        stats.mean = stats.mean + delta / stats.count;
        stats.m2 = stats.m2 + delta * (x - stats.mean);
    }
    return stats;
}

fn collect_neighborhood(
    beauty_texel: vec2i,
    input_color: vec4f,
    flicker_suppression: f32,
    hit_texel_center: f32,
) -> Neighborhood {
    let center = vec4f(
        rgb_to_ycocg(dampen_for_variance_clip(input_color.rgb, flicker_suppression)),
        input_color.a,
    );
    var moment1 = center;
    var moment2 = center * center;

    var ray_stats = RayStats(0.0, 0.0, 0.0, 0.0);
    ray_stats = add_ray_length(ray_stats, hit_texel_center);

    let offsets = array<vec2i, 8>(
        vec2i(-1, -1),
        vec2i(-1, 1),
        vec2i(1, -1),
        vec2i(1, 1),
        vec2i(1, 0),
        vec2i(0, -1),
        vec2i(0, 1),
        vec2i(-1, 0),
    );

    for (var i: i32 = 0; i < 8; i = i + 1) {
        let texel = beauty_texel + offsets[i];
        let neighbor = safe_clamp(sample_raw_texel(texel));
        let c = vec4f(
            rgb_to_ycocg(dampen_for_variance_clip(neighbor.rgb, flicker_suppression)),
            neighbor.a,
        );
        moment1 = moment1 + c;
        moment2 = moment2 + c * c;
        ray_stats = add_ray_length(ray_stats, sample_hit_texel(texel));
    }

    let count = 9.0;
    let mean = moment1 / count;
    let std_color = sqrt(max(moment2 / count - mean * mean, vec4f(0.0)));

    let env_probability = 1.0 - ray_stats.count / 9.0;
    let ray_length = select(
        ray_stats.sum / max(ray_stats.count, 1.0e-4),
        ENV_RAY_LENGTH,
        ray_stats.count < 0.5,
    );
    let std_dev_ray_length = max(sqrt(ray_stats.m2 / max(ray_stats.count, 1.0)), 1.0e-3);

    return Neighborhood(mean, std_color, ray_length, env_probability, std_dev_ray_length);
}

// ---------------------------------------------------------------- reprojection

fn project_world_to_uv(
    world_pos: vec3f,
    view_matrix: mat4x4f,
    projection_matrix: mat4x4f,
) -> vec2f {
    var result_uv = vec2f(-1.0);
    let view_space = view_matrix * vec4f(world_pos, 1.0);
    let clip_space = projection_matrix * view_space;
    let clip_w = clip_space.w;
    if (abs(clip_w) > 1.0e-5) {
        let ndc = clip_space.xyz / clip_w;
        result_uv = vec2f(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));
    }
    return result_uv;
}

fn reproject_hit_point(
    ray_orig: vec3f,
    ray_length: f32,
    camera_world_position: vec3f,
    prev_view_matrix: mat4x4f,
    prev_projection_matrix: mat4x4f,
) -> vec2f {
    let camera_ray = normalize(ray_orig - camera_world_position);
    let parallax_hit_point = ray_orig + camera_ray * ray_length;
    return project_world_to_uv(parallax_hit_point, prev_view_matrix, prev_projection_matrix);
}

fn reprojection_stretch_confidence(history_uv: vec2f, resolution: vec2f) -> f32 {
    let jx = dpdx(history_uv) * resolution;
    let jy = dpdy(history_uv) * resolution;
    let det = jx.x * jy.y - jx.y * jy.x;
    let fro2 = dot(jx, jx) + dot(jy, jy);
    let disc = sqrt(max(fro2 * fro2 * 0.25 - det * det, 0.0));
    let sig_min = sqrt(max(fro2 * 0.5 - disc, 0.0));
    return clamp(sig_min, 0.0, 1.0);
}

struct HistoryTap {
    color: vec4f,
    frame_weight: f32,
    weight: f32,
    confidence: f32,
};

fn sample_history_tap(
    tap_coord: vec2i,
    bilinear_weight: f32,
    world_position: vec3f,
    world_normal: vec3f,
) -> HistoryTap {
    let resolution = u.sizes.zw;
    let resolution_i = vec2i(resolution);
    if (tap_coord.x < 0 || tap_coord.y < 0 || tap_coord.x >= resolution_i.x || tap_coord.y >= resolution_i.y) {
        return HistoryTap(vec4f(0.0), 0.0, 0.0, 0.0);
    }

    let center_uv = texel_center(tap_coord, resolution);
    let color = safe_clamp(textureSampleLevel(t_history, s_nearest, center_uv, 0.0));
    let frame_weight = textureSampleLevel(t_history_fw, s_nearest, center_uv, 0.0).r;
    let reproj_depth = textureSampleLevel(t_prev_depth, s_nearest, center_uv, 0.0).r;

    let reproj_view_pos = get_view_position(center_uv, reproj_depth, u.prev_inv_camera_projection);
    let reproj_world_pos = (u.prev_camera_world_matrix * vec4f(reproj_view_pos, 1.0)).xyz;

    let prev_normal_raw = textureSampleLevel(t_prev_normal, s_nearest, center_uv, 0.0);
    var reproj_world_norm = decode_normal(prev_normal_raw);
    if (NORMAL_SPACE == 0) {
        reproj_world_norm = view_to_world_normal(reproj_world_norm, u.prev_camera_view_matrix);
    }
    reproj_world_norm = safe_normalize(reproj_world_norm);

    let plane_diff = abs(dot(reproj_world_pos - world_position, world_normal)) / max(abs(reproj_view_pos.z), 1.0e-6);
    let normal_confidence = smoothstep(0.95, 0.999, dot(reproj_world_norm, world_normal));
    let confidence = (1.0 - smoothstep(0.0, 0.01, plane_diff)) * normal_confidence;
    let weight = bilinear_weight * confidence;

    return HistoryTap(color * weight, frame_weight * weight, weight, confidence);
}

struct HistoryResult {
    color: vec4f,
    frame_weight: f32,
    tap_confidence: f32,
    min_confidence: f32,
};

fn sample_history_4tap(
    reproj_uv: vec2f,
    world_position: vec3f,
    world_normal: vec3f,
    input_color: vec4f,
) -> HistoryResult {
    let resolution = u.sizes.zw;
    let reproj_pixel_coord = reproj_uv * resolution - vec2f(0.5);
    let reproj_i_coord = vec2i(floor(reproj_pixel_coord));
    let f_coord = fract(reproj_pixel_coord);

    let fx = f_coord.x;
    let fy = f_coord.y;
    let f00 = (1.0 - fx) * (1.0 - fy);
    let f10 = fx * (1.0 - fy);
    let f01 = (1.0 - fx) * fy;
    let f11 = fx * fy;

    let tap00 = sample_history_tap(reproj_i_coord + vec2i(0, 0), f00, world_position, world_normal);
    let tap10 = sample_history_tap(reproj_i_coord + vec2i(1, 0), f10, world_position, world_normal);
    let tap01 = sample_history_tap(reproj_i_coord + vec2i(0, 1), f01, world_position, world_normal);
    let tap11 = sample_history_tap(reproj_i_coord + vec2i(1, 1), f11, world_position, world_normal);

    let color_sum = tap00.color + tap10.color + tap01.color + tap11.color;
    let frame_weight_sum = tap00.frame_weight + tap10.frame_weight + tap01.frame_weight + tap11.frame_weight;
    let weight_sum = tap00.weight + tap10.weight + tap01.weight + tap11.weight;
    let max_conf = max(max(tap00.confidence, tap10.confidence), max(tap01.confidence, tap11.confidence));
    let min_conf = min(min(tap00.confidence, tap10.confidence), min(tap01.confidence, tap11.confidence));

    let valid = weight_sum > 0.01;
    let denom = max(weight_sum, EPSILON);
    return HistoryResult(
        select(input_color, color_sum / denom, valid),
        select(1.0, frame_weight_sum / denom, valid),
        max_conf,
        min_conf,
    );
}

struct TemporalOutput {
    @location(0) color: vec4f,
    @location(1) frame_weight: f32,
};

fn fwidth_vec3(v: vec3f) -> vec3f {
    return abs(dpdx(v)) + abs(dpdy(v));
}

@fragment
fn fs_main(in: VertexOutput) -> TemporalOutput {
    var out: TemporalOutput;
    out.color = vec4f(0.0);
    out.frame_weight = 0.0;

    let uv = in.uv;
    let source_size = u.sizes.zw;
    let raw_size = vec2f(textureDimensions(t_raw));
    let depth = sample_depth_uv(uv);
    let background = is_background_depth(depth);

    let depth_safe = min(depth, 0.999999);
    let view_position = get_view_position(uv, depth_safe, u.inv_camera_projection);
    let world_position = (u.camera_world_matrix * vec4f(view_position, 1.0)).xyz;
    let view_normal = sample_normal_view_uv(uv);
    var world_normal = view_normal;
    if (NORMAL_SPACE == 0) {
        world_normal = view_to_world_normal(view_normal, u.camera_view_matrix);
    }
    world_normal = safe_normalize(world_normal);

    // History UV: surface velocity or camera-only reprojection from depth.
    var history_uv = uv;
    if (HAS_VELOCITY == 1) {
        let vel_texel = nearest_texel_coord(uv, source_size);
        let vel_uv = texel_center(vel_texel, source_size);
        let vel = textureSampleLevel(t_velocity, s_nearest, vel_uv, 0.0).xy;
        let vel_uv_offset = uv - vel * vec2f(0.5, -0.5);
        history_uv = select(vel_uv_offset, uv, background);
    } else {
        let projected = project_world_to_uv(
            world_position,
            u.prev_camera_view_matrix,
            u.prev_camera_projection,
        );
        history_uv = select(projected, uv, background);
    }

    // Derivative-based quantities are computed in uniform control flow.
    let stretch_confidence = reprojection_stretch_confidence(history_uv, source_size);
    let curvature_factor = clamp(length(fwidth_vec3(world_normal)) * 50.0, 0.0, 1.0);

    if (background) {
        discard;
    }

    let screen_texel = nearest_texel_coord(uv, source_size);
    let beauty_texel = vec2i(floor(
        vec2f(screen_texel) * raw_size / source_size,
    ));
    let raw_size_i = vec2i(raw_size);
    let beauty_texel_center = texel_center(beauty_texel, raw_size);
    let input_color = safe_clamp(textureSampleLevel(t_raw, s_nearest, beauty_texel_center, 0.0));

    let hit_texel_center = max(
        textureSampleLevel(
            t_hit,
            s_nearest,
            texel_center(beauty_texel, vec2f(textureDimensions(t_hit))),
            0.0,
        ).r,
        0.0,
    );

    if (u.flags.y == 0u) {
        out.color = input_color;
        out.frame_weight = 1.0;
        return out;
    }

    let flicker_suppression = u.temporal_params.z;
    let neighborhood = collect_neighborhood(
        beauty_texel,
        input_color,
        flicker_suppression,
        hit_texel_center,
    );

    let motion_factor = clamp(
        length((uv - history_uv) * source_size) / 128.0,
        0.0,
        1.0,
    );

    // Surface-velocity history.
    let surf = sample_history_4tap(history_uv, world_position, world_normal, input_color);

    // Specular hit-point history blended on top of the surface result.
    let surf_valid = all(history_uv >= vec2f(0.0)) && all(history_uv <= vec2f(1.0));
    let hit_uv = reproject_hit_point(
        world_position,
        neighborhood.ray_length,
        u.camera_position.xyz,
        u.prev_camera_view_matrix,
        u.prev_camera_projection,
    );
    let hit_valid = all(hit_uv >= vec2f(0.0)) && all(hit_uv <= vec2f(1.0)) && u.temporal_params.w > 0.5;
    let hit = sample_history_4tap(hit_uv, world_position, world_normal, input_color);

    var hc_hit = max(hit.color, vec4f(0.0));
    var hc_surf = max(surf.color, vec4f(0.0));
    var history_frame_weight = surf.frame_weight;

    let conf_hit = select(0.0, hit.tap_confidence, hit_valid);
    let conf_surf = select(0.0, surf.tap_confidence, surf_valid);
    let min_conf_hit = hit.min_confidence;

    var reflection_edge_factor = neighborhood.std_dev_ray_length * min(motion_factor * 100.0, 1.0) * 3.5;
    reflection_edge_factor = max(reflection_edge_factor, 0.0);
    reflection_edge_factor = 1.0 - min(reflection_edge_factor, 1.0);

    let env_probability = neighborhood.env_probability;
    let w_hit_raw = min_conf_hit
        * reflection_edge_factor
        * (1.0 - curvature_factor)
        * conf_hit;
    let w_hit = w_hit_raw * (1.0 - env_probability * env_probability);
    let w_surf = (1.0 - w_hit) * conf_surf;
    let w_sum_raw = w_hit + w_surf;
    let w_sum = max(w_sum_raw, EPSILON);

    var history_color = (hc_hit * w_hit + hc_surf * w_surf) / w_sum;
    var total_confidence = (conf_hit * w_hit + conf_surf * w_surf) / w_sum;
    var history_trust = w_hit_raw;

    if (w_sum_raw < EPSILON || history_color.a < EPSILON) {
        history_color = input_color;
        history_frame_weight = 1.0;
    }

    let a = max(history_frame_weight, EPSILON);
    total_confidence = total_confidence * stretch_confidence * stretch_confidence;

    let variance_gamma = mix(0.5, 1.0, pow(1.0 - motion_factor, 2.0));
    let clipped = apply_variance_clipping(
        history_color,
        neighborhood.mean,
        neighborhood.std_color,
        variance_gamma,
        flicker_suppression,
    );

    let clamp_intensity = u.temporal_params.y
        * max(min(motion_factor * 10.0, 1.0), 0.25)
        * (1.0 + clamp((1.0 - stretch_confidence) + (1.0 - history_trust), 0.0, 1.0));

    let original_history_color = history_color.rgb;
    history_color = mix(history_color, clipped, clamp_intensity);

    total_confidence = total_confidence * exp(-length(original_history_color - clipped.rgb) * clamp_intensity * 30.0);
    total_confidence = total_confidence * mix(1.0, history_trust * 0.05 + 0.95, clamp(motion_factor * 100.0, 0.0, 1.0));

    if (total_confidence < EPSILON) {
        history_color = input_color;
    }

    let current_frame_count = min(
        (1.0 / a) * total_confidence + 1.0,
        u.temporal_params.x,
    );

    out.color = history_color;
    out.frame_weight = 1.0 / max(current_frame_count, EPSILON);
    return out;
}
