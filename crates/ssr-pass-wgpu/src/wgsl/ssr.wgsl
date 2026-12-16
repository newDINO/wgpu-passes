// Stochastic GGX screen space reflection trace pass.
// Ported from three.js' SSRNode (stochastic path), SpecularHelpers.js and traceLinear.js.
// three.js is MIT licensed; see LICENSE-THREEJS.

@group(0) @binding(1) var t_color: texture_2d<f32>;
@group(0) @binding(2) var t_depth: texture_2d<f32>;
@group(0) @binding(3) var t_normal: texture_2d<f32>;
@group(0) @binding(4) var t_roughness: texture_2d<f32>;
@group(0) @binding(6) var s_nearest: sampler;

const MAX_STEPS: i32 = 64;

fn sample_color_bilinear(uv: vec2f) -> vec4f {
    let size = vec2f(textureDimensions(t_color));
    let p = clamp(uv * size - vec2f(0.5), vec2f(0.0), size - vec2f(1.0));
    let base = vec2i(floor(p));
    let f = fract(p);

    let p00 = texel_center(base, size);
    let p10 = texel_center(base + vec2i(1, 0), size);
    let p01 = texel_center(base + vec2i(0, 1), size);
    let p11 = texel_center(base + vec2i(1, 1), size);

    let c00 = textureSampleLevel(t_color, s_nearest, p00, 0.0);
    let c10 = textureSampleLevel(t_color, s_nearest, p10, 0.0);
    let c01 = textureSampleLevel(t_color, s_nearest, p01, 0.0);
    let c11 = textureSampleLevel(t_color, s_nearest, p11, 0.0);
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn sample_depth_uv(uv: vec2f) -> f32 {
    let size = vec2f(textureDimensions(t_depth));
    let p = texel_center(nearest_texel_coord(uv, size), size);
    return textureSampleLevel(t_depth, s_nearest, p, 0.0).r;
}

fn get_depth_uv(uv: vec2f) -> f32 {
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

fn sample_roughness_uv(uv: vec2f) -> f32 {
    if (ROUGHNESS_MODE == 0) {
        return 0.0;
    }
    let size = vec2f(textureDimensions(t_roughness));
    let p = texel_center(nearest_texel_coord(uv, size), size);
    let raw = textureSampleLevel(t_roughness, s_nearest, p, 0.0);
    return roughness_from_texel(raw);
}

// Bounded-VNDF sampler (Eto & Tokuyoshi 2023; spherical-cap form,
// Dupuy & Benyoub 2023). All inputs are in local tangent space.
fn sample_ggx_vndf(v: vec3f, ax: f32, ay: f32, r1: f32, r2: f32) -> vec3f {
    let wi_std = normalize(vec3f(ax * v.x, ay * v.y, v.z));

    let a = min(ax, ay);
    let s = 1.0 + length(v.xy);
    let a2 = a * a;
    let s2 = s * s;
    let k = (1.0 - a2) * s2 / (s2 + a2 * v.z * v.z);

    let b = wi_std.z * k;
    let phi = 6.283185307179586 * r1;
    let z = (1.0 - r2) * (1.0 + b) - b;
    let sin_theta = sqrt(max(0.0, 1.0 - z * z));
    let c = vec3f(sin_theta * cos(phi), sin_theta * sin(phi), z);

    let wm_std = c + wi_std;
    let ne = normalize(vec3f(
        ax * wm_std.x,
        ay * wm_std.y,
        max(0.0, wm_std.z),
    ));
    return ne;
}

fn ggx_reflection_sample(n: vec3f, v: vec3f, roughness: f32, xi: vec4f) -> vec3f {
    let a = max(roughness * roughness, 0.001);
    let tbn = orthonormal_basis(n);
    let t = tbn[0];
    let b = tbn[1];

    let v_local = vec3f(dot(t, v), dot(b, v), dot(n, v));
    var h_local = sample_ggx_vndf(v_local, a, a, xi.x, xi.y);
    if (h_local.z < 0.0) {
        h_local = -h_local;
    }

    let h = normalize(t * h_local.x + b * h_local.y + n * h_local.z);
    return normalize(reflect(-v, h));
}

fn specular_dominant_factor(no_v: f32, roughness: f32) -> f32 {
    let a = 0.298475 * log(39.4115 - 39.0029 * roughness);
    let f = pow(1.0 - no_v, 10.8649) * (1.0 - a) + a;
    return clamp(f, 0.0, 1.0);
}

fn compute_screen_border_factor(uv_coord: vec2f, border_width: f32) -> f32 {
    let border = max(border_width, 1.0e-4);
    let edge_dist = min(
        min(uv_coord.x, 1.0 - uv_coord.x),
        min(uv_coord.y, 1.0 - uv_coord.y),
    );
    let t = smoothstep(0.0, border, edge_dist);
    return pow(smoothstep(0.0, 1.0, t), 0.125);
}

struct SsrOutput {
    @location(0) color: vec4f,
    @location(1) hit_distance: f32,
};

fn reach(uv_s: vec2f, raw: f32, ray_end: vec3f, view_position: vec3f) -> vec3f {
    // Returns (view depth, away distance, thickness).
    let d = raw;
    let vp = get_view_position(uv_s, d, u.inv_camera_projection);
    let uv_step_x = vec2f(1.0 / u.sizes.x, 0.0);
    let min_thickness = (get_view_position(uv_s + uv_step_x, d, u.inv_camera_projection).x - vp.x) * 3.0;
    let away = point_to_line_distance(vp, view_position, ray_end);
    let tk = max(min_thickness, u.ssr0.w);
    return vec3f(d, away, tk);
}

fn ray_point_at(origin: vec3f, end: vec3f, s: f32) -> vec3f {
    return get_view_position(
        mix(origin.xy, end.xy, s),
        mix(origin.z, end.z, s),
        u.inv_camera_projection,
    );
}

fn accept_hit(
    uv_s: vec2f,
    s: f32,
    raw: f32,
    use_last: bool,
    last_s: f32,
    origin: vec3f,
    end: vec3f,
    view_position: vec3f,
    ray_end: vec3f,
    reflect_dir: vec3f,
) -> bool {
    let r = reach(uv_s, raw, ray_end, view_position);
    let d = r.x;
    let away = r.y;
    var tolerance = r.z;
    if (use_last) {
        tolerance = max(tolerance, distance(ray_point_at(origin, end, last_s), ray_point_at(origin, end, s)));
    }
    let hit_normal = sample_normal_view_uv(uv_s);
    return !is_background_depth(d) && away <= tolerance && dot(reflect_dir, hit_normal) < 0.0;
}

fn refine_hit_ok(uv_s: vec2f, reflect_dir: vec3f) -> bool {
    return dot(reflect_dir, sample_normal_view_uv(uv_s)) < 0.0;
}

@fragment
fn fs_main(in: VertexOutput) -> SsrOutput {
    var out: SsrOutput;
    out.color = vec4f(0.0);
    out.hit_distance = 0.0;

    let uv = in.uv;
    let depth_size = vec2f(textureDimensions(t_depth));
    let uv_pos = (floor(uv * depth_size) + vec2f(0.5)) / depth_size;

    let depth = get_depth_uv(uv_pos);
    if (is_background_depth(depth)) {
        discard;
    }

    let view_position = get_view_position(uv_pos, depth, u.inv_camera_projection);
    let world_position = (u.camera_world_matrix * vec4f(view_position, 1.0)).xyz;
    let view_normal = sample_normal_view_uv(uv_pos);
    let view_incident_dir = normalize(view_position);

    let roughness = sample_roughness_uv(uv_pos);
    let glossiness = 1.0 - min(roughness / 0.25, 1.0);
    let hit_border_width = u.ssr1.z * glossiness;

    let v_dir = normalize(-view_incident_dir);

    let noise_index = u.flags.z;
    let noise = analytic_noise(uv, noise_index, 47u);
    let xi = vec4f(noise.x, mix(noise.y, 0.0, u.ssr0.y * sqrt(noise.w)), noise.z, noise.w);

    var reflect_dir = ggx_reflection_sample(view_normal, v_dir, roughness, xi);
    if (dot(reflect_dir, view_normal) < 0.0) {
        let xi2 = fract(xi + xi * 7.0);
        reflect_dir = ggx_reflection_sample(view_normal, v_dir, roughness, xi2);
    }
    let spec_dominant_factor = specular_dominant_factor(max(dot(view_normal, v_dir), 0.0), roughness);

    let max_reflect_ray_len = u.ssr0.z / max(dot(-view_incident_dir, view_normal), 1.0e-4);
    var d1_pos = view_position + reflect_dir * max_reflect_ray_len;

    let near = u.camera_plane.x;
    if (d1_pos.z > -near) {
        let dz = reflect_dir.z;
        if (abs(dz) > 1.0e-7) {
            let t = (-near - view_position.z) / dz;
            if (t > 0.0) {
                d1_pos = view_position + reflect_dir * t;
            }
        }
    }

    let origin = vec3f(uv_pos, depth);
    let ray_end = get_screen_position_and_depth(d1_pos, u.camera_projection);
    let extent = ray_end.xy - uv_pos;
    let exit_t_x = select(uv_pos.x, 1.0 - uv_pos.x, extent.x >= 0.0) / max(abs(extent.x), 1.0e-9);
    let exit_t_y = select(uv_pos.y, 1.0 - uv_pos.y, extent.y >= 0.0) / max(abs(extent.y), 1.0e-9);
    let end = mix(origin, ray_end, min(min(exit_t_x, exit_t_y), 1.0));

    let pixels = abs((end.xy - uv_pos) * u.sizes.xy);
    let ray_len = max(max(pixels.x, pixels.y), 1.0);

    let quality = clamp(u.ssr0.x, 0.0, 1.0);
    let total_step = max(i32(quality * f32(MAX_STEPS)), 1);
    let steps = total_step - 1;

    let refine = u.flags.x != 0u;

    var hit = false;
    var hit_uv = vec2f(0.0);
    var hit_depth = 0.0;
    var hit_s = 0.0;
    var hit_previous_s = 0.0;
    var hit_previous_in_front = false;

    var previous_s = 0.0;
    var previous_in_front = true;

    let delta = end - origin;

    for (var i: i32 = 0; i < MAX_STEPS; i = i + 1) {
        if (i >= steps) {
            break;
        }
        let idx = i32(i + 1);
        let fraction_a = (f32(idx) + (noise.z - 0.5)) / f32(total_step);
        let fraction = max(pow(fraction_a, u.ssr1.w), f32(idx) / ray_len);
        let s = fraction;
        let sample_uv = origin.xy + delta.xy * s;

        if (s > 1.0 || any(sample_uv < vec2f(0.0)) || any(sample_uv > vec2f(1.0))) {
            break;
        }

        let raw = get_depth_uv(sample_uv);
        let ray_depth = origin.z + delta.z * s;
        let in_front = is_depth_in_front(ray_depth, raw);

        let last_s = previous_s;
        let last_in_front = previous_in_front;
        previous_s = s;
        previous_in_front = in_front;

        if (!in_front) {
            let accepted = accept_hit(
                sample_uv,
                s,
                raw,
                refine,
                last_s,
                origin,
                end,
                view_position,
                d1_pos,
                reflect_dir,
            );
            if (accepted) {
                hit = true;
                hit_uv = sample_uv;
                hit_depth = raw;
                hit_s = s;
                hit_previous_s = last_s;
                hit_previous_in_front = last_in_front;
                break;
            }
        }
    }

    if (refine && hit && hit_previous_in_front) {
        var prev_s = hit_previous_s;
        var cur_s = hit_s;
        for (var k: i32 = 0; k < 8; k = k + 1) {
            let s = (prev_s + cur_s) * 0.5;
            let sample_uv = origin.xy + delta.xy * s;
            let raw = get_depth_uv(sample_uv);
            let ray_depth = origin.z + delta.z * s;
            let in_front = is_depth_in_front(ray_depth, raw);
            if (!in_front && refine_hit_ok(sample_uv, reflect_dir)) {
                cur_s = s;
            } else {
                prev_s = s;
            }
        }
        hit_s = cur_s;
        hit_uv = origin.xy + delta.xy * hit_s;
        hit_depth = get_depth_uv(hit_uv);
        hit = accept_hit(
            hit_uv,
            hit_s,
            hit_depth,
            false,
            0.0,
            origin,
            end,
            view_position,
            d1_pos,
            reflect_dir,
        );
    }

    var output_rgb = vec3f(0.0);
    var output_a = 0.0;
    var hit_distance = 0.0;

    if (hit) {
        let hit_view_pos = get_view_position(hit_uv, hit_depth, u.inv_camera_projection);
        let reflect_color = sample_color_bilinear(hit_uv);
        var weighted_color = reflect_color.rgb * reflect_color.a;
        var coverage = reflect_color.a;

        let border_factor = compute_screen_border_factor(hit_uv, hit_border_width);
        weighted_color = weighted_color * border_factor;
        coverage = coverage * border_factor;

        output_rgb = weighted_color;
        output_a = coverage;

        let hit_world_position = (u.camera_world_matrix * vec4f(hit_view_pos, 1.0)).xyz;
        hit_distance = distance(world_position, hit_world_position) * spec_dominant_factor;
    } else {
        hit_distance = ENV_RAY_LENGTH;
    }

    let lum = max(luminance(output_rgb), 1.0e-4);
    output_rgb = output_rgb * min(u.ssr1.y / lum, 1.0);
    output_rgb = output_rgb * u.ssr1.x;
    output_a = output_a * u.ssr1.x;
    let output = max(vec4f(output_rgb, output_a), vec4f(0.0));

    out.color = output;
    out.hit_distance = hit_distance;
    return out;
}
