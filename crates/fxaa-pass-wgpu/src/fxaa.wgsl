// FXAA 3.11-style quality pass.
//
// The algorithm follows Timothy Lottes' FXAA: a 5-tap contrast test, an
// orientation decision based on the gradient of the four diagonal neighbours,
// and an edge search in both directions along the detected edge. The search
// length and step growth are exposed through the uniform block, so the
// quality presets in `config.rs` map directly onto the shader.
//
struct FxaaUniforms {
    // 1.0 / source width, 1.0 / source height.
    inv_screen_size: vec2<f32>,
    edge_threshold: f32,
    edge_threshold_min: f32,
    subpixel_quality: f32,
    search_steps: u32,
    search_acceleration: f32,
    _padding: f32,
};

@group(0) @binding(0)
var<uniform> uniforms: FxaaUniforms;

@group(1) @binding(0)
var source_texture: texture_2d<f32>;

@group(1) @binding(1)
var source_sampler: sampler;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// One oversized triangle covers the viewport; no vertex buffer is required.
@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var out: VertexOutput;

    let x = f32((vertex_index << 1u) & 2u);
    let y = f32(vertex_index & 2u);

    out.uv = vec2<f32>(x, y);
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);

    return out;
}

fn fxaa_luma(color: vec3<f32>) -> f32 {
    return dot(color, vec3<f32>(0.299, 0.587, 0.114));
}

fn sample_source(uv: vec2<f32>) -> vec4<f32> {
    // An explicit LOD keeps the samples usable inside the dynamic edge-search
    // loop, where implicit derivatives are not defined.
    return textureSampleLevel(source_texture, source_sampler, uv, 0.0);
}

fn fxaa(uv: vec2<f32>) -> vec4<f32> {
    // Derive the texel size from the bound view. This stays correct even when
    // the caller binds a mip level or a differently sized view.
    let texel_size = 1.0 / vec2<f32>(textureDimensions(source_texture));

    let center = sample_source(uv);
    let luma_m = fxaa_luma(center.rgb);

    let luma_n = fxaa_luma(sample_source(uv + vec2<f32>(0.0, -texel_size.y)).rgb);
    let luma_s = fxaa_luma(sample_source(uv + vec2<f32>(0.0, texel_size.y)).rgb);
    let luma_e = fxaa_luma(sample_source(uv + vec2<f32>(texel_size.x, 0.0)).rgb);
    let luma_w = fxaa_luma(sample_source(uv - vec2<f32>(texel_size.x, 0.0)).rgb);

    // Early-out for low-contrast pixels. This keeps flat areas untouched and is
    // also the main reason FXAA is much cheaper than a full-screen blur.
    let luma_min = min(luma_m, min(min(luma_n, luma_s), min(luma_e, luma_w)));
    let luma_max = max(luma_m, max(max(luma_n, luma_s), max(luma_e, luma_w)));
    let luma_range = luma_max - luma_min;
    let threshold = max(uniforms.edge_threshold_min, luma_max * uniforms.edge_threshold);
    if (luma_range < threshold) {
        return center;
    }

    let luma_nw = fxaa_luma(sample_source(uv + vec2<f32>(-texel_size.x, -texel_size.y)).rgb);
    let luma_ne = fxaa_luma(sample_source(uv + vec2<f32>(texel_size.x, -texel_size.y)).rgb);
    let luma_sw = fxaa_luma(sample_source(uv + vec2<f32>(-texel_size.x, texel_size.y)).rgb);
    let luma_se = fxaa_luma(sample_source(uv + vec2<f32>(texel_size.x, texel_size.y)).rgb);

    // Decide whether the local edge is horizontal or vertical. The formulas
    // below are the FXAA 3.11 quality edge metrics: each candidate axis is
    // compared using second derivatives around the centre pixel.
    let luma_ns = luma_n + luma_s;
    let luma_we = luma_w + luma_e;
    let luma_nwsw = luma_nw + luma_sw;
    let luma_nese = luma_ne + luma_se;
    let luma_nwne = luma_nw + luma_ne;
    let luma_swse = luma_sw + luma_se;

    let edge_horz1 = -2.0 * luma_m + luma_ns;
    let edge_vert1 = -2.0 * luma_m + luma_we;
    let edge_horz2 = -2.0 * luma_e + luma_nese;
    let edge_vert2 = -2.0 * luma_n + luma_nwne;
    let edge_horz3 = -2.0 * luma_w + luma_nwsw;
    let edge_vert3 = -2.0 * luma_s + luma_swse;

    let edge_horz4 = 2.0 * abs(edge_horz1) + abs(edge_horz2);
    let edge_vert4 = 2.0 * abs(edge_vert1) + abs(edge_vert2);
    let edge_horz = abs(edge_horz3) + edge_horz4;
    let edge_vert = abs(edge_vert3) + edge_vert4;
    let horz_span = edge_horz >= edge_vert;

    // Search perpendicular to the edge. For a horizontal edge the search runs
    // along x; for a vertical edge it runs along y.
    let off_np = select(
        vec2<f32>(0.0, texel_size.y),
        vec2<f32>(texel_size.x, 0.0),
        horz_span,
    );
    var length_sign = select(texel_size.x, texel_size.y, horz_span);

    var luma_n_axis = select(luma_w, luma_n, horz_span);
    var luma_s_axis = select(luma_e, luma_s, horz_span);

    let gradient_n = luma_n_axis - luma_m;
    let gradient_s = luma_s_axis - luma_m;
    let pair_n = abs(gradient_n) >= abs(gradient_s);
    let gradient = max(abs(gradient_n), abs(gradient_s));
    if (pair_n) {
        length_sign = -length_sign;
    }

    // Average luma of the side with the stronger gradient. The endpoint test
    // compares against half of this value, matching FXAA 3.11.
    let luma_nn = select(luma_s_axis + luma_m, luma_n_axis + luma_m, pair_n);

    // Sub-pixel aliasing removal term. It softens high-contrast edges when the
    // edge search does not find a good span, and is scaled by the user-facing
    // subpixel quality.
    let subpix_a = 2.0 * (luma_ns + luma_we) + (luma_nwsw + luma_nese);
    let subpix_b = subpix_a * (1.0 / 12.0) - luma_m;
    let subpix_c = clamp(abs(subpix_b) / max(luma_range, 0.0001), 0.0, 1.0);
    let subpix_d = -2.0 * subpix_c + 3.0;
    let subpix_e = subpix_c * subpix_c;
    let subpix_f = subpix_d * subpix_e;
    let subpix_g = subpix_f * subpix_f;
    let subpix_h = subpix_g * uniforms.subpixel_quality;

    // Start half a texel away from the centre so the first search sample lands
    // on the nearest neighbour in the chosen direction.
    var pos_b = uv;
    if (horz_span) {
        pos_b.y = pos_b.y + length_sign * 0.5;
    } else {
        pos_b.x = pos_b.x + length_sign * 0.5;
    }

    let gradient_scaled = gradient * 0.25;
    let luma_mm = luma_m - luma_nn * 0.5;
    let luma_mlt_zero = luma_mm < 0.0;

    var pos_n = pos_b;
    var pos_p = pos_b;
    var luma_end_n = 0.0;
    var luma_end_p = 0.0;
    var done_n = false;
    var done_p = false;

    let steps = clamp(uniforms.search_steps, 1u, 32u);
    let acceleration = max(uniforms.search_acceleration, 1.0);
    var step_offset = 1.0;
    var step_index = 0u;

    loop {
        if (step_index >= steps) {
            break;
        }

        if (!done_n) {
            pos_n = pos_b - off_np * step_offset;
            luma_end_n = fxaa_luma(sample_source(pos_n).rgb) - luma_nn * 0.5;
            done_n = abs(luma_end_n) >= gradient_scaled;
        }
        if (!done_p) {
            pos_p = pos_b + off_np * step_offset;
            luma_end_p = fxaa_luma(sample_source(pos_p).rgb) - luma_nn * 0.5;
            done_p = abs(luma_end_p) >= gradient_scaled;
        }

        if (done_n && done_p) {
            break;
        }

        // FXAA 3.11 treats acceleration 1.0 as linear unit-texel stepping
        // (1, 2, 3, ...). Multiplying unconditionally would keep the offset at
        // 1.0 forever, so the search would never leave the first neighbour.
        if (acceleration <= 1.0) {
            step_offset = step_offset + 1.0;
        } else {
            step_offset = step_offset * acceleration;
        }
        step_index = step_index + 1u;
    }

    // Find which side of the edge is closer and use the matching endpoint.
    var dst_n = uv.x - pos_n.x;
    var dst_p = pos_p.x - uv.x;
    if (!horz_span) {
        dst_n = uv.y - pos_n.y;
        dst_p = pos_p.y - uv.y;
    }

    let good_span_n = (luma_end_n < 0.0) != luma_mlt_zero;
    let good_span_p = (luma_end_p < 0.0) != luma_mlt_zero;
    let span_length = max(dst_n + dst_p, 0.0001);
    let direction_n = dst_n < dst_p;
    let dst = min(dst_n, dst_p);
    let good_span = select(good_span_p, good_span_n, direction_n);

    let pixel_offset = -dst / span_length + 0.5;
    let pixel_offset_good = select(0.0, pixel_offset, good_span);
    let pixel_offset_subpixel = max(pixel_offset_good, subpix_h);

    var result_uv = uv;
    if (horz_span) {
        result_uv.y = result_uv.y + pixel_offset_subpixel * length_sign;
    } else {
        result_uv.x = result_uv.x + pixel_offset_subpixel * length_sign;
    }

    return sample_source(result_uv);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return fxaa(in.uv);
}
