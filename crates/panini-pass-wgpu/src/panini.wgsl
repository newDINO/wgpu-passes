// Panini projection post-processing pass.
//
// The source image is a normal perspective render. For each output pixel the
// shader converts the screen position into the camera tangent plane and applies
// the inverse Panini mapping to find the corresponding source position. The
// forward mapping is:
//
//   inv      = 1 / sqrt(1 + x^2)
//   sin(phi) = x * inv
//   cos(phi) = inv
//   S        = (d + 1) / (d + cos(phi))
//   X        = S * sin(phi)
//   Y        = S * y * inv * mix(1, 1 / inv, s)
//
// where `d` is the Panini distance, `s` is the vertical compression fade and
// `(x, y)` is the perspective coordinate in the camera tangent plane. The
// function below inverts that mapping for `(X, Y)` to produce `(x, y)`.
//
// The math follows the Panini projection of T. K. Sharpless et al. and the
// parameterization used by Unreal's `PaniniProjection.ush` and Unity's
// `PaniniProjection` post-processing shader.

struct PaniniUniforms {
    // (aspect * tan(fov_y / 2), tan(fov_y / 2)).
    view_extents: vec2<f32>,
    // Projection distance. 0.0 is identity.
    distance: f32,
    // Vertical compression fade in [0, 1].
    vertical_compression: f32,
    // Scale applied to output coordinates so the projection fits the screen.
    crop_scale: f32,
    // Pad the uniform block to 32 bytes (multiple of 16) for downlevel backends.
    _padding0: f32,
    _padding1: f32,
    _padding2: f32,
};

@group(0) @binding(0)
var<uniform> uniforms: PaniniUniforms;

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

// Inverse mapping: Panini screen coordinate -> perspective camera tangent plane.
fn panini_inverse(panini_pos: vec2<f32>, distance: f32, vertical_compression: f32) -> vec2<f32> {
    let view_dist = 1.0 + distance;
    let hyp_sq = panini_pos.x * panini_pos.x + view_dist * view_dist;
    let isect_d = panini_pos.x * distance;
    let discrim = max(hyp_sq - isect_d * isect_d, 0.0);
    let cyl_dist_minus_d =
        (-isect_d * panini_pos.x + view_dist * sqrt(discrim)) / hyp_sq;
    let safe_cyl_minus_d = max(cyl_dist_minus_d, 1.0e-6);
    let cyl_dist = safe_cyl_minus_d + distance;

    // This is 1 / F(x), where F(x) is the horizontal forward scale of the
    // Panini projection at the recovered perspective coordinate x.
    let scale = cyl_dist / (view_dist * safe_cyl_minus_d);
    let perspective_x = panini_pos.x * scale;

    let inv = 1.0 / sqrt(1.0 + perspective_x * perspective_x);
    let vertical_scale = 1.0 + vertical_compression * (1.0 / inv - 1.0);

    return vec2<f32>(perspective_x, panini_pos.y * scale / vertical_scale);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Centered device coordinates in [-1, 1]. The vertical sign is irrelevant
    // because the Panini mapping is symmetric in y.
    let ndc = in.uv * 2.0 - 1.0;

    // Convert to the camera tangent plane and apply crop-to-fit scaling.
    let panini_pos = ndc * uniforms.view_extents * uniforms.crop_scale;

    // Invert the projection to find the source perspective coordinate.
    let perspective_pos = panini_inverse(
        panini_pos,
        uniforms.distance,
        uniforms.vertical_compression,
    );
    let source_uv = perspective_pos / uniforms.view_extents * 0.5 + 0.5;

    // Sampling outside the source happens when crop_to_fit < 1. Clamp to the
    // border so the output is always defined, matching the usual post-process
    // behavior of clamp-to-edge sampling.
    let clamped_uv = clamp(source_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    return textureSampleLevel(source_texture, source_sampler, clamped_uv, 0.0);
}
