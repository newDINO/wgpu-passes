// Copies the current depth and normal buffers into the persistent previous-frame
// textures used by temporal reprojection, without requiring COPY_SRC on the
// caller's depth/normal textures.
// three.js is MIT licensed; see LICENSE-THREEJS.

@group(0) @binding(1) var t_depth: texture_2d<f32>;
@group(0) @binding(2) var t_normal: texture_2d<f32>;
@group(0) @binding(3) var s_nearest: sampler;

struct CopyOutput {
    @location(0) normal: vec4f,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_copy(in: VertexOutput) -> CopyOutput {
    var out: CopyOutput;
    let size = vec2f(textureDimensions(t_depth));
    let p = texel_center(nearest_texel_coord(in.uv, size), size);
    let depth = textureSampleLevel(t_depth, s_nearest, p, 0.0).r;

    let nsize = vec2f(textureDimensions(t_normal));
    let np = texel_center(nearest_texel_coord(in.uv, nsize), nsize);
    let normal = textureSampleLevel(t_normal, s_nearest, np, 0.0);

    out.normal = normal;
    out.depth = depth;
    return out;
}
