struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@group(0) @binding(0) var t_scene: texture_2d<f32>;
@group(0) @binding(1) var t_reflection: texture_2d<f32>;
@group(0) @binding(2) var t_raw: texture_2d<f32>;
@group(0) @binding(3) var s_nearest: sampler;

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
    out.uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn tonemap(c_in: vec3f) -> vec3f {
    let c = max(c_in, vec3f(0.0));
    let mapped = c / (1.0 + c);
    return pow(mapped, vec3f(1.0 / 2.2));
}

fn sample_scene(uv: vec2f) -> vec4f {
    let size = vec2f(textureDimensions(t_scene));
    let p = (floor(uv * size) + vec2f(0.5)) / size;
    return textureSampleLevel(t_scene, s_nearest, p, 0.0);
}

fn sample_reflection(uv: vec2f) -> vec4f {
    let size = vec2f(textureDimensions(t_reflection));
    let p = (floor(uv * size) + vec2f(0.5)) / size;
    return textureSampleLevel(t_reflection, s_nearest, p, 0.0);
}

fn sample_raw(uv: vec2f) -> vec4f {
    let size = vec2f(textureDimensions(t_raw));
    let p = (floor(uv * size) + vec2f(0.5)) / size;
    return textureSampleLevel(t_raw, s_nearest, p, 0.0);
}

@fragment
fn fs_combined(in: VertexOutput) -> @location(0) vec4f {
    let scene = sample_scene(in.uv);
    let refl = sample_reflection(in.uv);
    return vec4f(tonemap(scene.rgb + refl.rgb), 1.0);
}

@fragment
fn fs_reflection(in: VertexOutput) -> @location(0) vec4f {
    let refl = sample_reflection(in.uv);
    return vec4f(tonemap(refl.rgb * 2.0), 1.0);
}

@fragment
fn fs_coverage(in: VertexOutput) -> @location(0) vec4f {
    let refl = sample_reflection(in.uv);
    let c = clamp(refl.a, 0.0, 1.0);
    return vec4f(c, c, c, 1.0);
}

@fragment
fn fs_compare(in: VertexOutput) -> @location(0) vec4f {
    let left = sample_reflection(in.uv);
    let right = sample_raw(in.uv);
    let split = select(right, left, in.uv.x < 0.5);
    return vec4f(tonemap(split.rgb * 2.0), 1.0);
}
