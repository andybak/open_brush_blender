// Port of Assets/Shaders/Darken.shader (Blend DstColor Zero, ColorMask RGB, Cull Off).

struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f,
    @location(2) id: f32,
};

@vertex
fn vs_main(in: VIn, @builtin(vertex_index) vid: u32) -> VOut {
    var o: VOut;
    o.pos = frame.view_proj * frame.model * vec4f(in.pos, 1.0);
    o.uv = in.uv0.xy;
    o.color = in.color;
    o.id = f32(vid);
    return o;
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4f {
    if (clip_by_vertex_index(in.id)) {
        discard;
    }
    if (dissolve_dither(in.pos.xy)) {
        discard;
    }

    // The brush fades the ends of the stroke. This fades its sides.
    var edge_fade = 1.0;
    if (material.p__EdgeFadeoff.x > 0.0) {
        edge_fade = saturate(min(in.uv.y, 1.0 - in.uv.y) / material.p__EdgeFadeoff.x);
    }
    let k = saturate(in.color.a * material.p__Opacity.x * material.p__AlphaMultiply.x
        * material.p__SoftMultiply.x * edge_fade);
    // Alpha is multiplied too, so 1 leaves it as it was, like ColorMask RGB
    return vec4f(mix(vec3f(1.0), in.color.rgb, k), 1.0);
}
