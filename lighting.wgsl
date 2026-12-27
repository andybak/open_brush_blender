// Blender's fourth bind group. Directions point toward each Sun in world space.
struct SceneLighting {
    shadow_matrix: mat4x4f,
    ambient: vec4f,  // w enables the imported rig
    main_dir: vec4f, // w enables the shadow map
    main_rgb: vec4f,
    fill_dir: vec4f,
    fill_rgb: vec4f,
}
@group(3) @binding(0) var<uniform> rig: SceneLighting;
@group(3) @binding(1) var shadow_map: texture_depth_2d;
@group(3) @binding(2) var shadow_sampler: sampler_comparison;

fn brush_lights(n: vec3f, world_pos: vec3f) -> BrushLights {
    if rig.ambient.w == 0.0 {
        return default_lights(n);
    }
    var visibility = 1.0;
    if rig.main_dir.w > 0.0 {
        let coord = rig.shadow_matrix * vec4f(world_pos, 1.0);
        let uv = coord.xy * vec2f(0.5, -0.5) + 0.5;
        if all(uv >= vec2f(0.0)) && all(uv <= vec2f(1.0)) && coord.z <= 1.0 {
            visibility = textureSampleCompareLevel(shadow_map, shadow_sampler, uv, coord.z - 0.00002);
        }
    }
    return BrushLights(rig.ambient.rgb, rig.main_dir.rgb, rig.main_rgb.rgb * visibility,
                       rig.fill_dir.rgb, rig.fill_rgb.rgb, true);
}
