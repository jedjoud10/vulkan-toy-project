#language slang 2026
#include "utils/bindless.slang"
#include "utils/sky.slang"
#include "utils/noises.slang"
#include "utils/zi7ar21_clouds.slang"

[shader("compute")]
[numthreads(4, 4, 1)]
void main(uint3 id: SV_DispatchThreadID) {
    let clouds_image = storage_images[FULLSCREEN_CLOUDS_STORAGE_IMAGE_IDX];

    uniforms = load_per_frame_uniforms();

    float2 screen_uvs = (id.xy / (uniforms.screen_resolution / CLOUDS_IMAGE_DOWNSCALE_FACTOR));
    float4 ndc = float4(screen_uvs * 2 - 1, 1, 1);
    float3 ray_dir = mul(ndc, uniforms.inv_projection_matrix).xyz;
    ray_dir = mul(float4(ray_dir.xy, 1, 0), uniforms.inv_view_matrix).xyz;
    ray_dir = normalize(-ray_dir);

    float3 ray_pos = uniforms.position.xyz;

    
    float3 inv_dir = 1.0 / abs(ray_dir);
    int8_t3 dir_sign = (int8_t3)sign(ray_dir);

    rand_cloud_id_seed = id.xy;

    let opaque_depth_image = sampled_images[RENDERED_DEPTH_SAMPLED_IMAGE_IDX];
    float2 pixel_size = 1 / (float2)uniforms.screen_resolution;
    float2 nf = extract_near_far_planes(uniforms.projection_matrix);

    // [0..1]
    let opaque_depth = opaque_depth_image.Sample(samplers[NEAREST_SAMPLER_IDX], screen_uvs + pixel_size).x;

    // [near..far] in depth space
    float linear_depth = depth_to_linear_depth(extract_near_far_planes(uniforms.projection_matrix), opaque_depth);

    // [near..far] in ray space
    float opaque_far_t = linear_depth_to_ray_t(ndc, uniforms.inv_projection_matrix, linear_depth);
    float4 colour = trace_volumetric_clouds(ray_pos, ray_dir, opaque_far_t);

    // colour.w is cloud opacity (1-transmittance)
    // need to do this to get rid of the pre-multiplied alpha, makes clouds a lot better
    if (colour.w > 0) {
        colour.xyz /= colour.w;
    }

    // clouds_image.Store(id.xy, linear_depth);
    clouds_image.Store(id.xy, saturate(colour));
}

[shader("compute")]
[numthreads(4, 4, 1)]
void shadow(uint3 id: SV_DispatchThreadID, uniform float4x4 matrix) {
    uniforms = load_per_frame_uniforms();

    float2 uvs = (id.xy / 256.0);
    uvs = uvs * 2.0 - 1.0;

    float4 ray_start = mul(float4(uvs, 1, 1), uniforms.inv_shadow_matrix);
    ray_start.xyz /= ray_start.w;

    float4 colour = trace_volumetric_clouds(ray_start.xyz, -uniforms.sun.xyz);

    float inv_transmittance = 1-colour.w*0.85;

    storage_images[SHADOW_CLOUDS_MAP_STORAGE_IMAGE_IDX].Store(id.xy, inv_transmittance);
}

[Differentiable]
float baked_volume(float3 p) {
    return psrddnoise_wrapper(p);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void bake(uint3 id: SV_DispatchThreadID) {
    let clouds_image = storage_images_3d[BAKED_CLOUDS_STORAGE_IMAGE_IDX];

    uniforms = load_per_frame_uniforms();

    float3 pos = float3(id.xyz) * 0.1;
    float v = baked_volume(pos);

    DifferentialPair<float3> dp_b = diffPair(pos);
    float3 dL_doutput;
    bwd_diff(baked_volume)(dp_b, 1);
    float3 normal = dp_b.d;
    float4 c = float4(v, normal);

    clouds_image.Store(id, c);
}
