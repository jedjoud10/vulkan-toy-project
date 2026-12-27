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

    float2 screen_uvs = (id.xy / (uniforms.screen_resolution/4));

    let ndc = float4(screen_uvs * 2 - 1, 1, 1);
    float3 ray_dir = mul(ndc, uniforms.inv_projection_matrix).xyz;
    ray_dir = mul(float4(ray_dir.xy, 1, 0), uniforms.inv_view_matrix).xyz;
    ray_dir = normalize(-ray_dir);

    float3 ray_pos = uniforms.position.xyz;

    
    float3 inv_dir = 1.0 / abs(ray_dir);
    int8_t3 dir_sign = (int8_t3)sign(ray_dir);

    rand_cloud_id_seed = id.xy;

    float4 colour = radiance2(ray_pos, ray_dir);
    clouds_image.Store(id.xy, saturate(colour));
}

[Differentiable]
float volume(float3 p) {
    return wrapper(p);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void bake(uint3 id: SV_DispatchThreadID) {
    let clouds_image = storage_images_3d[BAKED_CLOUDS_STORAGE_IMAGE_IDX];

    float3 pos = float3(id.xyz) * 0.03;
    float v = volume(pos);
    
    // v = 8.0 * smoothstep(0.05, 0.7, (v - 0.1) - 2.0 * pos.y * pos.y) * 0.032;
    // float v = sin(id.x * 0.2)*10;

    DifferentialPair<float3> dp_b = diffPair(pos);
    float3 dL_doutput;

    bwd_diff(volume)(dp_b, 1);

    float3 normal = dp_b.d;

    float4 c = float4(v, normal);

    clouds_image.Store(id, c);
}
