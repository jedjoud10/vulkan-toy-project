#language slang 2026
#include "utils/bindless.slang"
#include "utils/sky.slang"
// #include "utils/noises.slang"
#include "utils/noises.slang"
#include "utils/zi7ar21_clouds.slang"

float cloud_density(float3 p) {
    // return snoise(p * 0.001) + snoise(p * 0.05) * 0.05;
    // return snoise(p * 0.001);
}

float3 get_normal(float3 p) {
    float eps = 0.01;
    float x = cloud_density(p - float3(eps, 0, 0)).x;
    float y = cloud_density(p - float3(0, eps, 0)).x;
    float z = cloud_density(p - float3(0, 0, eps)).x;
    float b = cloud_density(p).x;
    return normalize(float3(b - x, b - y, b - z) / eps);
}

float accumulate_density_towards_light(float3 pos) {
    float accum_density = 0;
    for (int i = 0; i < 64; i++) {
        pos += uniforms.sun.xyz * 10;

        float density = cloud_density(pos);
        float height_factor = 1 - saturate(abs(pos.y - 220) / 200);

        density *= height_factor;
        accum_density += max(density, 0);
    }

    return accum_density;
}

struct RayBoxHit {
    float near;
    float far;
}

Optional<RayBoxHit> ray_box_intersection2(
    float3 inv_dir,
    int8_t3 dir_sign,
    float3 ray_pos,
    float3 aabb_min,
    float3 aabb_max,
) {
    float3 t1 = (aabb_min - ray_pos) * inv_dir * dir_sign;
    float3 t2 = (aabb_max - ray_pos) * inv_dir * dir_sign;

    float3 k1 = min(t1, t2);
    float3 k2 = max(t1, t2);

    float tmin = max3(k1.x, k1.y, k1.z);
    float tmax = min3(k2.x, k2.y, k2.z);

    if (max(tmin, 0) <= tmax) {
        return RayBoxHit(max(tmin, 0), tmax);
    } else {
        return none;
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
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

    float4 colour = 0;
    if (let hit = ray_box_intersection2(inv_dir, dir_sign, ray_pos, float3(-5000, 200, -5000), float3(5000, 400, 5000))) {
        colour = radiance(ray_pos + hit.near * ray_dir, ray_dir, id.xy);
        // colour = 1;
    }
    

    // clouds_image.Store(id.xy, saturate(0));
    clouds_image.Store(id.xy, saturate(colour));
}
