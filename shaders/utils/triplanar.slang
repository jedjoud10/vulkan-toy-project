#ifndef TRIPLANAR
#define TRIPLANAR
#include "bindless.slang"

static const float TRIPLANAR_SCALE = 0.2;
static const float TRIPLANAR_WEIGHT_POW = 20;
static const float TRIPLANAR_NORMAL_STRENGTH = 2.0;

// https://cprimozic.net/notes/posts/a-small-change-to-improve-triplanar-mapping/
float3 sample_triplanar(uint index, float3 world, float3 normal) {
    // let image = sampled_images[NonUniformResourceIndex(index)];
    let sampler = samplers[LINEAR_UNCAMPLED_SAMPLER_IDX];
    let scale = TRIPLANAR_SCALE;

    float3 blending = abs(normal);
    blending = pow(blending, TRIPLANAR_WEIGHT_POW);
    // blending = normalize(blending);
    blending /= blending.x + blending.y + blending.z;

    /*
    let planar_xy = sampled_images[NonUniformResourceIndex(index)].Sample(sampler, world.xy * scale).xyz;
    let planar_xz = sampled_images[NonUniformResourceIndex(index)].Sample(sampler, world.xz * scale).xyz;
    let planar_zy = sampled_images[NonUniformResourceIndex(index)].Sample(sampler, world.zy * scale).xyz;
    */

    let planar_xy: float3 = sample_non_uniform(index, sampler, world.xy * scale).xyz;
    let planar_xz: float3 = sample_non_uniform(index, sampler, world.xz * scale).xyz;
    let planar_zy: float3 = sample_non_uniform(index, sampler, world.zy * scale).xyz;
    

    return planar_xy * blending.z + planar_xz * blending.y + planar_zy * blending.x;
}

// https://cprimozic.net/notes/posts/a-small-change-to-improve-triplanar-mapping/
float4 sample_triplanar_4(uint index, float3 world, float3 normal) {
    // let image = sampled_images[NonUniformResourceIndex(index)];
    let sampler = samplers[LINEAR_UNCAMPLED_SAMPLER_IDX];
    let scale = TRIPLANAR_SCALE;

    float3 blending = abs(normal);
    blending = pow(blending, TRIPLANAR_WEIGHT_POW);
    // blending = normalize(blending);
    blending /= blending.x + blending.y + blending.z;

    /*
    let planar_xy = sampled_images[NonUniformResourceIndex(index)].Sample(sampler, world.xy * scale).xyz;
    let planar_xz = sampled_images[NonUniformResourceIndex(index)].Sample(sampler, world.xz * scale).xyz;
    let planar_zy = sampled_images[NonUniformResourceIndex(index)].Sample(sampler, world.zy * scale).xyz;
    */

    let planar_xy : float4 = sample_non_uniform(index, sampler, world.xy * scale);
    let planar_xz : float4 = sample_non_uniform(index, sampler, world.xz * scale);
    let planar_zy : float4 = sample_non_uniform(index, sampler, world.zy * scale);

    return planar_xy * blending.z + planar_xz * blending.y + planar_zy * blending.x;
}


// https://bgolus.medium.com/normal-mapping-for-a-triplanar-shader-10bf39dca05a
// https://github.com/jedjoud10/cflake-engine/blob/main/crates/assets/src/assets/engine/shaders/scene/terrain/terrain.frag#L94-L108
float3 sample_triplanar_normal(uint index, float3 world, float3 normal) {
    // let image = sampled_images[NonUniformResourceIndex(index)];
    let sampler = samplers[LINEAR_UNCAMPLED_SAMPLER_IDX];
    let scale = TRIPLANAR_SCALE;

    // float3 planar_xy = image.Sample(sampler, world.xy * scale).xyz * 2.0 - 1.0;
    // float3 planar_xz = image.Sample(sampler, world.xz * scale).xyz * 2.0 - 1.0;
    // float3 planar_zy = image.Sample(sampler, world.zy * scale).xyz * 2.0 - 1.0;

    float3 planar_xy = sample_non_uniform(index, sampler, world.xy * scale).xyz * 2.0 - 1.0;
    float3 planar_xz = sample_non_uniform(index, sampler, world.xz * scale).xyz * 2.0 - 1.0;
    float3 planar_zy = sample_non_uniform(index, sampler, world.zy * scale).xyz * 2.0 - 1.0;

    planar_xy.y *= -1;
    planar_xz.y *= -1;
    planar_zy.y *= -1;

    float3 blending = abs(normal);
    blending = pow(blending, TRIPLANAR_WEIGHT_POW);
    // blending = normalize(blending);
    blending /= blending.x + blending.y + blending.z;

    let normal_strength = TRIPLANAR_NORMAL_STRENGTH;
    float3 normalx = float3(planar_zy.xy * normal_strength + normal.zy, normal.x) * blending.x;
	float3 normaly = float3(planar_xz.xy * normal_strength + normal.xz, normal.y) * blending.y;
	float3 normalz = float3(planar_xy.xy * normal_strength + normal.xy, normal.z) * blending.z;
	return normalize(normalx.zyx + normaly.xzy + normalz.xyz);
}

// https://bgolus.medium.com/normal-mapping-for-a-triplanar-shader-10bf39dca05a
// https://github.com/jedjoud10/cflake-engine/blob/main/crates/assets/src/assets/engine/shaders/scene/terrain/terrain.frag#L94-L108
float3 sample_triplanar_normal_reconstruct_z(uint index, float3 world, float3 normal) {
    // let image = sampled_images[NonUniformResourceIndex(index)];
    let sampler = samplers[LINEAR_UNCAMPLED_SAMPLER_IDX];
    let scale = TRIPLANAR_SCALE;

    // float3 planar_xy = image.Sample(sampler, world.xy * scale).xyz * 2.0 - 1.0;
    // float3 planar_xz = image.Sample(sampler, world.xz * scale).xyz * 2.0 - 1.0;
    // float3 planar_zy = image.Sample(sampler, world.zy * scale).xyz * 2.0 - 1.0;

    float2 planar_xy_without_z = sample_non_uniform(index, sampler, world.xy * scale).xy * 2.0 - 1.0;
    float2 planar_xz_without_z = sample_non_uniform(index, sampler, world.xz * scale).xy * 2.0 - 1.0;
    float2 planar_zy_without_z = sample_non_uniform(index, sampler, world.zy * scale).xy * 2.0 - 1.0;


    float3 planar_xy = float3(planar_xy_without_z.x, planar_xy_without_z.y, 1.0 - sqrt(planar_xy_without_z.x*planar_xy_without_z.x + planar_xy_without_z.y*planar_xy_without_z.y)); 
    float3 planar_xz = float3(planar_xz_without_z.x, planar_xz_without_z.y, 1.0 - sqrt(planar_xz_without_z.x*planar_xz_without_z.x + planar_xz_without_z.y*planar_xz_without_z.y)); 
    float3 planar_zy = float3(planar_zy_without_z.x, planar_zy_without_z.y, 1.0 - sqrt(planar_zy_without_z.x*planar_zy_without_z.x + planar_zy_without_z.y*planar_zy_without_z.y));

    // planar_xy = normalize(planar_xy);
    // planar_xz = normalize(planar_xz);
    // planar_zy = normalize(planar_zy);

    planar_xy.y *= -1;
    planar_xz.y *= -1;
    planar_zy.y *= -1;

    float3 blending = abs(normal);
    blending = pow(blending, TRIPLANAR_WEIGHT_POW);
    // blending = normalize(blending);
    blending /= blending.x + blending.y + blending.z;

    let normal_strength = TRIPLANAR_NORMAL_STRENGTH;
    float3 normalx = float3(planar_zy.xy * normal_strength + normal.zy, normal.x) * blending.x;
    float3 normaly = float3(planar_xz.xy * normal_strength + normal.xz, normal.y) * blending.y;
    float3 normalz = float3(planar_xy.xy * normal_strength + normal.xy, normal.z) * blending.z;
    return normalize(normalx.zyx + normaly.xzy + normalz.xyz);
}

#endif