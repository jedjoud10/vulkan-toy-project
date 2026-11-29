#ifndef MATERIALS
#define MATERIALS
#include "bindless.slang"
#include "triplanar.slang"

struct Material : Layerable {
    GpuMaterialMetadata meta;

    static Material load(uint32_t material_index) {
        GpuMaterialMetadata meta = storage_buffers_readonly[STORAGE_BUFFER_MATERIALS_BUFFER].Load<GpuMaterialMetadata>(sizeof(GpuMaterialMetadata) * material_index);
        return Material(meta);
    }

    Layer sample_layer_triplanar(float3 world, float3 normal) {
        uint texture_base_index = meta.packed_base_index_with_flags & 0x00FFFFFF;

        let sampler = samplers[LINEAR_UNCAMPLED_SAMPLER_IDX];
        let scale = TRIPLANAR_SCALE;

        float3 blending = abs(normal);
        blending = pow(blending, TRIPLANAR_WEIGHT_POW);
        blending /= blending.x + blending.y + blending.z;

        // ignoring texture samples where the blend weight is too insignificant does NOT seem to help performance, at least with my quick and dirty mspf checks
        let tex1_planar_xy : float4 = sample_non_uniform(texture_base_index, sampler, world.xy * scale);
        let tex1_planar_xz : float4 = sample_non_uniform(texture_base_index, sampler, world.xz * scale);
        let tex1_planar_zy : float4 = sample_non_uniform(texture_base_index, sampler, world.zy * scale);

        let albedo_height : float4 = tex1_planar_xy * blending.z + tex1_planar_xz * blending.y + tex1_planar_zy * blending.x;
        let albedo : float3 = albedo_height.xyz;
        let height : float = pow(albedo_height.w, 2.2);




        let tex2_planar_xy : float4 = sample_non_uniform(texture_base_index+1, sampler, world.xy * scale);
        let tex2_planar_xz : float4 = sample_non_uniform(texture_base_index+1, sampler, world.xz * scale);
        let tex2_planar_zy : float4 = sample_non_uniform(texture_base_index+1, sampler, world.zy * scale);

        let planar_xy_without_z : float2 = tex2_planar_xy.xy * 2.0 - 1.0;
        let planar_xz_without_z : float2 = tex2_planar_xz.xy * 2.0 - 1.0;
        let planar_zy_without_z : float2 = tex2_planar_zy.xy * 2.0 - 1.0;

        float3 planar_xy = float3(planar_xy_without_z.x, planar_xy_without_z.y, 1.0 - sqrt(planar_xy_without_z.x * planar_xy_without_z.x + planar_xy_without_z.y * planar_xy_without_z.y));
        float3 planar_xz = float3(planar_xz_without_z.x, planar_xz_without_z.y, 1.0 - sqrt(planar_xz_without_z.x * planar_xz_without_z.x + planar_xz_without_z.y * planar_xz_without_z.y));
        float3 planar_zy = float3(planar_zy_without_z.x, planar_zy_without_z.y, 1.0 - sqrt(planar_zy_without_z.x * planar_zy_without_z.x + planar_zy_without_z.y * planar_zy_without_z.y));

        // planar_xy = normalize(planar_xy);
        // planar_xz = normalize(planar_xz);
        // planar_zy = normalize(planar_zy);

        planar_xy.y *= -1;
        planar_xz.y *= -1;
        planar_zy.y *= -1;

        let normal_strength = TRIPLANAR_NORMAL_STRENGTH;
        float3 normalx = float3(planar_zy.xy * normal_strength + normal.zy, normal.x) * blending.x;
        float3 normaly = float3(planar_xz.xy * normal_strength + normal.xz, normal.y) * blending.y;
        float3 normalz = float3(planar_xy.xy * normal_strength + normal.xy, normal.z) * blending.z;
        normal = normalize(normalx.zyx + normaly.xzy + normalz.xyz);

        return Layer(albedo, normal, float3(1.0, 1.0, 0));
    }

    Layer sample_layer_uv(float2 uvs) {
        // float3 diffuse = sample_triplanar(mat.base_texture_index, world, normal);
        // float3 arm = sample_triplanar(mat.base_texture_index + 1, world, normal);
        // float3 normal = normalize(sample_triplanar_normal(mat.base_texture_index + 2, world, normal));
        return Layer(0, 0, 0);
    }
}

struct Layer {
    float3 diffuse;
    float3 normal;
    float3 arm;
}

struct BaseEmptyLayer : Layerable {
    Layer sample_layer_triplanar(float3 world, float3 normal) { return Layer(0, normal, 0); }
    Layer sample_layer_uv(float2 uvs) { return Layer(0, float3(0, 1, 0), 0); }
}

struct Layered<T : Layerable, T2 : Layerable> : Layerable {
    T previous_layers;
    T2 other_layer;
    float weight;

    Layer sample_layer_triplanar(float3 world, float3 normal) {
        // skip evaluating the bottom layer if we know this layer will be on top
        // must make sure the the ENTIRE wave agrees on this decision, otherwise we get 2x2 artifacts
        // this totally saves frame time, I just profiled. 23ms -> 16ms (CPU time) with both of these branches. nice
        if (WaveActiveAllTrue(weight == 1.0)) {
            return other_layer.sample_layer_triplanar(world, normal);
        }

        // skip evaluating the top layer if we know it will not influence the result
        // must make sure the the ENTIRE wave agrees on this decision, otherwise we get 2x2 artifacts
        if (WaveActiveAllTrue(weight == 0.0)) {
            return previous_layers.sample_layer_triplanar(world, normal);
        }

        // over here, still no texture samples done yet, perform both
        Layer b = previous_layers.sample_layer_triplanar(world, normal);
        Layer a = other_layer.sample_layer_triplanar(world, normal);
        float3 diffuse = lerp(b.diffuse, a.diffuse, weight);
        float3 arm = lerp(b.arm, a.arm, weight);

        // TODO: this is actually wrong, needs to "re-orient" the top normal based on the bottom normal
        float3 normal = normalize(lerp(b.normal, a.normal, weight));

        return Layer(diffuse, normal, arm);
    }

    Layer sample_layer_uv(float2 uvs) {
        // skip evaluating the bottom layer if we know this layer will be on top
        // must make sure the the ENTIRE wave agrees on this decision, otherwise we get 2x2 artifacts
        // this totally saves frame time, I just profiled. 23ms -> 16ms (CPU time) with both of these branches. nice
        if (WaveActiveAllTrue(weight == 1.0)) {
            return other_layer.sample_layer_uv(uvs);
        }

        // skip evaluating the top layer if we know it will not influence the result
        // must make sure the the ENTIRE wave agrees on this decision, otherwise we get 2x2 artifacts
        if (WaveActiveAllTrue(weight == 0.0)) {
            return previous_layers.sample_layer_uv(uvs);
        }

        // over here, still no texture samples done yet, perform both
        Layer b = previous_layers.sample_layer_uv(uvs);
        Layer a = other_layer.sample_layer_uv(uvs);
        float3 diffuse = lerp(b.diffuse, a.diffuse, weight);
        float3 arm = lerp(b.arm, a.arm, weight);

        // TODO: this is actually wrong, needs to "re-orient" the top normal based on the bottom normal
        float3 normal = normalize(lerp(b.normal, a.normal, weight));

        return Layer(diffuse, normal, arm);
    }
}

interface Layerable {
    Layer sample_layer_triplanar(float3 world, float3 normal);
    Layer sample_layer_uv(float2 uvs);
}

Layered<T, N> add_layer<T : Layerable, N : Layerable>(T previous, N wowza, float weight) where T : Layerable {
    return Layered<T, N>(previous, wowza, weight);
}

Layer smush<T : Layerable>(T layered, float3 world, float3 normal) where T : Layerable {
    return layered.sample_layer_triplanar(world, normal);
}

#endif