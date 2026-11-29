#language slang 2026
#include "utils/pbr.slang"
#include "utils/bindless.slang"
#include "utils/materials.slang"

struct PushConstants {
    float4x4 object_to_world;
    uint material_index;
    uint _padding;

    float3* vertex_buffer_address;
    float3* normal_buffer_address;
    float2* uv_buffer_address;
};

struct VertexOutput {
    float3 world_pos;
    float3 world_normal;
    float2 uv;
    float4 sv_position : SV_Position;
};

[shader("vertex")]
VertexOutput vert_main(uint index: SV_VertexID, uniform PushConstants pc) {
    VertexOutput output;

    let uniforms = load_per_frame_uniforms();

    float3 local_position = pc.vertex_buffer_address[index];
    float3 local_normal = pc.normal_buffer_address[index];
    float2 uv = pc.uv_buffer_address[index];

    float4 world_position = mul(float4(local_position, 1), pc.object_to_world);
    float4 world_normal = mul(float4(local_normal, 0), pc.object_to_world);
    


    float4 t = mul(world_position, uniforms.view_projection_matrix);
    t.y = -t.y;
    t.x = -t.x;

    output.sv_position = t;
    output.world_pos = world_position.xyz;
    output.world_normal = world_normal.xyz;
    output.uv = uv;
    return output;
}

[shader("fragment")]
float4 frag_main(VertexOutput in_vert, uniform PushConstants pc) : SV_Target {
    let uniforms = load_per_frame_uniforms();

    // I eventually need to understand why this works but I don't...
    // compute tangent and bitangent from derivatives of position and UV
    float3 dp1 = ddx(in_vert.world_pos);
    float3 dp2 = ddy(in_vert.world_pos);
    float2 duv1 = ddx(in_vert.uv);
    float2 duv2 = ddy(in_vert.uv);

    // solve for tangent and bitangent
    float3 normal = normalize(cross(dp1, dp2));
    float3 tangent = normalize(duv2.y * dp1 - duv1.y * dp2);
    float3 bitangent = normalize(-duv2.x * dp1 + duv1.x * dp2);
    float3x3 tbn = float3x3(tangent, bitangent, normal);
    float3x3 invtbn = transpose(tbn);
    float3 world = in_vert.world_pos;
    float3 view = -normalize(in_vert.world_pos - uniforms.position.xyz);

    if ((uniforms.toggles_bitmask & 1) == 1) {
        normal = normalize(in_vert.world_normal);
    }
    // sample material
    Material material = Material.load(4);

    float step_size = 0.0003;
    float min_ray_height_increment = 0.0002;
    float height_offset = 0.1;
    float sampled_height_mul = 0.5;
    float ray_height_mul = 100;
    float max_depth = 1.0;

    float2 uvs = in_vert.uv;
    float ray_height = 0;
    float2 lastuv = uvs;
    float last_sampled_height;
    for (int i = 0; i < 64; i++) {
        float3 step = -view * step_size;
        world += step;

        // transform WORLD space normal to TANGENT space
        float3 uvoffset = mul(step, invtbn);
        uvs += uvoffset.xy;


        ray_height += max(-dot(normal, step), min_ray_height_increment);
        
        Layer sampled_layer = material.sample_layer_uv_tangent_space_normals(uvs);

        float sampled_height = (1 - sampled_layer.arm.x) * sampled_height_mul;

        if (sampled_height < ray_height * ray_height_mul + height_offset) {
            break;
        }
        
        if (ray_height > max_depth) {
            break;
        }

        lastuv = uvs;
        last_sampled_height = sampled_height;
    }

    Layer sampled_layer = material.sample_layer_uv_tangent_space_normals(uvs);

    // calculate world space normal perturbed by sampled tangent normal map
    if ((uniforms.toggles_bitmask & 2) == 2) {
        normal = normalize(mul(sampled_layer.normal, tbn));
    }

    // construct PBR data
    PbrSurfaceData pbr_surface_data = PbrSurfaceData(world, sampled_layer.diffuse, normal, AoRoughnessMetallic(sampled_layer.arm));
    CameraData camera_data = CameraData(view);
    float3 sun = uniforms.sun.xyz;
    float3 sun_colour = sun_colour(sun.xyz);
    SunData sun_data = SunData(sun.xyz, sun.y > 0 ? (3.2 * sun_colour) : 0);

    // return float4(lighting3<1>(pbr_surface_data, camera_data, sun_data), 1);
    float3 rendered = lighting2(pbr_surface_data, camera_data, sun_data);
    return float4(rendered, 1);
}