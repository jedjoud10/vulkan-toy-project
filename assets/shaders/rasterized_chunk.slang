#language slang 2026
#include "utils/pbr.slang"
#include "utils/bindless.slang"
#include "utils/triplanar.slang"
#include "utils/materials.slang"

struct PushConstants {
    float3 *vertex_buffer_address;
    float3 *normal_buffer_address;
};

struct VertexOutput {
    float3 world_pos;
    float3 normal;
    float3 colour;
    float4 sv_position : SV_Position;
    uint draw_hash;
};

[shader("vertex")]
VertexOutput vert_main(uint unoffsetted_vertex_index: SV_VertexID, int vertex_offset: SV_StartVertexLocation, uint draw_index: SV_DrawIndex, uniform PushConstants pc) {
    VertexOutput output;

    // SV_VertexID does not have the base vertex offset already applied to it?
    uint index = unoffsetted_vertex_index + vertex_offset;

    float3 world = pc.vertex_buffer_address[index];
    float3 normal = pc.normal_buffer_address[index];

    let uniforms = load_per_frame_uniforms();

    float4 world_position = float4(world, 1.0);

    float4 t = mul(world_position, uniforms.view_projection_matrix);
    t.y = -t.y;
    t.x = -t.x;

    output.sv_position = t;
    output.world_pos = world_position.xyz;
    output.colour = (snoise(world_position.xyz * 0.1) * 0.5 + 0.5);
    output.normal = normal;
    output.draw_hash = vertex_offset % 0xFFFF;
    return output;
}


[shader("fragment")]
float4 frag_main(VertexOutput in_vert, uniform PushConstants pc) : SV_Target {
    let uniforms = load_per_frame_uniforms();

    if (is_bit_set(uniforms.toggles_bitmask, 1)) {
        return float4(hash31((float)(in_vert.draw_hash) * 123.8749), 1);
    }

    if (is_bit_set(uniforms.toggles_bitmask, 2)) {
        return float4(sin(normalize(in_vert.normal)*100), 1);
    }

    /*
    float3 dp1 = ddx(in_vert.world_pos);
    float3 dp2 = ddy(in_vert.world_pos);
    float3 normal = normalize(cross(dp1, dp2));
    */

    float3 normal = normalize(in_vert.normal);
    float3 world = in_vert.world_pos;
    float3 view = -normalize(in_vert.world_pos - uniforms.position.xyz);

    // bottom layer
    let with_rock = Material.load(7);

    // top layer
    let with_grass_3 = add_layer(Material.load(9), Material.load(10), 1.0);

    // combine bottom and top with normal
    let combined = add_layer(with_rock, with_grass_3, smoothstep(0.96, 0.99, normal.y + snoise_fbm<4>(world.xz * 0.05, 3.3, 0.5) * 0.02));
    Layer res = smush(combined, world*0.5, normal);
    
    // construct PBR data
    PbrSurfaceData pbr_surface_data = PbrSurfaceData(world, res.diffuse, res.normal, AoRoughnessMetallic(res.arm));
    CameraData camera_data = CameraData(view);
    float3 sun = uniforms.sun.xyz;
    float3 sun_colour = sun_colour(sun.xyz);
    SunData sun_data = SunData(sun.xyz, sun.y > 0 ? (3.2 * sun_colour) : 0);
    float3 rendered = lighting2(pbr_surface_data, camera_data, sun_data);
    return float4(rendered, 1);
}