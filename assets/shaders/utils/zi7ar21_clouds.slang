#include "utils/bindless.slang"
#include "utils/glsl.slang"
#include "utils/sky.slang"
#include "utils/noises.slang"
#include "utils/intersection.slang"

// ####### Real-Time Volumetric Clouds #######
// Made by Jacob Bingham (Zi7ar21) on June 26th, 2021

// Last Updated on June 26th, 2021 at 00:00 Mountain Standard Time



// Check out my friends!
// michael0884
// https://www.shadertoy.com/user/michael0884
// loicvdb
// https://www.shadertoy.com/user/loicvdb
// Dumb_Psycho
// https://www.shadertoy.com/user/Dumb_Psycho

// https://youtu.be/4QOcCGI6xOU

// ##### Parameters #####

// Fractal Brownian Motion Noise Octaves (higher = slower, but higher quality)
// Potato = 3
// Decent = 5
// Modest = 8
// Insane = 10+
// There is not really a reason to go any higher than 16,
// detail may be limited by 32-Bit Floating-Point Precision
#define octaves 4

// ##### Constants #####

// http://www.mimirgames.com/articles/programming/digits-of-pi-needed-for-floating-point-numbers/
// TLDR: "eh just put a few more digits than the minimum required just in case the compiler is sh*t"
#define pi 3.1415926535897932384626433832795028841971693993751058209749445923078164


// ##### Rendering #####
[Differentiable]
vec2 rotate(vec2 vec, float rot) {
    float s = sin(rot), c = cos(rot);
    return vec2(vec.x*c-vec.y*s, vec.x*s+vec.y*c);
}


[Differentiable]
float fbm3(vec3 pos) {
    // Set-Up Variables
    float value = 0.0;
    float scale = 1.0;
    float atten = 1.0;
    float t = 0.0;

    // Octaves
    for (int i = 0; i < octaves; i++) {
        t += atten;

        float density = sample_density_baked_texture(pos * scale) * atten;

        // value += noise(pos*scale, i)*atten;
        value += density * atten;
        scale *= 3.0;
        atten *= 0.65;

        pos = vec3(rotate(pos.xz, pi * 0.25), pos.y).xzy;
    }

    // Return Final Value
    return value / t;
}

float4 sample_baked_texture(in vec3 uvw) {
    let sampler = samplers[LINEAR_UNCAMPLED_SAMPLER_IDX];
    return sampled_images_3d[BAKED_CLOUDS_SAMPLED_IMAGE_IDX].Sample(sampler, uvw);
}

float sample_density_baked_texture(in vec3 uvw) {
    return sample_baked_texture(uvw).x;
}

[BackwardDerivativeOf(sample_density_baked_texture)]
void sample_density_baked_texture(inout DifferentialPair<float3> p_pair, float dOut) {
    float4 sampled = sample_baked_texture(p_pair.p);
    p_pair = diffPair<float3>(p_pair.p, sampled.yzw * dOut);
}

[Differentiable]
float dsmoothstep2(float a, float b, float x) {
    let k = saturate((x - a) / (b - a));
    return 3 * k * k - 2 * k * k * k;
}

[Differentiable]
float sample_volume(in vec3 pos) {
    float3 scale = float3(1, 4, 1);
    // float curl = sample_density_baked_texture(pos * 0.0003) * 0.01;
    float density = fbm3((pos - 300) * 0.00015 * scale + uniforms.time * 0.002);
    density = dsmoothstep2(0.3, 1.2, density+0.4);
    float height_factor = (abs(pos.y - 400) * 0.01);
    // density = min(density, density+sample_density_baked_texture(pos * 0.002)*0.15);
    
    return max(density - height_factor * 0.4, 0) * 0.20;
}

float3 sample_grad(in vec3 pos) {
    DifferentialPair<float3> dp_b = diffPair(pos);
    float3 dL_doutput;

    bwd_diff(sample_volume)(dp_b, 1000);

    float3 grad = dp_b.d;
    return grad;
}


#define stepSize 16.0
#define shadowStepSize 16.0
#define maxSteps 128
#define maxDist 15000.0
#define shadowSteps 8

// You can change the anisotropy to whatever
#define anisotropy 0.5

// Henyey-Greenstein Scattering Function
float henyeygreenstein(vec3 rd, vec3 lightDirection) {
    float cos_theta = dot(rd, lightDirection); // TODO: not supposed to be called theta!!!
    const float x = 1.0/(4.0*pi);
    float g = anisotropy;
    return x*((1.0-(g*g))/pow(((1.0+(g*g))-((2.0*g)*cos_theta)), 1.5));
}

float getLight(vec3 pos) {
    float t = hash12(rand_cloud_id_seed * 942.6945) * shadowStepSize;
    float3 lightDirection = uniforms.sun.xyz;
    float transmittance = 1.0;
    for(int i = 0; i < shadowSteps; i++) {
        float density = max(sample_volume(pos + lightDirection * t), 0.0);
        transmittance *= exp(-density * shadowStepSize);

        if (transmittance < 0.001) {
            break;
        }

        t += shadowStepSize;
    }
    return transmittance;
}

static uint2 rand_cloud_id_seed;

float4 radiance(vec3 ro, vec3 rd, float near, float far, float opaque_far_t) {
    float t = near + hash12(rand_cloud_id_seed * 1123.43242123)*stepSize;
    float transmittance = 1.0;
    float3 lightDir = uniforms.sun.xyz;
    float lightEnergy = 0.0;

    float3 ambient = 0.0;
    float3 ambient_transmitted = 0.0;

    for(int i = 0; i < maxSteps; i++) {
        float3 pos = ro + rd * t;

        if (t > maxDist | t > far | t > opaque_far_t) {
            break;
        }

        float density = sample_volume(pos);
        if (density > 0.0) {
            float lightTransmittance = getLight(pos);
            lightEnergy += density.x * stepSize * transmittance * lightTransmittance;
            transmittance *= exp(-density.x * stepSize);

            float3 normal = -sample_grad(pos);
            if (length(normal) > 0.0) {
                ambient += density.x * stepSize * transmittance * get_environment_diffuse(normalize(normal));
            }

            ambient_transmitted += density.x * stepSize * transmittance;
        }

        if (transmittance < 0.01) {
            break;
        }

        t += stepSize;
    }
    float3 sun_colour = sun_colour(uniforms.sun.xyz);

    vec3 color = lightEnergy * sun_colour * 5.0 * henyeygreenstein(rd, lightDir);
    ambient_transmitted *= get_environment_diffuse(rd);

    return float4(color + ambient * 0.2 + ambient_transmitted * 0.20, 1-transmittance);
}

Optional<RayBoxHit> intersect_cloud_box_volume(float3 ro, float3 rd) {
    float horizontal_bounds = 5000;
    float min_height = 200;
    float max_height = 600;

    return ray_box(ro, rd, float3(-horizontal_bounds, min_height, -horizontal_bounds), float3(horizontal_bounds, max_height, horizontal_bounds));
}

float4 trace_volumetric_clouds(float3 ro, float3 rd, float opaque_far_t = 100000) {
    if (let hit = intersect_cloud_box_volume(ro, rd)) {
        float e_opaque_far_t = opaque_far_t;

        // if the opaque object is much closer than the clouds (i.e not in the cloud volume), then we will handle the compositing in the full-screen pass
        // this is to avoid the "glittering" issue that occurs with very thin objects as the clouds behind them do not get rendered sometimes
        // this also harms performance as we will render clouds even in the case of a fully opaque object covering the screen
        // TODO(OPTIMIZATION): a better idea would be to store some sort of hierarchical depth texture that contains the MAX depth of each of the lower mips (bigger texture), and use mip 2 or 3 to check if
        // there is a SIGNIFICANT portion of the screen that is covered by opaque objects, and in which case, we can optimize hiding away the clouds in the background
        if (opaque_far_t < hit.near) {
            e_opaque_far_t = 100000;
        }

        return radiance(ro, rd, hit.near, hit.far, e_opaque_far_t);
    }

    return 0.0;
}