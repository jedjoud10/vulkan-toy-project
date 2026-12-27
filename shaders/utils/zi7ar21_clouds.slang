#include "utils/bindless.slang"
#include "utils/glsl.slang"
#include "utils/sky.slang"
#include "utils/noises.slang"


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
#define octaves 3

// ##### Constants #####

// http://www.mimirgames.com/articles/programming/digits-of-pi-needed-for-floating-point-numbers/
// TLDR: "eh just put a few more digits than the minimum required just in case the compiler is sh*t"
#define pi 3.1415926535897932384626433832795028841971693993751058209749445923078164

// Traditional Input Names
// lmao why does Shadertoy use "iResolution" and "iTime" and "iFrame"
// Possibly smoother if the time input stutters
//#define time (float(frame)/60.0)

// ##### Rendering #####
[Differentiable]
vec2 rotate(vec2 vec, float rot)
{
    float s = sin(rot), c = cos(rot);
    return vec2(vec.x*c-vec.y*s, vec.x*s+vec.y*c);
}

// Fractal Brownian Motion Noise
[Differentiable]
float fbm(vec3 pos)
{
    // Set-Up Variables
    float value = 0.0;
    float scale = 1.0;
    float atten = 0.5;
    float t = 0.0;

    // Octaves
    for(int i = 0; i < 4; i++)
    {
        t += atten;
        // value += noise(pos*scale, i)*atten;
        value += wrapper(pos * scale) * atten;
        scale *= 3.5;
        atten *= 0.3;
        pos = vec3(rotate(pos.xz, pi*0.25), pos.y).xzy;
    }

    // Return Final Value
    return value/t;
}


float4 fbm2(vec3 pos)
{
    let sampler = samplers[LINEAR_UNCAMPLED_SAMPLER_IDX];
    // Set-Up Variables
    float4 value = 0.0;
    float scale = 1.0;
    float atten = 0.5;
    float t = 0.0;

    // Octaves
    for (int i = 0; i < 2; i++)
    {
        t += atten;

        float4 c = sampled_images_3d[BAKED_CLOUDS_SAMPLED_IMAGE_IDX].Sample(sampler, pos * scale);

        // value += noise(pos*scale, i)*atten;
        value += c.x * atten;
        scale *= 3.5;
        atten *= 0.3;


        pos = vec3(rotate(pos.xz, pi * 0.25), pos.y).xzy;
    }

    // Return Final Value
    return value / t;
}

float4 sampleVolumeAndGrad(in vec3 pos) {
    float3 offset = float3(0, -300, 0);
    pos += offset;
    pos *= 0.0005;

    // let sampler = samplers[LINEAR_UNCAMPLED_SAMPLER_IDX];
    // float4 c = sampled_images_3d[BAKED_CLOUDS_SAMPLED_IMAGE_IDX].Sample(sampler, pos);
    // float k = c.x;
    float4 kgrad = fbm2(pos);

    float k = kgrad.x;

    /*
    pos *= 0.005;
    //pos = floor(pos*8.0)/8.0;

    if(abs(pos.y) > 0.45)
    {
        return 0.0;
    }
    */

    float density = smoothstep(0.2, 1.2, k-0.2);
    // float density = k * (1 - abs(pos.y+100));
    // float density = 8.0 * smoothstep(0.2, 0.8, (k)-8.0 * pos.y * pos.y) * 0.32;
    float3 normal = normalize(kgrad.yzw);

    return float4(density, normal);
}

float sampleVolume(in vec3 pos) {
    return sampleVolumeAndGrad(pos).x;
}

vec3 skyColor(vec3 dir) {
    return sky(uniforms.sun.xyz, dir, 0, false, false);
}


#define stepSize 8.0
#define shadowStepSize 4.0
//#define stepSize max(t*t*0.005, 0.1)
#define maxSteps 256
#define maxDist 5000.0
#define shadowSteps 8

// You can change the anisotropy to whatever
#define anisotropy 0.2

// Henyey-Greenstein Scattering Function
float henyeygreenstein(vec3 rd, vec3 lightDirection) {
    float cos_theta = dot(rd, lightDirection); // TODO: not supposed to be called theta!!!
    const float x = 1.0/(4.0*pi);
    float g = anisotropy;
    return x*((1.0-(g*g))/pow(((1.0+(g*g))-((2.0*g)*cos_theta)), 1.5));
}

//
float3 getLight(vec3 pos)
{
    //float t = rand()*stepSize;
    float t = 0.0;
    // const vec3 lightDirection = lightDir;
    //  vec3 lightDirection = lightDir;
    float3 lightDirection = uniforms.sun.xyz;
    float transmittance = 1.0;
    for(int i = 0; i < shadowSteps; i++)
    {
        float density = max(sampleVolume(pos + lightDirection * t) * shadowStepSize, 0.0);
        transmittance *= exp(-density * shadowSteps);

        /*
        if (transmittance < 0.01) {
            break;
        }
        */

        t += shadowStepSize;

    }
    // float transmittance = exp(-totalDensity);
    // return transmittance * sky(lightDirection, lightDirection, pos, false, false);
    return transmittance;
}

//
float4 radiance(vec3 ro, vec3 rd, uint2 id)
{
    float t = hash12(id * 1123.43242123)*stepSize;
    float transmittance = 1.0;
    float3 lightDir = uniforms.sun.xyz;
    vec3 lightEnergy = vec3(0.0);
    float3 ambient = 0.0;
    for(int i = 0; i < maxSteps; i++) {
        float3 pos = ro + rd * t;

        if(t > maxDist) {
            break;
        }

        float4 density_and_normals = sampleVolumeAndGrad(pos);
        if (density_and_normals.x > 0.0) {
            float3 lightTransmittance = getLight(pos);
            lightEnergy += density_and_normals.x * stepSize * transmittance * lightTransmittance;
            transmittance *= exp(-density_and_normals.x * stepSize);

            float3 normal = density_and_normals.yzw;

            /*
            DifferentialPair<float3> dp_b = diffPair(pos);
            float3 dL_doutput;

            bwd_diff(wrapper)(dp_b, 1);

            float3 normal = dp_b.d;

            if (length(normal) > 0.001) {
                }
                */
            ambient += density_and_normals.x * stepSize * transmittance * skyColor(normalize(normal));
            
            if(transmittance < 0.001) {
                break;
            }
        }

        t += stepSize;
    }
    float3 sun_colour = sun_colour(uniforms.sun.xyz);
    vec3 color = lightEnergy * sun_colour * 20.0 * henyeygreenstein(rd, lightDir);
    return float4(color + ambient * 0.5, 1-transmittance);
    // return color;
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

static uint2 rand_cloud_id_seed;  

float4 radiance2(float3 ray_pos, float3 ray_dir) {

    float3 inv_dir = 1.0 / abs(ray_dir);
    int8_t3 dir_sign = (int8_t3)sign(ray_dir);
    if (let hit = ray_box_intersection2(inv_dir, dir_sign, ray_pos, float3(-5000, 200, -5000), float3(5000, 400, 5000))) {
        return radiance(ray_pos + hit.near * ray_dir, ray_dir, rand_cloud_id_seed);
        // colour = 1;
    }

    return 0.0;
}