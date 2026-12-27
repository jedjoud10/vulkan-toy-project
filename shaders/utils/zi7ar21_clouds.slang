#include "utils/bindless.slang"
#include "utils/glsl.slang"
#include "utils/sky.slang"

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

// Hash44 Hash without Sine by Dave_Hoskins: https://www.shadertoy.com/view/4djSRW
float hash(vec3 pos, float t)
{
    vec4 p4 = vec4(pos, t);

    p4  = fract(vec4(0.1031, 0.1030, 0.0973, 0.1099)*p4);
    p4 += dot(p4, p4.wzxy+33.33);
    return fract((p4.wxyz+p4.yzzw)*p4.zywx).x;
}

// Value Noise (from Hash)
float noise(vec3 pos, int octave)
{
    //
    float t = float(octave);

    //
    vec3 f = fract(pos);
    pos = floor(pos);

    // Sample the Hash
    float t0 = hash(vec3(0.0, 0.0, 0.0)+pos, t);
    float t1 = hash(vec3(1.0, 0.0, 0.0)+pos, t);
    float t2 = hash(vec3(0.0, 1.0, 0.0)+pos, t);
    float t3 = hash(vec3(1.0, 1.0, 0.0)+pos, t);
    float t4 = hash(vec3(0.0, 0.0, 1.0)+pos, t);
    float t5 = hash(vec3(1.0, 0.0, 1.0)+pos, t);
    float t6 = hash(vec3(0.0, 1.0, 1.0)+pos, t);
    float t7 = hash(vec3(1.0, 1.0, 1.0)+pos, t);

    // Return Interpolated Result (Bilinear)
    return lerp(lerp(lerp(t0, t1, f.x), lerp(t2, t3, f.x), f.y), lerp(lerp(t4, t5, f.x), lerp(t6, t7, f.x), f.y), f.z);
}

// https://www.shadertoy.com/view/4djSRW
float rand()
{
    // TODO
    return 0;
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

// Dot Product
// length(x) is the same as sqrt(dot(x)) so we can use this in some places to cut down on the number of times
// we use the expensive sqrt() function by just using dot() (dotp() is so we don't have to put the input 2 times)
float dotp(vec3 vec)
{
    //return vec.x*vec.x+vec.y*vec.y+vec.z*vec.z;
    // Using dot() may either make no performance difference or actually increase performance
    // (if modern GPU's have a hardware dot() function)
    return dot(vec, vec);
}

//
float sampleVolume(in vec3 pos)
{
    float3 offset = float3(0, -200, 0);
    pos += offset;
    pos *= 0.005;
    //pos = floor(pos*8.0)/8.0;

    if(abs(pos.y) > 0.45)
    {
        return 0.0;
    }
    return 8.0 * smoothstep(0.05, 0.7, (fbm(pos) - 0.1) - 2.0 * pos.y * pos.y) * 0.32;
}

vec3 skyColor(vec3 dir)
{
    return sky(uniforms.sun.xyz, dir, 0, false, false);
}


#define stepSize 4.0
#define shadowStepSize 2.0
//#define stepSize max(t*t*0.005, 0.1)
#define maxSteps 128
#define maxDist 500.0
#define shadowSteps 8

// You can change the anisotropy to whatever
#define anisotropy 0.2

// Henyey-Greenstein Scattering Function
float henyeygreenstein(vec3 rd, vec3 lightDirection)
{
    float theta = dot(rd, lightDirection);
    const float x = 1.0/(4.0*pi);
    float g = anisotropy;
    return x*((1.0-(g*g))/pow(((1.0+(g*g))-((2.0*g)*cos(theta))), 1.5));
}

//
float3 getLight(vec3 pos)
{
    //float t = rand()*stepSize;
    float t = 0.0;
    // const vec3 lightDirection = lightDir;
    //  vec3 lightDirection = lightDir;
    float3 lightDirection = uniforms.sun.xyz;
    float totalDensity = 0.0;
    for(int i = 0; i < shadowSteps; i++)
    {
        totalDensity += max(sampleVolume(pos+lightDirection*t)*shadowStepSize, 0.0);
        t += shadowStepSize;
    }
    float transmittance = exp(-totalDensity);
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
    for(int i = 0; i < maxSteps; i++)
    {
        float3 pos = ro + rd * t;

        if(t > maxDist)
        {
            break;
        }
        float density = sampleVolume(pos);
        if(density > 0.0)
        {
            float3 lightTransmittance = getLight(pos);
            lightEnergy += density*stepSize*transmittance*lightTransmittance;
            transmittance *= exp(-density * stepSize);

            // float3 normal = norm(pos, 50.);
            

            DifferentialPair<float3> dp_b = diffPair(pos);
            float3 dL_doutput;

            bwd_diff(wrapper)(dp_b, 1);

            float3 normal = dp_b.d;

            if (length(normal) > 0.001) {
                ambient += skyColor(normalize(normal));
            }
            
            if(transmittance < 0.001)
            {
                break;
            }
        }
        t += stepSize;
    }
    float3 sun_colour = sun_colour(uniforms.sun.xyz);
    vec3 color = lightEnergy * sun_colour * 20.0 * henyeygreenstein(rd, lightDir);
    return float4(color + ambient * 0.04 * (1-transmittance), 1-transmittance);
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