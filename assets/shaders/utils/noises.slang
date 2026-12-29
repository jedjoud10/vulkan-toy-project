#ifndef NOISES
#define NOISES

#include "utils/glsl.slang"
#include "noises/commons.slang"
#include "noises/noise3D.slang"
#include "noises/noise2D.slang"
#include "noises/psrdnoise2D.slang"
#include "noises/cellular3D.slang"
#include "noises/psrddnoise3.slang"

float snoise_fbm<uint N>(float2 pos, float scale_factor = 2.0, float atten_factor = 0.5) {
    // Set-Up Variables
    float value = 0.0;
    float scale = 1.0;
    float atten = 1.0;
    float t = 0.0;

    // Octaves
    for (int i = 0; i < N; i++) {
        t += atten;

        value += snoise(pos * scale) * atten;
        scale *= scale_factor;
        atten *= atten_factor;

        // pos = vec3(rotate(pos.xz, pi * 0.25), pos.y).xzy;
    }

    // Return Final Value
    return value / t;
}

#endif