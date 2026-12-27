#ifndef INTERSECTION
#define INTERSECTION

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

Optional<RayBoxHit> ray_box(
    float3 ray_pos,
    float3 ray_dir,
    float3 aabb_min,
    float3 aabb_max,
) {
    float3 inv_dir = 1.0 / abs(ray_dir);
    int8_t3 dir_sign = (int8_t3)sign(ray_dir);

    return ray_box_intersection2(inv_dir, dir_sign, ray_pos, aabb_min, aabb_max);
}

#endif