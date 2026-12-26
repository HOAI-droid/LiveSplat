// Gaussian splat renderer, runs on the iPhone since 22 Dec 2026.
//
// Pipeline per frame:
//   1. splat_preprocess: decode the packed splat (R2, fp16 storage, fp32 math),
//      project every Gaussian (EWA, same math as
//      Renderer/Projection.swift), evaluate SH, write a 48-byte record and a
//      back-to-front sort key.
//   2. radix_histogram / radix_scan / radix_scatter: global LSD radix sort,
//      4 passes of 8 bits; identical block structure to RadixSort.swift
//      (256 keys per block, digit-major histogram, stable scatter).
//   3. splat_vertex / splat_fragment: one instanced quad per splat, drawn
//      back to front with premultiplied alpha blending.
// The source is compiled at runtime (see MetalSplatRenderer.swift).

#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float4x4 view;        // world -> camera
    float4 intrinsics;    // fx, fy, cx, cy
    float4 cameraNear;    // camera position xyz, near
    uint4 sizes;          // width, height, count, shDegree (+ 256: depth instead of color, + 512: depth as well)
    float4 entrance;      // seconds since the splats began to fall, floor, height, drop (E90)
    float4 fall;          // longest delay, seconds of one fall (0: all in place), share of the height in the delay, smallest size
};

struct SplatRecord {
    float4 centerRadiusOpacity; // center px (x, y), half length px, opacity
    float4 conic;               // a, b, c, half width px
    float4 color;               // rgb (or 1 / depth and its slope), angle of the long axis
};

struct SortParams {
    uint count;
    uint shift;
    uint blockCount;
    uint pad;
};

constant float SH_C0 = 0.28209479f;
constant float SH_C1 = 0.48860251f;
constant float SH_C2[5] = { 1.0925484f, -1.0925484f, 0.31539157f, -1.0925484f, 0.5462742f };
constant float SH_C3[7] = { -0.5900436f, 2.8906114f, -0.4570458f, 0.37317633f, -0.4570458f, 1.4453057f, -0.5900436f };

static float3 load3h(device const half* p, uint i) {
    return float3(float(p[i * 3]), float(p[i * 3 + 1]), float(p[i * 3 + 2]));
}

// R2 packing (PackedSplats.swift): smallest three in 10 bits each, the
// largest component's index in the top two bits.
static float4 unpackSmallestThree(uint comp) {
    uint largest = comp >> 30;
    float4 q = float4(0.0f);
    float sumSquares = 0.0f;
    for (int i = 3; i >= 0; --i) {
        if (uint(i) == largest) continue;
        uint magnitude = comp & 511u;
        bool negative = ((comp >> 9) & 1u) == 1u;
        comp >>= 10;
        float v = 0.70710678f * float(magnitude) / 511.0f;
        q[i] = negative ? -v : v;
        sumSquares += v * v;
    }
    q[largest] = sqrt(max(0.0f, 1.0f - sumSquares));
    return q;
}

static float3 shColor(float3 dc, device const half* rest, uint i, uint degree, uint restCount, float3 dir) {
    float3 result = SH_C0 * dc + 0.5f;
    if (degree > 0) {
        device const half* sh = rest + i * restCount * 3;
        float x = dir.x, y = dir.y, z = dir.z;
        result += -SH_C1 * y * load3h(sh, 0) + SH_C1 * z * load3h(sh, 1) - SH_C1 * x * load3h(sh, 2);
        if (degree > 1) {
            float xx = x * x, yy = y * y, zz = z * z;
            result += SH_C2[0] * x * y * load3h(sh, 3) + SH_C2[1] * y * z * load3h(sh, 4)
                + SH_C2[2] * (2.0f * zz - xx - yy) * load3h(sh, 5) + SH_C2[3] * x * z * load3h(sh, 6)
                + SH_C2[4] * (xx - yy) * load3h(sh, 7);
            if (degree > 2) {
                result += SH_C3[0] * y * (3.0f * xx - yy) * load3h(sh, 8)
                    + SH_C3[1] * x * y * z * load3h(sh, 9)
                    + SH_C3[2] * y * (4.0f * zz - xx - yy) * load3h(sh, 10)
                    + SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * load3h(sh, 11)
                    + SH_C3[4] * x * (4.0f * zz - xx - yy) * load3h(sh, 12)
                    + SH_C3[5] * z * (xx - yy) * load3h(sh, 13)
                    + SH_C3[6] * x * (xx - 3.0f * yy) * load3h(sh, 14);
            }
        }
    }
    return max(result, 0.0f);
}

// Same as SplatEntrance.state: lift, share of the size, share of the opacity.
static float3 entranceState(constant Uniforms& u, float y, uint i) {
    uint h = i * 2654435761u;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    float share = clamp((y - u.entrance.y) / u.entrance.z, 0.0f, 1.0f);
    float delay = u.fall.x * (u.fall.z * share + (1.0f - u.fall.z) * float(h >> 8) / 16777216.0f);
    float t = clamp((u.entrance.x - delay) / u.fall.y, 0.0f, 1.0f);
    return float3(u.entrance.w * (1.0f - t * t), u.fall.w + (1.0f - u.fall.w) * t * t * t, min(1.0f, 5.0f * t));
}

kernel void splat_preprocess(device const uint* core [[buffer(0)]],  // 8 words per splat (R2)
                             device const half* shRest [[buffer(5)]],
                             constant Uniforms& u [[buffer(6)]],
                             device SplatRecord* records [[buffer(7)]],
                             device uint* keys [[buffer(8)]],
                             device uint* values [[buffer(9)]],
                             device const uint* ranges [[buffer(10)]],
                             constant uint& rangeCount [[buffer(11)]],
                             device float4* planes [[buffer(12)]],  // only with + 512
                             uint slot [[thread_position_in_grid]]) {
    uint count = u.sizes.z;
    if (slot >= count) return;
    values[slot] = slot;
    keys[slot] = 0xFFFFFFFFu;
    records[slot].centerRadiusOpacity = float4(0.0f);

    // Visible chunks (R3): slot -> splat through the range table of
    // (first slot, first splat) pairs; same search as SplatChunks.source.
    uint i = slot;
    if (rangeCount > 0) {
        uint lo = 0, hi = rangeCount - 1;
        while (lo < hi) {
            uint mid = (lo + hi + 1) / 2;
            if (ranges[mid * 2] <= slot) lo = mid; else hi = mid - 1;
        }
        i = ranges[lo * 2 + 1] + slot - ranges[lo * 2];
    }

    uint o = i * 8;
    float3 world = float3(as_type<float>(core[o]), as_type<float>(core[o + 1]), as_type<float>(core[o + 2]));
    half2 scaleXY = as_type<half2>(core[o + 4]);
    half2 scaleZOpacity = as_type<half2>(core[o + 5]);
    half2 dcRG = as_type<half2>(core[o + 6]);
    half2 dcB = as_type<half2>(core[o + 7]);
    float3 falling = float3(0.0f, 1.0f, 1.0f);
    if (u.fall.y > 0.0f) {
        falling = entranceState(u, world.y, i);
        world.y += falling.x;
    }
    float3 t = (u.view * float4(world, 1.0f)).xyz;
    float depth = -t.z;
    if (!(depth > u.cameraNear.w)) return;

    float fx = u.intrinsics.x, fy = u.intrinsics.y;
    float width = float(u.sizes.x), height = float(u.sizes.y);
    // CameraIntrinsics.guardSlope
    float limX = 1.3f * max(u.intrinsics.z, width - u.intrinsics.z) / fx;
    float limY = 1.3f * max(u.intrinsics.w, height - u.intrinsics.w) / fy;
    float tx = clamp(t.x / depth, -limX, limX) * depth;
    float ty = clamp(t.y / depth, -limY, limY) * depth;

    // Σ = R S Sᵀ Rᵀ (quaternion stored x, y, z, w).
    float4 q = unpackSmallestThree(core[o + 3]);
    float x = q.x, y = q.y, z = q.z, w = q.w;
    // Column-major constructor: arguments are columns.
    float3x3 R = float3x3(
        float3(1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y + w * z), 2.0f * (x * z - w * y)),
        float3(2.0f * (x * y - w * z), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z + w * x)),
        float3(2.0f * (x * z + w * y), 2.0f * (y * z - w * x), 1.0f - 2.0f * (x * x + y * y)));
    float3 s = exp(float3(float(scaleXY.x), float(scaleXY.y), float(scaleZOpacity.x))) * falling.y;
    float3x3 M = R * float3x3(float3(s.x, 0, 0), float3(0, s.y, 0), float3(0, 0, s.z));
    float3x3 sigma = M * transpose(M);

    float3x3 W = float3x3(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
    // Rows of J: (fx/d, 0, fx tx/d²) and (0, -fy/d, -fy ty/d²); as columns of a 3x3 with a zero third row.
    float d2 = depth * depth;
    float3x3 J = float3x3(float3(fx / depth, 0.0f, 0.0f),
                          float3(0.0f, -fy / depth, 0.0f),
                          float3(fx * tx / d2, -fy * ty / d2, 0.0f));
    float3x3 T = J * W;
    float3x3 cov = T * sigma * transpose(T);
    float a = cov[0][0] + 0.3f, b = cov[1][0], c = cov[1][1] + 0.3f;

    float det = a * c - b * b;
    if (!(det > 0.0f)) return;
    float mid = 0.5f * (a + c);
    float lambda = mid + sqrt(max(0.1f, mid * mid - det));
    float radius = ceil(3.0f * sqrt(lambda));
    float2 center = float2(fx * t.x / depth + u.intrinsics.z, -fy * t.y / depth + u.intrinsics.w);
    if (center.x + radius < 0.0f || center.y + radius < 0.0f || center.x - radius > width || center.y - radius > height) return;

    float opacity = falling.z / (1.0f + exp(-float(scaleZOpacity.y)));
    float3 dir = normalize(world - u.cameraNear.xyz);
    uint degree = u.sizes.w & 255u;
    uint restCount = (degree + 1) * (degree + 1) - 1;
    float3 plane = float3(0.0f);
    if ((u.sizes.w & (256u | 512u)) != 0) {
        // The splat as a small plane: 1 / depth is linear in the picture
        // (same as SplatPlane.inverseDepth).
        plane.x = 1.0f / depth;
        float small = min(s.x, min(s.y, s.z)), large = max(s.x, max(s.y, s.z));
        float3 n = W * (small == s.x ? R[0] : (small == s.y ? R[1] : R[2]));
        float3 ray = t / depth;
        float facing = dot(n, ray);
        if (abs(facing) > 0.2f * length(ray) && small < 0.5f * (s.x + s.y + s.z - small - large)) {
            plane.y = n.x / fx / facing / depth;
            plane.z = -n.y / fy / facing / depth;
        }
    }
    if ((u.sizes.w & 512u) != 0) planes[slot] = float4(plane, 0.0f);
    float3 color = plane;
    if ((u.sizes.w & 256u) == 0) {
        color = shColor(float3(float(dcRG.x), float(dcRG.y), float(dcB.x)), shRest, i, degree, restCount, dir);
    }

    // The quad is turned along the ellipse and ends where the splat falls
    // below 1/255 (E70): most splats are thin, and a square around them
    // is mostly empty pixels that still cost fill rate.
    float reach = opacity * 255.0f > 1.0f ? sqrt(2.0f * log(opacity * 255.0f)) : 0.0f;
    if (reach == 0.0f) return;
    float major = mid + sqrt(max(0.0f, mid * mid - det));
    float angle = abs(b) + abs(a - c) > 1e-6f ? 0.5f * atan2(2.0f * b, a - c) : 0.0f;

    records[slot].centerRadiusOpacity = float4(center, reach * sqrt(major) + 0.5f, opacity);
    records[slot].conic = float4(c / det, -b / det, a / det, reach * sqrt(det / major) + 0.5f);
    records[slot].color = float4(color, angle);
    keys[slot] = ~as_type<uint>(depth); // far first
}

kernel void radix_histogram(device const uint* keys [[buffer(0)]],
                            device uint* histogram [[buffer(1)]],
                            constant SortParams& p [[buffer(2)]],
                            uint gid [[thread_position_in_grid]],
                            uint lid [[thread_position_in_threadgroup]],
                            uint block [[threadgroup_position_in_grid]]) {
    threadgroup atomic_uint local[256];
    atomic_store_explicit(&local[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid < p.count) {
        uint digit = (keys[gid] >> p.shift) & 255u;
        atomic_fetch_add_explicit(&local[digit], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    histogram[lid * p.blockCount + block] = atomic_load_explicit(&local[lid], memory_order_relaxed);
}

// Exclusive scan over all 256 * blockCount counters in one threadgroup:
// every thread sums a contiguous chunk, the chunk sums are scanned
// (Hillis-Steele), then each thread writes its chunk. Simple, not fast.
kernel void radix_scan(device uint* histogram [[buffer(0)]],
                       constant uint& total [[buffer(1)]],
                       uint tid [[thread_position_in_threadgroup]],
                       uint threads [[threads_per_threadgroup]]) {
    threadgroup uint sums[1024];
    uint chunk = (total + threads - 1) / threads;
    uint begin = min(tid * chunk, total);
    uint end = min(begin + chunk, total);
    uint s = 0;
    for (uint i = begin; i < end; ++i) s += histogram[i];
    sums[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = 1; offset < threads; offset <<= 1) {
        uint v = tid >= offset ? sums[tid - offset] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sums[tid] += v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint running = tid > 0 ? sums[tid - 1] : 0u;
    for (uint i = begin; i < end; ++i) {
        uint v = histogram[i];
        histogram[i] = running;
        running += v;
    }
}

kernel void radix_scatter(device const uint* keysIn [[buffer(0)]],
                          device const uint* valuesIn [[buffer(1)]],
                          device uint* keysOut [[buffer(2)]],
                          device uint* valuesOut [[buffer(3)]],
                          device const uint* offsets [[buffer(4)]],
                          constant SortParams& p [[buffer(5)]],
                          uint gid [[thread_position_in_grid]],
                          uint lid [[thread_position_in_threadgroup]],
                          uint block [[threadgroup_position_in_grid]]) {
    threadgroup uint digits[256];
    bool valid = gid < p.count;
    uint key = valid ? keysIn[gid] : 0u;
    uint digit = valid ? ((key >> p.shift) & 255u) : 256u;
    digits[lid] = digit;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!valid) return;
    uint rank = 0;
    for (uint i = 0; i < lid; ++i) rank += digits[i] == digit ? 1u : 0u;
    uint destination = offsets[digit * p.blockCount + block] + rank;
    keysOut[destination] = key;
    valuesOut[destination] = valuesIn[gid];
}

struct SplatVertexOut {
    float4 position [[position]];
    float2 offset;   // pixels from the splat center
    float4 conic;
    float4 color;    // rgb, opacity
};

static SplatVertexOut splatCorner(uint vid, SplatRecord r, float2 viewport) {
    float2 corner = float2(float(vid & 1u), float((vid >> 1) & 1u)) * 2.0f - 1.0f;
    float2 axis = float2(cos(r.color.w), sin(r.color.w));
    float2 along = corner.x * r.centerRadiusOpacity.z * axis;
    float2 across = corner.y * r.conic.w * float2(-axis.y, axis.x);
    float2 offset = along + across;
    float2 pixel = r.centerRadiusOpacity.xy + offset;
    SplatVertexOut out;
    out.position = float4(pixel.x / viewport.x * 2.0f - 1.0f, 1.0f - pixel.y / viewport.y * 2.0f, 0.0f, 1.0f);
    out.offset = offset;
    out.conic = r.conic;
    out.color = float4(r.color.rgb, r.centerRadiusOpacity.w);
    return out;
}

vertex SplatVertexOut splat_vertex(uint vid [[vertex_id]],
                                   uint instance [[instance_id]],
                                   device const SplatRecord* records [[buffer(0)]],
                                   device const uint* order [[buffer(1)]],
                                   constant float2& viewport [[buffer(2)]]) {
    return splatCorner(vid, records[order[instance]], viewport);
}

fragment float4 splat_fragment(SplatVertexOut in [[stage_in]]) {
    float2 d = in.offset;
    float power = -0.5f * (in.conic.x * d.x * d.x + in.conic.z * d.y * d.y) - in.conic.y * d.x * d.y;
    if (power > 0.0f) discard_fragment();
    float alpha = min(0.99f, in.color.a * exp(power));
    if (alpha < 1.0f / 255.0f) discard_fragment();
    return float4(in.color.rgb * alpha, alpha); // premultiplied
}

// Surface of the splats for the mesh export (E75): mean of 1 / depth in x,
// opacity in the alpha channel.
fragment float4 splat_depth(SplatVertexOut in [[stage_in]]) {
    float2 d = in.offset;
    float power = -0.5f * (in.conic.x * d.x * d.x + in.conic.z * d.y * d.y) - in.conic.y * d.x * d.y;
    if (power > 0.0f) discard_fragment();
    float alpha = min(0.99f, in.color.a * exp(power));
    if (alpha < 1.0f / 255.0f) discard_fragment();
    return float4(alpha * max(0.0f, in.color.x + in.color.y * d.x + in.color.z * d.y), 0.0f, 0.0f, alpha);
}

// Overdraw view (E72): counts the shaded layers per pixel (additive target),
// then colors them on a logarithmic scale. Every fragment of a quad counts,
// also those that end up transparent: they cost the same.
fragment float4 splat_count(SplatVertexOut in [[stage_in]]) {
    return float4(1.0f, 0.0f, 0.0f, 0.0f);
}

struct FullscreenOut {
    float4 position [[position]];
};

vertex FullscreenOut fullscreen_vertex(uint vid [[vertex_id]]) {
    FullscreenOut out;
    out.position = float4(vid == 1u ? 3.0f : -1.0f, vid == 2u ? 3.0f : -1.0f, 0.0f, 1.0f);
    return out;
}

// Same stops as HeatScale.overdraw: rgb and the number of layers.
constant float4 OVERDRAW_STOPS[6] = {
    float4(0.02f, 0.02f, 0.10f, 1.0f), float4(0.05f, 0.25f, 0.95f, 8.0f), float4(0.00f, 0.75f, 0.80f, 24.0f),
    float4(0.20f, 0.80f, 0.25f, 64.0f), float4(0.98f, 0.80f, 0.10f, 128.0f), float4(0.90f, 0.12f, 0.10f, 256.0f)
};

fragment float4 overdraw_color(FullscreenOut in [[stage_in]], texture2d<float> counts [[texture(0)]]) {
    float n = max(1.0f, counts.read(uint2(in.position.xy)).x);
    float4 low = OVERDRAW_STOPS[0];
    float3 color = low.rgb;
    for (int i = 1; i < 6; ++i) {
        float4 high = OVERDRAW_STOPS[i];
        if (n >= low.w) color = mix(low.rgb, high.rgb, saturate(log2(n / low.w) / log2(high.w / low.w)));
        low = high;
    }
    return float4(color, 1.0f);
}

// Photo detail (E92): the splats are drawn together with their surface, then
// a triangle over the whole picture adds what the photos show beyond them.
struct SplatSurfaceOut {
    float4 position [[position]];
    float2 offset;
    float4 conic;
    float4 color;
    float3 plane [[flat]]; // 1 / depth at the center and its slope per pixel
};

struct SplatSurfaceTargets {
    float4 color [[color(0)]];
    float4 surface [[color(1)]]; // mean of 1 / depth in x, opacity in the alpha channel
};

vertex SplatSurfaceOut splat_surface_vertex(uint vid [[vertex_id]],
                                            uint instance [[instance_id]],
                                            device const SplatRecord* records [[buffer(0)]],
                                            device const uint* order [[buffer(1)]],
                                            constant float2& viewport [[buffer(2)]],
                                            device const float4* planes [[buffer(3)]]) {
    SplatVertexOut v = splatCorner(vid, records[order[instance]], viewport);
    SplatSurfaceOut out;
    out.position = v.position;
    out.offset = v.offset;
    out.conic = v.conic;
    out.color = v.color;
    out.plane = planes[order[instance]].xyz;
    return out;
}

fragment SplatSurfaceTargets splat_surface_fragment(SplatSurfaceOut in [[stage_in]]) {
    float2 d = in.offset;
    float power = -0.5f * (in.conic.x * d.x * d.x + in.conic.z * d.y * d.y) - in.conic.y * d.x * d.y;
    if (power > 0.0f) discard_fragment();
    float alpha = min(0.99f, in.color.a * exp(power));
    if (alpha < 1.0f / 255.0f) discard_fragment();
    SplatSurfaceTargets out;
    out.color = float4(in.color.rgb * alpha, alpha);
    out.surface = float4(alpha * max(0.0f, in.plane.x + in.plane.y * d.x + in.plane.z * d.y), 0.0f, 0.0f, alpha);
    return out;
}

// PhotoDetailUniforms and PhotoDetailView in PhotoDetails.swift.
struct PhotoDetailUniforms {
    float4x4 pose;      // camera -> world
    float4 intrinsics;  // fx, fy, cx, cy
    float4 limits;      // 1 / angle^2, tolerance, slack (m), border
    float4 more;        // weight for the full detail, number of photos, bias and last of the levels
};

struct PhotoDetailView {
    float4x4 view;      // world -> camera
    float4 lens;        // fx, fy, cx, cy in shares of the width and height
    float4 center;      // place of the camera, trust
    float4 more;        // share while fading, layer, height / width, fx in pixels
};

// Same as PhotoDetails.compose. Reads the picture and the surface where they
// were just drawn, in the tile memory.
fragment float4 photo_detail(FullscreenOut in [[stage_in]],
                             float4 picture [[color(0)]],
                             float4 surface [[color(1)]],
                             constant PhotoDetailUniforms& u [[buffer(0)]],
                             constant PhotoDetailView* photos [[buffer(1)]],
                             texture2d_array<float> luma [[texture(0)]],
                             texture2d_array<float> chroma [[texture(1)]],
                             texture2d_array<float> depths [[texture(2)]]) {
    constexpr sampler between(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
    if (surface.w <= 0.5f || !(surface.x > 0.0f)) return picture;
    float z = surface.w / surface.x;
    float4 local = float4((in.position.x - u.intrinsics.z) / u.intrinsics.x * z, -(in.position.y - u.intrinsics.w) / u.intrinsics.y * z, -z, 1.0f);
    float3 place = (u.pose * local).xyz;
    float3 a = place - u.pose[3].xyz;
    float la = length(a);
    float2 size = float2(float(depths.get_width()), float(depths.get_height()));
    float3 sum = float3(0.0f);
    float total = 0.0f, best = 0.0f;
    int count = int(u.more.y);
    for (int i = 0; i < count; ++i) {
        PhotoDetailView p = photos[i];
        float3 q = (p.view * float4(place, 1.0f)).xyz;
        float d = -q.z;
        if (!(d > 0.05f)) continue;
        float2 uv = float2(p.lens.x * q.x / d + p.lens.z, p.lens.w - p.lens.y * q.y / d);
        float inside = min(min(uv.x, 1.0f - uv.x), min(uv.y, 1.0f - uv.y) * p.more.z);
        if (!(inside > 0.0f)) continue;
        uint layer = uint(p.more.y);
        float there = depths.read(uint2(uv * size), layer).x;
        float off = abs(there - d) / (u.limits.y * d + u.limits.z);
        if (!(there > 0.0f) || off >= 2.0f) continue;
        float3 b = place - p.center.xyz;
        float lb = length(b);
        float turn = 2.0f * (1.0f - min(1.0f, dot(a, b) / (la * lb)));
        float weight = exp(-turn * u.limits.x - off * off) * min(1.0f, la / lb) * p.center.w * min(1.0f, inside / u.limits.w);
        best = max(best, weight * p.more.x);
        float part = p.more.x * weight * weight;
        float fine = clamp(log2(p.more.w * z / (d * u.intrinsics.x)) - u.more.z, 0.0f, u.more.w);
        float y = luma.sample(between, uv, layer, level(fine)).x;
        float2 c = chroma.sample(between, uv, layer, level(fine)).xy;
        total += part;
        sum += part * float3(y, c.x, c.y);
    }
    if (total <= 1e-7f) return picture;
    float3 c = (sum / total - 128.0f / 255.0f) * min(1.0f, best / u.more.x); // Y, Co, Cg
    float t = c.x - c.z;
    return float4(picture.xyz + float3(t + c.y, c.x + c.z, t - c.y), picture.w);
}
