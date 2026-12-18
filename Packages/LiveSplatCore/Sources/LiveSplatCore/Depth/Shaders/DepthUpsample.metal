// Joint bilateral depth upsampling, one thread per output pixel.
// Same math as DepthUpsampler.swift (the CPU reference and test oracle):
// joint bilateral weights, edge-preserving sample selection, weighted
// linear fit centered on the weighted mean.
#include <metal_stdlib>
using namespace metal;

struct UpsampleParams {
    uint2 lowSize;        // LiDAR depth size
    uint2 outSize;        // guide / output size
    int radius;           // window radius in low-res pixels (max 4)
    float invSpatial;     // 1 / (2 sigma_s^2)
    float invRange;       // 1 / (2 sigma_r^2)
    float edgeRelative;
    float edgeAbsolute;
    float minWeight;
    float maxDepth;
    uint hasConfidence;
    float4 confidenceWeights; // low, medium, high, unused
};

kernel void depth_upsample(device const float *lowDepth [[buffer(0)]],
                           device const uchar *confidence [[buffer(1)]],
                           device const float *guide [[buffer(2)]],
                           constant UpsampleParams &p [[buffer(3)]],
                           device float *out [[buffer(4)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.outSize.x || gid.y >= p.outSize.y) return;
    const float sx = float(p.lowSize.x) / float(p.outSize.x);
    const float sy = float(p.lowSize.y) / float(p.outSize.y);
    const float lx = (float(gid.x) + 0.5f) * sx - 0.5f;
    const float ly = (float(gid.y) + 0.5f) * sy - 0.5f;
    const int x0 = int(floor(lx)) - p.radius + 1;
    const int y0 = int(floor(ly)) - p.radius + 1;
    const int window = 2 * p.radius;
    const float g = guide[gid.y * p.outSize.x + gid.x];

    float depths[64];
    float weights[64];
    float supports[64];
    float2 positions[64];
    int count = 0;
    int best = -1;
    float bestWeight = 0.0f;
    for (int j = 0; j < window; ++j) {
        const int qy = y0 + j;
        if (qy < 0 || qy >= int(p.lowSize.y)) continue;
        for (int i = 0; i < window; ++i) {
            const int qx = x0 + i;
            if (qx < 0 || qx >= int(p.lowSize.x)) continue;
            const uint q = uint(qy) * p.lowSize.x + uint(qx);
            const float d = lowDepth[q];
            if (!isfinite(d) || d <= 0.0f || d > p.maxDepth) continue;
            const float c = p.hasConfidence ? p.confidenceWeights[min(uint(confidence[q]), 2u)] : 1.0f;
            if (c <= 0.0f) continue;
            const float dx = float(qx) - lx;
            const float dy = float(qy) - ly;
            const int gx = clamp(int((float(qx) + 0.5f) / sx), 0, int(p.outSize.x) - 1);
            const int gy = clamp(int((float(qy) + 0.5f) / sy), 0, int(p.outSize.y) - 1);
            const float dg = g - guide[uint(gy) * p.outSize.x + uint(gx)];
            const float support = c * exp(-(dx * dx + dy * dy) * p.invSpatial);
            const float w = support * (exp(-dg * dg * p.invRange) + 1e-4f); // rangeFloor
            depths[count] = d;
            weights[count] = w;
            supports[count] = support;
            positions[count] = float2(qx, qy);
            if (w > bestWeight) { bestWeight = w; best = count; }
            ++count;
        }
    }
    float result = 0.0f;
    if (best >= 0) {
        const float reference = depths[best];
        const float tolerance = p.edgeRelative * reference + p.edgeAbsolute;
        const float2 r = positions[best];
        const float2 target = float2(lx, ly);
        bool included[64];
        float s0 = 0.0f, md = 0.0f, support = 0.0f, lowest = INFINITY, highest = 0.0f;
        float2 m = float2(0.0f);
        for (int k = 0; k < count; ++k) {
            const float spacing = length(positions[k] - r);
            included[k] = abs(depths[k] - reference) <= tolerance * (1.0f + spacing);
            if (!included[k]) continue;
            s0 += weights[k];
            m += weights[k] * (positions[k] - target);
            md += weights[k] * depths[k];
            support += supports[k];
            lowest = min(lowest, depths[k]);
            highest = max(highest, depths[k]);
        }
        if (support >= p.minWeight) {
            m /= s0;
            md /= s0;
            float cxx = 0.0f, cxy = 0.0f, cyy = 0.0f, cxd = 0.0f, cyd = 0.0f;
            for (int k = 0; k < count; ++k) {
                if (!included[k]) continue;
                const float2 dp = positions[k] - target - m;
                const float dd = depths[k] - md;
                cxx += weights[k] * dp.x * dp.x; cxy += weights[k] * dp.x * dp.y; cyy += weights[k] * dp.y * dp.y;
                cxd += weights[k] * dp.x * dd; cyd += weights[k] * dp.y * dd;
            }
            result = md;
            const float det = cxx * cyy - cxy * cxy;
            if (det > 1e-4f * cxx * cyy && det > 0.0f) {
                const float gx = (cyy * cxd - cxy * cyd) / det;
                const float gy = (cxx * cyd - cxy * cxd) / det;
                result = clamp(md - gx * m.x - gy * m.y, lowest - tolerance, highest + tolerance);
            }
        }
    }
    out[gid.y * p.outSize.x + gid.x] = result;
}
