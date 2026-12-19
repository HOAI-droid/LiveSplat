// Training kernels (M4), UNTESTED on hardware so far.
//
// Same math as the CPU reference (Trainer/DifferentiableRasterizer.swift,
// PhotometricLoss.swift, SplatTrainer.swift), which is their test oracle.
// The structure follows msplat and 3DGS: project, bin splats into 16 x 16
// tiles, sort by (tile, depth), rasterize front to back per pixel, loss,
// rasterize back to front per pixel with atomic float adds, chain rule per
// splat, fused Adam.
//
// Per (view, patch) render, driven by MetalSplatTrainer.swift:
//   train_project -> exclusive scan of tile counts (radix_scan of the renderer)
//   -> train_emit -> radix sort by depth (4 passes) -> train_gather
//   -> radix sort by tile (2 passes) -> train_ranges -> train_forward
//   -> loss_prepare, blur, ssim_terms, blur, ssim_combine
//   -> train_backward_pixels -> train_backward_project.
// Per step: train_adam per parameter group, train_normalize_rotations.

#include <metal_stdlib>
using namespace metal;

struct TrainUniforms {
    float4x4 view;        // world -> camera
    float4 intrinsics;    // fx, fy, cx, cy
    float4 cameraNear;    // camera position xyz, near
    uint4 sizes;          // width, height, splat count, SH degree
    uint4 patch;          // x0, y0, x1, y1 in pixels of the full image
    uint4 tiles;          // tilesX, tilesY, offset of the target image (in values), unused
    float4 background;    // rgb, loss scale (1 / patches per step)
    float4 loss;          // SSIM weight, unused x3
    float4 gain;          // T7 exposure: rendered' = gain * rendered + bias (rgb, unused)
    float4 bias;
};

// Record per splat (16 floats): center x, y, depth, radius, conic A, B, C,
// opacity, color rgb, color active rgb (1 where not clamped), visible, unused.
constant uint REC = 16;
constant uint TILE = 16;

constant float SH_C0 = 0.28209479f;
constant float SH_C1 = 0.48860251f;
constant float SH_C2[5] = { 1.0925484f, -1.0925484f, 0.31539157f, -1.0925484f, 0.5462742f };
constant float SH_C3[7] = { -0.5900436f, 2.8906114f, -0.4570458f, 0.37317633f, -0.4570458f, 1.4453057f, -0.5900436f };

static float3 ld3(device const float* p, uint i) {
    return float3(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
}

static float3 shColor(device const float* dc, device const float* rest, uint i, uint degree, float3 dir) {
    float3 result = SH_C0 * ld3(dc, i);
    if (degree > 0) {
        uint restCount = (degree + 1) * (degree + 1) - 1;
        device const float* sh = rest + i * restCount * 3;
        float x = dir.x, y = dir.y, z = dir.z;
        result += -SH_C1 * y * ld3(sh, 0) + SH_C1 * z * ld3(sh, 1) - SH_C1 * x * ld3(sh, 2);
        if (degree > 1) {
            float xx = x * x, yy = y * y, zz = z * z;
            result += SH_C2[0] * x * y * ld3(sh, 3) + SH_C2[1] * y * z * ld3(sh, 4)
                + SH_C2[2] * (2.0f * zz - xx - yy) * ld3(sh, 5) + SH_C2[3] * x * z * ld3(sh, 6)
                + SH_C2[4] * (xx - yy) * ld3(sh, 7);
            if (degree > 2) {
                result += SH_C3[0] * y * (3.0f * xx - yy) * ld3(sh, 8)
                    + SH_C3[1] * x * y * z * ld3(sh, 9)
                    + SH_C3[2] * y * (4.0f * zz - xx - yy) * ld3(sh, 10)
                    + SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * ld3(sh, 11)
                    + SH_C3[4] * x * (4.0f * zz - xx - yy) * ld3(sh, 12)
                    + SH_C3[5] * z * (xx - yy) * ld3(sh, 13)
                    + SH_C3[6] * x * (xx - 3.0f * yy) * ld3(sh, 14);
            }
        }
    }
    return max(result + 0.5f, 0.0f);
}

/// Rotation matrix rows from the stored quaternion (x, y, z, w), not normalized.
static void rotationRows(float4 q, thread float3& r0, thread float3& r1, thread float3& r2) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    r0 = float3(1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y - w * z), 2.0f * (x * z + w * y));
    r1 = float3(2.0f * (x * y + w * z), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z - w * x));
    r2 = float3(2.0f * (x * z - w * y), 2.0f * (y * z + w * x), 1.0f - 2.0f * (x * x + y * y));
}

/// Symmetric 3x3 as (xx, xy, xz, yy, yz, zz).
struct Sym3 { float xx, xy, xz, yy, yz, zz; };

static float3 symMul(Sym3 s, float3 v) {
    return float3(s.xx * v.x + s.xy * v.y + s.xz * v.z,
                  s.xy * v.x + s.yy * v.y + s.yz * v.z,
                  s.xz * v.x + s.yz * v.y + s.zz * v.z);
}

static Sym3 covariance(float4 q, float3 s) {
    float3 r0, r1, r2;
    rotationRows(q, r0, r1, r2);
    float3 m0 = r0 * s, m1 = r1 * s, m2 = r2 * s;
    return Sym3{ dot(m0, m0), dot(m0, m1), dot(m0, m2), dot(m1, m1), dot(m1, m2), dot(m2, m2) };
}

static int clampTile(float v, int limit) {
    return min(limit, max(0, int(v)));
}

/// Tiles of the splat inside the patch's tiles: (x0, y0, x1, y1).
static int4 splatTiles(float2 center, float radius, constant TrainUniforms& u) {
    float s = float(TILE);
    int tilesX = int(u.tiles.x), tilesY = int(u.tiles.y);
    int x0 = clampTile((center.x - radius) / s, tilesX), y0 = clampTile((center.y - radius) / s, tilesY);
    int x1 = clampTile((center.x + radius + s - 1.0f) / s, tilesX), y1 = clampTile((center.y + radius + s - 1.0f) / s, tilesY);
    int px0 = int(u.patch.x / TILE), py0 = int(u.patch.y / TILE);
    int px1 = int((u.patch.z + TILE - 1) / TILE), py1 = int((u.patch.w + TILE - 1) / TILE);
    return int4(max(x0, px0), max(y0, py0), min(x1, px1), min(y1, py1));
}

// MARK: Projection

kernel void train_project(device const float* positions [[buffer(0)]],
                          device const float* logScales [[buffer(1)]],
                          device const float* rotations [[buffer(2)]],
                          device const float* logits [[buffer(3)]],
                          device const float* shDC [[buffer(4)]],
                          device const float* shRest [[buffer(5)]],
                          constant TrainUniforms& u [[buffer(6)]],
                          device float* records [[buffer(7)]],
                          device uint* counts [[buffer(8)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= u.sizes.z) return;
    device float* r = records + i * REC;
    r[14] = 0.0f;
    counts[i] = 0;

    float3 p = ld3(positions, i);
    float3 t = (u.view * float4(p, 1.0f)).xyz;
    float d = -t.z;
    if (!(d > u.cameraNear.w)) return;
    float fx = u.intrinsics.x, fy = u.intrinsics.y;
    float limX = 1.3f * float(u.sizes.x) * 0.5f / fx;
    float limY = 1.3f * float(u.sizes.y) * 0.5f / fy;
    float tx = clamp(t.x / d, -limX, limX) * d;
    float ty = clamp(t.y / d, -limY, limY) * d;
    float j00 = fx / d, j02 = fx * tx / (d * d);
    float j11 = -fy / d, j12 = -fy * ty / (d * d);
    // Rows of the view rotation W.
    float3 w0 = float3(u.view[0].x, u.view[1].x, u.view[2].x);
    float3 w1 = float3(u.view[0].y, u.view[1].y, u.view[2].y);
    float3 w2 = float3(u.view[0].z, u.view[1].z, u.view[2].z);
    float3 t0 = j00 * w0 + j02 * w2;
    float3 t1 = j11 * w1 + j12 * w2;
    float4 q = float4(rotations[i * 4], rotations[i * 4 + 1], rotations[i * 4 + 2], rotations[i * 4 + 3]);
    Sym3 sigma = covariance(q, exp(ld3(logScales, i)));
    float3 s0 = symMul(sigma, t0), s1 = symMul(sigma, t1);
    float a = dot(t0, s0) + 0.3f, b = dot(t0, s1), c = dot(t1, s1) + 0.3f;
    float det = a * c - b * b;
    if (!(det > 0.0f)) return;
    float mid = 0.5f * (a + c);
    float lambda = mid + sqrt(max(0.1f, mid * mid - det));
    float radius = ceil(3.0f * sqrt(lambda));
    float2 center = float2(fx * t.x / d + u.intrinsics.z, -fy * t.y / d + u.intrinsics.w);
    float3 dir = p - u.cameraNear.xyz;
    float len = length(dir);
    if (len > 0.0f) dir /= len;
    float3 color = shColor(shDC, shRest, i, u.sizes.w, dir);

    r[0] = center.x; r[1] = center.y; r[2] = d; r[3] = radius;
    r[4] = c / det; r[5] = -b / det; r[6] = a / det;
    r[7] = 1.0f / (1.0f + exp(-logits[i]));
    r[8] = color.x; r[9] = color.y; r[10] = color.z;
    r[11] = color.x > 0.0f ? 1.0f : 0.0f;
    r[12] = color.y > 0.0f ? 1.0f : 0.0f;
    r[13] = color.z > 0.0f ? 1.0f : 0.0f;
    r[14] = 1.0f;
    int4 rect = splatTiles(center, radius, u);
    if (rect.x < rect.z && rect.y < rect.w) counts[i] = uint((rect.z - rect.x) * (rect.w - rect.y));
}

// MARK: Binning

/// One (depth, tile, splat) entry per touched tile, in splat order.
kernel void train_emit(device const float* records [[buffer(0)]],
                       device const uint* offsets [[buffer(1)]],
                       device uint* depthKeys [[buffer(2)]],
                       device uint* pairIndex [[buffer(3)]],
                       device uint* pairTile [[buffer(4)]],
                       device uint* pairSplat [[buffer(5)]],
                       constant TrainUniforms& u [[buffer(6)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= u.sizes.z) return;
    device const float* r = records + i * REC;
    if (r[14] == 0.0f) return;
    int4 rect = splatTiles(float2(r[0], r[1]), r[3], u);
    uint o = offsets[i];
    uint key = as_type<uint>(r[2]); // positive floats sort like their bits
    for (int ty = rect.y; ty < rect.w; ++ty) {
        for (int tx = rect.x; tx < rect.z; ++tx) {
            depthKeys[o] = key;
            pairIndex[o] = o;
            pairTile[o] = uint(ty) * u.tiles.x + uint(tx);
            pairSplat[o] = i;
            ++o;
        }
    }
}

/// After the stable sort by depth: tile keys and splats in that order.
kernel void train_gather(device const uint* order [[buffer(0)]],
                         device const uint* pairTile [[buffer(1)]],
                         device const uint* pairSplat [[buffer(2)]],
                         device uint* tileKeys [[buffer(3)]],
                         device uint* splats [[buffer(4)]],
                         constant uint& count [[buffer(5)]],
                         uint k [[thread_position_in_grid]]) {
    if (k >= count) return;
    uint j = order[k];
    tileKeys[k] = pairTile[j];
    splats[k] = pairSplat[j];
}

/// Range [start, end) per tile of the list sorted by (tile, depth, splat).
/// Start and end of one tile come from different threads, so they are
/// written as separate 32-bit words: a store to one component of a uint2
/// may write the whole vector and undo the other thread's store.
kernel void train_ranges(device const uint* tileKeys [[buffer(0)]],
                         device uint* ranges [[buffer(1)]],
                         constant uint& count [[buffer(2)]],
                         uint k [[thread_position_in_grid]]) {
    if (k >= count) return;
    uint tile = tileKeys[k];
    if (k == 0 || tileKeys[k - 1] != tile) ranges[tile * 2] = k;
    if (k == count - 1 || tileKeys[k + 1] != tile) ranges[tile * 2 + 1] = k + 1;
}

// MARK: Rasterization

kernel void train_forward(device const float* records [[buffer(0)]],
                          device const uint* splats [[buffer(1)]],
                          device const uint2* ranges [[buffer(2)]],
                          constant TrainUniforms& u [[buffer(3)]],
                          device float* image [[buffer(4)]],
                          device float* finalT [[buffer(5)]],
                          device uint* ends [[buffer(6)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint pw = u.patch.z - u.patch.x, ph = u.patch.w - u.patch.y;
    if (gid.x >= pw || gid.y >= ph) return;
    uint px = u.patch.x + gid.x, py = u.patch.y + gid.y;
    uint2 range = ranges[(py / TILE) * u.tiles.x + px / TILE];
    float2 pixel = float2(float(px) + 0.5f, float(py) + 0.5f);
    float transmittance = 1.0f;
    float3 color = float3(0.0f);
    uint last = range.x;
    for (uint k = range.x; k < range.y; ++k) {
        device const float* r = records + splats[k] * REC;
        float2 d = pixel - float2(r[0], r[1]);
        float power = -0.5f * (r[4] * d.x * d.x + r[6] * d.y * d.y) - r[5] * d.x * d.y;
        if (power > 0.0f) continue;
        float alpha = min(0.99f, r[7] * exp(power));
        if (alpha < 1.0f / 255.0f) continue;
        float next = transmittance * (1.0f - alpha);
        if (next < 0.0001f) break;
        color += float3(r[8], r[9], r[10]) * alpha * transmittance;
        transmittance = next;
        last = k + 1;
    }
    color += u.background.xyz * transmittance;
    uint o = gid.y * pw + gid.x;
    image[o * 3] = color.x;
    image[o * 3 + 1] = color.y;
    image[o * 3 + 2] = color.z;
    finalT[o] = transmittance;
    ends[o] = last;
}

// MARK: Loss (L1 + D-SSIM, gradient with respect to the rendered patch)

/// Planes per channel c: 5c + (x, y, x², y², xy); L1 part of the gradient.
kernel void loss_prepare(device const float* image [[buffer(0)]],
                         device const half* targets [[buffer(1)]],
                         constant TrainUniforms& u [[buffer(2)]],
                         device float* planes [[buffer(3)]],
                         device float* gradient [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint pw = u.patch.z - u.patch.x, ph = u.patch.w - u.patch.y;
    if (gid.x >= pw || gid.y >= ph) return;
    uint n = pw * ph, o = gid.y * pw + gid.x;
    uint t = u.tiles.z + ((u.patch.y + gid.y) * u.sizes.x + u.patch.x + gid.x) * 3;
    float l1Scale = (1.0f - u.loss.x) * u.background.w / float(n * 3);
    for (uint c = 0; c < 3; ++c) {
        float x = u.gain[c] * image[o * 3 + c] + u.bias[c], y = float(targets[t + c]);
        float diff = x - y;
        gradient[o * 3 + c] = diff > 0.0f ? l1Scale : (diff < 0.0f ? -l1Scale : 0.0f);
        planes[(c * 5 + 0) * n + o] = x;
        planes[(c * 5 + 1) * n + o] = y;
        planes[(c * 5 + 2) * n + o] = x * x;
        planes[(c * 5 + 3) * n + o] = y * y;
        planes[(c * 5 + 4) * n + o] = x * y;
    }
}

/// Separable 11-tap Gaussian, zero padding; gid.z is the plane.
kernel void blur_h(device const float* input [[buffer(0)]],
                   device float* output [[buffer(1)]],
                   constant float* weights [[buffer(2)]],
                   constant uint2& size [[buffer(3)]],
                   uint3 gid [[thread_position_in_grid]]) {
    int w = int(size.x), h = int(size.y);
    if (int(gid.x) >= w || int(gid.y) >= h) return;
    int x = int(gid.x), y = int(gid.y);
    device const float* plane = input + gid.z * size.x * size.y;
    float s = 0.0f;
    for (int k = max(-5, -x); k <= min(5, w - 1 - x); ++k) s += weights[k + 5] * plane[y * w + x + k];
    output[gid.z * size.x * size.y + uint(y * w + x)] = s;
}

kernel void blur_v(device const float* input [[buffer(0)]],
                   device float* output [[buffer(1)]],
                   constant float* weights [[buffer(2)]],
                   constant uint2& size [[buffer(3)]],
                   uint3 gid [[thread_position_in_grid]]) {
    int w = int(size.x), h = int(size.y);
    if (int(gid.x) >= w || int(gid.y) >= h) return;
    int x = int(gid.x), y = int(gid.y);
    device const float* plane = input + gid.z * size.x * size.y;
    float s = 0.0f;
    for (int k = max(-5, -y); k <= min(5, h - 1 - y); ++k) s += weights[k + 5] * plane[(y + k) * w + x];
    output[gid.z * size.x * size.y + uint(y * w + x)] = s;
}

/// From blurred moments to the three maps whose blur gives the SSIM gradient:
/// per channel c, planes 3c + (dMu, dXX, dXY).
kernel void ssim_terms(device const float* moments [[buffer(0)]],
                       constant TrainUniforms& u [[buffer(1)]],
                       device float* terms [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint pw = u.patch.z - u.patch.x, ph = u.patch.w - u.patch.y;
    if (gid.x >= pw || gid.y >= ph) return;
    uint n = pw * ph, o = gid.y * pw + gid.x;
    const float c1 = 0.0001f, c2 = 0.0009f;
    float scale = -u.loss.x * u.background.w / float(n * 3);
    for (uint c = 0; c < 3; ++c) {
        float ux = moments[(c * 5 + 0) * n + o], uy = moments[(c * 5 + 1) * n + o];
        float sxx = moments[(c * 5 + 2) * n + o] - ux * ux;
        float syy = moments[(c * 5 + 3) * n + o] - uy * uy;
        float sxy = moments[(c * 5 + 4) * n + o] - ux * uy;
        float n1 = 2.0f * ux * uy + c1, n2 = 2.0f * sxy + c2;
        float d1 = ux * ux + uy * uy + c1, d2 = sxx + syy + c2;
        float s = n1 * n2 / (d1 * d2);
        float dsdMu = 2.0f * uy * n2 / (d1 * d2) - s * 2.0f * ux / d1;
        float dsdSxx = -s / d2;
        float dsdSxy = 2.0f * n1 / (d1 * d2);
        terms[(c * 3 + 0) * n + o] = (dsdMu - 2.0f * ux * dsdSxx - uy * dsdSxy) * scale;
        terms[(c * 3 + 1) * n + o] = dsdSxx * scale;
        terms[(c * 3 + 2) * n + o] = dsdSxy * scale;
    }
}

kernel void ssim_combine(device const float* blurredTerms [[buffer(0)]],
                         device const float* planes [[buffer(1)]],
                         constant TrainUniforms& u [[buffer(2)]],
                         device float* gradient [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint pw = u.patch.z - u.patch.x, ph = u.patch.w - u.patch.y;
    if (gid.x >= pw || gid.y >= ph) return;
    uint n = pw * ph, o = gid.y * pw + gid.x;
    for (uint c = 0; c < 3; ++c) {
        float x = planes[(c * 5 + 0) * n + o], y = planes[(c * 5 + 1) * n + o];
        gradient[o * 3 + c] += blurredTerms[(c * 3 + 0) * n + o] + 2.0f * x * blurredTerms[(c * 3 + 1) * n + o]
            + y * blurredTerms[(c * 3 + 2) * n + o];
    }
}

// MARK: Backward

/// Screen-space gradients per splat (9 floats): center xy, conic ABC,
/// opacity, color rgb.
kernel void train_backward_pixels(device const float* records [[buffer(0)]],
                                  device const uint* splats [[buffer(1)]],
                                  device const uint2* ranges [[buffer(2)]],
                                  constant TrainUniforms& u [[buffer(3)]],
                                  device const float* finalT [[buffer(4)]],
                                  device const uint* ends [[buffer(5)]],
                                  device const float* dLdImage [[buffer(6)]],
                                  device atomic_float* screen [[buffer(7)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    uint pw = u.patch.z - u.patch.x, ph = u.patch.w - u.patch.y;
    if (gid.x >= pw || gid.y >= ph) return;
    uint o = gid.y * pw + gid.x;
    float3 dC = float3(dLdImage[o * 3], dLdImage[o * 3 + 1], dLdImage[o * 3 + 2]);
    if (all(dC == 0.0f)) return;
    uint px = u.patch.x + gid.x, py = u.patch.y + gid.y;
    uint2 range = ranges[(py / TILE) * u.tiles.x + px / TILE];
    float2 pixel = float2(float(px) + 0.5f, float(py) + 0.5f);
    float transmittance = finalT[o];
    float3 behind = u.background.xyz * transmittance;
    for (int k = int(ends[o]) - 1; k >= int(range.x); --k) {
        uint index = splats[k];
        device const float* r = records + index * REC;
        float2 d = pixel - float2(r[0], r[1]);
        float power = -0.5f * (r[4] * d.x * d.x + r[6] * d.y * d.y) - r[5] * d.x * d.y;
        if (power > 0.0f) continue;
        float gaussian = exp(power);
        float raw = r[7] * gaussian;
        float alpha = min(0.99f, raw);
        if (alpha < 1.0f / 255.0f) continue;
        transmittance /= (1.0f - alpha);
        float weight = alpha * transmittance;
        float3 color = float3(r[8], r[9], r[10]);
        device atomic_float* g = screen + index * 9;
        atomic_fetch_add_explicit(&g[6], dC.x * weight, memory_order_relaxed);
        atomic_fetch_add_explicit(&g[7], dC.y * weight, memory_order_relaxed);
        atomic_fetch_add_explicit(&g[8], dC.z * weight, memory_order_relaxed);
        float dAlpha = dot(dC, color * transmittance - behind / (1.0f - alpha));
        behind += color * weight;
        if (!(raw < 0.99f)) continue;
        atomic_fetch_add_explicit(&g[5], dAlpha * gaussian, memory_order_relaxed);
        float dPower = dAlpha * alpha;
        atomic_fetch_add_explicit(&g[2], dPower * -0.5f * d.x * d.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&g[3], dPower * -d.x * d.y, memory_order_relaxed);
        atomic_fetch_add_explicit(&g[4], dPower * -0.5f * d.y * d.y, memory_order_relaxed);
        atomic_fetch_add_explicit(&g[0], dPower * (r[4] * d.x + r[5] * d.y), memory_order_relaxed);
        atomic_fetch_add_explicit(&g[1], dPower * (r[6] * d.y + r[5] * d.x), memory_order_relaxed);
    }
}

/// Chain rule to the parameters; adds to the step's gradients and clears the
/// splat's screen gradients for the next render.
kernel void train_backward_project(device const float* positions [[buffer(0)]],
                                   device const float* logScales [[buffer(1)]],
                                   device const float* rotations [[buffer(2)]],
                                   device const float* records [[buffer(3)]],
                                   device float* screen [[buffer(4)]],
                                   constant TrainUniforms& u [[buffer(5)]],
                                   device float* gPositions [[buffer(6)]],
                                   device float* gLogScales [[buffer(7)]],
                                   device float* gRotations [[buffer(8)]],
                                   device float* gLogits [[buffer(9)]],
                                   device float* gDC [[buffer(10)]],
                                   uint i [[thread_position_in_grid]]) {
    if (i >= u.sizes.z) return;
    device const float* r = records + i * REC;
    device float* sg = screen + i * 9;
    float2 gCenter = float2(sg[0], sg[1]);
    float3 gConic = float3(sg[2], sg[3], sg[4]);
    float gOpacity = sg[5];
    float3 gColor = float3(sg[6], sg[7], sg[8]);
    for (uint k = 0; k < 9; ++k) sg[k] = 0.0f;
    if (r[14] == 0.0f) return;
    if (all(gCenter == 0.0f) && all(gConic == 0.0f) && gOpacity == 0.0f && all(gColor == 0.0f)) return;

    float3 gd3 = gColor * float3(r[11], r[12], r[13]) * SH_C0;
    gDC[i * 3] += gd3.x; gDC[i * 3 + 1] += gd3.y; gDC[i * 3 + 2] += gd3.z;
    float opacity = r[7];
    gLogits[i] += gOpacity * opacity * (1.0f - opacity);

    float fx = u.intrinsics.x, fy = u.intrinsics.y;
    float limX = 1.3f * float(u.sizes.x) * 0.5f / fx;
    float limY = 1.3f * float(u.sizes.y) * 0.5f / fy;
    float3 w0 = float3(u.view[0].x, u.view[1].x, u.view[2].x);
    float3 w1 = float3(u.view[0].y, u.view[1].y, u.view[2].y);
    float3 w2 = float3(u.view[0].z, u.view[1].z, u.view[2].z);
    float3 t = (u.view * float4(ld3(positions, i), 1.0f)).xyz;
    float d = -t.z;
    float rx = t.x / d, ry = t.y / d;
    bool clampX = rx < -limX || rx > limX, clampY = ry < -limY || ry > limY;
    float tx = clamp(rx, -limX, limX) * d;
    float ty = clamp(ry, -limY, limY) * d;
    float j00 = fx / d, j02 = fx * tx / (d * d);
    float j11 = -fy / d, j12 = -fy * ty / (d * d);
    float3 t0 = j00 * w0 + j02 * w2;
    float3 t1 = j11 * w1 + j12 * w2;
    float4 q = float4(rotations[i * 4], rotations[i * 4 + 1], rotations[i * 4 + 2], rotations[i * 4 + 3]);
    float3 sc = exp(ld3(logScales, i));
    Sym3 sigma = covariance(q, sc);
    float3 s0 = symMul(sigma, t0), s1 = symMul(sigma, t1);
    float a = dot(t0, s0) + 0.3f, b = dot(t0, s1), c = dot(t1, s1) + 0.3f;
    float det = a * c - b * b;

    float qa = c / det, qb = -b / det, qc = a / det;
    float ga = gConic.x, gb = 0.5f * gConic.y, gc = gConic.z;
    float m00 = ga * qa + gb * qb, m01 = ga * qb + gb * qc;
    float m10 = gb * qa + gc * qb, m11 = gb * qb + gc * qc;
    float dA = -(qa * m00 + qb * m10);
    float dB = -(qa * m01 + qb * m11);
    float dCc = -(qb * m01 + qc * m11);
    float3 gT0 = 2.0f * (dA * s0 + dB * s1);
    float3 gT1 = 2.0f * (dB * s0 + dCc * s1);
    // dL/dSigma = dA t0 t0^T + dB (t0 t1^T + t1 t0^T) + dC t1 t1^T.
    Sym3 gS;
    gS.xx = dA * t0.x * t0.x + 2.0f * dB * t0.x * t1.x + dCc * t1.x * t1.x;
    gS.yy = dA * t0.y * t0.y + 2.0f * dB * t0.y * t1.y + dCc * t1.y * t1.y;
    gS.zz = dA * t0.z * t0.z + 2.0f * dB * t0.z * t1.z + dCc * t1.z * t1.z;
    gS.xy = dA * t0.x * t0.y + dB * (t0.x * t1.y + t0.y * t1.x) + dCc * t1.x * t1.y;
    gS.xz = dA * t0.x * t0.z + dB * (t0.x * t1.z + t0.z * t1.x) + dCc * t1.x * t1.z;
    gS.yz = dA * t0.y * t0.z + dB * (t0.y * t1.z + t0.z * t1.y) + dCc * t1.y * t1.z;

    float gj00 = dot(gT0, w0), gj02 = dot(gT0, w2);
    float gj11 = dot(gT1, w1), gj12 = dot(gT1, w2);
    float3 gt = float3(0.0f);
    float gdd = gj00 * (-fx / (d * d)) + gj11 * (fy / (d * d));
    gdd += gj02 * (-2.0f * fx * tx / (d * d * d)) + gj12 * (2.0f * fy * ty / (d * d * d));
    float gtx = gj02 * fx / (d * d), gty = gj12 * (-fy) / (d * d);
    if (clampX) gdd += gtx * (rx < 0.0f ? -limX : limX); else gt.x += gtx;
    if (clampY) gdd += gty * (ry < 0.0f ? -limY : limY); else gt.y += gty;
    gt.x += gCenter.x * fx / d;
    gt.y += gCenter.y * (-fy) / d;
    gdd += gCenter.x * (-fx * t.x / (d * d)) + gCenter.y * (fy * t.y / (d * d));
    gt.z -= gdd;
    float3 gp = w0 * gt.x + w1 * gt.y + w2 * gt.z;
    gPositions[i * 3] += gp.x; gPositions[i * 3 + 1] += gp.y; gPositions[i * 3 + 2] += gp.z;

    float3 r0, r1, r2;
    rotationRows(q, r0, r1, r2);
    float3 mr0 = r0 * sc, mr1 = r1 * sc, mr2 = r2 * sc;
    float3 gm0 = 2.0f * (gS.xx * mr0 + gS.xy * mr1 + gS.xz * mr2);
    float3 gm1 = 2.0f * (gS.xy * mr0 + gS.yy * mr1 + gS.yz * mr2);
    float3 gm2 = 2.0f * (gS.xz * mr0 + gS.yz * mr1 + gS.zz * mr2);
    float3 gScale = (gm0 * r0 + gm1 * r1 + gm2 * r2) * sc;
    gLogScales[i * 3] += gScale.x; gLogScales[i * 3 + 1] += gScale.y; gLogScales[i * 3 + 2] += gScale.z;
    float3 g0 = gm0 * sc, g1 = gm1 * sc, g2 = gm2 * sc;
    float x = q.x, y = q.y, z = q.z, w = q.w;
    gRotations[i * 4] += 2.0f * (y * g0.y + z * g0.z + y * g1.x - 2.0f * x * g1.y - w * g1.z + z * g2.x + w * g2.y - 2.0f * x * g2.z);
    gRotations[i * 4 + 1] += 2.0f * (-2.0f * y * g0.x + x * g0.y + w * g0.z + x * g1.x + z * g1.z - w * g2.x + z * g2.y - 2.0f * y * g2.z);
    gRotations[i * 4 + 2] += 2.0f * (-2.0f * z * g0.x - w * g0.y + x * g0.z + w * g1.x - 2.0f * z * g1.y + y * g1.z + x * g2.x + y * g2.y);
    gRotations[i * 4 + 3] += 2.0f * (-z * g0.y + y * g0.z + z * g1.x - x * g1.z - y * g2.x + x * g2.y);
}

// MARK: Optimizer

struct AdamParams {
    float learningRate;
    float beta1;
    float beta2;
    float epsilon;
    float biasCorrection1;
    float biasCorrection2;
    uint count;
    uint pad;
};

/// Fused Adam (as msplat fused_adam_kernel); clears the gradient.
kernel void train_adam(device float* values [[buffer(0)]],
                       device float* gradients [[buffer(1)]],
                       device float* m [[buffer(2)]],
                       device float* v [[buffer(3)]],
                       constant AdamParams& p [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= p.count) return;
    float g = gradients[i];
    gradients[i] = 0.0f;
    float mi = p.beta1 * m[i] + (1.0f - p.beta1) * g;
    float vi = p.beta2 * v[i] + (1.0f - p.beta2) * g * g;
    m[i] = mi;
    v[i] = vi;
    float stepSize = p.learningRate / p.biasCorrection1;
    values[i] -= stepSize * mi / (sqrt(vi) / sqrt(p.biasCorrection2) + p.epsilon);
}

kernel void train_normalize_rotations(device float* rotations [[buffer(0)]],
                                      constant uint& count [[buffer(1)]],
                                      uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    float4 q = float4(rotations[i * 4], rotations[i * 4 + 1], rotations[i * 4 + 2], rotations[i * 4 + 3]);
    float n = sqrt(dot(q, q));
    q = n > 1e-12f ? q / n : float4(0.0f, 0.0f, 0.0f, 1.0f);
    rotations[i * 4] = q.x; rotations[i * 4 + 1] = q.y; rotations[i * 4 + 2] = q.z; rotations[i * 4 + 3] = q.w;
}
