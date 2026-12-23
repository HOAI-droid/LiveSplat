// Training kernels (E64): one full image per step.
//
// Driven by SceneTrainer.swift. Per step:
//   scene_project -> scan of the visibility flags -> scene_compact,
//   tile counts summed (the host reads both totals)
//   -> radix sort of the visible splats by depth (4 passes)
//   -> scene_pair_counts -> scan -> scene_emit (pairs in depth order)
//   -> radix sort by tile (2 passes, stable) -> scene_ranges
//   -> scene_forward -> scene_loss_prepare, blur, ssim, blur, combine
//   -> scene_backward (pixels) -> scene_update (chain rule and Adam per
//   visible splat) -> scene_pose_reduce.
//
// No kernel here needs threadgroup memory or barriers, so each one is a plain
// function of its thread index; tests run them on the CPU as well.
// The radix sort kernels come from GaussianSplat.metal.
//
// Parameters are interleaved, `sizes.w` floats per splat:
//   0-2 position, 3-5 log scale, 6-9 rotation (x, y, z, w), 10 logit opacity,
//   11-13 SH band 0, then the higher bands (coefficient-major, color inner).

#include <metal_stdlib>
using namespace metal;

struct SceneUniforms {
    float4x4 view;      // world -> camera
    float4 intrinsics;  // fx, fy, cx, cy
    float4 cameraNear;  // camera position xyz, near
    uint4 sizes;        // width, height, splats, floats per splat
    uint4 tiles;        // tiles x, tiles y, SH degree in use, unused
    uint4 source;       // first pixel of the photo, first value of the depth map, depth width, depth height (0 = none)
    uint4 counts;       // visible splats, pairs, unused, unused
    float4 loss;        // SSIM weight, depth weight, depth tolerance (m), relative depth tolerance
    float4 gain;        // exposure of the photo: photo = gain * rendered; w = loss scale
    float4 rates;       // position, log scale, rotation, logit opacity
    float4 rates2;      // band 0, higher bands, opacity decay, scale decay
    float4 adam;        // beta1, beta2, epsilon, 1 = update the splats
};

// Record per splat (16 floats): center x, y, depth, radius, conic A, B, C,
// opacity, color rgb, color active rgb (1 where not clamped), visible, unused.
constant uint REC = 16;
constant uint TILE = 16;
constant uint SCREEN = 10;   // screen gradients per splat: center xy, conic ABC, opacity, color rgb, depth
constant uint STATS = 4;     // per splat: updates, summed center gradient (px), views, largest radius (px)
constant uint BLOCK = 256;   // elements per thread in scans and sums
constant float DEPTH_CAP = 0.25f;

constant float SH_C0 = 0.28209479f;
constant float SH_C1 = 0.48860251f;

static float3 ld3(device const float* p, uint i) {
    return float3(p[i], p[i + 1], p[i + 2]);
}

/// Real SH basis of bands 1 to 3 in the order of the .ply format.
static void shBasis(float3 d, uint degree, thread float* b) {
    float x = d.x, y = d.y, z = d.z;
    if (degree > 0) {
        b[0] = -SH_C1 * y; b[1] = SH_C1 * z; b[2] = -SH_C1 * x;
    }
    if (degree > 1) {
        b[3] = 1.0925484f * x * y; b[4] = -1.0925484f * y * z;
        b[5] = 0.31539157f * (2.0f * z * z - x * x - y * y);
        b[6] = -1.0925484f * x * z; b[7] = 0.5462742f * (x * x - y * y);
    }
    if (degree > 2) {
        float xx = x * x, yy = y * y, zz = z * z;
        b[8] = -0.5900436f * y * (3.0f * xx - yy); b[9] = 2.8906114f * x * y * z;
        b[10] = -0.4570458f * y * (4.0f * zz - xx - yy);
        b[11] = 0.37317633f * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
        b[12] = -0.4570458f * x * (4.0f * zz - xx - yy);
        b[13] = 1.4453057f * z * (xx - yy); b[14] = -0.5900436f * x * (xx - 3.0f * yy);
    }
}

static void rotationRows(float4 q, thread float3& r0, thread float3& r1, thread float3& r2) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    r0 = float3(1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y - w * z), 2.0f * (x * z + w * y));
    r1 = float3(2.0f * (x * y + w * z), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z - w * x));
    r2 = float3(2.0f * (x * z - w * y), 2.0f * (y * z + w * x), 1.0f - 2.0f * (x * x + y * y));
}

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

/// Tiles touched by a splat: (x0, y0, x1, y1), end exclusive.
static int4 splatTiles(float2 center, float radius, constant SceneUniforms& u) {
    float s = float(TILE);
    int tx = int(u.tiles.x), ty = int(u.tiles.y);
    return int4(clampTile((center.x - radius) / s, tx), clampTile((center.y - radius) / s, ty),
                clampTile((center.x + radius + s - 1.0f) / s, tx), clampTile((center.y + radius + s - 1.0f) / s, ty));
}

// MARK: Scan and sum

/// Sum per block of BLOCK values.
kernel void scan_reduce(device const uint* values [[buffer(0)]],
                        device uint* sums [[buffer(1)]],
                        constant uint& count [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    uint begin = i * BLOCK;
    if (begin >= count && i > 0) return;
    uint end = min(begin + BLOCK, count), s = 0;
    for (uint k = begin; k < end; ++k) s += values[k];
    sums[i] = s;
}

/// Exclusive prefix sum in place; `sums` holds the start of each block.
kernel void scan_down(device uint* values [[buffer(0)]],
                      device const uint* sums [[buffer(1)]],
                      constant uint2& countAndTop [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    uint begin = i * BLOCK;
    if (begin >= countAndTop.x) return;
    uint end = min(begin + BLOCK, countAndTop.x);
    uint running = countAndTop.y != 0 ? 0u : sums[i];
    for (uint k = begin; k < end; ++k) {
        uint v = values[k];
        values[k] = running;
        running += v;
    }
}

// MARK: Projection

kernel void scene_project(device const float* params [[buffer(0)]],
                          constant SceneUniforms& u [[buffer(1)]],
                          device float* records [[buffer(2)]],
                          device uint* flags [[buffer(3)]],
                          device uint* counts [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= u.sizes.z) return;
    device float* r = records + i * REC;
    r[14] = 0.0f;
    flags[i] = 0;
    counts[i] = 0;
    device const float* s = params + i * u.sizes.w;

    float3 p = ld3(s, 0);
    float3 t = (u.view * float4(p, 1.0f)).xyz;
    float d = -t.z;
    if (!(d > u.cameraNear.w)) return;
    float fx = u.intrinsics.x, fy = u.intrinsics.y;
    float2 center = float2(fx * t.x / d + u.intrinsics.z, -fy * t.y / d + u.intrinsics.w);
    // CameraIntrinsics.guardSlope
    float limX = 1.3f * max(u.intrinsics.z, float(u.sizes.x) - u.intrinsics.z) / fx;
    float limY = 1.3f * max(u.intrinsics.w, float(u.sizes.y) - u.intrinsics.w) / fy;
    float tx = clamp(t.x / d, -limX, limX) * d;
    float ty = clamp(t.y / d, -limY, limY) * d;
    float j00 = fx / d, j02 = fx * tx / (d * d);
    float j11 = -fy / d, j12 = -fy * ty / (d * d);
    float3 w0 = float3(u.view[0].x, u.view[1].x, u.view[2].x);
    float3 w1 = float3(u.view[0].y, u.view[1].y, u.view[2].y);
    float3 w2 = float3(u.view[0].z, u.view[1].z, u.view[2].z);
    float3 t0 = j00 * w0 + j02 * w2;
    float3 t1 = j11 * w1 + j12 * w2;
    float4 q = float4(s[6], s[7], s[8], s[9]);
    Sym3 sigma = covariance(q, exp(ld3(s, 3)));
    float3 s0 = symMul(sigma, t0), s1 = symMul(sigma, t1);
    float a = dot(t0, s0) + 0.3f, b = dot(t0, s1), c = dot(t1, s1) + 0.3f;
    float det = a * c - b * b;
    if (!(det > 0.0f)) return;
    float mid = 0.5f * (a + c);
    float lambda = mid + sqrt(max(0.1f, mid * mid - det));
    float radius = ceil(3.0f * sqrt(lambda));
    if (!(center.x + radius > 0.0f && center.y + radius > 0.0f
          && center.x - radius < float(u.sizes.x) && center.y - radius < float(u.sizes.y))) return;
    int4 rect = splatTiles(center, radius, u);
    if (rect.x >= rect.z || rect.y >= rect.w) return;

    float3 dir = p - u.cameraNear.xyz;
    float len = length(dir);
    if (len > 0.0f) dir /= len;
    float3 color = SH_C0 * ld3(s, 11);
    uint degree = u.tiles.z;
    if (degree > 0) {
        float basis[15];
        shBasis(dir, degree, basis);
        uint n = (degree + 1) * (degree + 1) - 1;
        for (uint k = 0; k < n; ++k) color += basis[k] * ld3(s, 14 + k * 3);
    }
    color = max(color + 0.5f, float3(0.0f));

    r[0] = center.x; r[1] = center.y; r[2] = d; r[3] = radius;
    r[4] = c / det; r[5] = -b / det; r[6] = a / det;
    r[7] = 1.0f / (1.0f + exp(-s[10]));
    r[8] = color.x; r[9] = color.y; r[10] = color.z;
    r[11] = color.x > 0.0f ? 1.0f : 0.0f;
    r[12] = color.y > 0.0f ? 1.0f : 0.0f;
    r[13] = color.z > 0.0f ? 1.0f : 0.0f;
    r[14] = 1.0f;
    flags[i] = 1;
    counts[i] = uint((rect.z - rect.x) * (rect.w - rect.y));
}

/// List of visible splats; positive floats sort like their bits.
kernel void scene_compact(device const float* records [[buffer(0)]],
                          device const uint* offsets [[buffer(1)]],
                          device uint* keys [[buffer(2)]],
                          device uint* visible [[buffer(3)]],
                          constant SceneUniforms& u [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= u.sizes.z) return;
    if (records[i * REC + 14] == 0.0f) return;
    uint o = offsets[i];
    keys[o] = as_type<uint>(records[i * REC + 2]);
    visible[o] = i;
}

/// Tile counts in depth order.
kernel void scene_pair_counts(device const uint* visible [[buffer(0)]],
                              device const uint* counts [[buffer(1)]],
                              device uint* pairOffsets [[buffer(2)]],
                              constant SceneUniforms& u [[buffer(3)]],
                              uint k [[thread_position_in_grid]]) {
    if (k >= u.counts.x) return;
    pairOffsets[k] = counts[visible[k]];
}

kernel void scene_emit(device const float* records [[buffer(0)]],
                       device const uint* visible [[buffer(1)]],
                       device const uint* pairOffsets [[buffer(2)]],
                       device uint* tileKeys [[buffer(3)]],
                       device uint* splats [[buffer(4)]],
                       constant SceneUniforms& u [[buffer(5)]],
                       uint k [[thread_position_in_grid]]) {
    if (k >= u.counts.x) return;
    uint i = visible[k], o = pairOffsets[k];
    device const float* r = records + i * REC;
    int4 rect = splatTiles(float2(r[0], r[1]), r[3], u);
    for (int ty = rect.y; ty < rect.w; ++ty) {
        for (int tx = rect.x; tx < rect.z; ++tx) {
            tileKeys[o] = uint(ty) * u.tiles.x + uint(tx);
            splats[o] = i;
            ++o;
        }
    }
}

kernel void scene_clear(device uint* values [[buffer(0)]],
                        constant uint& count [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    if (i < count) values[i] = 0;
}

/// Start and end of each tile's splats. Written as separate words: two
/// threads write the two halves.
kernel void scene_ranges(device const uint* tileKeys [[buffer(0)]],
                         device uint* ranges [[buffer(1)]],
                         constant SceneUniforms& u [[buffer(2)]],
                         uint k [[thread_position_in_grid]]) {
    uint count = u.counts.y;
    if (k >= count) return;
    uint tile = tileKeys[k];
    if (k == 0 || tileKeys[k - 1] != tile) ranges[tile * 2] = k;
    if (k == count - 1 || tileKeys[k + 1] != tile) ranges[tile * 2 + 1] = k + 1;
}

// MARK: Rasterization

/// Front to back; image is interleaved rgb, `finalT` what is left behind.
kernel void scene_forward(device const float* records [[buffer(0)]],
                          device const uint* splats [[buffer(1)]],
                          device const uint* ranges [[buffer(2)]],
                          constant SceneUniforms& u [[buffer(3)]],
                          device float* image [[buffer(4)]],
                          device float* finalT [[buffer(5)]],
                          device uint* ends [[buffer(6)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= u.sizes.x || gid.y >= u.sizes.y) return;
    uint tile = (gid.y / TILE) * u.tiles.x + gid.x / TILE;
    uint begin = ranges[tile * 2], end = ranges[tile * 2 + 1];
    float2 pixel = float2(float(gid.x) + 0.5f, float(gid.y) + 0.5f);
    float transmittance = 1.0f;
    float3 color = float3(0.0f);
    uint last = begin;
    for (uint k = begin; k < end; ++k) {
        device const float* r = records + splats[k] * REC;
        float dx = pixel.x - r[0], dy = pixel.y - r[1];
        float power = -0.5f * (r[4] * dx * dx + r[6] * dy * dy) - r[5] * dx * dy;
        if (power > 0.0f || power < -5.55f) continue;
        float alpha = min(0.99f, r[7] * exp(power));
        if (alpha < 1.0f / 255.0f) continue;
        float next = transmittance * (1.0f - alpha);
        color += float3(r[8], r[9], r[10]) * (alpha * transmittance);
        transmittance = next;
        last = k + 1;
        if (next < 0.001f) break;
    }
    uint o = gid.y * u.sizes.x + gid.x;
    image[o * 3] = color.x;
    image[o * 3 + 1] = color.y;
    image[o * 3 + 2] = color.z;
    finalT[o] = transmittance;
    ends[o] = last;
}

// MARK: Loss (L1 + D-SSIM)

static float3 photoColor(uint packed) {
    return float3(float(packed & 255u), float((packed >> 8) & 255u), float((packed >> 16) & 255u)) / 255.0f;
}

/// Pixels to leave out (people) have alpha 0.
static bool photoUsed(uint packed) {
    return (packed >> 24) != 0;
}

/// Planes per channel c: 5c + (x, y, x², y², xy); L1 part of the gradient
/// with respect to the exposure-corrected image.
kernel void scene_loss_prepare(device const float* image [[buffer(0)]],
                               device const uint* photos [[buffer(1)]],
                               constant SceneUniforms& u [[buffer(2)]],
                               device float* planes [[buffer(3)]],
                               device float* gradient [[buffer(4)]],
                               uint2 gid [[thread_position_in_grid]]) {
    uint w = u.sizes.x, h = u.sizes.y;
    if (gid.x >= w || gid.y >= h) return;
    uint n = w * h, o = gid.y * w + gid.x;
    float3 target = photoColor(photos[u.source.x + o]);
    bool used = photoUsed(photos[u.source.x + o]);
    float l1Scale = (1.0f - u.loss.x) * u.gain.w * as_type<float>(u.tiles.w) / float(n * 3);
    for (uint c = 0; c < 3; ++c) {
        // An unused pixel is its own target, so it does not disturb the SSIM of its neighbors.
        float x = u.gain[c] * image[o * 3 + c], y = used ? target[c] : x;
        float diff = x - y;
        gradient[o * 3 + c] = diff > 0.0f ? l1Scale : (diff < 0.0f ? -l1Scale : 0.0f);
        planes[(c * 5 + 0) * n + o] = x;
        planes[(c * 5 + 1) * n + o] = y;
        planes[(c * 5 + 2) * n + o] = x * x;
        planes[(c * 5 + 3) * n + o] = y * y;
        planes[(c * 5 + 4) * n + o] = x * y;
    }
}

/// Per image row and channel: sums for the exposure fit (x·y, x², over well
/// exposed pixels), the squared error and the pixels used; 10 floats per row.
kernel void scene_row_sums(device const float* image [[buffer(0)]],
                           device const uint* photos [[buffer(1)]],
                           constant SceneUniforms& u [[buffer(2)]],
                           device float* sums [[buffer(3)]],
                           uint y [[thread_position_in_grid]]) {
    if (y >= u.sizes.y) return;
    float3 xy = float3(0.0f), xx = float3(0.0f), error = float3(0.0f);
    float used = 0.0f;
    for (uint x = 0; x < u.sizes.x; ++x) {
        uint o = y * u.sizes.x + x;
        if (!photoUsed(photos[u.source.x + o])) continue;
        used += 1.0f;
        float3 target = photoColor(photos[u.source.x + o]);
        float3 value = float3(image[o * 3], image[o * 3 + 1], image[o * 3 + 2]);
        float3 diff = value * u.gain.xyz - target;
        error += diff * diff;
        float high = max(target.x, max(target.y, target.z)), low = min(target.x, min(target.y, target.z));
        if (high < 0.97f && low > 0.03f && abs(diff.x) + abs(diff.y) + abs(diff.z) < 0.6f) {
            xy += value * target;
            xx += value * value;
        }
    }
    device float* s = sums + y * 10;
    s[0] = xy.x; s[1] = xy.y; s[2] = xy.z;
    s[3] = xx.x; s[4] = xx.y; s[5] = xx.z;
    s[6] = error.x; s[7] = error.y; s[8] = error.z; s[9] = used;
}

/// Separable 11-tap Gaussian, zero padding; gid.z is the plane.
kernel void scene_blur_h(device const float* input [[buffer(0)]],
                         device float* output [[buffer(1)]],
                         constant float* weights [[buffer(2)]],
                         constant uint2& size [[buffer(3)]],
                         uint3 gid [[thread_position_in_grid]]) {
    int w = int(size.x), h = int(size.y);
    if (int(gid.x) >= w || int(gid.y) >= h) return;
    int x = int(gid.x);
    uint row = gid.z * size.x * size.y + gid.y * size.x;
    float s = 0.0f;
    for (int k = max(-5, -x); k <= min(5, w - 1 - x); ++k) s += weights[k + 5] * input[row + uint(x + k)];
    output[row + gid.x] = s;
}

kernel void scene_blur_v(device const float* input [[buffer(0)]],
                         device float* output [[buffer(1)]],
                         constant float* weights [[buffer(2)]],
                         constant uint2& size [[buffer(3)]],
                         uint3 gid [[thread_position_in_grid]]) {
    int w = int(size.x), h = int(size.y);
    if (int(gid.x) >= w || int(gid.y) >= h) return;
    int y = int(gid.y);
    uint plane = gid.z * size.x * size.y;
    float s = 0.0f;
    for (int k = max(-5, -y); k <= min(5, h - 1 - y); ++k) s += weights[k + 5] * input[plane + uint(y + k) * size.x + gid.x];
    output[plane + gid.y * size.x + gid.x] = s;
}

/// From blurred moments to the three maps whose blur gives the SSIM gradient.
kernel void scene_ssim_terms(device const float* moments [[buffer(0)]],
                             constant SceneUniforms& u [[buffer(1)]],
                             device float* terms [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= u.sizes.x || gid.y >= u.sizes.y) return;
    uint n = u.sizes.x * u.sizes.y, o = gid.y * u.sizes.x + gid.x;
    const float c1 = 0.0001f, c2 = 0.0009f;
    float scale = -u.loss.x * u.gain.w * as_type<float>(u.tiles.w) / float(n * 3);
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

/// Adds the SSIM part and carries the gradient through the exposure.
kernel void scene_loss_combine(device const float* blurredTerms [[buffer(0)]],
                               device const float* planes [[buffer(1)]],
                               constant SceneUniforms& u [[buffer(2)]],
                               device float* gradient [[buffer(3)]],
                               device const uint* photos [[buffer(4)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= u.sizes.x || gid.y >= u.sizes.y) return;
    uint n = u.sizes.x * u.sizes.y, o = gid.y * u.sizes.x + gid.x;
    if (!photoUsed(photos[u.source.x + o])) {
        for (uint c = 0; c < 3; ++c) gradient[o * 3 + c] = 0.0f;
        return;
    }
    for (uint c = 0; c < 3; ++c) {
        float g = gradient[o * 3 + c];
        if (u.loss.x > 0.0f) {
            float x = planes[(c * 5 + 0) * n + o], y = planes[(c * 5 + 1) * n + o];
            g += blurredTerms[(c * 3 + 0) * n + o] + 2.0f * x * blurredTerms[(c * 3 + 1) * n + o]
                + y * blurredTerms[(c * 3 + 2) * n + o];
        }
        gradient[o * 3 + c] = g * u.gain[c];
    }
}

// MARK: Backward

/// Back to front per pixel. The depth term is the opacity-weighted distance
/// of every splat from the LiDAR surface beyond a tolerance, capped; empty
/// space counts as the cap, so it also closes holes.
kernel void scene_backward(device const float* records [[buffer(0)]],
                           device const uint* splats [[buffer(1)]],
                           device const uint* ranges [[buffer(2)]],
                           constant SceneUniforms& u [[buffer(3)]],
                           device const float* finalT [[buffer(4)]],
                           device const uint* ends [[buffer(5)]],
                           device const float* dLdImage [[buffer(6)]],
                           device const half* depths [[buffer(7)]],
                           device atomic_float* screen [[buffer(8)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= u.sizes.x || gid.y >= u.sizes.y) return;
    uint o = gid.y * u.sizes.x + gid.x;
    float3 dC = float3(dLdImage[o * 3], dLdImage[o * 3 + 1], dLdImage[o * 3 + 2]);
    float surface = 0.0f, dD = 0.0f, tolerance = 0.0f;
    if (u.source.w > 0 && u.loss.y > 0.0f) {
        uint x = min(gid.x * u.source.z / u.sizes.x, u.source.z - 1), y = min(gid.y * u.source.w / u.sizes.y, u.source.w - 1);
        surface = float(depths[u.source.y + y * u.source.z + x]);
        if (surface > 0.0f) {
            dD = u.loss.y * u.gain.w / float(u.sizes.x * u.sizes.y);
            tolerance = u.loss.z + u.loss.w * surface;
        }
    }
    uint begin = ranges[((gid.y / TILE) * u.tiles.x + gid.x / TILE) * 2];
    float2 pixel = float2(float(gid.x) + 0.5f, float(gid.y) + 0.5f);
    float transmittance = finalT[o];
    float3 behind = float3(0.0f);
    float behindDepth = DEPTH_CAP * transmittance;
    for (int k = int(ends[o]) - 1; k >= int(begin); --k) {
        uint index = splats[k];
        device const float* r = records + index * REC;
        float dx = pixel.x - r[0], dy = pixel.y - r[1];
        float power = -0.5f * (r[4] * dx * dx + r[6] * dy * dy) - r[5] * dx * dy;
        if (power > 0.0f || power < -5.55f) continue;
        float gaussian = exp(power);
        float raw = r[7] * gaussian;
        float alpha = min(0.99f, raw);
        if (alpha < 1.0f / 255.0f) continue;
        transmittance /= (1.0f - alpha);
        float weight = alpha * transmittance;
        float3 color = float3(r[8], r[9], r[10]);
        device atomic_float* g = screen + index * SCREEN;
        atomic_fetch_add_explicit(&g[6], dC.x * weight, memory_order_relaxed);
        atomic_fetch_add_explicit(&g[7], dC.y * weight, memory_order_relaxed);
        atomic_fetch_add_explicit(&g[8], dC.z * weight, memory_order_relaxed);
        float dAlpha = dot(dC, color * transmittance - behind / (1.0f - alpha));
        behind += color * weight;
        if (dD > 0.0f) {
            float offset = r[2] - surface, beyond = abs(offset) - tolerance;
            float cost = clamp(beyond, 0.0f, DEPTH_CAP);
            if (beyond > 0.0f && beyond < DEPTH_CAP) {
                atomic_fetch_add_explicit(&g[9], (offset > 0.0f ? dD : -dD) * weight, memory_order_relaxed);
            }
            dAlpha += dD * (cost * transmittance - behindDepth / (1.0f - alpha));
            behindDepth += cost * weight;
        }
        if (!(raw < 0.99f)) continue;
        atomic_fetch_add_explicit(&g[5], dAlpha * gaussian, memory_order_relaxed);
        float dPower = dAlpha * alpha;
        atomic_fetch_add_explicit(&g[2], dPower * -0.5f * dx * dx, memory_order_relaxed);
        atomic_fetch_add_explicit(&g[3], dPower * -dx * dy, memory_order_relaxed);
        atomic_fetch_add_explicit(&g[4], dPower * -0.5f * dy * dy, memory_order_relaxed);
        atomic_fetch_add_explicit(&g[0], dPower * (r[4] * dx + r[5] * dy), memory_order_relaxed);
        atomic_fetch_add_explicit(&g[1], dPower * (r[6] * dy + r[5] * dx), memory_order_relaxed);
    }
}

/// The same as scene_backward, but the pixels of a SIMD group, all of one
/// tile, walk through the tile's splats together and add their sum once
/// instead of up to 32 times (E86). SceneTrainer measures both on the device
/// and takes this one only if it is faster and gives the same result.
kernel void scene_backward_grouped(device const float* records [[buffer(0)]],
                                   device const uint* splats [[buffer(1)]],
                                   device const uint* ranges [[buffer(2)]],
                                   constant SceneUniforms& u [[buffer(3)]],
                                   device const float* finalT [[buffer(4)]],
                                   device const uint* ends [[buffer(5)]],
                                   device const float* dLdImage [[buffer(6)]],
                                   device const half* depths [[buffer(7)]],
                                   device atomic_float* screen [[buffer(8)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= u.sizes.x || gid.y >= u.sizes.y) return;
    uint o = gid.y * u.sizes.x + gid.x;
    float3 dC = float3(dLdImage[o * 3], dLdImage[o * 3 + 1], dLdImage[o * 3 + 2]);
    float surface = 0.0f, dD = 0.0f, tolerance = 0.0f;
    if (u.source.w > 0 && u.loss.y > 0.0f) {
        uint x = min(gid.x * u.source.z / u.sizes.x, u.source.z - 1), y = min(gid.y * u.source.w / u.sizes.y, u.source.w - 1);
        surface = float(depths[u.source.y + y * u.source.z + x]);
        if (surface > 0.0f) {
            dD = u.loss.y * u.gain.w / float(u.sizes.x * u.sizes.y);
            tolerance = u.loss.z + u.loss.w * surface;
        }
    }
    float2 pixel = float2(float(gid.x) + 0.5f, float(gid.y) + 0.5f);
    float transmittance = finalT[o];
    float3 behind = float3(0.0f);
    float behindDepth = DEPTH_CAP * transmittance;
    // The threads still here share the tile, so also `begin` and every k.
    int begin = int(ranges[((gid.y / TILE) * u.tiles.x + gid.x / TILE) * 2]), end = int(ends[o]);
    for (int k = simd_max(end) - 1; k >= begin; --k) {
        uint index = splats[k];
        device const float* r = records + index * REC;
        float dx = pixel.x - r[0], dy = pixel.y - r[1];
        float power = -0.5f * (r[4] * dx * dx + r[6] * dy * dy) - r[5] * dx * dy;
        float gaussian = power > 0.0f || power < -5.55f ? 0.0f : exp(power);
        float raw = r[7] * gaussian;
        float alpha = min(0.99f, raw);
        bool covered = k < end && alpha >= 1.0f / 255.0f;
        if (!simd_any(covered)) continue;
        float g[SCREEN];
        for (uint j = 0; j < SCREEN; ++j) g[j] = 0.0f;
        if (covered) {
            transmittance /= (1.0f - alpha);
            float weight = alpha * transmittance;
            float3 color = float3(r[8], r[9], r[10]);
            g[6] = dC.x * weight;
            g[7] = dC.y * weight;
            g[8] = dC.z * weight;
            float dAlpha = dot(dC, color * transmittance - behind / (1.0f - alpha));
            behind += color * weight;
            if (dD > 0.0f) {
                float offset = r[2] - surface, beyond = abs(offset) - tolerance;
                float cost = clamp(beyond, 0.0f, DEPTH_CAP);
                if (beyond > 0.0f && beyond < DEPTH_CAP) g[9] = (offset > 0.0f ? dD : -dD) * weight;
                dAlpha += dD * (cost * transmittance - behindDepth / (1.0f - alpha));
                behindDepth += cost * weight;
            }
            if (raw < 0.99f) {
                float dPower = dAlpha * alpha;
                g[0] = dPower * (r[4] * dx + r[5] * dy);
                g[1] = dPower * (r[6] * dy + r[5] * dx);
                g[2] = dPower * -0.5f * dx * dx;
                g[3] = dPower * -dx * dy;
                g[4] = dPower * -0.5f * dy * dy;
                g[5] = dAlpha * gaussian;
            }
        }
        bool writes = simd_is_first();
        for (uint j = 0; j < SCREEN; ++j) {
            float sum = simd_sum(g[j]);
            if (writes) atomic_fetch_add_explicit(&screen[index * SCREEN + j], sum, memory_order_relaxed);
        }
    }
}

/// One Adam step on a value (bias correction by the splat's own step count).
static void adam(device float* value, device float* m, device float* v, float g, float rate,
                 float c1, float c2, constant SceneUniforms& u) {
    float mi = u.adam.x * *m + (1.0f - u.adam.x) * g;
    float vi = u.adam.y * *v + (1.0f - u.adam.y) * g * g;
    *m = mi;
    *v = vi;
    *value -= rate * (mi / c1) / (sqrt(vi / c2) + u.adam.z);
}

/// Chain rule from the screen gradients to the parameters of one visible
/// splat, its Adam step, the statistics for densification and its share of
/// the camera's gradient (rotation, translation in camera space).
/// With adam.w == 0 the raw gradient goes to `m` instead (tests).
kernel void scene_update(device float* params [[buffer(0)]],
                         device float* moment1 [[buffer(1)]],
                         device float* moment2 [[buffer(2)]],
                         device const float* records [[buffer(3)]],
                         device float* screen [[buffer(4)]],
                         device float* stats [[buffer(5)]],
                         device const uint* visible [[buffer(6)]],
                         device float* poseGradients [[buffer(7)]],
                         constant SceneUniforms& u [[buffer(8)]],
                         uint k [[thread_position_in_grid]]) {
    if (k >= u.counts.x) return;
    uint i = visible[k], stride = u.sizes.w;
    device const float* r = records + i * REC;
    device float* sg = screen + i * SCREEN;
    device float* s = params + i * stride;
    device float* pg = poseGradients + k * 6;
    for (uint j = 0; j < 6; ++j) pg[j] = 0.0f;
    float2 gCenter = float2(sg[0], sg[1]);
    float3 gConic = float3(sg[2], sg[3], sg[4]);
    float gOpacity = sg[5];
    float3 gColor = float3(sg[6], sg[7], sg[8]);
    float gDepth = sg[9];
    // Hidden behind other splats: no gradient, no step.
    if (gColor.x == 0.0f && gColor.y == 0.0f && gColor.z == 0.0f && gOpacity == 0.0f) return;
    for (uint j = 0; j < SCREEN; ++j) sg[j] = 0.0f;

    float fx = u.intrinsics.x, fy = u.intrinsics.y;
    // CameraIntrinsics.guardSlope
    float limX = 1.3f * max(u.intrinsics.z, float(u.sizes.x) - u.intrinsics.z) / fx;
    float limY = 1.3f * max(u.intrinsics.w, float(u.sizes.y) - u.intrinsics.w) / fy;
    float3 w0 = float3(u.view[0].x, u.view[1].x, u.view[2].x);
    float3 w1 = float3(u.view[0].y, u.view[1].y, u.view[2].y);
    float3 w2 = float3(u.view[0].z, u.view[1].z, u.view[2].z);
    float3 position = ld3(s, 0);
    float3 t = (u.view * float4(position, 1.0f)).xyz;
    float d = -t.z;
    float rx = t.x / d, ry = t.y / d;
    bool clampX = rx < -limX || rx > limX, clampY = ry < -limY || ry > limY;
    float tx = clamp(rx, -limX, limX) * d;
    float ty = clamp(ry, -limY, limY) * d;
    float j00 = fx / d, j02 = fx * tx / (d * d);
    float j11 = -fy / d, j12 = -fy * ty / (d * d);
    float3 t0 = j00 * w0 + j02 * w2;
    float3 t1 = j11 * w1 + j12 * w2;
    float4 q = float4(s[6], s[7], s[8], s[9]);
    float3 sc = exp(ld3(s, 3));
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
    Sym3 gS;
    gS.xx = dA * t0.x * t0.x + 2.0f * dB * t0.x * t1.x + dCc * t1.x * t1.x;
    gS.yy = dA * t0.y * t0.y + 2.0f * dB * t0.y * t1.y + dCc * t1.y * t1.y;
    gS.zz = dA * t0.z * t0.z + 2.0f * dB * t0.z * t1.z + dCc * t1.z * t1.z;
    gS.xy = dA * t0.x * t0.y + dB * (t0.x * t1.y + t0.y * t1.x) + dCc * t1.x * t1.y;
    gS.xz = dA * t0.x * t0.z + dB * (t0.x * t1.z + t0.z * t1.x) + dCc * t1.x * t1.z;
    gS.yz = dA * t0.y * t0.z + dB * (t0.y * t1.z + t0.z * t1.y) + dCc * t1.y * t1.z;

    // Camera-space gradient of the center, including the Jacobian.
    float3 h0 = float3(dot(gT0, w0), dot(gT0, w1), dot(gT0, w2));
    float3 h1 = float3(dot(gT1, w0), dot(gT1, w1), dot(gT1, w2));
    float3 gt = float3(0.0f);
    float gdd = gDepth + h0.x * (-fx / (d * d)) + h1.y * (fy / (d * d));
    gdd += h0.z * (-2.0f * fx * tx / (d * d * d)) + h1.z * (2.0f * fy * ty / (d * d * d));
    float gtx = h0.z * fx / (d * d), gty = h1.z * (-fy) / (d * d);
    if (clampX) gdd += gtx * (rx < 0.0f ? -limX : limX); else gt.x += gtx;
    if (clampY) gdd += gty * (ry < 0.0f ? -limY : limY); else gt.y += gty;
    gt.x += gCenter.x * fx / d;
    gt.y += gCenter.y * (-fy) / d;
    gdd += gCenter.x * (-fx * t.x / (d * d)) + gCenter.y * (fy * t.y / (d * d));
    gt.z -= gdd;
    float3 gp = w0 * gt.x + w1 * gt.y + w2 * gt.z;

    // Camera: view' = exp(rotation, translation) * view.
    float3 rowX = float3(j00, 0.0f, j02), rowY = float3(0.0f, j11, j12);
    float3 gRot = cross(t, gt) - cross(rowX, h0) - cross(rowY, h1);
    pg[0] = gRot.x; pg[1] = gRot.y; pg[2] = gRot.z;
    pg[3] = gt.x; pg[4] = gt.y; pg[5] = gt.z;

    float3 r0, r1, r2;
    rotationRows(q, r0, r1, r2);
    float3 mr0 = r0 * sc, mr1 = r1 * sc, mr2 = r2 * sc;
    float3 gm0 = 2.0f * (gS.xx * mr0 + gS.xy * mr1 + gS.xz * mr2);
    float3 gm1 = 2.0f * (gS.xy * mr0 + gS.yy * mr1 + gS.yz * mr2);
    float3 gm2 = 2.0f * (gS.xz * mr0 + gS.yz * mr1 + gS.zz * mr2);
    float3 gScale = (gm0 * r0 + gm1 * r1 + gm2 * r2) * sc;
    float3 g0 = gm0 * sc, g1 = gm1 * sc, g2 = gm2 * sc;
    float x = q.x, y = q.y, z = q.z, w = q.w;
    float4 gq;
    gq.x = 2.0f * (y * g0.y + z * g0.z + y * g1.x - 2.0f * x * g1.y - w * g1.z + z * g2.x + w * g2.y - 2.0f * x * g2.z);
    gq.y = 2.0f * (-2.0f * y * g0.x + x * g0.y + w * g0.z + x * g1.x + z * g1.z - w * g2.x + z * g2.y - 2.0f * y * g2.z);
    gq.z = 2.0f * (-2.0f * z * g0.x - w * g0.y + x * g0.z + w * g1.x - 2.0f * z * g1.y + y * g1.z + x * g2.x + y * g2.y);
    gq.w = 2.0f * (-z * g0.y + y * g0.z + z * g1.x - x * g1.z - y * g2.x + x * g2.y);

    float opacity = r[7];
    float gLogit = gOpacity * opacity * (1.0f - opacity);
    float3 gActive = gColor * float3(r[11], r[12], r[13]);
    uint degree = u.tiles.z, rest = (degree + 1) * (degree + 1) - 1;
    float basis[15];
    if (degree > 0) {
        float3 dir = position - u.cameraNear.xyz;
        float len = length(dir);
        if (len > 0.0f) dir /= len;
        shBasis(dir, degree, basis);
    }

    device float* m = moment1 + i * stride;
    if (u.adam.w == 0.0f) {
        m[0] = gp.x; m[1] = gp.y; m[2] = gp.z;
        m[3] = gScale.x; m[4] = gScale.y; m[5] = gScale.z;
        m[6] = gq.x; m[7] = gq.y; m[8] = gq.z; m[9] = gq.w;
        m[10] = gLogit;
        for (uint j = 0; j < 3; ++j) m[11 + j] = gActive[j] * SH_C0;
        for (uint n = 0; n < rest; ++n) for (uint j = 0; j < 3; ++j) m[14 + n * 3 + j] = gActive[j] * basis[n];
        return;
    }

    device float* st = stats + i * STATS;
    float steps = st[0] + 1.0f;
    st[0] = steps;
    st[1] += length(gCenter);
    st[2] += 1.0f;
    st[3] = max(st[3], r[3]);
    device float* v = moment2 + i * stride;
    float c1 = 1.0f - pow(u.adam.x, steps), c2 = 1.0f - pow(u.adam.y, steps);
    // Decay terms relative to the image loss: they thin out splats nobody needs.
    float share = u.gain.w / float(max(u.counts.x, 1u));
    gLogit += u.rates2.z * share * opacity * (1.0f - opacity);
    gScale += u.rates2.w * share * sc;
    for (uint j = 0; j < 3; ++j) adam(s + j, m + j, v + j, gp[j], u.rates.x, c1, c2, u);
    for (uint j = 0; j < 3; ++j) adam(s + 3 + j, m + 3 + j, v + 3 + j, gScale[j], u.rates.y, c1, c2, u);
    for (uint j = 0; j < 4; ++j) adam(s + 6 + j, m + 6 + j, v + 6 + j, gq[j], u.rates.z, c1, c2, u);
    adam(s + 10, m + 10, v + 10, gLogit, u.rates.w, c1, c2, u);
    for (uint j = 0; j < 3; ++j) adam(s + 11 + j, m + 11 + j, v + 11 + j, gActive[j] * SH_C0, u.rates2.x, c1, c2, u);
    for (uint n = 0; n < rest; ++n) {
        for (uint j = 0; j < 3; ++j) {
            uint e = 14 + n * 3 + j;
            adam(s + e, m + e, v + e, gActive[j] * basis[n], u.rates2.y, c1, c2, u);
        }
    }
    float4 nq = float4(s[6], s[7], s[8], s[9]);
    float norm = sqrt(dot(nq, nq));
    nq = norm > 1e-12f ? nq / norm : float4(0.0f, 0.0f, 0.0f, 1.0f);
    s[6] = nq.x; s[7] = nq.y; s[8] = nq.z; s[9] = nq.w;
}

/// Camera gradient summed over blocks of visible splats (the host adds the blocks).
kernel void scene_pose_reduce(device const float* poseGradients [[buffer(0)]],
                              device float* sums [[buffer(1)]],
                              constant SceneUniforms& u [[buffer(2)]],
                              uint i [[thread_position_in_grid]]) {
    uint begin = i * BLOCK;
    if (begin >= u.counts.x) return;
    uint end = min(begin + BLOCK, u.counts.x);
    float s[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k = begin; k < end; ++k) for (uint j = 0; j < 6; ++j) s[j] += poseGradients[k * 6 + j];
    for (uint j = 0; j < 6; ++j) sums[i * 6 + j] = s[j];
}
