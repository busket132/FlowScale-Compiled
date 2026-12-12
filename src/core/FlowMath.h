// FlowScale — optical-flow reference math (pure C++, no OS/GPU dependencies).
//
// The HLSL compute shaders in src/framegen/shaders implement exactly these
// operations on the GPU; this header is the executable specification used by
// tests/math_tests.cpp to validate constants, kernels and sub-pixel logic.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>

namespace fs::flow {

// ---------------------------------------------------------------- sampling --
// Bilinear sample of a single-channel float image with clamped addressing.
inline float BilinearSample(const std::vector<float>& img, int w, int h, float x, float y) {
    x = std::clamp(x, 0.0f, static_cast<float>(w - 1));
    y = std::clamp(y, 0.0f, static_cast<float>(h - 1));
    const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    const int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    const float fx = x - static_cast<float>(x0), fy = y - static_cast<float>(y0);
    const float v00 = img[y0 * w + x0], v10 = img[y0 * w + x1];
    const float v01 = img[y1 * w + x0], v11 = img[y1 * w + x1];
    return v00 * (1 - fx) * (1 - fy) + v10 * fx * (1 - fy)
         + v01 * (1 - fx) * fy       + v11 * fx * fy;
}

// SAD between the 8x8 block at (ax,ay) in image a and the block at (bx,by) in b.
inline float Sad8x8(const std::vector<float>& a, const std::vector<float>& b,
                    int w, int h, int ax, int ay, int bx, int by) {
    float sum = 0.0f;
    for (int dy = -4; dy < 4; ++dy) {
        const int ya = std::clamp(ay + dy, 0, h - 1), yb = std::clamp(by + dy, 0, h - 1);
        for (int dx = -4; dx < 4; ++dx) {
            const int xa = std::clamp(ax + dx, 0, w - 1), xb = std::clamp(bx + dx, 0, w - 1);
            sum += std::fabs(a[ya * w + xa] - b[yb * w + xb]);
        }
    }
    return sum / 64.0f;
}


// Texture-grid cell centres must line up with normalized Texture2D sampling.
// Returns a texel-index coordinate (0 is the first texel centre). Using
// block*step instead of this expression shifts the estimated field by half a
// cell and causes the warp shader to sample vectors at the wrong positions.
inline float GridCellCenterIndex(int cell, int extent, int gridExtent) {
    if (extent <= 0 || gridExtent <= 0) return 0.0f;
    return (static_cast<float>(cell) + 0.5f) *
           static_cast<float>(extent) / static_cast<float>(gridExtent) - 0.5f;
}

inline float NormalizedPeakUniqueness(float bestSad, float secondSad,
                                      float relativeScale = 2.5f) {
    if (!std::isfinite(bestSad) || !std::isfinite(secondSad) ||
        secondSad <= bestSad + 1e-6f) return 0.0f;
    const float margin = secondSad - bestSad;
    // Relative margin remains meaningful as SAD changes with pyramid scale,
    // patch size, contrast and the number of samples in the matching kernel.
    return std::clamp((margin / std::max(std::fabs(secondSad), 0.02f)) *
                      relativeScale, 0.0f, 1.0f);
}

// Compute peak uniqueness only against a *distinct* local minimum. Adjacent
// search offsets usually belong to the same smooth SAD basin; treating the
// immediately neighboring sample as a competing match makes a good, broad
// minimum look ambiguous. The HLSL coarse pass performs the same non-maximum
// suppression window before evaluating its second-best cost.
inline float DistinctPeakUniqueness(const std::vector<float>& costs,
                                    int width, int height,
                                    int bestX, int bestY,
                                    int suppressionRadius,
                                    float relativeScale = 2.5f) {
    if (width <= 0 || height <= 0 ||
        costs.size() != static_cast<size_t>(width) * static_cast<size_t>(height) ||
        bestX < 0 || bestY < 0 || bestX >= width || bestY >= height) return 0.0f;
    const float best = costs[static_cast<size_t>(bestY) * width + bestX];
    if (!std::isfinite(best) || best >= 9999.0f) return 0.0f;
    const int radius = std::max(0, suppressionRadius);
    float secondDistinct = 1e30f;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (std::abs(x - bestX) <= radius && std::abs(y - bestY) <= radius)
                continue;
            const float candidate = costs[static_cast<size_t>(y) * width + x];
            if (std::isfinite(candidate)) secondDistinct = std::min(secondDistinct, candidate);
        }
    }
    if (secondDistinct >= 9999.0f) return 0.0f;
    return NormalizedPeakUniqueness(best, secondDistinct, relativeScale);
}

// Legacy scalar reference helper retained for tests and external callers. The
// GPU path now uses a structure-tensor texture term instead of scalar gradient
// energy, but this function follows the same relative-uniqueness calibration.
inline float MatchConfidence(float bestSad, float secondSad, float textureEnergy) {
    const float uniqueness = NormalizedPeakUniqueness(bestSad, secondSad);
    const float texture = std::clamp(textureEnergy * 24.0f, 0.0f, 1.0f);
    const float match = std::clamp(1.0f - bestSad / 2.25f, 0.0f, 1.0f);
    return uniqueness * texture * match;
}

inline float StructureTensorMinEigenvalue(float jxx, float jxy, float jyy) {
    const float trace = std::max(jxx + jyy, 0.0f);
    const float disc = std::sqrt(std::max((jxx - jyy) * (jxx - jyy) +
                                          4.0f * jxy * jxy, 0.0f));
    return std::max(0.0f, 0.5f * (trace - disc));
}

inline float StructureTensorConfidence(float jxx, float jxy, float jyy,
                                       float eigenScale = 0.05f) {
    const float lambdaMin = StructureTensorMinEigenvalue(jxx, jxy, jyy);
    return std::clamp(std::sqrt(lambdaMin) / std::max(eigenScale, 1e-6f), 0.0f, 1.0f);
}

inline float SmoothStep(float edge0, float edge1, float value) {
    if (edge1 <= edge0) return value >= edge1 ? 1.0f : 0.0f;
    const float x = std::clamp((value - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return x * x * (3.0f - 2.0f * x);
}

inline float ForwardBackwardConfidence(float errorPx, float tolerancePx) {
    const float tolerance = std::max(tolerancePx, 1e-3f);
    return 1.0f - SmoothStep(tolerance * 0.5f, tolerance * 1.5f,
                             std::max(errorPx, 0.0f));
}

// Confidence is a measurement of the *current level's* image match. The coarse
// vector is a search seed, not an independent observation of current image
// evidence. Multiplying by the previous confidence at every pyramid level
// repeatedly attenuates valid matches (e.g. 0.65^6) and is mathematically wrong.
// Keep priorConfidence in diagnostics, but do not multiply it into this score.
inline float CombineFlowConfidence(float uniqueness, float texture, float match,
                                   float /*priorConfidence*/) {
    const float u = std::clamp(uniqueness, 0.0f, 1.0f);
    const float t = std::clamp(texture, 0.0f, 1.0f);
    const float m = std::clamp(match, 0.0f, 1.0f);
    return u * t * m;
}

// In a pyramid, global uniqueness is measured once at the coarsest search
// (where alternatives are spatially distinct). Finer levels only refine the
// same peak, so they refresh local texture/match evidence without recomputing
// uniqueness from adjacent samples in a tiny 3x3 residual window.
inline float CombinePyramidConfidence(float globalUniqueness, float texture,
                                      float match) {
    return std::clamp(globalUniqueness, 0.0f, 1.0f) *
           std::clamp(texture, 0.0f, 1.0f) *
           std::clamp(match, 0.0f, 1.0f);
}

// Maximum source-pixel displacement reachable by the coarse-to-fine search.
// Each luma pyramid level represents 2^(level+1) source pixels per texel;
// the final half-resolution refinement contributes one more local search.
inline float PyramidSearchRangePixels(int coarseRadius, int refineRadius, int levels) {
    if (levels <= 0 || coarseRadius < 0 || refineRadius < 0) return 0.0f;
    const int safeCoarse = coarseRadius;
    const int safeRefine = std::max(1, refineRadius);
    float range = float(safeCoarse) * float(2 << (levels - 1));
    for (int level = levels - 2; level >= 0; --level)
        range += float(safeRefine) * float(2 << level);
    range += float(safeRefine) * 2.0f; // final half-resolution integer refinement
    range += 1.0f;                    // final sub-pixel fit can add one source pixel
    return range;
}

// ------------------------------------------------------------ sub-pixel fit --
// Vertex of the parabola through (-1,s1),(0,s0),(+1,s2): in [-0.5, +0.5] when the
// center sample is the minimum. This is the exact formula used by flow_refine.hlsl.
inline float ParabolaSubPixel(float s1, float s0, float s2) {
    const float denom = s1 - 2.0f * s0 + s2;
    if (denom <= 1e-6f) return 0.0f;
    return std::clamp(0.5f * (s1 - s2) / denom, -0.5f, 0.5f);
}

// --------------------------------------------------------------- lanczos-3 --
// Normalized 2-lobe Lanczos kernel (matches lanczos3.hlsl). Weights over a 6x6
// support sum to 1 by construction of the normalization pass.
inline float Lanczos2(float x) {
    x = std::fabs(x);
    constexpr float PI = 3.14159265358979f;
    if (x < 1e-5f) return 1.0f;
    if (x >= 2.0f) return 0.0f;
    const float px = PI * x;
    return 2.0f * std::sin(px) * std::sin(px / 2.0f) / (px * px);
}

// -------------------------------------------------------------- occlusion ----
// Exponential disagreement weight: 1 when luma values agree, decays to 0 past tau.
// Matches the occlusion weighting in warp_blend.hlsl.
inline float OcclusionWeight(float ya, float yb, float tau, float k) {
    return std::exp(-std::fabs(ya - yb) / std::max(tau, 1e-4f) * k);
}

// ------------------------------------------------- flow field, CPU reference --
// Minimal multi-level block-matching used by tests to validate shader behavior.
// Returns per-grid-cell flow (in *source pixels*, pointing cur -> prev, i.e. the
// offset to add to a current position to find the same content in prev).
struct FlowField {
    int gw = 0, gh = 0;                 // grid size
    int step = 8;                       // source pixels per grid cell
    std::vector<float> u, v;            // flow components
};

inline FlowField EstimateFlow(const std::vector<float>& prevY, const std::vector<float>& curY,
                              int w, int h, int step, int searchRadius) {
    FlowField f;
    f.gw = (w + step - 1) / step;
    f.gh = (h + step - 1) / step;
    f.step = step;
    f.u.assign(static_cast<size_t>(f.gw) * f.gh, 0.0f);
    f.v.assign(static_cast<size_t>(f.gw) * f.gh, 0.0f);

    for (int gy = 0; gy < f.gh; ++gy) {
        for (int gx = 0; gx < f.gw; ++gx) {
            const int cx = static_cast<int>(std::lround(GridCellCenterIndex(gx, w, f.gw)));
            const int cy = static_cast<int>(std::lround(GridCellCenterIndex(gy, h, f.gh)));
            float best = 1e30f; float bu = 0.0f, bv = 0.0f;
            for (int dy = -searchRadius; dy <= searchRadius; ++dy) {
                for (int dx = -searchRadius; dx <= searchRadius; ++dx) {
                    const float sad = Sad8x8(curY, prevY, w, h, cx, cy, cx + dx, cy + dy);
                    if (sad < best) { best = sad; bu = static_cast<float>(dx); bv = static_cast<float>(dy); }
                }
            }
            f.u[gy * f.gw + gx] = bu;
            f.v[gy * f.gw + gx] = bv;
        }
    }
    return f;
}

} // namespace fs::flow
