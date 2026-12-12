// FlowScale — optical-flow reference math (pure C++, no OS/GPU dependencies).
//
// The HLSL compute shaders in src/framegen/shaders implement exactly these
// operations on the GPU; this header is the executable specification used by
// tests/math_tests.cpp to validate constants, kernels and sub-pixel logic.
#pragma once
#include <cmath>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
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

inline float TemporalFallbackWeight(float t, float suppression) {
    const float u = std::clamp(t, 0.f, 1.f);
    return u + std::clamp(suppression, 0.f, 1.f) * (SmoothStep(0.f, 1.f, u) - u);
}

inline float PartialLocalWeight(float forward, float reverse, float consistency,
                                float photo, float motionPx, float gain) {
    if (forward < .05f || reverse < .05f || consistency < .70f ||
        photo < .55f || motionPx < .5f) return 0.f;
    const float prediction = std::sqrt(forward * reverse) * consistency * photo;
    const float weight = SmoothStep(.08f, .20f, prediction) * SmoothStep(0.f, .035f, gain);
    return weight > .05f ? weight : 0.f;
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

// ------------------------------------------------------- global motion prior --
// CPU reference for the robust affine prior estimated by global_motion_fit.hlsl.
// Coordinates are normalized to [-1,+1], while dx/dy remain source pixels.
// The GPU implementation uses the same confidence weights and two Tukey
// reweighting rounds. This model is a conservative prior for low-texture areas;
// it must never replace a confident local flow vector.
struct GlobalMotionSample {
    float x = 0.0f;
    float y = 0.0f;
    float dx = 0.0f;
    float dy = 0.0f;
    float confidence = 0.0f;
};

struct GlobalMotionPrior {
    std::array<float, 3> dx{}; // dx = c0 + c1*x + c2*y
    std::array<float, 3> dy{}; // dy = c0 + c1*x + c2*y
    float confidence = 0.0f;
    float meanResidual = 0.0f;
    size_t support = 0;
    uint32_t coveredQuadrants = 0;
    float spatialCoverage = 0.0f;
    bool valid = false;
};

// Global model confidence is an aggregate fit/consensus score, not a
// per-pixel probability. It gates whether the model may be considered at all;
// each target pixel is then independently validated by geometric consistency
// and photometric agreement. Do not multiply this aggregate score into the
// per-pixel product: doing so double-penalizes a model that already passed the
// support/coverage/residual validity checks above.
inline constexpr float kGlobalPriorMinModelConfidence = 0.10f;
inline constexpr size_t kGlobalPriorMinModelSupport = 16;
inline constexpr float kGlobalPriorMinSpatialCoverage = 0.75f;
inline constexpr float kGlobalPriorMinConsistency = 0.25f;
inline constexpr float kGlobalPriorMinPhotometric = 0.20f;
inline constexpr float kGlobalPriorMinPrediction = 0.18f;

enum class GlobalPriorRejectReason : uint8_t {
    Accepted = 5,
    ModelQuality = 8,
    TextureOrEdgeProtected = 9,
    OutOfBounds = 10,
    ForwardBackward = 11,
    Photometric = 12,
    CombinedPrediction = 13
};

struct GlobalPriorPixelEvidence {
    bool modelValid = false;
    float modelConfidence = 0.0f;
    size_t modelSupport = 0;
    float spatialCoverage = 0.0f;
    bool lowTexture = false;
    bool lowEdge = false;
    bool inBounds = false;
    float consistencyConfidence = 0.0f;
    float photometricConfidence = 0.0f;
};

struct GlobalPriorPixelDecision {
    bool accepted = false;
    float predictionConfidence = 0.0f;
    GlobalPriorRejectReason reason = GlobalPriorRejectReason::ModelQuality;
};

inline GlobalPriorPixelDecision EvaluateGlobalPriorPixel(
    const GlobalPriorPixelEvidence& evidence) {
    GlobalPriorPixelDecision result;
    if (!evidence.modelValid ||
        !std::isfinite(evidence.modelConfidence) ||
        evidence.modelConfidence < kGlobalPriorMinModelConfidence ||
        evidence.modelSupport < kGlobalPriorMinModelSupport ||
        !std::isfinite(evidence.spatialCoverage) ||
        evidence.spatialCoverage < kGlobalPriorMinSpatialCoverage) {
        result.reason = GlobalPriorRejectReason::ModelQuality;
        return result;
    }
    if (!evidence.lowTexture || !evidence.lowEdge) {
        result.reason = GlobalPriorRejectReason::TextureOrEdgeProtected;
        return result;
    }
    if (!evidence.inBounds) {
        result.reason = GlobalPriorRejectReason::OutOfBounds;
        return result;
    }
    if (!std::isfinite(evidence.consistencyConfidence) ||
        evidence.consistencyConfidence < kGlobalPriorMinConsistency) {
        result.reason = GlobalPriorRejectReason::ForwardBackward;
        return result;
    }
    if (!std::isfinite(evidence.photometricConfidence) ||
        evidence.photometricConfidence < kGlobalPriorMinPhotometric) {
        result.reason = GlobalPriorRejectReason::Photometric;
        return result;
    }
    result.predictionConfidence = std::clamp(
        evidence.consistencyConfidence, 0.0f, 1.0f) *
        std::clamp(evidence.photometricConfidence, 0.0f, 1.0f);
    if (result.predictionConfidence < kGlobalPriorMinPrediction) {
        result.reason = GlobalPriorRejectReason::CombinedPrediction;
        return result;
    }
    result.accepted = true;
    result.reason = GlobalPriorRejectReason::Accepted;
    return result;
}

namespace detail {
inline bool SolveSymmetric3x3(const std::array<float, 6>& m,
                              const std::array<float, 3>& b,
                              std::array<float, 3>& out) {
    const float a = m[0], c = m[1], d = m[2];
    const float e = m[3], f = m[4], g = m[5];
    const float det = a * (e * g - f * f)
                    - c * (c * g - d * f)
                    + d * (c * f - d * e);
    if (!std::isfinite(det) || std::fabs(det) < 1e-8f || a <= 1e-6f)
        return false;
    const float invDet = 1.0f / det;
    out[0] = (b[0] * (e * g - f * f) - c * (b[1] * g - f * b[2])
            + d * (b[1] * f - e * b[2])) * invDet;
    out[1] = (a * (b[1] * g - f * b[2]) - b[0] * (c * g - d * f)
            + d * (c * b[2] - d * b[1])) * invDet;
    out[2] = (a * (e * b[2] - f * b[1]) - c * (c * b[2] - d * b[1])
            + b[0] * (c * f - d * e)) * invDet;
    return std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); });
}
} // namespace detail

inline GlobalMotionPrior FitGlobalMotionPrior(
    const std::vector<GlobalMotionSample>& samples,
    float minSampleConfidence = 0.035f,
    float robustScalePx = 6.0f,
    size_t minSupport = 16) {
    GlobalMotionPrior result;
    if (samples.size() < minSupport || !std::isfinite(robustScalePx) || robustScalePx <= 0.0f)
        return result;

    std::vector<size_t> eligible;
    eligible.reserve(samples.size());
    float baseWeightSum = 0.0f;
    for (size_t i = 0; i < samples.size(); ++i) {
        const auto& sample = samples[i];
        if (!std::isfinite(sample.x) || !std::isfinite(sample.y) ||
            !std::isfinite(sample.dx) || !std::isfinite(sample.dy) ||
            !std::isfinite(sample.confidence)) continue;
        const float weight = std::clamp(sample.confidence, 0.0f, 1.0f);
        if (weight < minSampleConfidence) continue;
        eligible.push_back(i);
        baseWeightSum += weight;
    }
    if (eligible.size() < minSupport || baseWeightSum <= 1e-4f) return result;
    std::array<float, 6> matrix{};
    std::array<float, 3> rhsX{}, rhsY{};

    auto quadrantOf = [](float x, float y) -> uint32_t {
        return (x >= 0.0f ? 1u : 0u) + (y >= 0.0f ? 2u : 0u);
    };
    auto countQuadrants = [](uint32_t mask) -> uint32_t {
        return (mask & 1u) + ((mask >> 1u) & 1u) +
               ((mask >> 2u) & 1u) + ((mask >> 3u) & 1u);
    };

    auto accumulate = [&](const std::array<float, 3>& modelX,
                          const std::array<float, 3>& modelY, bool robust,
                          std::array<float, 6>& outMatrix,
                          std::array<float, 3>& outX,
                          std::array<float, 3>& outY,
                          float& effectiveWeight, float& residualSum,
                          size_t& support, uint32_t& quadrantMask) {
        outMatrix = {}; outX = {}; outY = {};
        effectiveWeight = 0.0f; residualSum = 0.0f; support = 0; quadrantMask = 0;
        for (const size_t index : eligible) {
            const auto& sample = samples[index];
            const float base = std::clamp(sample.confidence, 0.0f, 1.0f);
            float weight = base;
            float residual = 0.0f;
            if (robust) {
                const float px = modelX[0] + modelX[1] * sample.x + modelX[2] * sample.y;
                const float py = modelY[0] + modelY[1] * sample.x + modelY[2] * sample.y;
                residual = std::hypot(sample.dx - px, sample.dy - py);
                const float u = residual / robustScalePx;
                const float oneMinus = std::max(0.0f, 1.0f - u * u);
                weight *= oneMinus * oneMinus; // Tukey biweight
            }
            if (weight <= 1e-5f) continue;
            const float x = sample.x, y = sample.y;
            outMatrix[0] += weight;
            outMatrix[1] += weight * x;
            outMatrix[2] += weight * y;
            outMatrix[3] += weight * x * x;
            outMatrix[4] += weight * x * y;
            outMatrix[5] += weight * y * y;
            outX[0] += weight * sample.dx;
            outX[1] += weight * x * sample.dx;
            outX[2] += weight * y * sample.dx;
            outY[0] += weight * sample.dy;
            outY[1] += weight * x * sample.dy;
            outY[2] += weight * y * sample.dy;
            effectiveWeight += weight;
            residualSum += weight * residual;
            ++support;
            quadrantMask |= 1u << quadrantOf(x, y);
        }
    };

    // Deterministic RANSAC over confidence-qualified points. Sampling directly
    // from the full grid wastes hypotheses on rejected cells; sampling this
    // compact eligible set gives each affine hypothesis a useful triplet.
    auto hashIndex = [&](uint32_t value) {
        value ^= value >> 16; value *= 0x7feb352du;
        value ^= value >> 15; value *= 0x846ca68bu;
        value ^= value >> 16;
        return static_cast<size_t>(value % static_cast<uint32_t>(eligible.size()));
    };
    float bestRansacScore = -1.0f;
    size_t bestRansacSupport = 0;
    uint32_t bestQuadrantMask = 0;
    const float ransacThreshold = robustScalePx * 1.5f;
    for (uint32_t hypothesis = 0; hypothesis < 64; ++hypothesis) {
        bool hypothesisReady = false;
        std::array<float, 3> modelX{}, modelY{};
        for (uint32_t tripletAttempt = 0; tripletAttempt < 8; ++tripletAttempt) {
            size_t ids[3] = { hashIndex(hypothesis * 3u + 17u + tripletAttempt * 131u),
                              hashIndex(hypothesis * 3u + 53u + tripletAttempt * 197u),
                              hashIndex(hypothesis * 3u + 97u + tripletAttempt * 251u) };
            if (ids[1] == ids[0]) ids[1] = (ids[1] + 1) % eligible.size();
            if (ids[2] == ids[0] || ids[2] == ids[1]) ids[2] = (ids[2] + 2) % eligible.size();
            const auto& s0 = samples[eligible[ids[0]]];
            const auto& s1 = samples[eligible[ids[1]]];
            const auto& s2 = samples[eligible[ids[2]]];
            const float area2 = std::fabs((s1.x - s0.x) * (s2.y - s0.y) -
                                          (s2.x - s0.x) * (s1.y - s0.y));
            if (area2 < 0.16f) continue;
            const std::array<const GlobalMotionSample*, 3> picked{ &s0, &s1, &s2 };
            std::array<float, 6> hypothesisMatrix{};
            std::array<float, 3> hypothesisX{}, hypothesisY{};
            for (const auto* sample : picked) {
                const float weight = std::clamp(sample->confidence, 0.0f, 1.0f);
                hypothesisMatrix[0] += weight;
                hypothesisMatrix[1] += weight * sample->x;
                hypothesisMatrix[2] += weight * sample->y;
                hypothesisMatrix[3] += weight * sample->x * sample->x;
                hypothesisMatrix[4] += weight * sample->x * sample->y;
                hypothesisMatrix[5] += weight * sample->y * sample->y;
                hypothesisX[0] += weight * sample->dx;
                hypothesisX[1] += weight * sample->x * sample->dx;
                hypothesisX[2] += weight * sample->y * sample->dx;
                hypothesisY[0] += weight * sample->dy;
                hypothesisY[1] += weight * sample->x * sample->dy;
                hypothesisY[2] += weight * sample->y * sample->dy;
            }
            if (detail::SolveSymmetric3x3(hypothesisMatrix, hypothesisX, modelX) &&
                detail::SolveSymmetric3x3(hypothesisMatrix, hypothesisY, modelY)) {
                hypothesisReady = true;
                break;
            }
        }
        if (!hypothesisReady) continue;

        float score = 0.0f;
        size_t support = 0;
        uint32_t quadrantMask = 0;
        for (const size_t index : eligible) {
            const auto& sample = samples[index];
            const float weight = std::clamp(sample.confidence, 0.0f, 1.0f);
            const float px = modelX[0] + modelX[1] * sample.x + modelX[2] * sample.y;
            const float py = modelY[0] + modelY[1] * sample.x + modelY[2] * sample.y;
            const float residual = std::hypot(sample.dx - px, sample.dy - py);
            if (residual >= ransacThreshold) continue;
            score += weight * (1.0f - residual / ransacThreshold);
            ++support;
            quadrantMask |= 1u << quadrantOf(sample.x, sample.y);
        }
        if (support < minSupport || countQuadrants(quadrantMask) < 3u) continue;
        score *= 0.75f + 0.25f * (float(countQuadrants(quadrantMask)) * 0.25f);
        if (score > bestRansacScore) {
            bestRansacScore = score;
            bestRansacSupport = support;
            bestQuadrantMask = quadrantMask;
            result.dx = modelX;
            result.dy = modelY;
        }
    }
    if (bestRansacSupport < minSupport || countQuadrants(bestQuadrantMask) < 3u ||
        bestRansacScore <= 1e-4f) return result;

    float robustWeight = 0.0f, robustResidual = 0.0f;
    size_t robustSupport = 0;
    uint32_t robustQuadrantMask = 0;
    for (int iteration = 0; iteration < 2; ++iteration) {
        accumulate(result.dx, result.dy, true, matrix, rhsX, rhsY,
                   robustWeight, robustResidual, robustSupport, robustQuadrantMask);
        if (robustSupport < minSupport || robustWeight <= 1e-4f ||
            countQuadrants(robustQuadrantMask) < 3u) return {};
        std::array<float, 3> nextX{}, nextY{};
        if (!detail::SolveSymmetric3x3(matrix, rhsX, nextX))
            nextX = std::array<float, 3>{ rhsX[0] / matrix[0], 0.0f, 0.0f };
        if (!detail::SolveSymmetric3x3(matrix, rhsY, nextY))
            nextY = std::array<float, 3>{ rhsY[0] / matrix[0], 0.0f, 0.0f };
        result.dx = nextX;
        result.dy = nextY;
    }

    accumulate(result.dx, result.dy, true, matrix, rhsX, rhsY,
               robustWeight, robustResidual, robustSupport, robustQuadrantMask);
    if (robustSupport < minSupport || robustWeight <= 1e-4f ||
        countQuadrants(robustQuadrantMask) < 3u) return {};
    result.support = robustSupport;
    result.coveredQuadrants = countQuadrants(robustQuadrantMask);
    result.spatialCoverage = static_cast<float>(result.coveredQuadrants) * 0.25f;
    result.meanResidual = robustResidual / robustWeight;
    const float supportConfidence = std::clamp(
        static_cast<float>(robustSupport) / 48.0f, 0.0f, 1.0f);
    const float inlierRatio = std::clamp(robustWeight / std::max(baseWeightSum, 1e-4f), 0.0f, 1.0f);
    result.confidence = std::clamp(
        supportConfidence * inlierRatio * std::exp(-result.meanResidual / robustScalePx) *
        result.spatialCoverage, 0.0f, 1.0f);
    result.valid = result.confidence >= 0.10f;
    return result;
}

// ----------------------------------------------- low-texture flow propagation --
// CPU reference for flow_propagate.hlsl. It is intentionally conservative:
// only low-confidence, flat target cells may be filled; trusted local matches
// remain immutable anchors. The path-luma barrier prevents a neighbour on the
// other side of a visible boundary from donating its motion vector.
struct FlowPropagationCell {
    float dx = 0.0f;
    float dy = 0.0f;
    float confidence = 0.0f;
    float sad = 0.0f;
    float uniqueness = 0.0f;
    float texture = 0.0f;
    float match = 0.0f;
    float edge = 0.0f;
    float luma = 0.0f;
};

struct FlowPropagationResult {
    FlowPropagationCell cell{};
    bool propagated = false;
    uint32_t anchorCount = 0;
    float totalWeight = 0.0f;
};

inline float FlowPropagationPathWeight(const std::vector<FlowPropagationCell>& grid,
                                       int width, int height,
                                       int x0, int y0, int x1, int y1) {
    const int dx = x1 - x0;
    const int dy = y1 - y0;
    const int steps = std::max(std::abs(dx), std::abs(dy));
    if (steps <= 0) return 1.0f;
    float previous = grid[static_cast<size_t>(y0 * width + x0)].luma;
    float maxJump = 0.0f;
    for (int step = 1; step <= steps; ++step) {
        const float u = static_cast<float>(step) / static_cast<float>(steps);
        const int x = step == steps ? x1 : std::clamp(
            static_cast<int>(std::lround(static_cast<float>(x0) + float(dx) * u)), 0, width - 1);
        const int y = step == steps ? y1 : std::clamp(
            static_cast<int>(std::lround(static_cast<float>(y0) + float(dy) * u)), 0, height - 1);
        const float current = grid[static_cast<size_t>(y * width + x)].luma;
        maxJump = std::max(maxJump, std::fabs(current - previous));
        previous = current;
    }
    return std::exp(-maxJump / 0.10f);
}

inline FlowPropagationResult PropagateLowTextureCell(
    const std::vector<FlowPropagationCell>& grid, int width, int height,
    int x, int y, int radius = 3, float minAnchorConfidence = 0.12f,
    float minOutputConfidence = 0.12f, float maxFlowPx = 320.0f) {
    FlowPropagationResult result;
    if (width <= 0 || height <= 0 || grid.size() != static_cast<size_t>(width * height) ||
        x < 0 || y < 0 || x >= width || y >= height) return result;
    const size_t targetIndex = static_cast<size_t>(y * width + x);
    const FlowPropagationCell target = grid[targetIndex];
    result.cell = target;
    if (!std::isfinite(target.dx) || !std::isfinite(target.dy) ||
        !std::isfinite(target.confidence) || !std::isfinite(target.luma) ||
        target.confidence >= minAnchorConfidence || target.texture >= 0.25f ||
        target.edge >= 0.35f) return result;

    const int safeRadius = std::clamp(radius, 1, 4);
    float totalWeight = 0.0f;
    float weightedFlowX = 0.0f, weightedFlowY = 0.0f;
    float weightedConfidence = 0.0f, weightedUniqueness = 0.0f;
    float weightedMatch = 0.0f, weightedSad = 0.0f;
    float minDistance = std::numeric_limits<float>::max();
    uint32_t anchorCount = 0;

    auto anchorWeight = [&](int nx, int ny, const FlowPropagationCell& cell) {
        if (!std::isfinite(cell.dx) || !std::isfinite(cell.dy) ||
            !std::isfinite(cell.confidence) || !std::isfinite(cell.luma) ||
            cell.confidence < minAnchorConfidence || std::hypot(cell.dx, cell.dy) > maxFlowPx)
            return 0.0f;
        const float colourWeight = std::exp(-std::fabs(target.luma - cell.luma) / 0.075f);
        const float edgeWeight = 1.0f - 0.5f * std::fabs(target.edge - cell.edge);
        const int ox = nx - x, oy = ny - y;
        const float distance2 = float(ox * ox + oy * oy);
        const float spatialWeight = std::exp(-distance2 / 8.0f);
        const float pathWeight = FlowPropagationPathWeight(grid, width, height, x, y, nx, ny);
        return std::clamp(cell.confidence, 0.0f, 1.0f) * colourWeight *
               edgeWeight * spatialWeight * pathWeight;
    };

    for (int ny = std::max(0, y - safeRadius); ny <= std::min(height - 1, y + safeRadius); ++ny) {
        for (int nx = std::max(0, x - safeRadius); nx <= std::min(width - 1, x + safeRadius); ++nx) {
            if (nx == x && ny == y) continue;
            const FlowPropagationCell& cell = grid[static_cast<size_t>(ny * width + nx)];
            const float weight = anchorWeight(nx, ny, cell);
            if (weight <= 1e-4f) continue;
            totalWeight += weight;
            weightedFlowX += cell.dx * weight;
            weightedFlowY += cell.dy * weight;
            weightedConfidence += std::clamp(cell.confidence, 0.0f, 1.0f) * weight;
            weightedUniqueness += std::clamp(cell.uniqueness, 0.0f, 1.0f) * weight;
            weightedMatch += std::clamp(cell.match, 0.0f, 1.0f) * weight;
            weightedSad += std::max(cell.sad, 0.0f) * weight;
            ++anchorCount;
        }
    }
    result.anchorCount = anchorCount;
    result.totalWeight = totalWeight;
    if (anchorCount < 2 || totalWeight < 0.40f) return result;

    float meanX = weightedFlowX / totalWeight;
    float meanY = weightedFlowY / totalWeight;
    const float robustScale = std::clamp(2.5f + std::hypot(meanX, meanY) * 0.08f, 3.0f, 9.0f);
    uint32_t inliers = 0;
    float robustWeightSum = 0.0f;
    float robustFlowX = 0.0f, robustFlowY = 0.0f;
    float robustConfidence = 0.0f, robustUniqueness = 0.0f;
    float robustMatch = 0.0f, robustSad = 0.0f, residualSum = 0.0f;

    for (int ny = std::max(0, y - safeRadius); ny <= std::min(height - 1, y + safeRadius); ++ny) {
        for (int nx = std::max(0, x - safeRadius); nx <= std::min(width - 1, x + safeRadius); ++nx) {
            if (nx == x && ny == y) continue;
            const FlowPropagationCell& cell = grid[static_cast<size_t>(ny * width + nx)];
            const float baseWeight = anchorWeight(nx, ny, cell);
            if (baseWeight <= 1e-4f) continue;
            const float residual = std::hypot(cell.dx - meanX, cell.dy - meanY);
            const float u = residual / robustScale;
            const float oneMinus = std::max(0.0f, 1.0f - u * u);
            const float weight = baseWeight * oneMinus * oneMinus;
            if (weight <= 1e-5f) continue;
            if (weight >= 0.05f) {
                ++inliers;
                minDistance = std::min(minDistance, std::hypot(float(nx - x), float(ny - y)));
            }
            robustWeightSum += weight;
            robustFlowX += cell.dx * weight;
            robustFlowY += cell.dy * weight;
            robustConfidence += std::clamp(cell.confidence, 0.0f, 1.0f) * weight;
            robustUniqueness += std::clamp(cell.uniqueness, 0.0f, 1.0f) * weight;
            robustMatch += std::clamp(cell.match, 0.0f, 1.0f) * weight;
            robustSad += std::max(cell.sad, 0.0f) * weight;
            residualSum += residual * weight;
        }
    }
    if (inliers < 2 || robustWeightSum < 0.25f) return result;

    meanX = robustFlowX / robustWeightSum;
    meanY = robustFlowY / robustWeightSum;
    const float meanResidual = residualSum / robustWeightSum;
    const float coherence = std::exp(-meanResidual / robustScale);
    const float support = std::clamp(robustWeightSum / 0.85f, 0.0f, 1.0f);
    const float locality = std::exp(-minDistance / 4.0f);
    const float averageConfidence = robustConfidence / robustWeightSum;
    const float propagatedConfidence = std::min(0.35f,
        averageConfidence * coherence * support * locality);
    if (!std::isfinite(meanX) || !std::isfinite(meanY) ||
        propagatedConfidence < minOutputConfidence || std::hypot(meanX, meanY) > maxFlowPx)
        return result;

    result.cell.dx = meanX;
    result.cell.dy = meanY;
    result.cell.confidence = propagatedConfidence;
    result.cell.sad = std::max(0.0f, robustSad / robustWeightSum);
    result.cell.uniqueness = std::clamp(
        (robustUniqueness / robustWeightSum) * coherence, 0.0f, 1.0f);
    result.cell.match = std::clamp((robustMatch / robustWeightSum) * coherence, 0.0f, 1.0f);
    // The target's own texture and edge terms are deliberately preserved.
    result.propagated = true;
    return result;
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
