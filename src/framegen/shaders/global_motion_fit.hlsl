// Robust dominant-scene affine motion prior.
// This pass runs once per source pair, not once per generated output frame.
// It samples a spatially distributed subset of the final coarse flow grid,
// selects a dominant affine model with deterministic RANSAC, then refines it
// with two Tukey IRLS rounds. The result is only a conservative prior for
// genuinely low-texture regions; confident local object flow always wins.
Texture2D<float4> texFlow : register(t0); // dx, dy in source px, confidence, SAD
RWTexture2D<float4> dstModel : register(u0); // 3x1 RGBA32F model record

cbuffer GlobalMotionParams : register(b0)
{
    uint2 flowSize;
    float minSampleConfidence;
    float robustScalePx;
    uint hypothesisCount;
    float maxModelFlowPx;
    uint configuredStride;
    uint padding;
}


#define sampleStride clamp(configuredStride, 2u, 4u)
static const uint kMinimumSupport = 16;
static const uint kMinimumCoveredQuadrants = 3;

struct NormalEquations
{
    float m00, m01, m02, m11, m12, m22;
    float bx0, bx1, bx2;
    float by0, by1, by2;
    float baseWeight, robustWeight, residualWeighted, inlierCount;
    uint quadrantMask;
};

uint HashIndex(uint value)
{
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    value ^= value >> 16;
    return value;
}

uint CountQuadrants(uint mask)
{
    return (mask & 1u) + ((mask >> 1) & 1u) +
           ((mask >> 2) & 1u) + ((mask >> 3) & 1u);
}

uint2 SampleCell(uint index, uint sampleWidth)
{
    const uint2 cell = uint2((index % sampleWidth) * sampleStride,
                             (index / sampleWidth) * sampleStride);
    return min(cell, flowSize - 1u);
}

float2 CellCoordinate(uint2 cell)
{
    return (float2(cell) + 0.5) / float2(flowSize) * 2.0 - 1.0;
}

uint QuadrantOf(float2 p)
{
    return (p.x >= 0.0 ? 1u : 0u) + (p.y >= 0.0 ? 2u : 0u);
}

// Probe deterministic pseudo-random locations until a usable flow sample is
// found. Sampling directly from the full grid (rather than the valid subset)
// made the earlier small RANSAC budget waste most hypotheses on rejected cells.
bool PickValidSample(uint seed, uint forbiddenA, uint forbiddenB, uint sampleCount,
                     uint sampleWidth, out uint selectedIndex,
                     out uint2 selectedCell, out float4 selectedFlow)
{
    selectedIndex = 0u;
    selectedCell = 0u;
    selectedFlow = 0.0;
    [loop]
    for (uint attempt = 0u; attempt < 64u; ++attempt)
    {
        const uint index = HashIndex(seed + attempt * 0x9e3779b9u) % sampleCount;
        if (index == forbiddenA || index == forbiddenB) continue;
        const uint2 cell = SampleCell(index, sampleWidth);
        const float4 flow = texFlow.Load(int3(cell, 0));
        if (!all(isfinite(flow)) || saturate(flow.z) < minSampleConfidence) continue;
        selectedIndex = index;
        selectedCell = cell;
        selectedFlow = flow;
        return true;
    }
    return false;
}

bool SolveThreePoints(float2 p0, float2 p1, float2 p2,
                      float2 v0, float2 v1, float2 v2,
                      out float3 modelX, out float3 modelY)
{
    const float2 d1 = p1 - p0;
    const float2 d2 = p2 - p0;
    const float det = d1.x * d2.y - d2.x * d1.y;
    if (abs(det) < 0.08)
    {
        modelX = 0.0;
        modelY = 0.0;
        return false;
    }
    const float invDet = rcp(det);
    modelX.y = ((v1.x - v0.x) * d2.y - (v2.x - v0.x) * d1.y) * invDet;
    modelX.z = (d1.x * (v2.x - v0.x) - d2.x * (v1.x - v0.x)) * invDet;
    modelX.x = v0.x - modelX.y * p0.x - modelX.z * p0.y;
    modelY.y = ((v1.y - v0.y) * d2.y - (v2.y - v0.y) * d1.y) * invDet;
    modelY.z = (d1.x * (v2.y - v0.y) - d2.x * (v1.y - v0.y)) * invDet;
    modelY.x = v0.y - modelY.y * p0.x - modelY.z * p0.y;
    return all(isfinite(modelX)) && all(isfinite(modelY));
}

float2 PredictMotion(float3 modelX, float3 modelY, float2 p)
{
    return float2(modelX.x + modelX.y * p.x + modelX.z * p.y,
                  modelY.x + modelY.y * p.x + modelY.z * p.y);
}

void ClearSums(out NormalEquations sums)
{
    sums.m00 = sums.m01 = sums.m02 = sums.m11 = sums.m12 = sums.m22 = 0.0;
    sums.bx0 = sums.bx1 = sums.bx2 = 0.0;
    sums.by0 = sums.by1 = sums.by2 = 0.0;
    sums.baseWeight = sums.robustWeight = sums.residualWeighted = sums.inlierCount = 0.0;
    sums.quadrantMask = 0u;
}

void AccumulateRobust(float3 modelX, float3 modelY, out NormalEquations sums,
                      uint sampleWidth, uint sampleHeight)
{
    ClearSums(sums);
    [loop]
    for (uint sy = 0; sy < sampleHeight; ++sy)
    {
        [loop]
        for (uint sx = 0; sx < sampleWidth; ++sx)
        {
            const uint2 cell = min(uint2(sx, sy) * sampleStride, flowSize - 1u);
            const float4 flow = texFlow.Load(int3(cell, 0));
            const float base = saturate(flow.z);
            if (!all(isfinite(flow)) || base < minSampleConfidence) continue;
            const float2 p = CellCoordinate(cell);
            const float2 predicted = PredictMotion(modelX, modelY, p);
            const float residual = length(flow.xy - predicted);
            const float u = residual / max(robustScalePx, 0.5);
            const float oneMinus = max(0.0, 1.0 - u * u);
            const float weight = base * oneMinus * oneMinus; // Tukey biweight
            sums.baseWeight += base;
            if (weight <= 1e-5) continue;

            sums.m00 += weight;
            sums.m01 += weight * p.x;
            sums.m02 += weight * p.y;
            sums.m11 += weight * p.x * p.x;
            sums.m12 += weight * p.x * p.y;
            sums.m22 += weight * p.y * p.y;
            sums.bx0 += weight * flow.x;
            sums.bx1 += weight * p.x * flow.x;
            sums.bx2 += weight * p.y * flow.x;
            sums.by0 += weight * flow.y;
            sums.by1 += weight * p.x * flow.y;
            sums.by2 += weight * p.y * flow.y;
            sums.robustWeight += weight;
            sums.residualWeighted += weight * residual;
            sums.inlierCount += 1.0;
            sums.quadrantMask |= 1u << QuadrantOf(p);
        }
    }
}

bool SolveNormalEquations(NormalEquations sums, out float3 modelX, out float3 modelY)
{
    const float a = sums.m00, b = sums.m01, c = sums.m02;
    const float d = sums.m11, e = sums.m12, f = sums.m22;
    const float det = a * (d * f - e * e)
                    - b * (b * f - c * e)
                    + c * (b * e - c * d);
    if (abs(det) < 1e-8 || !isfinite(det) || a <= 1e-6)
    {
        modelX = float3(sums.bx0 / max(a, 1e-6), 0.0, 0.0);
        modelY = float3(sums.by0 / max(a, 1e-6), 0.0, 0.0);
        return a > 1e-6 && all(isfinite(modelX)) && all(isfinite(modelY));
    }

    const float invDet = rcp(det);
    modelX.x = (sums.bx0 * (d * f - e * e)
              - b * (sums.bx1 * f - e * sums.bx2)
              + c * (sums.bx1 * e - d * sums.bx2)) * invDet;
    modelX.y = (a * (sums.bx1 * f - e * sums.bx2)
              - sums.bx0 * (b * f - c * e)
              + c * (b * sums.bx2 - c * sums.bx1)) * invDet;
    modelX.z = (a * (d * sums.bx2 - e * sums.bx1)
              - b * (b * sums.bx2 - c * sums.bx1)
              + sums.bx0 * (b * e - c * d)) * invDet;
    modelY.x = (sums.by0 * (d * f - e * e)
              - b * (sums.by1 * f - e * sums.by2)
              + c * (sums.by1 * e - d * sums.by2)) * invDet;
    modelY.y = (a * (sums.by1 * f - e * sums.by2)
              - sums.by0 * (b * f - c * e)
              + c * (b * sums.by2 - c * sums.by1)) * invDet;
    modelY.z = (a * (d * sums.by2 - e * sums.by1)
              - b * (b * sums.by2 - c * sums.by1)
              + sums.by0 * (b * e - c * d)) * invDet;
    return all(isfinite(modelX)) && all(isfinite(modelY));
}

void ClearModel()
{
    dstModel[uint2(0, 0)] = 0.0;
    dstModel[uint2(1, 0)] = 0.0;
    dstModel[uint2(2, 0)] = 0.0;
}

groupshared float gTotalBaseWeight;
groupshared uint gTotalSupport;
groupshared float gScores[64];
groupshared float3 gCandidateX[64];
groupshared float3 gCandidateY[64];
groupshared uint gCandidateSupport[64];
groupshared uint gCandidateQuadrants[64];

// One 64-lane group evaluates independent RANSAC hypotheses in parallel.
// The older single-lane implementation serially scored every hypothesis over
// the entire flow grid; that made a tiny fit dispatch unexpectedly expensive
// on integrated GPUs. Only the final robust normal-equation refinement is
// reduced to lane 0.
[numthreads(64, 1, 1)]
void main(uint3 groupThread : SV_GroupThreadID)
{
    const uint lane = groupThread.x;
    if (lane == 0u)
    {
        gTotalBaseWeight = 0.0;
        gTotalSupport = 0u;
        if (all(flowSize > 0u))
        {
            const uint sampleWidth0 = (flowSize.x + sampleStride - 1u) / sampleStride;
            const uint sampleHeight0 = (flowSize.y + sampleStride - 1u) / sampleStride;
            [loop]
            for (uint sy = 0; sy < sampleHeight0; ++sy)
            {
                [loop]
                for (uint sx = 0; sx < sampleWidth0; ++sx)
                {
                    const uint2 cell = min(uint2(sx, sy) * sampleStride, flowSize - 1u);
                    const float4 flow = texFlow.Load(int3(cell, 0));
                    const float confidence = saturate(flow.z);
                    if (!all(isfinite(flow)) || confidence < minSampleConfidence) continue;
                    gTotalBaseWeight += confidence;
                    gTotalSupport++;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (any(flowSize == 0u))
    {
        if (lane == 0u) ClearModel();
        return;
    }

    const uint sampleWidth = (flowSize.x + sampleStride - 1u) / sampleStride;
    const uint sampleHeight = (flowSize.y + sampleStride - 1u) / sampleStride;
    const uint sampleCount = sampleWidth * sampleHeight;
    const uint tests = clamp(hypothesisCount, 1u, 64u);
    if (sampleCount < 12u || gTotalSupport < kMinimumSupport ||
        gTotalBaseWeight <= 1e-4)
    {
        if (lane == 0u)
        {
            ClearModel();
            dstModel[uint2(2, 0)] = float4(gTotalBaseWeight, 0.0, 0.0, 0.0);
        }
        return;
    }

    float3 candidateX = 0.0;
    float3 candidateY = 0.0;
    bool hypothesisReady = false;
    if (lane < tests)
    {
        [loop]
        for (uint tripletAttempt = 0u; tripletAttempt < 8u; ++tripletAttempt)
        {
            uint i0, i1, i2;
            uint2 c0, c1, c2;
            float4 f0, f1, f2;
            const uint seed = lane * 0x45d9f3bu + tripletAttempt * 0x119de1f3u;
            if (!PickValidSample(HashIndex(seed + 17u), 0xffffffffu, 0xffffffffu,
                                 sampleCount, sampleWidth, i0, c0, f0)) continue;
            if (!PickValidSample(HashIndex(seed + 53u), i0, 0xffffffffu,
                                 sampleCount, sampleWidth, i1, c1, f1)) continue;
            if (!PickValidSample(HashIndex(seed + 97u), i0, i1,
                                 sampleCount, sampleWidth, i2, c2, f2)) continue;

            const float2 p0 = CellCoordinate(c0);
            const float2 p1 = CellCoordinate(c1);
            const float2 p2 = CellCoordinate(c2);
            const float area2 = abs((p1.x - p0.x) * (p2.y - p0.y) -
                                    (p2.x - p0.x) * (p1.y - p0.y));
            if (area2 < 0.16) continue;
            if (!SolveThreePoints(p0, p1, p2, f0.xy, f1.xy, f2.xy,
                                  candidateX, candidateY)) continue;
            hypothesisReady = true;
            break;
        }
    }

    float score = -1.0;
    uint support = 0u;
    uint quadrantMask = 0u;
    if (hypothesisReady)
    {
        score = 0.0;
        const float ransacThreshold = max(robustScalePx * 1.5, 1.0);
        [loop]
        for (uint sy = 0; sy < sampleHeight; ++sy)
        {
            [loop]
            for (uint sx = 0; sx < sampleWidth; ++sx)
            {
                const uint2 cell = min(uint2(sx, sy) * sampleStride, flowSize - 1u);
                const float4 flow = texFlow.Load(int3(cell, 0));
                const float confidence = saturate(flow.z);
                if (!all(isfinite(flow)) || confidence < minSampleConfidence) continue;
                const float2 p = CellCoordinate(cell);
                const float residual = length(flow.xy - PredictMotion(candidateX, candidateY, p));
                if (residual >= ransacThreshold) continue;
                score += confidence * (1.0 - residual / ransacThreshold);
                support++;
                quadrantMask |= 1u << QuadrantOf(p);
            }
        }
        const uint coveredQuadrants = CountQuadrants(quadrantMask);
        if (support < kMinimumSupport || coveredQuadrants < kMinimumCoveredQuadrants)
            score = -1.0;
        else
            score *= 0.75 + 0.25 * (float(coveredQuadrants) * 0.25);
    }

    gScores[lane] = score;
    gCandidateX[lane] = candidateX;
    gCandidateY[lane] = candidateY;
    gCandidateSupport[lane] = support;
    gCandidateQuadrants[lane] = quadrantMask;
    GroupMemoryBarrierWithGroupSync();

    if (lane != 0u) return;

    float bestScore = -1.0;
    float3 bestX = 0.0;
    float3 bestY = 0.0;
    [unroll]
    for (uint hypothesis = 0u; hypothesis < 64u; ++hypothesis)
    {
        if (gScores[hypothesis] > bestScore)
        {
            bestScore = gScores[hypothesis];
            bestX = gCandidateX[hypothesis];
            bestY = gCandidateY[hypothesis];
        }
    }

    if (bestScore <= 1e-4)
    {
        ClearModel();
        dstModel[uint2(2, 0)] = float4(gTotalBaseWeight, 0.0, 0.0, 0.0);
        return;
    }

    // Two Tukey IRLS rounds refine the selected dominant-motion hypothesis.
    [unroll]
    for (int iteration = 0; iteration < 2; ++iteration)
    {
        NormalEquations sums;
        AccumulateRobust(bestX, bestY, sums, sampleWidth, sampleHeight);
        if (sums.inlierCount < kMinimumSupport || sums.robustWeight <= 1e-4) break;
        float3 nextX, nextY;
        if (!SolveNormalEquations(sums, nextX, nextY)) break;
        bestX = nextX;
        bestY = nextY;
    }

    NormalEquations finalSums;
    AccumulateRobust(bestX, bestY, finalSums, sampleWidth, sampleHeight);
    const float meanResidual = finalSums.robustWeight > 1e-4
        ? finalSums.residualWeighted / finalSums.robustWeight : 1e9;
    const uint coveredQuadrants = CountQuadrants(finalSums.quadrantMask);
    const float coverageConfidence = float(coveredQuadrants) * 0.25;
    const float supportConfidence = saturate(finalSums.inlierCount / 48.0);
    const float inlierRatio = saturate(finalSums.robustWeight / max(gTotalBaseWeight, 1e-4));
    const float modelConfidence = supportConfidence * inlierRatio *
                                  exp(-meanResidual / max(robustScalePx, 0.5)) *
                                  coverageConfidence;

    const float2 corner0 = PredictMotion(bestX, bestY, float2(-1.0, -1.0));
    const float2 corner1 = PredictMotion(bestX, bestY, float2( 1.0, -1.0));
    const float2 corner2 = PredictMotion(bestX, bestY, float2(-1.0,  1.0));
    const float2 corner3 = PredictMotion(bestX, bestY, float2( 1.0,  1.0));
    const float maxCornerFlow = max(max(length(corner0), length(corner1)),
                                    max(length(corner2), length(corner3)));
    const bool valid = finalSums.inlierCount >= kMinimumSupport &&
                       coveredQuadrants >= kMinimumCoveredQuadrants &&
                       meanResidual <= robustScalePx * 1.5 &&
                       modelConfidence >= 0.10 &&
                       maxCornerFlow <= max(maxModelFlowPx, 1.0) &&
                       all(isfinite(bestX)) && all(isfinite(bestY));

    dstModel[uint2(0, 0)] = valid
        ? float4(bestX.x, bestX.y, bestX.z, bestY.x) : 0.0;
    dstModel[uint2(1, 0)] = valid
        ? float4(bestY.y, bestY.z, modelConfidence, finalSums.inlierCount) : 0.0;
    dstModel[uint2(2, 0)] = float4(gTotalBaseWeight, meanResidual, valid ? 1.0 : 0.0,
                                   coverageConfidence);
}
