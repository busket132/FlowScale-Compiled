// FlowScale pure-math test suite.
//
// Deliberately dependency-free (no Windows/D3D headers): it validates the
// pacing state machine and the optical-flow reference math that the HLSL
// shaders implement, and it builds on any OS (CI runs it on Linux).
//
//   cmake -B build-tests -DFLOWSCALE_BUILD_TESTS=ON && cmake --build build-tests && ctest
#include "../src/core/PacerMath.h"
#include "../src/core/FlowMath.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <array>
#include <utility>

using namespace fs;

static int g_failed = 0;
#define CHECK(cond) do { \
    if (!(cond)) { printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); ++g_failed; } \
} while (0)

static bool Near(double a, double b, double eps = 1e-6) { return std::fabs(a - b) <= eps; }

// ------------------------------------------------------------------ pacing --
static void TestFrameSlotTimestamps() {
    const double a = 10.0;
    const double b = 10.020;
    const double delay = 0.050;
    CHECK(Near(fs::FrameSlotTimestamp(a, b, 0, 2, delay), 10.050));
    CHECK(Near(fs::FrameSlotTimestamp(a, b, 1, 2, delay), 10.060));
    CHECK(Near(fs::FrameSlotTimestamp(a, b, 2, 2, delay), 10.070));
    CHECK(Near(fs::FrameSlotTimestamp(a, b, 1, 3, delay), 10.0566666667, 1e-8));
    CHECK(Near(fs::FrameSlotTimestamp(a, b, 2, 3, delay), 10.0633333333, 1e-8));
    CHECK(Near(fs::FrameSlotTimestamp(a, b, 4, 5, delay), 10.066));
    CHECK(Near(fs::FrameSlotTimestamp(a, b, 5, 5, delay), 10.070));
}

static void TestFramePacingSchedulerBuildsOrderedDeadlines() {
    const auto schedule = FramePacingScheduler::BuildSegment(10.0, 10.033, 2);
    CHECK(schedule.count == 2);
    CHECK(schedule.frames[0].generated);
    CHECK(Near(schedule.frames[0].t, 0.5));
    CHECK(Near(schedule.frames[0].pts, 10.0165));
    CHECK(!schedule.frames[1].generated);
    CHECK(Near(schedule.frames[1].t, 1.0));
    CHECK(Near(schedule.frames[1].pts, 10.033));

    const auto x5 = FramePacingScheduler::BuildSegment(1.0, 1.050, 99);
    CHECK(x5.count == 5); // factor is bounded to the supported x5 path
    for (size_t i = 0; i < x5.count; ++i) {
        CHECK(x5.frames[i].pts > 1.0);
        CHECK(x5.frames[i].pts <= 1.050 + 1e-9);
        CHECK(Near(x5.frames[i].t, double(i + 1) / 5.0));
        CHECK(Near(x5.frames[i].pts, 1.0 + 0.010 * double(i + 1)));
        if (i > 0) CHECK(x5.frames[i].pts > x5.frames[i - 1].pts);
        CHECK(x5.frames[i].generated == (i + 1 < x5.count));
    }

    CHECK(FramePacingScheduler::BuildSegment(2.0, 2.0, 2).count == 0);
    CHECK(FramePacingScheduler::BuildSegment(2.0, 1.0, 2).count == 0);
}

static void TestGeneratedOnlyScheduleMarksEverySlotGenerated() {
    const auto schedule = FramePacingScheduler::BuildGeneratedOnlySegment(
        5.0, 5.050, 5);
    CHECK(schedule.count == 5);
    for (size_t i = 0; i < schedule.count; ++i) {
        CHECK(schedule.frames[i].generated);
        CHECK(Near(schedule.frames[i].t, double(i + 1) / 5.0));
        CHECK(Near(schedule.frames[i].pts, 5.0 + 0.010 * double(i + 1)));
        if (i > 0) CHECK(schedule.frames[i].pts > schedule.frames[i - 1].pts);
    }
    CHECK(Near(schedule.frames.front().t, 0.2));
    CHECK(Near(schedule.frames.back().t, 1.0));
    CHECK(FramePacingScheduler::BuildGeneratedOnlySegment(2.0, 2.0, 5).count == 0);
    CHECK(FramePacingScheduler::BuildGeneratedOnlySegment(2.0, 1.0, 5).count == 0);
}

static void TestSchedulerSleepHintIsBounded() {
    CHECK(Near(FramePacingScheduler::SleepHint(1.0, 1.010), 0.001));
    CHECK(Near(FramePacingScheduler::SleepHint(1.0, 1.0002), 0.0002));
    CHECK(Near(FramePacingScheduler::SleepHint(1.0, 0.9), 0.0));
    CHECK(Near(FramePacingScheduler::SleepHint(1.0, 2.0, 0.0), 0.0));
}

static void TestRecommendedPlayoutDelay() {
    const double x2 = RecommendedPlayoutDelay(0.020, 2, 5.0, 3.0, 144.0);
    const double x4 = RecommendedPlayoutDelay(0.020, 4, 5.0, 3.0, 144.0);
    const double off = RecommendedPlayoutDelay(0.020, 1, 0.0, 0.0, 144.0);
    CHECK(x2 > 0.024 && x2 < 0.026);
    CHECK(x4 > x2 && x4 < 0.037);
    CHECK(Near(off, 0.008)); // clamp minimum dominates a 144 Hz refresh interval
    CHECK(Near(RecommendedPlayoutDelay(0.020, 2, 1000.0, 1000.0, 60.0), 0.120));
}

static void TestPacerX2Schedule() {
    PacerMath p(1.0, 2);
    p.OnSourceFrame(0.0);
    CHECK(p.Tick(0.0).kind == TickDecision::Kind::Skip);
    p.OnSourceFrame(0.033);
    CHECK(p.Tick(0.033).kind == TickDecision::Kind::Real);
    auto midAB = p.Tick(0.049);
    CHECK(midAB.kind == TickDecision::Kind::Generated);
    CHECK(Near(midAB.t, 0.5));
    CHECK(p.Tick(0.050).kind == TickDecision::Kind::Skip); // one generated slot per interval
    p.OnSourceFrame(0.066);
    CHECK(p.Tick(0.066).kind == TickDecision::Kind::Real);
    auto midBC = p.Tick(0.083);
    CHECK(midBC.kind == TickDecision::Kind::Generated);
    CHECK(Near(midBC.t, 0.5));
}

static void TestPacerX3Schedule() {
    PacerMath p(1.0, 3);
    p.OnSourceFrame(0.0);
    p.OnSourceFrame(0.030);
    CHECK(p.Tick(0.030).kind == TickDecision::Kind::Real);
    const auto one = p.Tick(0.040);
    const auto two = p.Tick(0.050);
    CHECK(one.kind == TickDecision::Kind::Generated);
    CHECK(two.kind == TickDecision::Kind::Generated);
    CHECK(Near(one.t, 1.0 / 3.0));
    CHECK(Near(two.t, 2.0 / 3.0));
}

static void TestPacerX4Schedule() {
    PacerMath p(1.0, 4);
    p.OnSourceFrame(0.0);
    p.OnSourceFrame(0.040);
    CHECK(p.Tick(0.040).kind == TickDecision::Kind::Real);
    const auto one = p.Tick(0.050);
    const auto two = p.Tick(0.060);
    const auto three = p.Tick(0.070);
    CHECK(one.kind == TickDecision::Kind::Generated);
    CHECK(two.kind == TickDecision::Kind::Generated);
    CHECK(three.kind == TickDecision::Kind::Generated);
    CHECK(Near(one.t, 0.25));
    CHECK(Near(two.t, 0.50));
    CHECK(Near(three.t, 0.75));
}

static void TestPacerOffModeShowsRealFrames() {
    PacerMath p(1.0, 1);
    p.OnSourceFrame(0.0);
    CHECK(p.Tick(0.0).kind == TickDecision::Kind::Real);
    p.OnSourceFrame(0.016);
    CHECK(p.Tick(0.016).kind == TickDecision::Kind::Real);
    CHECK(p.Tick(0.024).kind == TickDecision::Kind::Skip);
}


static void TestPacer144HzChoosesNearestX2Sample() {
    PacerMath p(1.0, 2);
    p.OnSourceFrame(0.0);
    p.OnSourceFrame(1.0 / 60.0);
    CHECK(p.Tick(1.0 / 60.0).kind == TickDecision::Kind::Real);

    // 144 Hz output refreshes do not coincide with the ideal 120 Hz X2 cadence.
    // Select the nearest temporal slot, but pass the slot's exact t (.5) to
    // the shader rather than the wall-clock phase (.416), which caused uneven
    // motion vectors and a non-midpoint sample.
    const auto first = p.Tick(1.0 / 60.0 + 1.0 / 144.0);
    CHECK(first.kind == TickDecision::Kind::Generated);
    CHECK(Near(first.t, 0.5, 1e-5));
    CHECK(p.Tick(1.0 / 60.0 + 2.0 / 144.0).kind == TickDecision::Kind::Skip);
}

static void TestPacerPredictiveExtrapolation() {
    PacerMath p(1.04, 2);
    p.OnSourceFrame(0.0);
    p.OnSourceFrame(0.016);
    CHECK(p.Tick(0.016).kind == TickDecision::Kind::Real);
    const auto interior = p.Tick(0.024);
    CHECK(interior.kind == TickDecision::Kind::Generated);
    CHECK(Near(interior.t, 0.5));
    CHECK(p.Tick(0.032).kind == TickDecision::Kind::Current); // endpoint shown once
    const auto extrapolated = p.Tick(0.03248);
    CHECK(extrapolated.kind == TickDecision::Kind::Generated);
    CHECK(Near(extrapolated.t, 1.03));
    CHECK(p.Tick(0.034).kind == TickDecision::Kind::Skip); // no duplicate endpoint after clamp
}

static void TestPacerSkipsStaleSamplesAfterLateTick() {
    PacerMath p(1.0, 4);
    p.OnSourceFrame(0.0);
    p.OnSourceFrame(0.040);
    CHECK(p.Tick(0.040).kind == TickDecision::Kind::Real);
    const auto late = p.Tick(0.067); // phase .675; do not emit stale t=.25
    CHECK(late.kind == TickDecision::Kind::Generated);
    CHECK(Near(late.t, 0.75));
    CHECK(p.Tick(0.070).kind == TickDecision::Kind::Skip); // nearest .75 slot was emitted at t=.675
}

static void TestPacerRejectsDuplicateAndOutOfOrderTimestamps() {
    PacerMath p(1.0, 2);
    p.OnSourceFrame(1.0);
    p.OnSourceFrame(1.0);
    p.OnSourceFrame(0.9);
    CHECK(p.Tick(1.0).kind == TickDecision::Kind::Skip);
    p.OnSourceFrame(1.016);
    CHECK(p.Tick(1.016).kind == TickDecision::Kind::Real);
}

static void TestPacerLargeGapResetsToCurrent() {
    PacerMath p(1.04, 2);
    p.OnSourceFrame(0.0);
    p.OnSourceFrame(0.5);
    CHECK(p.Tick(0.5).kind == TickDecision::Kind::Current);
    CHECK(p.Tick(0.55).kind == TickDecision::Kind::Skip);
}


static void TestPacerDoesNotDoublePresentSourceEndpoint() {
    PacerMath p(1.0, 2);
    p.OnSourceFrame(0.0);
    p.OnSourceFrame(0.020);
    CHECK(p.Tick(0.020).kind == TickDecision::Kind::Real);       // A
    CHECK(p.Tick(0.030).kind == TickDecision::Kind::Generated);  // A/B midpoint
    CHECK(p.Tick(0.041).kind == TickDecision::Kind::Current);    // B endpoint
    CHECK(p.Tick(0.048).kind == TickDecision::Kind::Skip);       // hold B
    p.OnSourceFrame(0.040);
    CHECK(p.Tick(0.050).kind == TickDecision::Kind::Skip);       // B already shown
    CHECK(p.Tick(0.060).kind == TickDecision::Kind::Generated);  // B/C midpoint
}

static void TestPacerMonotonicAndBounded() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> jitter(0.0, 0.0015);
    PacerMath p(1.04, 2);
    double now = 0.0;
    double arrival = 0.0;
    p.OnSourceFrame(arrival);
    double lastT = -1.0;
    for (int i = 0; i < 20000; ++i) {
        now += 1.0 / 240.0;
        if (now >= arrival + 1.0 / 60.0 + jitter(rng)) {
            arrival += 1.0 / 60.0;
            p.OnSourceFrame(arrival);
        }
        const auto d = p.Tick(now);
        if (d.kind == TickDecision::Kind::Generated) {
            CHECK(d.t >= 0.0 && d.t <= 1.08 + 1e-9);
            CHECK(d.t >= lastT - 1e-9);
            lastT = d.t;
        } else if (d.kind == TickDecision::Kind::Real || d.kind == TickDecision::Kind::Current) {
            lastT = -1.0;
        }
    }
}

// --------------------------------------------------------------- flow math --
static void TestMatchConfidenceRejectsAmbiguousPatches() {
    // Uniform/flat regions must not receive arbitrary motion vectors.
    CHECK(Near(fs::flow::MatchConfidence(0.0f, 0.0f, 0.0f), 0.0f));
    CHECK(Near(fs::flow::MatchConfidence(0.1f, 0.1f, 0.08f), 0.0f));

    // A textured patch with a clearly better match should be trusted.
    const float confident = fs::flow::MatchConfidence(0.1f, 0.6f, 0.08f);
    CHECK(confident > 0.8f && confident <= 1.0f);

    // Poor photometric match is rejected even when the winner is unique.
    CHECK(Near(fs::flow::MatchConfidence(3.0f, 4.0f, 0.08f), 0.0f));
}

static void TestFlowConfidenceDoesNotDecayAcrossPyramidLevels() {
    // A coarse vector is a search seed. Fine-level evidence must not be
    // multiplied by the same weak prior repeatedly at every pyramid level.
    const float recovered = fs::flow::CombineFlowConfidence(0.9f, 0.9f, 0.9f, 0.0f);
    const float trusted = fs::flow::CombineFlowConfidence(0.9f, 0.9f, 0.9f, 1.0f);
    CHECK(recovered > 0.70f);
    CHECK(Near(recovered, trusted));
    CHECK(trusted <= 1.0f);
    CHECK(Near(fs::flow::CombineFlowConfidence(0.0f, 1.0f, 1.0f, 1.0f), 0.0f));
    CHECK(Near(fs::flow::CombineFlowConfidence(1.0f, 1.0f, 1.0f, 0.0f), 1.0f));
}

static void TestFlowGridSamplesAreCellCentered() {
    // 2560/24 produces a 107-cell grid. Every level must use the centre of
    // its normalized texture cell, not block*step (a half-cell offset).
    CHECK(Near(fs::flow::GridCellCenterIndex(0, 640, 107), 2.4906542f, 1e-5f));
    CHECK(Near(fs::flow::GridCellCenterIndex(53, 640, 107), 319.5f, 1e-5f));
    CHECK(Near(fs::flow::GridCellCenterIndex(106, 640, 107), 636.50934f, 1e-4f));
    CHECK(Near(fs::flow::GridCellCenterIndex(0, 40, 4), 4.5f));
    CHECK(Near(fs::flow::GridCellCenterIndex(3, 40, 4), 34.5f));
    CHECK(Near(fs::flow::GridCellCenterIndex(0, 640, 0), 0.0f));
}

static void TestNormalizedUniquenessAndStructureTensor() {
    CHECK(Near(fs::flow::NormalizedPeakUniqueness(0.1f, 0.1f), 0.0f));
    CHECK(fs::flow::NormalizedPeakUniqueness(0.05f, 0.055f) > 0.20f);
    CHECK(fs::flow::NormalizedPeakUniqueness(0.05f, 0.20f) > 0.90f);
    CHECK(Near(fs::flow::StructureTensorMinEigenvalue(0.04f, 0.0f, 0.0f), 0.0f));
    CHECK(fs::flow::StructureTensorMinEigenvalue(0.04f, 0.0f, 0.04f) > 0.039f);
    CHECK(fs::flow::StructureTensorConfidence(0.04f, 0.0f, 0.0f) < 1e-6f);
    CHECK(fs::flow::StructureTensorConfidence(0.04f, 0.0f, 0.04f) > 0.99f);
}

static void TestDistinctPeakUniquenessIgnoresSameBasinNeighbors() {
    // The adjacent 0.11 costs belong to the same broad minimum as the 0.10
    // winner. The true competing peak is 0.15, outside the 3x3 suppression
    // window. Measuring against 0.11 would artificially collapse uniqueness.
    std::vector<float> costs(25, 0.90f);
    costs[2 * 5 + 2] = 0.10f;
    costs[2 * 5 + 1] = 0.11f;
    costs[2 * 5 + 3] = 0.11f;
    costs[1 * 5 + 2] = 0.11f;
    costs[3 * 5 + 2] = 0.11f;
    costs[0 * 5 + 0] = 0.15f;

    const float distinct = fs::flow::DistinctPeakUniqueness(costs, 5, 5, 2, 2, 1);
    CHECK(Near(distinct, (0.15f - 0.10f) / 0.15f * 2.5f, 1e-5f));
    CHECK(distinct > 0.80f);

    // If no spatially distinct candidate exists, do not claim a unique match.
    std::vector<float> localOnly(9, 0.10f);
    CHECK(Near(fs::flow::DistinctPeakUniqueness(localOnly, 3, 3, 1, 1, 1), 0.0f));
    CHECK(Near(fs::flow::DistinctPeakUniqueness({}, 0, 0, 0, 0, 1), 0.0f));
}

static void TestPyramidConfidenceUsesGlobalUniquenessAndLocalEvidence() {
    const float globalUnique = 0.85f;
    const float texture = 0.75f;
    const float match = 0.90f;
    const float combined = fs::flow::CombinePyramidConfidence(globalUnique, texture, match);
    CHECK(Near(combined, globalUnique * texture * match));

    // Several refinement levels re-evaluate local evidence but do not replace
    // the coarsest level's uniqueness with a second-best adjacent 3x3 sample.
    float confidence = combined;
    for (int level = 0; level < 5; ++level)
        confidence = fs::flow::CombinePyramidConfidence(globalUnique, texture, match);
    CHECK(Near(confidence, combined));
    CHECK(confidence > 0.57f);
}

static void TestForwardBackwardConfidence() {
    CHECK(Near(fs::flow::ForwardBackwardConfidence(0.0f, 2.5f), 1.0f));
    CHECK(Near(fs::flow::ForwardBackwardConfidence(1.25f, 2.5f), 1.0f));
    CHECK(Near(fs::flow::ForwardBackwardConfidence(3.75f, 2.5f), 0.0f));
    CHECK(fs::flow::ForwardBackwardConfidence(2.5f, 2.5f) > 0.0f);
    CHECK(fs::flow::ForwardBackwardConfidence(2.5f, 2.5f) < 1.0f);
}

static void TestPyramidSearchRangeMatchesConfiguredHierarchy() {
    // Balanced 1440p: 4 * 64px at the coarsest level, 1px residual
    // searches at each finer level, plus the final half-resolution refinement.
    CHECK(Near(fs::flow::PyramidSearchRangePixels(4, 1, 6), 321.0f));
    // Quality has a wider coarsest search and two-pixel residual windows.
    CHECK(Near(fs::flow::PyramidSearchRangePixels(7, 2, 6), 577.0f));
    CHECK(Near(fs::flow::PyramidSearchRangePixels(4, 1, 0), 0.0f));
}

static void TestParabolaSubPixel() {
    CHECK(Near(fs::flow::ParabolaSubPixel(2.0f, 1.0f, 2.0f), 0.0f));
    // Parabola through (-1,3),(0,1),(1,2): vertex at x = 1/6 (slightly right).
    CHECK(Near(fs::flow::ParabolaSubPixel(3.0f, 1.0f, 2.0f), 1.0f / 6.0f, 1e-6f));
    // Symmetric is 0; flat is 0.
    CHECK(Near(fs::flow::ParabolaSubPixel(1.0f, 1.0f, 1.0f), 0.0f));
    // Clamped to +/-0.5.
    CHECK(std::fabs(fs::flow::ParabolaSubPixel(4.0f, 0.0f, 2.0f)) <= 0.5f + 1e-6f);
}

static void TestBilinearSample() {
    std::vector<float> img = {
        0, 10,
        20, 30,
    };
    CHECK(Near(fs::flow::BilinearSample(img, 2, 2, 0, 0), 0.0f));
    CHECK(Near(fs::flow::BilinearSample(img, 2, 2, 1, 0), 10.0f));
    CHECK(Near(fs::flow::BilinearSample(img, 2, 2, 0.5, 0), 5.0f));
    CHECK(Near(fs::flow::BilinearSample(img, 2, 2, 0.5, 0.5), 15.0f));
    // Clamped addressing outside the image.
    CHECK(Near(fs::flow::BilinearSample(img, 2, 2, -3, 0), 0.0f));
    CHECK(Near(fs::flow::BilinearSample(img, 2, 2, 5, 5), 30.0f));
}

static void TestSad() {
    std::vector<float> a(16 * 16, 0.5f), b(16 * 16, 0.5f);
    CHECK(Near(fs::flow::Sad8x8(a, b, 16, 16, 8, 8, 8, 8), 0.0f));
    for (auto& v : b) v = 0.75f;
    CHECK(Near(fs::flow::Sad8x8(a, b, 16, 16, 8, 8, 8, 8), 0.25f));
}

static void TestFlowEstimateRecover() {
    // Translate a random-noise pattern by (2, 1) px; the estimator must recover it.
    // (Noise has a unique SAD minimum, unlike e.g. periodic gradients which are
    // ambiguous by construction — a real lesson from running this test.)
    const int W = 64, H = 64;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> val(0.0f, 16.0f);
    std::vector<float> prev(size_t(W * H)), cur(size_t(W * H));
    for (auto& v : prev) v = val(rng);

    const int dx = 2, dy = 1;                    // content moved by (dx, dy)
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const int sx = std::clamp(x - dx, 0, W - 1), sy = std::clamp(y - dy, 0, H - 1);
            cur[size_t(y) * W + x] = prev[size_t(sy) * W + sx];
        }

    const auto f = fs::flow::EstimateFlow(prev, cur, W, H, /*step*/8, /*radius*/4);
    // Check the cells far from borders.
    int ok = 0, total = 0;
    for (int gy = 1; gy < f.gh - 1; ++gy)
        for (int gx = 1; gx < f.gw - 1; ++gx) {
            ++total;
            if (Near(f.u[size_t(gy) * f.gw + gx], float(-dx), 1e-3f) &&
                Near(f.v[size_t(gy) * f.gw + gx], float(-dy), 1e-3f))
                ++ok;
        }
    CHECK(total > 0);
    // Flow points cur -> prev (hence negative); interior cells must all agree.
    CHECK(ok == total);
}

static void TestFlowEstimateRecoverLargeTranslations() {
    // Synthetic ground-truth translations across several displacement sizes.
    // The test validates the direction convention and the search primitive
    // independently of the D3D11 pyramid dispatch.
    constexpr int W = 128, H = 128, Step = 16;
    std::mt19937 rng(20261212);
    std::uniform_real_distribution<float> val(0.0f, 1.0f);
    std::vector<float> prev(size_t(W * H)), cur(size_t(W * H));
    for (auto [dx, dy] : std::array<std::pair<int, int>, 4>{
             std::pair<int, int>{1, 1}, {6, -4}, {12, 8}, {-20, 16}}) {
        for (auto& pixel : prev) pixel = val(rng);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int sx = std::clamp(x - dx, 0, W - 1);
                const int sy = std::clamp(y - dy, 0, H - 1);
                cur[size_t(y) * W + x] = prev[size_t(sy) * W + sx];
            }
        }

        const int radius = std::max(std::abs(dx), std::abs(dy)) + 2;
        const auto field = fs::flow::EstimateFlow(prev, cur, W, H, Step, radius);
        int checked = 0;
        int exact = 0;
        for (int gy = 1; gy < field.gh - 1; ++gy) {
            for (int gx = 1; gx < field.gw - 1; ++gx) {
                const size_t index = size_t(gy) * field.gw + gx;
                ++checked;
                if (Near(field.u[index], float(-dx), 1e-3f) &&
                    Near(field.v[index], float(-dy), 1e-3f)) ++exact;
            }
        }
        CHECK(checked > 0);
        CHECK(exact == checked);
    }
}

static void TestLanczosNormalization() {
    // Discrete kernel over the 6-tap support must sum ~1 at integer offsets.
    float sum = 0;
    for (int i = -2; i <= 3; ++i) sum += fs::flow::Lanczos2(float(i));
    CHECK(std::fabs(sum - 1.0f) < 0.02f);
}

static void TestOcclusionWeight() {
    CHECK(Near(fs::flow::OcclusionWeight(0.5f, 0.5f, 0.1f, 10.0f), 1.0f));
    CHECK(fs::flow::OcclusionWeight(0.0f, 1.0f, 0.1f, 10.0f) < 1e-3f);
}

int main() {
    TestFrameSlotTimestamps();
    TestFramePacingSchedulerBuildsOrderedDeadlines();
    TestGeneratedOnlyScheduleMarksEverySlotGenerated();
    TestSchedulerSleepHintIsBounded();
    TestRecommendedPlayoutDelay();
    TestPacerX2Schedule();
    TestPacerX3Schedule();
    TestPacerX4Schedule();
    TestPacerOffModeShowsRealFrames();
    TestPacer144HzChoosesNearestX2Sample();
    TestPacerPredictiveExtrapolation();
    TestPacerSkipsStaleSamplesAfterLateTick();
    TestPacerRejectsDuplicateAndOutOfOrderTimestamps();
    TestPacerLargeGapResetsToCurrent();
    TestPacerDoesNotDoublePresentSourceEndpoint();
    TestPacerMonotonicAndBounded();
    TestMatchConfidenceRejectsAmbiguousPatches();
    TestFlowConfidenceDoesNotDecayAcrossPyramidLevels();
    TestFlowGridSamplesAreCellCentered();
    TestNormalizedUniquenessAndStructureTensor();
    TestDistinctPeakUniquenessIgnoresSameBasinNeighbors();
    TestPyramidConfidenceUsesGlobalUniquenessAndLocalEvidence();
    TestForwardBackwardConfidence();
    TestPyramidSearchRangeMatchesConfiguredHierarchy();
    TestParabolaSubPixel();
    TestBilinearSample();
    TestSad();
    TestFlowEstimateRecover();
    TestFlowEstimateRecoverLargeTranslations();
    TestLanczosNormalization();
    TestOcclusionWeight();

    if (g_failed == 0) { printf("all math tests passed\n"); return 0; }
    printf("%d test(s) FAILED\n", g_failed);
    return 1;
}
