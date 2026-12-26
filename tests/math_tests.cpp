// FlowScale pure-math test suite.
//
// Deliberately dependency-free (no Windows/D3D headers): it validates the
// pacing state machine and the optical-flow reference math that the HLSL
// shaders implement, and it builds on any OS (CI runs it on Linux).
//
//   cmake -B build-tests -DFLOWSCALE_BUILD_TESTS=ON && cmake --build build-tests && ctest
#include "../src/core/PacerMath.h"
#include "../src/core/PlayoutTrace.h"
#include <memory>
#include <deque>
#include <sstream>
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

static void TestGlobalMotionPriorRecoversAffineCameraMotion() {
    std::vector<fs::flow::GlobalMotionSample> samples;
    for (int y = -5; y <= 5; ++y) {
        for (int x = -7; x <= 7; ++x) {
            const float nx = static_cast<float>(x) / 7.0f;
            const float ny = static_cast<float>(y) / 5.0f;
            fs::flow::GlobalMotionSample sample;
            sample.x = nx;
            sample.y = ny;
            sample.dx = 12.0f + 4.0f * nx - 2.0f * ny;
            sample.dy = -7.0f + 1.5f * nx + 3.0f * ny;
            sample.confidence = 0.85f;
            samples.push_back(sample);
        }
    }
    // Add independently moving objects as high-confidence outliers.
    for (int i = 0; i < 120; ++i) {
        fs::flow::GlobalMotionSample sample;
        sample.x = static_cast<float>((i * 13) % 17 - 8) / 8.0f;
        sample.y = static_cast<float>((i * 7) % 13 - 6) / 6.0f;
        sample.dx = 70.0f - 18.0f * sample.y;
        sample.dy = -55.0f + 9.0f * sample.x;
        sample.confidence = 0.95f;
        samples.push_back(sample);
    }

    const auto model = fs::flow::FitGlobalMotionPrior(samples, 0.025f, 6.0f, 12);
    CHECK(model.valid);
    CHECK(model.support >= 120);
    CHECK(model.coveredQuadrants >= 3);
    CHECK(model.spatialCoverage >= 0.75f);
    CHECK(Near(model.dx[0], 12.0f, 1.0f));
    CHECK(Near(model.dx[1], 4.0f, 1.0f));
    CHECK(Near(model.dx[2], -2.0f, 1.0f));
    CHECK(Near(model.dy[0], -7.0f, 1.0f));
    CHECK(Near(model.dy[1], 1.5f, 1.0f));
    CHECK(Near(model.dy[2], 3.0f, 1.0f));
    CHECK(model.meanResidual < 1.5f);
}

static void TestGlobalMotionPriorRejectsSpatiallyClusteredSupport() {
    std::vector<fs::flow::GlobalMotionSample> samples;
    for (int y = 0; y < 12; ++y) {
        for (int x = 0; x < 12; ++x) {
            fs::flow::GlobalMotionSample sample;
            // All support is confined to the upper-right quadrant. The affine
            // fit may be locally accurate, but extrapolating it over the whole
            // frame would be unsafe for a global prior.
            sample.x = 0.10f + 0.85f * static_cast<float>(x) / 11.0f;
            sample.y = -0.98f + 0.85f * static_cast<float>(y) / 11.0f;
            sample.dx = 8.0f + 2.0f * sample.x - 1.0f * sample.y;
            sample.dy = -3.0f + 0.5f * sample.x + 1.5f * sample.y;
            sample.confidence = 0.9f;
            samples.push_back(sample);
        }
    }
    const auto model = fs::flow::FitGlobalMotionPrior(samples, 0.025f, 6.0f, 12);
    CHECK(!model.valid);
    CHECK(model.coveredQuadrants < 3);
}

static void TestGlobalMotionPriorRejectsInsufficientSupport() {
    std::vector<fs::flow::GlobalMotionSample> samples(8);
    for (size_t i = 0; i < samples.size(); ++i) {
        samples[i].x = static_cast<float>(i) / 8.0f;
        samples[i].y = static_cast<float>(i % 3) / 3.0f;
        samples[i].dx = 5.0f;
        samples[i].dy = -2.0f;
        samples[i].confidence = 0.9f;
    }
    const auto model = fs::flow::FitGlobalMotionPrior(samples, 0.025f, 6.0f, 12);
    CHECK(!model.valid);
    CHECK(Near(model.confidence, 0.0f));
}

static void TestGlobalPriorAcceptanceSeparatesModelAndPixelConfidence() {
    fs::flow::GlobalPriorPixelEvidence evidence;
    evidence.modelValid = true;
    evidence.modelConfidence = 0.111846f; // observed valid v6 forward model
    evidence.modelSupport = 460;
    evidence.spatialCoverage = 1.0f;
    evidence.lowTexture = true;
    evidence.lowEdge = true;
    evidence.inBounds = true;
    evidence.consistencyConfidence = 0.85f;
    evidence.photometricConfidence = 0.55f;

    const auto accepted = fs::flow::EvaluateGlobalPriorPixel(evidence);
    CHECK(accepted.accepted);
    CHECK(accepted.reason == fs::flow::GlobalPriorRejectReason::Accepted);
    CHECK(Near(accepted.predictionConfidence, 0.4675f, 1e-4f));
    // The v6 bug multiplied the aggregate model score into the per-pixel score:
    // 0.111846 * 0.85 * 0.55 = 0.052 < 0.18, making this valid model unusable.
    CHECK(evidence.modelConfidence * accepted.predictionConfidence <
          fs::flow::kGlobalPriorMinPrediction);

    auto rejected = evidence;
    rejected.modelConfidence = 0.099f;
    auto decision = fs::flow::EvaluateGlobalPriorPixel(rejected);
    CHECK(!decision.accepted);
    CHECK(decision.reason == fs::flow::GlobalPriorRejectReason::ModelQuality);

    rejected = evidence;
    rejected.lowEdge = false;
    decision = fs::flow::EvaluateGlobalPriorPixel(rejected);
    CHECK(!decision.accepted);
    CHECK(decision.reason == fs::flow::GlobalPriorRejectReason::TextureOrEdgeProtected);

    rejected = evidence;
    rejected.inBounds = false;
    decision = fs::flow::EvaluateGlobalPriorPixel(rejected);
    CHECK(!decision.accepted);
    CHECK(decision.reason == fs::flow::GlobalPriorRejectReason::OutOfBounds);

    rejected = evidence;
    rejected.consistencyConfidence = 0.20f;
    decision = fs::flow::EvaluateGlobalPriorPixel(rejected);
    CHECK(!decision.accepted);
    CHECK(decision.reason == fs::flow::GlobalPriorRejectReason::ForwardBackward);

    rejected = evidence;
    rejected.photometricConfidence = 0.19f;
    decision = fs::flow::EvaluateGlobalPriorPixel(rejected);
    CHECK(!decision.accepted);
    CHECK(decision.reason == fs::flow::GlobalPriorRejectReason::Photometric);

    rejected = evidence;
    rejected.consistencyConfidence = 0.30f;
    rejected.photometricConfidence = 0.50f;
    decision = fs::flow::EvaluateGlobalPriorPixel(rejected);
    CHECK(!decision.accepted);
    CHECK(decision.reason == fs::flow::GlobalPriorRejectReason::CombinedPrediction);
}

static void TestLowTexturePropagationFillsFlatRegionFromLocalAnchors() {
    constexpr int width = 9;
    constexpr int height = 9;
    std::vector<fs::flow::FlowPropagationCell> grid(width * height);
    for (auto& cell : grid) {
        cell.dx = 18.0f;
        cell.dy = -6.0f;
        cell.confidence = 0.85f;
        cell.sad = 0.04f;
        cell.uniqueness = 0.8f;
        cell.texture = 0.7f;
        cell.match = 0.9f;
        cell.edge = 0.12f;
        cell.luma = 0.42f;
    }
    auto& target = grid[4 * width + 4];
    target.dx = target.dy = 0.0f;
    target.confidence = 0.02f;
    target.uniqueness = 0.01f;
    target.texture = 0.05f;
    target.match = 0.2f;
    target.edge = 0.08f;

    const auto propagated = fs::flow::PropagateLowTextureCell(
        grid, width, height, 4, 4, 3, 0.12f, 0.12f, 320.0f);
    CHECK(propagated.propagated);
    CHECK(propagated.anchorCount >= 2);
    CHECK(Near(propagated.cell.dx, 18.0f, 0.05f));
    CHECK(Near(propagated.cell.dy, -6.0f, 0.05f));
    CHECK(propagated.cell.confidence >= 0.12f);
    CHECK(propagated.cell.confidence <= 0.35f);
    CHECK(Near(propagated.cell.texture, target.texture));
    CHECK(Near(propagated.cell.edge, target.edge));
}

static void TestLowTexturePropagationDoesNotCrossLumaBoundary() {
    constexpr int width = 9;
    constexpr int height = 9;
    std::vector<fs::flow::FlowPropagationCell> grid(width * height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            auto& cell = grid[y * width + x];
            const bool left = x <= 4;
            cell.dx = left ? 14.0f : -24.0f;
            cell.dy = 0.0f;
            cell.confidence = 0.90f;
            cell.sad = 0.03f;
            cell.uniqueness = 0.8f;
            cell.texture = 0.75f;
            cell.match = 0.9f;
            cell.edge = left ? 0.08f : 0.82f;
            cell.luma = left ? 0.20f : 0.80f;
        }
    }
    auto& target = grid[4 * width + 4];
    target.dx = target.dy = 0.0f;
    target.confidence = 0.01f;
    target.texture = 0.03f;
    target.match = 0.1f;
    target.edge = 0.05f;
    target.luma = 0.20f;

    const auto propagated = fs::flow::PropagateLowTextureCell(
        grid, width, height, 4, 4, 3, 0.12f, 0.12f, 320.0f);
    CHECK(propagated.propagated);
    CHECK(propagated.cell.dx > 8.0f);
    CHECK(propagated.cell.dx < 20.0f);
    CHECK(std::fabs(propagated.cell.dx + 24.0f) > 25.0f);
}

static void TestLowTexturePropagationRejectsHighEdgeTargets() {
    constexpr int width = 7;
    constexpr int height = 7;
    std::vector<fs::flow::FlowPropagationCell> grid(width * height);
    for (auto& cell : grid) {
        cell.dx = 10.0f;
        cell.confidence = 0.9f;
        cell.texture = 0.8f;
        cell.edge = 0.1f;
        cell.luma = 0.5f;
    }
    auto& target = grid[3 * width + 3];
    target.confidence = 0.01f;
    target.texture = 0.05f;
    target.edge = 0.8f;
    const auto propagated = fs::flow::PropagateLowTextureCell(
        grid, width, height, 3, 3);
    CHECK(!propagated.propagated);
    CHECK(Near(propagated.cell.confidence, target.confidence));
}

static void TestLowTexturePropagationPreservesTrustedLocalFlow() {
    constexpr int width = 7;
    constexpr int height = 7;
    std::vector<fs::flow::FlowPropagationCell> grid(width * height);
    for (auto& cell : grid) {
        cell.dx = 5.0f;
        cell.confidence = 0.9f;
        cell.texture = 0.8f;
        cell.edge = 0.1f;
        cell.luma = 0.5f;
    }
    auto& target = grid[3 * width + 3];
    target.dx = 23.0f;
    target.dy = -11.0f;
    target.confidence = 0.42f;
    target.texture = 0.05f;
    target.edge = 0.05f;
    const auto propagated = fs::flow::PropagateLowTextureCell(
        grid, width, height, 3, 3);
    CHECK(!propagated.propagated);
    CHECK(Near(propagated.cell.dx, 23.0f));
    CHECK(Near(propagated.cell.dy, -11.0f));
}

static void TestOcclusionWeight() {
    CHECK(Near(fs::flow::OcclusionWeight(0.5f, 0.5f, 0.1f, 10.0f), 1.0f));
    CHECK(fs::flow::OcclusionWeight(0.0f, 1.0f, 0.1f, 10.0f) < 1e-3f);
}

static void TestSmoothMotionRecovery() {
    using namespace fs::flow;
    for (float suppression : {0.f, .5f, 1.f}) {
        float previous = -1.f;
        for (int i = 0; i <= 100; ++i) {
            const float t = float(i) / 100.f;
            const float weight = TemporalFallbackWeight(t, suppression);
            CHECK(weight >= previous);
            CHECK(Near(weight + TemporalFallbackWeight(1.f-t, suppression), 1.f));
            previous = weight;
        }
    }
    CHECK(Near(TemporalFallbackWeight(.5f,.5f),.5f));
    CHECK(Near(TemporalFallbackWeight(.25f,.5f),.203125f));
    CHECK(PartialLocalWeight(.18f,.18f,.95f,.9f,8.f,.04f) > 0.f);
    CHECK(PartialLocalWeight(.18f,.18f,.95f,.9f,8.f,-.01f) == 0.f);
    CHECK(PartialLocalWeight(.18f,.18f,.5f,.9f,8.f,.04f) == 0.f);
    CHECK(PartialLocalWeight(.18f,0.f,.95f,.9f,8.f,.04f) == 0.f);
    std::vector<FlowPropagationCell> grid(9);
    grid[3].edge = 1.f;
    grid[3].dx = 8.f;
    grid[3].confidence = .8f;
    CHECK(!PropagateLowTextureCell(grid,3,3,1,1).propagated);
    grid[5] = grid[3];
    CHECK(PropagateLowTextureCell(grid,3,3,1,1).propagated);
    grid[5].dx = -8.f;
    CHECK(!PropagateLowTextureCell(grid,3,3,1,1).propagated);
    for (bool generatedOnly : {false,true}) {
        const auto schedule = generatedOnly ?
            FramePacingScheduler::BuildGeneratedOnlySegment(1.,1.05,4) :
            FramePacingScheduler::BuildSegment(1.,1.05,4);
        int middle = 0;
        for (size_t i = 0; i < schedule.count; ++i) {
            const auto& slot = schedule.frames[i];
            if (slot.generated && slot.t < 1.) ++middle;
            CHECK(Near(slot.pts,1.+.0125*(i+1)));
        }
        CHECK(middle == 3);
    }
}

static void TestAdaptiveClock() {
    for (auto rates : {std::pair{20,80}, {27,60}, {60,144}, {50,75}, {24,90},
                       {24,165}, {30,165}, {48,165}, {60,165}, {30,240}}) {
        const auto [source,target] = rates;
        double next = 0.0, previous = 67716.0;
        int count = 0;
        for (int i=0; i<10*source; ++i) {
            const double start = 67716.0 + double(i)/source;
            const auto plan = FramePacingScheduler::Adaptive(start, start+1.0/source,
                                                              target,next,false);
            CHECK(plan.count <= static_cast<size_t>(kMaxAdaptiveFactor));
            for (size_t j=0; j<plan.count; ++j) {
                const auto& f = plan.frames[j];
                CHECK(f.t > 0.0 && f.t <= 1.0);
                CHECK(f.generated == (f.t < 1.0));
                CHECK(Near(f.pts-previous,1.0/target,1e-7));
                previous = f.pts;
                ++count;
            }
        }
        CHECK(count == target*10);
    }
    double next=0.;
    const auto plan = FramePacingScheduler::Adaptive(1.,1.05,144.,next,true);
    CHECK(plan.count==7 && plan.frames[6].generated && plan.frames[6].t < 1.0);
    const auto capped = FramePacingScheduler::Adaptive(1.,1.10,200.,next,true);
    CHECK(capped.count==12 && capped.frames[11].generated && capped.frames[11].t==1.);
    CHECK(FramePacingScheduler::Superseded(plan,0,1.015));
    CHECK(!FramePacingScheduler::Superseded(plan,1,1.014));
    CHECK(!FramePacingScheduler::Superseded(plan,6,2.0));
    CHECK(FramePacingScheduler::Adaptive(2.,1.,60.,next,false).count==0);
    CHECK(FramePacingScheduler::Adaptive(1.,2.,0.,next,false).count==0);
    CHECK(FramePacingScheduler::Adaptive(1.,1.005,60.,next,false).count==0);
    CHECK(FramePacingScheduler::Adaptive(1.005,1.020,60.,next,false).count==1);

    // Real-frame passthrough under WGC-like jitter: 60->120 and 60->90 should
    // reuse real endpoints (generated=false) instead of warping 100% of frames,
    // while keeping output PTS spacing strictly uniform.
    {
        double jNext = 0.0, jPrev = 100.0;
        int realCount = 0, genCount = 0;
        double start = 100.0;
        for (int i = 0; i < 600; ++i) {
            const double jitter = ((i % 3) - 1) * 0.0004; // +-0.4 ms WGC jitter
            const double end = 100.0 + double(i + 1) / 60.0 + jitter;
            const auto p120 = FramePacingScheduler::Adaptive(start, end, 120.0, jNext, false);
            for (size_t j = 0; j < p120.count; ++j) {
                const auto& f = p120.frames[j];
                CHECK(Near(f.pts - jPrev, 1.0 / 120.0, 1e-7));
                jPrev = f.pts;
                if (f.generated) ++genCount; else ++realCount;
            }
            start = end;
        }
        CHECK(realCount >= 550 && genCount <= 650);
    }
    {
        double jNext = 0.0, jPrev = 200.0;
        int realCount = 0, genCount = 0;
        double start = 200.0;
        for (int i = 0; i < 600; ++i) {
            const double jitter = ((i % 5) - 2) * 0.00025;
            const double end = 200.0 + double(i + 1) / 60.0 + jitter;
            const auto p90 = FramePacingScheduler::Adaptive(start, end, 90.0, jNext, false);
            for (size_t j = 0; j < p90.count; ++j) {
                const auto& f = p90.frames[j];
                CHECK(Near(f.pts - jPrev, 1.0 / 90.0, 1e-7));
                jPrev = f.pts;
                if (f.generated) ++genCount; else ++realCount;
            }
            start = end;
        }
        CHECK(realCount >= 280 && genCount <= 620);
    }
}

static void TestBurstAndRecovery() {
    CHECK(BurstCapacity(5,2,10)==8);
    CHECK(BurstCapacity(4,2,10)==7);
    CHECK(BurstCapacity(3,2,10)==6);
    CHECK(BurstCapacity(8,4,10)==10);
    CHECK(BurstCapacity(10,5,10)==10);
    CHECK(BurstCapacity(2,1,10)==2);
    CHECK(BurstCapacity(12,5,10)==10);
    const double start = RecoverSegmentStart(1.,.025,2,1.04,1.037,.120,true);
    auto plan=FramePacingScheduler::BuildSegment(start,start+.025,2);
    CHECK(Near(plan.frames[0].pts,1.042));
    CHECK(Near(plan.frames[1].pts-plan.frames[0].pts,.0125));
    CHECK(!FramePacingScheduler::Superseded(plan,0,1.04));
    CHECK(RecoverSegmentStart(1.,.025,2,1.04,1.037,.120,false)==1.);
    CHECK(RecoverSegmentStart(1.,.025,2,1.01,1.005,.120,true)==1.);
    CHECK(RecoverSegmentStart(1.,.025,2,1.20,1.037,.120,true)==1.);
    CHECK(RecoverSegmentStart(1.,.025,1,1.04,1.037,.120,true)==1.);
}

static void TestResponsiveClock() {
    ResponsiveClock clock;
    double end = 0.0285;
    for (int i=1; i<=100; ++i) {
        double capture = i*0.025;
        auto p = clock.Schedule(end,capture,capture+0.006,0.025,165,0,0.120);
        CHECK(!p.recovered && Near(p.start,end));
        CHECK(Near((p.end-p.start)/2,0.0125));
        end = p.end;
    }
    double t = 2.5;
    for (int i=0; i<100; ++i) {
        double dt = i%2 ? 0.030 : 0.018;
        t += dt;
        auto p = clock.Schedule(end,t,t+0.006,dt,165,0,0.120);
        CHECK(p.start >= end);
        CHECK(std::abs(p.end-p.start-0.024)<0.003);
        end = p.end;
    }
    t += 0.127;
    auto stall = clock.Schedule(end,t,t+0.012,0.127,165,0,0.120);
    CHECK(stall.recovered && stall.end-stall.start<0.030);
    CHECK((stall.start+stall.end)*0.5>t+0.012);
    CHECK(Near(clock.Schedule(end,t,t+0.012,0.127,165,1,0.120).start,end));
    CHECK(!clock.Schedule(end,t,t+0.119,0.020,165,0,0.120).recovered);
    clock.Reset();
    CHECK(Near(clock.Schedule(0.0285,0.025,0.031,0.025,165,0,0.120).end,0.0535));
    // Deferred single-GPU rebase must reserve gpuLeadSec for the intermediate frame
    // instead of hardcoding 1 ms (negative control: 0.001 s leaves only 1 ms lead).
    {
        ResponsiveClock cLead, cNoLead;
        const auto pLead   = cLead.Schedule(0.000, 0.024, 0.030, 0.024, 165, 0, 0.120, false, 0.010);
        const auto pNoLead = cNoLead.Schedule(0.000, 0.024, 0.030, 0.024, 165, 0, 0.120, false, 0.001);
        const double midLead   = 0.5 * (pLead.start + pLead.end);
        const double midNoLead = 0.5 * (pNoLead.start + pNoLead.end);
        CHECK(pLead.recovered && midLead >= 0.030 + 0.0099);
        CHECK(pLead.end >= 0.030 + 0.010 + 0.0119);
        CHECK(midNoLead < 0.030 + 0.002); // negative control
    }
    end = 0.0535;
    for (int i=1; i<=1000; ++i) {
        double capture = 0.025+i*0.010;
        auto p = clock.Schedule(end,capture,capture+0.005,0.010,165,i%4,0.120);
        CHECK(p.end>p.start && p.start>=end);
        CHECK(p.end-capture<0.050);
        end = p.end;
    }
}

static void TestCadenceFloor() {
    constexpr double hz = 165.003, period = 1./hz;
    ResponsiveClock clock;
    for (int i=0; i<6; ++i)
        clock.Schedule(1.,1.,1.001,.020,hz,0,.120);
    auto before = clock;
    auto after = clock;
    const auto legacy = before.Schedule(1.010,1.,1.001,period,hz,3,.120);
    const auto fixed = after.Schedule(1.010,1.,1.001,period,hz,3,.120,true);
    CHECK(Near((legacy.end-legacy.start)*.5, .25*period));
    CHECK((legacy.end-legacy.start)*.5 < ResponsiveSubmitInterval(hz,0));
    CHECK(fixed.cadenceLimited && !legacy.cadenceLimited);
    CHECK(Near(fixed.start,legacy.start) && Near(fixed.end-fixed.start,2.*period));
    CHECK((fixed.end-fixed.start)*.5 >= ResponsiveSubmitInterval(hz,0));
    before = after = clock;
    CHECK(Near(before.Schedule(1.010,1.,1.001,period,hz,2,.120).end,
               after.Schedule(1.010,1.,1.001,period,hz,2,.120,true).end));
    // When the pre-pressure pair is already shorter than two periods, the
    // guard cannot stretch it. Sustained overload must not accrue phase debt.
    clock.Reset();
    double end = 1.;
    for (int i=0; i<1000; ++i) {
        const double t = 1. + i*period;
        auto free = clock;
        const auto uncompressed = free.Schedule(end,t,t+.001,period,hz,2,.120);
        const auto p = clock.Schedule(end,t,t+.001,period,hz,4,.120,true);
        CHECK(p.end <= uncompressed.end + 1.e-9 && p.end > p.start);
        CHECK(p.end-t < .050);
        end = p.end;
    }
}

static void TestHostStartGate() {
    const double hz=165.003, r=1./hz, submit=10., returned=submit+.004;
    const auto legacy=MakeSubmitGate(hz,0.,returned,submit,true,false);
    const auto host=MakeSubmitGate(hz,0.,returned,submit,true,true);
    CHECK(!legacy.fromStart && Near(legacy.anchor,returned) && Near(legacy.interval,.9*r));
    CHECK(host.fromStart && Near(host.anchor,submit) && Near(host.interval,r));
    CHECK(!host.Open(submit+r-.000001));
    CHECK(host.Open(submit+r+.000001) && !legacy.Open(submit+r+.000001));
    // If a call lasts longer than a refresh, do not add another period.
    CHECK(MakeSubmitGate(hz,0.,submit+.022,submit,true,true).Open(submit+.022));
    // A refused call still has a start; the last accepted return is older.
    CHECK(!MakeSubmitGate(hz,0.,returned,submit+.010,true,true).Open(submit+.011));
    for(double cap:{.001,.020}) {
        const auto capped=MakeSubmitGate(hz,cap,returned,submit,true,true);
        CHECK(!capped.fromStart && Near(capped.anchor,returned));
        CHECK(Near(capped.interval,ResponsiveSubmitInterval(hz,cap)));
    }
    for(double cap:{0.,.020}) {
        const auto other=MakeSubmitGate(hz,cap,returned,submit,false,true);
        CHECK(!other.fromStart && Near(other.anchor,returned) && Near(other.interval,cap));
    }
    struct Slot { double pts; };
    std::deque<Slot> q{{10.040},{10.050}};
    CHECK(RephaseFutureQueue(q,true,returned,host.anchor,host.interval)>0.);
    CHECK(Near(q.front().pts,submit+r) && Near(q.back().pts-q.front().pts,.010));
    // Variable service, admission jitter and refused attempts: only starts
    // have the refresh floor; adjacent returns may be closer.
    double last=submit, accepted=returned;
    for(int i=0;i<1000;++i) {
        const auto g=MakeSubmitGate(hz,0.,accepted,last,true,true);
        const double at=std::max(accepted,last+r+.000001+(i%7)*.0001);
        CHECK(g.Open(at) && at-last>=r);
        last=at;
        if(i%13) accepted=at+(i%5)*.002;
    }
}

static void TestFutureQueueRephase() {
    struct Item { double pts; int id; };
    std::deque<Item> q;
    CHECK(RephaseFutureQueue(q,true,1.,.99,.005)==0.);
    for (int i=0; i<6; ++i) q.push_back({1.020 + i*.006,i});
    const auto before=q;
    CHECK(RephaseFutureQueue(q,false,1.,.998,.005)==0.); // no future eviction
    CHECK(RephaseFutureQueue(q,true,1.,.998,.030)==0.);  // gate later than head
    CHECK(RephaseFutureQueue(q,true,1.021,.998,.005)==0.); // already due
    const double shift=RephaseFutureQueue(q,true,1.,.998,.005);
    CHECK(Near(shift,.017) && Near(q.front().pts,1.003));
    CHECK(q.size()==before.size());
    for (size_t i=0; i<q.size(); ++i) {
        CHECK(q[i].id==before[i].id && Near(before[i].pts-q[i].pts,shift));
        if (i) CHECK(Near(q[i].pts-q[i-1].pts,.006));
    }
    CHECK(Near(before.back().pts-shift,q.back().pts)); // next pair anchor
    CHECK(Near(RephaseFutureQueue(q,true,1.,.998,.005),0.));
    // Consecutive captures cannot keep postponing the oldest survivor.
    double last=1.;
    for (int i=1; i<=32; ++i) {
        const double ready=1.+i*.006;
        q.pop_front();
        q.pop_front();
        for (int j=0; j<2; ++j) q.push_back({q.back().pts+.006,i});
        RephaseFutureQueue(q,true,ready,last,.005);
        CHECK(Near(q.front().pts,ready));
        CHECK(q.front().pts>last && q.size()==6);
        last=q.front().pts;
    }
}

static void TestPlayoutTrace() {
    using Kind = PlayoutTrace::Kind;
    auto trace = std::make_unique<PlayoutTrace>(100.);
    auto record = [&](PlayoutTrace::Event e) { trace->Record(e,3,1.25f,1.75f); };
    record({Kind::Pair,100.002,100.004,100.008,3,false,0.,2,.020,100.,100.,100.016,true});
    trace->Poll(100.009,100.005,.005,1,false,false,2,true);
    trace->Poll(100.012,100.005,.005,1,true,false,2,true);
    trace->Poll(100.017,100.004,.006,2,true,true,2,true,true);
    record({Kind::Late,100.017,100.004,100.008,2,true,100.016});
    PlayoutTrace::Event accepted{Kind::Accepted,100.021,100.004,100.016,1};
    accepted.submit = 100.018;
    accepted.slotWait = .005;
    record(accepted);
    for (auto k : {Kind::Capacity,Kind::Skipped,Kind::Generation,Kind::Invalid,Kind::Refused})
        record({k,101.050,101.,101.01,6});
    record({Kind::Flush,101.060,0.,0.,3,false,0.,3});
    record({Kind::Rephase,101.070,101.05,101.085,6,false,101.070,6});
    std::ostringstream seconds, bursts;
    trace->WriteSeconds(seconds);
    trace->WriteBursts(bursts);
    CHECK(seconds.str().find("\n0,2,1,1,0,0,0,0,0,0,1,1,1,1,3,2,20.00000,20.00000,-2.00000,6.00000,") != std::string::npos);
    CHECK(seconds.str().find("\n1,0,0,0,1,1,1,1,3,1,0,0,") != std::string::npos);
    CHECK(bursts.str().find("100.0170000,100.0170000,1,1,pair,") != std::string::npos);
    CHECK(bursts.str().find(",rephase,101.0700000,") != std::string::npos);
    CHECK(bursts.str().find("101.0500000,101.0500000,4,") != std::string::npos);
    CHECK(bursts.str().find(",1,100.0090000,1,100.0120000,2,1,") != std::string::npos);

    CHECK(bursts.str().find(",gate_anchor_s,gate_from_start\n") != std::string::npos);
    CHECK(bursts.str().find(",100.0040000,1\n") != std::string::npos);

    // Keep an early long burst through >4096 later rows and >8 later bursts.
    trace = std::make_unique<PlayoutTrace>(0.);
    for (int i=0; i<300; ++i) record({Kind::Late,1.+i*.001,1.,1.,2});
    for (int i=0; i<5000; ++i) record({Kind::Source,2.+i*.008,2.,2.,1});
    for (int i=1; i<=9; ++i)
        for (int j=0; j<i; ++j) record({Kind::Capacity,50.+i,50.,50.,6});
    std::ostringstream detail;
    trace->WriteBursts(detail);
    const auto csv = detail.str();
    CHECK(csv.find("1.0000000,1.2990000,300,1,late,") != std::string::npos);
    CHECK(csv.find("1.0000000,1.2990000,300,300,late,") != std::string::npos);
    CHECK(csv.find("1.0000000,1.2990000,300,150,late,") == std::string::npos);
    CHECK(csv.find("\n51.0000000,") == std::string::npos);
    CHECK(csv.find("\n52.0000000,") == std::string::npos);
    CHECK(csv.find("\n53.0000000,") != std::string::npos);
    CHECK(csv.find("\n59.0000000,59.0000000,9,") != std::string::npos);
    CHECK(std::count(csv.begin(),csv.end(),'\n') <= 1+8*160);
}

int main() {
    TestCadenceFloor();
    TestHostStartGate();
    TestFutureQueueRephase();
    TestPlayoutTrace();
    CHECK(Near(ResponsiveSubmitInterval(165, 0), 0.90 / 165));
    CHECK(Near(ResponsiveSubmitInterval(165, 1.0 / 80), 1.0 / 80));
    CHECK(Near(ResponsiveSubmitInterval(60, 1.0 / 240), 0.015));
    TestResponsiveClock();
    TestBurstAndRecovery();
    TestAdaptiveClock();
    TestSmoothMotionRecovery();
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
    TestGlobalMotionPriorRecoversAffineCameraMotion();
    TestGlobalMotionPriorRejectsSpatiallyClusteredSupport();
    TestGlobalMotionPriorRejectsInsufficientSupport();
    TestGlobalPriorAcceptanceSeparatesModelAndPixelConfidence();
    TestLowTexturePropagationFillsFlatRegionFromLocalAnchors();
    TestLowTexturePropagationDoesNotCrossLumaBoundary();
    TestLowTexturePropagationRejectsHighEdgeTargets();
    TestLowTexturePropagationPreservesTrustedLocalFlow();
    TestOcclusionWeight();

    if (g_failed == 0) { printf("all math tests passed\n"); return 0; }
    printf("%d test(s) FAILED\n", g_failed);
    return 1;
}
