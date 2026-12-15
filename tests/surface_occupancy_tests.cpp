// Pure-math verification for RGB-only symmetric surface separation:
// 1) Ray-based candidate recall from raw forward + negated reverse fields.
// 2) Endpoint occupancy test (visible in A only, B only, or neither).
// 3) Anti-halo boundary color cleaning and non-ghosting fallback.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
    Vec2 operator+(Vec2 o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(Vec2 o) const { return {x - o.x, y - o.y}; }
    Vec2 operator-() const { return {-x, -y}; }
    Vec2 operator*(float s) const { return {x * s, y * s}; }
};

float Dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
Vec2 Normalize(Vec2 v) {
    float l = std::sqrt(Dot(v, v));
    return l > 1e-6f ? Vec2{v.x / l, v.y / l} : Vec2{0.0f, 0.0f};
}

struct RGB {
    float r = 0.0f, g = 0.0f, b = 0.0f;
};

float Difference(RGB a, RGB b) {
    return std::abs(a.r - b.r) * 0.25f +
           std::abs(a.g - b.g) * 0.625f +
           std::abs(a.b - b.b) * 0.125f;
}

RGB Lerp(RGB a, RGB b, float t) {
    return {a.r + (b.r - a.r) * t,
            a.g + (b.g - a.g) * t,
            a.b + (b.b - a.b) * t};
}

struct Image {
    int w, h;
    std::vector<RGB> px;
    RGB SampleLinear(float x, float y) const {
        x = std::clamp(x, 0.0f, float(w - 1));
        y = std::clamp(y, 0.0f, float(h - 1));
        int x0 = int(std::floor(x));
        int y0 = int(std::floor(y));
        int x1 = std::min(x0 + 1, w - 1);
        int y1 = std::min(y0 + 1, h - 1);
        float fx = x - x0;
        float fy = y - y0;
        RGB c00 = px[y0 * w + x0];
        RGB c10 = px[y0 * w + x1];
        RGB c01 = px[y1 * w + x0];
        RGB c11 = px[y1 * w + x1];
        return Lerp(Lerp(c00, c10, fx), Lerp(c01, c11, fx), fy);
    }
};

RGB CleanBoundarySample(const Image& img, Vec2 basePx, Vec2 awayDir, RGB occluderColor) {
    RGB c0 = img.SampleLinear(basePx.x, basePx.y);
    Vec2 interior = basePx + awayDir * 1.5f;
    if (interior.x < 0.5f || interior.x > img.w - 1.5f ||
        interior.y < 0.5f || interior.y > img.h - 1.5f) {
        return c0;
    }
    RGB cIn = img.SampleLinear(interior.x, interior.y);
    float grad = Difference(c0, cIn);
    if (grad > 0.045f && Difference(c0, occluderColor) < Difference(cIn, occluderColor))
        return cIn;
    return c0;
}

enum class VisCase { TwoSided, OnlyA, OnlyB, HiddenBoth, None };

struct OccResult {
    bool found = false;
    VisCase vis = VisCase::None;
    RGB color{};
};

OccResult ResolveOccupancy(const Image& prevA, const Image& curB,
                           Vec2 p, float t, Vec2 vFg, RGB fgColor,
                           const std::vector<Vec2>& cands) {
    OccResult out;
    float bestScore = 1e9f;
    Vec2 fgDir = Normalize(vFg);

    for (Vec2 vBg : cands) {
        Vec2 pa = p + vBg * t;
        Vec2 pb = p - vBg * (1.0f - t);
        if (pa.x < 1.0f || pa.x > prevA.w - 2.0f || pb.x < 1.0f || pb.x > curB.w - 2.0f ||
            pa.y < 1.0f || pa.y > prevA.h - 2.0f || pb.y < 1.0f || pb.y > curB.h - 2.0f)
            continue;

        RGB ca = prevA.SampleLinear(pa.x, pa.y);
        RGB cb = curB.SampleLinear(pb.x, pb.y);
        float pairErr = Difference(ca, cb);

        if (pairErr < 0.036f) {
            if (pairErr < bestScore) {
                bestScore = pairErr;
                out.found = true;
                out.vis = VisCase::TwoSided;
                out.color = Lerp(ca, cb, t);
            }
            continue;
        }

        Vec2 paToB = pa - vFg;
        Vec2 pbToA = pb + vFg;
        if (paToB.x < 1.0f || paToB.x > curB.w - 2.0f ||
            pbToA.x < 1.0f || pbToA.x > prevA.w - 2.0f)
            continue;

        float occAErr = Difference(ca, curB.SampleLinear(paToB.x, paToB.y));
        float occBErr = Difference(cb, prevA.SampleLinear(pbToA.x, pbToA.y));
        bool occA = occAErr < 0.048f && pairErr > occAErr + 0.015f;
        bool occB = occBErr < 0.048f && pairErr > occBErr + 0.015f;

        Vec2 rel = vFg - vBg;
        Vec2 awayDir = Dot(rel, rel) > 1e-4f ? Normalize(rel) : fgDir;

        if (occA && occB) {
            float simFgA = Difference(ca, fgColor);
            float simFgB = Difference(cb, fgColor);
            if (simFgA + 0.025f < simFgB) occB = false;
            else if (simFgB + 0.025f < simFgA) occA = false;
        }
        if (occA != occB) {
            float score = 0.018f + std::min(occAErr, occBErr);
            if (score < bestScore) {
                bestScore = score;
                out.found = true;
                out.vis = occA ? VisCase::OnlyB : VisCase::OnlyA;
                out.color = occA
                    ? CleanBoundarySample(curB, pb, awayDir * -1.0f, ca)
                    : CleanBoundarySample(prevA, pa, awayDir, cb);
            }
        } else if (occA && occB) {
            for (int dir : {-1, 1}) {
                Vec2 off = awayDir * (2.5f * float(dir));
                Vec2 qb = pb + off;
                if (qb.x >= 1.0f && qb.x <= curB.w - 2.0f &&
                    qb.x + vFg.x >= 1.0f && qb.x + vFg.x <= prevA.w - 2.0f) {
                    RGB cTest = curB.SampleLinear(qb.x, qb.y);
                    float eOcc = Difference(cTest, prevA.SampleLinear(qb.x + vFg.x, qb.y + vFg.y));
                    if (eOcc > 0.065f && 0.045f < bestScore) {
                        bestScore = 0.045f;
                        out.found = true;
                        out.vis = VisCase::HiddenBoth;
                        out.color = cTest;
                    }
                }
            }
        }
    }
    return out;
}

void TestLeadingTrailingAndReversal() {
    // Background: textured gradient around dark blue (0.1, 0.2, 0.5)
    // Foreground block (orange: 0.9, 0.4, 0.1) width 24 px.
    // In A (t=0): fg at [40, 64). In B (t=1): fg at [56, 80).
    // Vector B->A for fg is (-16, 0). Background moves by (-2, 0).
    const int W = 128, H = 32;
    Image A{W, H, std::vector<RGB>(W * H)};
    Image B{W, H, std::vector<RGB>(W * H)};
    auto bgColor = [](float x) -> RGB {
        float m = 0.02f * std::sin(x * 0.35f);
        return {0.10f + m, 0.20f + m, 0.50f};
    };
    RGB fg{0.90f, 0.40f, 0.10f};
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            A.px[y * W + x] = (x >= 40 && x < 64) ? fg : bgColor(float(x));
            B.px[y * W + x] = (x >= 56 && x < 80) ? fg : bgColor(float(x) - 2.0f);
        }
    }
    const float t = 0.5f;
    // At t=0.5, fg is at [48, 72).
    // Trailing disocclusion (visible in B only): x in [41, 47]
    // Leading occlusion (visible in A only): x in [73, 79]
    Vec2 vFg{-16.0f, 0.0f};
    std::vector<Vec2> cands = {{0.0f, 0.0f}, {-2.0f, 0.0f}};

    for (int x = 42; x <= 46; ++x) {
        auto r = ResolveOccupancy(A, B, {float(x), 16.0f}, t, vFg, fg, cands);
        assert(r.found);
        assert(r.vis == VisCase::OnlyB);
        assert(Difference(r.color, bgColor(float(x) - 1.0f)) < 0.02f);
    }
    for (int x = 74; x <= 78; ++x) {
        auto r = ResolveOccupancy(A, B, {float(x), 16.0f}, t, vFg, fg, cands);
        assert(r.found);
        assert(r.vis == VisCase::OnlyA);
        assert(Difference(r.color, bgColor(float(x) - 1.0f)) < 0.02f);
    }

    // Reversed motion on the next frame: fg moves left (-16 -> +16 B->A)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            A.px[y * W + x] = (x >= 56 && x < 80) ? fg : bgColor(float(x));
            B.px[y * W + x] = (x >= 40 && x < 64) ? fg : bgColor(float(x) - 2.0f);
        }
    }
    Vec2 vFgRev{16.0f, 0.0f};
    auto rTrailRev = ResolveOccupancy(A, B, {75.0f, 16.0f}, t, vFgRev, fg, cands);
    assert(rTrailRev.found && rTrailRev.vis == VisCase::OnlyB);
    auto rLeadRev = ResolveOccupancy(A, B, {44.0f, 16.0f}, t, vFgRev, fg, cands);
    assert(rLeadRev.found && rLeadRev.vis == VisCase::OnlyA);
}

void TestBoundaryHaloCleaning() {
    const int W = 32, H = 8;
    Image B{W, H, std::vector<RGB>(W * H)};
    RGB fg{0.9f, 0.2f, 0.1f};
    RGB bg{0.1f, 0.3f, 0.8f};
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (x < 10) B.px[y * W + x] = fg;
            else if (x == 10) B.px[y * W + x] = Lerp(fg, bg, 0.4f); // 1px AA halo
            else B.px[y * W + x] = bg;
        }
    }
    // Stepping away from fg (+x) should bypass the halo at x=10 and return clean bg.
    RGB cleaned = CleanBoundarySample(B, {10.0f, 4.0f}, {1.0f, 0.0f}, fg);
    assert(Difference(cleaned, bg) < 0.01f);
}

void TestRayCandidateRecall() {
    // Simulate a 16px grid where a 36px wide foreground object zeros out 3 cells
    // of motionGrid around the trailing edge, while rawForwardField behind it
    // and -rawReverseField ahead of it retain the background vector (-3, 0).
    const int gridW = 16;
    std::vector<Vec2> motionGrid(gridW, {0.0f, 0.0f});
    std::vector<Vec2> rawFwd(gridW, {0.0f, 0.0f});
    std::vector<Vec2> rawRev(gridW, {0.0f, 0.0f});

    // Cells 5..7 are foreground (-16, 0); cells 0..4 and 8..15 are background (-3, 0),
    // but cell 4 (trailing disocclusion) was zeroed in motionGrid & corrupted in rawFwd.
    for (int i = 0; i < gridW; ++i) {
        if (i >= 5 && i <= 7) {
            motionGrid[i] = {-16.0f, 0.0f};
            rawFwd[i] = {-16.0f, 0.0f};
            rawRev[i] = {16.0f, 0.0f};
        } else {
            motionGrid[i] = {-3.0f, 0.0f};
            rawFwd[i] = {-3.0f, 0.0f};
            rawRev[i] = {3.0f, 0.0f}; // A->B is opposite sign
        }
    }
    motionGrid[4] = {0.0f, 0.0f}; // Zeroed by prepare_motion
    rawFwd[4] = {-16.0f, 0.0f};   // Corrupted in B->A

    // At cell 6 (inside disocclusion at t=0.5), 3x3 around cell 6 only sees {-16, 0}!
    // Ray along +/- fgDir at offsets 1, 2, 4 in rawFwd(-dir) and -rawRev(+dir) finds {-3, 0}.
    int hits = 0;
    const int cell = 6;
    for (int scale : {1, 2, 4}) {
        int behind = std::clamp(cell - scale, 0, gridW - 1);
        int ahead = std::clamp(cell + scale, 0, gridW - 1);
        Vec2 f = rawFwd[behind];
        Vec2 r = -rawRev[ahead];
        if (std::abs(f.x - (-3.0f)) < 1.0f || std::abs(r.x - (-3.0f)) < 1.0f) {
            ++hits;
        }
    }
    assert(hits >= 2);
}

} // namespace

int main() {
    TestLeadingTrailingAndReversal();
    TestBoundaryHaloCleaning();
    TestRayCandidateRecall();
    std::cout << "surface occupancy tests passed\n";
    return 0;
}
