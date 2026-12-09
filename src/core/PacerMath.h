// FlowScale — source/display pacing state machine (pure math, no OS dependencies).
#pragma once
#include <algorithm>
#include <cmath>

namespace fs {

struct TickDecision {
    enum class Kind { Skip, Real, Current, Generated };
    Kind kind = Kind::Skip;
    double t = 0.0; // interpolation position [0,1], or bounded extrapolation >1
};

class PacerMath {
public:
    explicit PacerMath(double clampMax = 1.0, int outputFactor = 2)
        : clampMax_(std::clamp(clampMax, 1.0, 1.04)),
          factor_(std::clamp(outputFactor, 1, 4)) {}

    void OnSourceFrame(double captureTime) {
        if (!std::isfinite(captureTime)) return;

        if (!haveFrame_) {
            latestArrival_ = captureTime;
            haveFrame_ = true;
            firstRealPending_ = (factor_ == 1);
            return;
        }

        // Ignore duplicate or out-of-order timestamps. WGC/DDA now supply
        // compositor/presentation QPC timestamps rather than callback time.
        const double delta = captureTime - latestArrival_;
        if (delta <= 1e-5) return;

        previousArrival_ = latestArrival_;
        latestArrival_ = captureTime;
        segmentStart_ = captureTime;
        segmentSpan_ = delta;
        nextGenIndex_ = 1;
        lastGeneratedT_ = 0.0;
        realPending_ = true;
        haveSegment_ = true;

        // Very large discontinuities (window alt-tab, pause/resume, capture
        // stall) should not be turned into giant motion vectors. Present the
        // newest real endpoint and wait for the next pair to resume FG.
        segmentDiscontinuous_ = delta > 0.250;
    }

    TickDecision Tick(double now) {
        if (!haveFrame_) return {};
        if (firstRealPending_) {
            firstRealPending_ = false;
            return { TickDecision::Kind::Real, 0.0 };
        }
        if (realPending_) {
            realPending_ = false;
            // Anchor the interpolation segment to the instant its left endpoint
            // is actually submitted. The capture timestamp belongs to the source
            // timeline and can already be almost one refresh old when the present
            // thread consumes it. Using it directly made the first generated
            // sample jump to a late phase (e.g. t=.8) and skipped intermediate
            // slots on 120/144/165 Hz displays.
            segmentStart_ = now;
            return { segmentDiscontinuous_ ? TickDecision::Kind::Current
                                           : TickDecision::Kind::Real, 0.0 };
        }
        if (!haveSegment_ || segmentSpan_ <= 1e-5) return {};

        if (segmentDiscontinuous_) return { TickDecision::Kind::Current, 1.0 };

        // The current real pair is A->B. We display A when B arrives, then
        // derive the phase from elapsed display time. If a refresh is late, the
        // nearest still-pending temporal slot is selected; samples are never
        // warped at arbitrary t values.
        const double phase = (now - segmentStart_) / segmentSpan_;
        if (phase <= 0.0) return {};

        if (phase < 1.0 && factor_ > 1) {
            // Generate at the display refresh closest to each ideal fractional
            // sample. Waiting until phase >= k/factor made 144 Hz displays
            // consistently late for 60 Hz sources (e.g. t=.83 instead of .5).
            // The midpoint threshold avoids emitting a sample too early.
            if (nextGenIndex_ < factor_) {
                const double threshold = (double(nextGenIndex_) - 0.5) / double(factor_);
                if (phase + 1e-4 >= threshold) {
                    const int nearestSlot = std::clamp(
                        static_cast<int>(std::floor(phase * factor_ + 0.5)),
                        nextGenIndex_, factor_ - 1);
                    nextGenIndex_ = nearestSlot + 1;
                    // Sample the temporal slot we selected, not the wall-clock
                    // phase. Feeding the raw phase (e.g. .91) to the shader turns
                    // a nominal X2 midpoint into an almost-current frame and
                    // produces uneven motion cadence.
                    lastGeneratedT_ = double(nearestSlot) / double(factor_);
                    return { TickDecision::Kind::Generated, lastGeneratedT_ };
                }
            }
            return {};
        }

        if (phase > 1.0 + 1e-4 && phase <= clampMax_ + 1e-4 && clampMax_ > 1.0) {
            const double t = std::min(phase, clampMax_);
            if (t > lastGeneratedT_ + 1e-4) {
                lastGeneratedT_ = t;
                return { TickDecision::Kind::Generated, t };
            }
        }

        // At/after the right endpoint, show the newest actual source frame.
        // If prediction is enabled, the short extrapolation window above gets
        // first priority; after the bounded 1.04x window we fall back to this crisp real endpoint.
        return { TickDecision::Kind::Current, 1.0 };
    }

    bool HasSegment() const { return haveSegment_ && segmentSpan_ > 1e-5; }
    double LatestArrival() const { return haveFrame_ ? latestArrival_ : 0.0; }
    double SegmentSpan() const { return HasSegment() ? segmentSpan_ : 0.0; }
    double ClampMax() const { return clampMax_; }
    int OutputFactor() const { return factor_; }

private:
    double previousArrival_ = 0.0;
    double latestArrival_ = 0.0;
    double segmentStart_ = 0.0;
    double segmentSpan_ = 0.0;
    double clampMax_ = 1.0;
    int factor_ = 2;
    double lastGeneratedT_ = 0.0;
    int nextGenIndex_ = 1;
    bool haveFrame_ = false;
    bool haveSegment_ = false;
    bool firstRealPending_ = false;
    bool realPending_ = false;
    bool segmentDiscontinuous_ = false;
};

} // namespace fs
