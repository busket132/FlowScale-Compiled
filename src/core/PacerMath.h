// FlowScale — source/display pacing state machine (pure math, no OS dependencies).
#pragma once
#include <algorithm>

namespace fs {

struct TickDecision {
    enum class Kind { Skip, Real, Generated };
    Kind kind = Kind::Skip;
    double t = 0.0; // interpolation position [0,1], or extrapolation position >1
};

class PacerMath {
public:
    explicit PacerMath(double clampMax = 1.0, int outputFactor = 2)
        : factor_(std::clamp(outputFactor, 1, 4)),
          clampMax_(std::max(1.0, clampMax)) {}

    void OnSourceFrame(double arrival) {
        if (n_ == 0) {
            arrivals_[0] = arrival;
            n_ = 1;
            firstRealPending_ = (factor_ == 1);
            realPending_ = false;
            return;
        }

        if (n_ == 1) {
            // Preserve the timestamp of the first frame: the pair A/B defines
            // the first interpolation interval. For FG, display A only after
            // B has arrived, so the first generated frame can be placed after A.
            arrivals_[1] = arrival;
            n_ = 2;
            PrepareSegment(arrival, true);
            return;
        }

        arrivals_[0] = arrivals_[1];
        arrivals_[1] = arrival;
        // FrameGen has rotated its history before Tick() is called: `a` is B,
        // the previous endpoint of the newly received B/C segment.
        PrepareSegment(arrival, true);
    }

    TickDecision Tick(double now) {
        if (n_ == 0) return {};
        if (n_ == 1) {
            if (firstRealPending_) {
                firstRealPending_ = false;
                return { TickDecision::Kind::Real, 0.0 };
            }
            return {};
        }

        if (realPending_) {
            realPending_ = false;
            return { TickDecision::Kind::Real, 0.0 };
        }

        const double span = arrivals_[1] - arrivals_[0];
        if (span <= 0.0) return {};

        // For x2/x3/x4, emit (factor - 1) interior samples for each source
        // interval. The caller holds the last presented image on other ticks.
        if (factor_ > 1 && nextGenIndex_ < factor_) {
            const double t = double(nextGenIndex_) / double(factor_);
            const double due = segmentStart_ + span * t;
            if (now >= due) {
                ++nextGenIndex_;
                return { TickDecision::Kind::Generated, t };
            }
        }

        // Optional extrapolation only after all interior samples have been
        // produced. Do not emit t==1: that is the real right endpoint, not FG.
        if (clampMax_ > 1.0 && nextGenIndex_ >= factor_) {
            const double t = (now - segmentStart_) / span;
            if (t > 1.0 + 1e-6 && t <= clampMax_)
                return { TickDecision::Kind::Generated, t };
        }
        return {};
    }

    bool HasSegment() const { return n_ == 2 && arrivals_[1] > arrivals_[0]; }
    double LatestArrival() const { return n_ ? arrivals_[n_ - 1] : 0.0; }
    double SegmentSpan() const { return HasSegment() ? arrivals_[1] - arrivals_[0] : 0.0; }
    double ClampMax() const { return clampMax_; }
    int OutputFactor() const { return factor_; }

private:
    void PrepareSegment(double arrival, bool showPreviousReal) {
        segmentStart_ = arrival;
        nextGenIndex_ = 1;
        realPending_ = (factor_ == 1) || showPreviousReal;
    }

    double arrivals_[2] = { 0.0, 0.0 };
    int n_ = 0;
    int factor_ = 2;
    int nextGenIndex_ = 1;
    double segmentStart_ = 0.0;
    double clampMax_ = 1.0;
    bool firstRealPending_ = false;
    bool realPending_ = false;
};

} // namespace fs
