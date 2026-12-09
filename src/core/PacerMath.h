// FlowScale — source/display pacing state machine (pure math, no OS dependencies).
//
// The scheduler emits each source endpoint at most once and only asks the
// presenter to submit a new image when a temporal slot is due. Skip means
// "hold the current scanout image"; the engine may re-submit the retained
// texture to keep the waitable flip-model chain paced, but counts that as HOLD.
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
        : clampMax_(std::clamp(clampMax, 1.0, 1.08)),
          factor_(std::clamp(outputFactor, 1, 4)) {}

    void OnSourceFrame(double captureTime) {
        if (!std::isfinite(captureTime)) return;

        if (!haveFrame_) {
            latestArrival_ = captureTime;
            haveFrame_ = true;
            firstRealPending_ = (factor_ == 1);
            return;
        }

        const double delta = captureTime - latestArrival_;
        if (delta <= 1e-5) return; // duplicate or out-of-order timestamp

        previousArrival_ = latestArrival_;
        latestArrival_ = captureTime;
        segmentSpan_ = delta;
        segmentStart_ = 0.0;
        nextGenIndex_ = 1;
        lastGeneratedT_ = 0.0;
        realPending_ = true;
        segmentStarted_ = false;
        segmentFinished_ = false;
        endpointShown_ = false;
        segmentDiscontinuous_ = delta > 0.250;
    }

    TickDecision Tick(double now) {
        if (!haveFrame_) return {};

        // FG-off mode: every newly consumed source frame is the output frame.
        if (firstRealPending_) {
            firstRealPending_ = false;
            lastShownSource_ = latestArrival_;
            haveShownSource_ = true;
            return { TickDecision::Kind::Real, 0.0 };
        }

        if (realPending_) {
            realPending_ = false;
            segmentStart_ = now;
            segmentStarted_ = true;

            if (factor_ <= 1) {
                lastShownSource_ = latestArrival_;
                haveShownSource_ = true;
                segmentFinished_ = true;
                return { TickDecision::Kind::Real, 0.0 };
            }

            // Do not show the left endpoint twice. If a previous segment
            // already presented its right endpoint, that same timestamp is
            // now the left endpoint of this pair.
            const bool leftAlreadyShown =
                haveShownSource_ && previousArrival_ <= lastShownSource_ + 1e-5;

            if (segmentDiscontinuous_) {
                if (!haveShownSource_ || latestArrival_ > lastShownSource_ + 1e-5) {
                    lastShownSource_ = latestArrival_;
                    haveShownSource_ = true;
                    endpointShown_ = true;
                    segmentFinished_ = true;
                    return { TickDecision::Kind::Current, 1.0 };
                }
                segmentFinished_ = true;
                return {};
            }

            if (!leftAlreadyShown) {
                lastShownSource_ = previousArrival_;
                haveShownSource_ = true;
                return { TickDecision::Kind::Real, 0.0 };
            }
            // The left endpoint was already displayed by the previous
            // segment. Keep the new segment's QPC anchor and continue below.
        }

        if (segmentFinished_ || !segmentStarted_ || segmentSpan_ <= 1e-5)
            return {};

        const double phase = (now - segmentStart_) / segmentSpan_;
        if (phase <= 0.0) return {};

        if (phase < 1.0 && factor_ > 1) {
            if (nextGenIndex_ < factor_) {
                const double threshold =
                    (double(nextGenIndex_) - 0.5) / double(factor_);
                if (phase + 1e-4 >= threshold) {
                    const int nearestSlot = std::clamp(
                        static_cast<int>(std::floor(phase * factor_ + 0.5)),
                        nextGenIndex_, factor_ - 1);
                    nextGenIndex_ = nearestSlot + 1;
                    lastGeneratedT_ = double(nearestSlot) / double(factor_);
                    return { TickDecision::Kind::Generated, lastGeneratedT_ };
                }
            }
            return {};
        }

        // Emit the real right endpoint before any extrapolated sample. If a
        // refresh was missed and the first late tick is already beyond t=1,
        // never show a future prediction before the actual source frame.
        if (!endpointShown_ &&
            (!haveShownSource_ || latestArrival_ > lastShownSource_ + 1e-5)) {
            endpointShown_ = true;
            lastShownSource_ = latestArrival_;
            haveShownSource_ = true;
            if (clampMax_ <= 1.0)
                segmentFinished_ = true;
            return { TickDecision::Kind::Current, 1.0 };
        }

        // Predictive mode emits bounded samples just beyond the right endpoint,
        // but only after its real endpoint has been shown.
        if (clampMax_ > 1.0 && phase > 1.0 + 1e-4 &&
            phase <= clampMax_ + 1e-4) {
            const double t = std::min(phase, clampMax_);
            if (t > lastGeneratedT_ + 1e-4) {
                lastGeneratedT_ = t;
                return { TickDecision::Kind::Generated, t };
            }
            return {};
        }

        if (clampMax_ <= 1.0 || phase > clampMax_ + 1e-4)
            segmentFinished_ = true;
        return {};
    }

    bool HasSegment() const { return segmentSpan_ > 1e-5 && segmentStarted_; }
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
    double lastShownSource_ = 0.0;
    int nextGenIndex_ = 1;
    bool haveFrame_ = false;
    bool haveShownSource_ = false;
    bool firstRealPending_ = false;
    bool realPending_ = false;
    bool segmentStarted_ = false;
    bool segmentFinished_ = false;
    bool endpointShown_ = false;
    bool segmentDiscontinuous_ = false;
};

} // namespace fs
