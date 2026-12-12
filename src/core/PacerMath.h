// FlowScale — source/display pacing state machine (pure math, no OS dependencies).
//
// Timestamp helpers for the bounded playout queue. The engine submits only
// new source/generated images; it does not explicitly re-submit a stale image
// for a missed slot. The physical display may still scan out the last image
// until the next refresh when the output rate is below the monitor refresh.
#pragma once
#include <algorithm>
#include <cmath>
#include <array>
#include <cstddef>

namespace fs {


// Return the presentation timestamp for a fixed interpolation slot. `slot`
// ranges from 0 (left endpoint) through `factor` (right endpoint).
inline double FrameSlotTimestamp(double leftSourceTime, double rightSourceTime,
                                 int slot, int factor, double playoutDelay) {
    const int safeFactor = std::clamp(factor, 1, 5);
    const int safeSlot = std::clamp(slot, 0, safeFactor);
    const double span = std::max(0.0, rightSourceTime - leftSourceTime);
    return leftSourceTime + span * (double(safeSlot) / double(safeFactor))
           + std::max(0.0, playoutDelay);
}



// A single source segment is converted into an ordered, bounded playout plan.
// The timestamps are derived from the corrected segment endpoints, not from
// the time at which optical-flow computation happens to finish.
struct ScheduledFrame {
    double t = 1.0;       // interpolation position; 1.0 is the real endpoint
    double pts = 0.0;     // monotonic presentation deadline (QPC seconds)
    bool generated = false;
};

struct FrameSchedule {
    std::array<ScheduledFrame, 5> frames{};
    std::size_t count = 0;
};

class FramePacingScheduler {
public:
    // Supports x1 through x5 (x5 is the existing predictive x4 mode).
    // Generated samples are always strictly between the real endpoints.
    static FrameSchedule BuildSegment(double startPts, double endPts, int factor) {
        FrameSchedule result{};
        const int safeFactor = std::clamp(factor, 1, 5);
        if (!std::isfinite(startPts) || !std::isfinite(endPts) ||
            endPts <= startPts) return result;

        for (int slot = 1; slot <= safeFactor; ++slot) {
            const double t = double(slot) / double(safeFactor);
            result.frames[result.count++] = {
                t, FrameSlotTimestamp(startPts, endPts, slot, safeFactor, 0.0),
                slot < safeFactor
            };
        }
        return result;
    }

    // Experimental diagnostic mode: every output slot is materialized by
    // FrameGen, including t=1.0 (the right endpoint). The endpoint is still
    // derived from the two captured source frames, but is rendered into a
    // generated-output texture instead of submitting the captured texture
    // directly. This preserves exactly `factor` evenly spaced output slots
    // per source interval while allowing a generated-only presentation test.
    static FrameSchedule BuildGeneratedOnlySegment(double startPts,
                                                   double endPts, int factor) {
        FrameSchedule result{};
        const int safeFactor = std::clamp(factor, 1, 5);
        if (!std::isfinite(startPts) || !std::isfinite(endPts) ||
            endPts <= startPts) return result;

        for (int slot = 1; slot <= safeFactor; ++slot) {
            const double t = double(slot) / double(safeFactor);
            result.frames[result.count++] = {
                t, FrameSlotTimestamp(startPts, endPts, slot, safeFactor, 0.0),
                true
            };
        }
        return result;
    }

    // A bounded polling hint for the capture/present loop. Never sleep past
    // the next deadline by more than maxSleep; the caller can still poll WGC.
    static double SleepHint(double now, double nextDeadline,
                            double maxSleep = 0.001) {
        if (!std::isfinite(now) || !std::isfinite(nextDeadline) ||
            !std::isfinite(maxSleep) || maxSleep <= 0.0) return 0.0;
        return std::clamp(nextDeadline - now, 0.0, maxSleep);
    }
};

inline double RecommendedPlayoutDelay(double sourceInterval, int factor,
                                      double flowGpuMs, double blendGpuMs,
                                      double refreshHz,
                                      double minDelay = 0.008,
                                      double maxDelay = 0.120) {
    const int safeFactor = std::clamp(factor, 1, 5);
    const double interval = std::isfinite(sourceInterval)
        ? std::clamp(sourceInterval, 0.0, 0.250) : 0.0;
    const double flow = std::isfinite(flowGpuMs)
        ? std::clamp(flowGpuMs, 0.0, 250.0) / 1000.0 : 0.0;
    const double blend = std::isfinite(blendGpuMs)
        ? std::clamp(blendGpuMs, 0.0, 250.0) / 1000.0 : 0.0;
    const double refresh = std::isfinite(refreshHz)
        ? 1.0 / std::clamp(refreshHz, 1.0, 1000.0) : 1.0 / 60.0;
    const double lookahead = interval * (1.0 - 1.0 / double(safeFactor));
    const double compute = flow + blend * double(safeFactor - 1);
    const double lo = std::max(0.0, minDelay);
    const double hi = std::max(lo, maxDelay);
    return std::clamp(std::max(lo, lookahead + compute + refresh), lo, hi);
}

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
