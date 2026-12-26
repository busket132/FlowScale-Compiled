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

inline constexpr int kMaxAdaptiveFactor = 12;

struct FrameSchedule {
    std::array<ScheduledFrame, 16> frames{};
    std::size_t count = 0;
};

// A queue target controls delay feedback. A separate hard limit protects
// already scheduled samples during a short burst. No extra wait is inserted.
inline size_t BurstCapacity(size_t target, int factor, size_t maxSlots) {
    target = std::min(target, maxSlots);
    if (factor < 2) return target;
    const size_t reserve = static_cast<size_t>(std::clamp(factor, 2, kMaxAdaptiveFactor)) + 1;
    return target + std::min(reserve, maxSlots - target);
}

// After a stall the old phase can put an entire new segment in the past.
// Only rebase an empty queue, preserving spacing and the interpolation phases.
// Do not carry a stale capture forward beyond the maximum playout budget.
inline double RecoverSegmentStart(double start, double sourceInterval,
                                  int factor, double ready, double captured,
                                  double maxDelay, bool empty) {
    if (!empty || factor < 2 || sourceInterval <= 0.0 ||
        !std::isfinite(start) || !std::isfinite(ready) || !std::isfinite(captured))
        return start;
    const double slot = sourceInterval / factor;
    if (start + slot >= ready) return start;
    const double lead = std::min(0.002,slot*0.25);
    const double candidate = ready + lead - slot;
    return candidate + sourceInterval <= captured + maxDelay ? candidate : start;
}

// Bound catch-up bursts after a delayed Present. Allow a small wake-up
// tolerance at the display ceiling so polling jitter doesn't compound.
inline double ResponsiveSubmitInterval(double refreshHz, double capInterval) {
    return std::max(capInterval, 0.90 / std::clamp(refreshHz, 10.0, 1000.0));
}

// A host start is immediately before Presenter::Present, not swap_->Present
// or scanout. Keep return-based admission outside the opt-in fixed x2 path.
struct SubmitGate {
    double anchor, interval;
    bool fromStart;
    bool Open(double now) const { return now - anchor >= interval; }
};

inline SubmitGate MakeSubmitGate(double hz, double capInterval, double lastReturn,
                                 double lastSubmit, bool responsive, bool useHostStart) {
    if (responsive && useHostStart && capInterval == 0.)
        return {lastSubmit, 1.0 / std::clamp(hz, 10.0, 1000.0), true};
    return {lastReturn, responsive ? ResponsiveSubmitInterval(hz,capInterval) : capInterval, false};
}

// Under overload each arriving pair can evict two not-yet-due outputs,
// moving the queue head farther into the future on every capture. Only
// recover on an actual eviction from an entirely future queue. Advance
// the survivors uniformly, no earlier than the unchanged submission gate.
// The caller also advances the anchor for the next source pair.
template<class Queue>
double RephaseFutureQueue(Queue& queue, bool futureEviction, double ready,
                          double gateAnchor, double minimumInterval) {
    if (!futureEviction || queue.empty()) return 0.;
    const double earliest = std::max(ready,gateAnchor + minimumInterval);
    const double advance = queue.front().pts - earliest;
    if (!(advance > 0.)) return 0.;
    for (auto& item : queue) item.pts -= advance;
    return advance;
}

// Fixed x2 only. Follow elapsed capture time across a short window instead
// of repeatedly locking onto a single 165 Hz capture quantum. Times in seconds.
class ResponsiveClock {
    std::array<double,6> intervals_{};
    size_t cursor_ = 0, count_ = 0;
    double processing_ = 0.006;
public:
    struct Plan { double start, end; bool recovered, cadenceLimited; };

    void Reset() { *this = ResponsiveClock{}; }

    Plan Schedule(double original, double captured, double ready, double dt,
                  double hz, size_t depth, double maxDelay,
                  bool guardCadence = false, double gpuLeadSec = 0.001) {
        // A single capture stall must not set the pace for the next six pairs.
        const size_t last = (cursor_ + intervals_.size() - 1) % intervals_.size();
        const double ceiling = count_ ? std::max(0.032, 1.3 * intervals_[last]) : dt;
        intervals_[cursor_] = std::clamp(dt,0.001,std::clamp(ceiling,0.001,0.100));
        cursor_ = (cursor_+1) % intervals_.size();
        count_ = std::min(count_+1,intervals_.size());
        double interval = 0;
        for (size_t i=0; i<count_; ++i) interval += intervals_[i];
        interval /= double(count_);

        // Time already spent getting the frame is not additional buffering.
        processing_ += 0.12*(std::clamp(ready-captured,0.0,0.016)-processing_);
        const double refresh = 1.0/std::clamp(hz,10.0,1000.0);
        const double lead = std::clamp(gpuLeadSec,0.001,0.015);
        const double margin = std::clamp(0.45*interval,0.005,0.010);
        const double target = std::min(maxDelay,0.5*interval+processing_+std::max(margin,lead));
        const double error = captured+target-(original+interval);
        double span = interval + std::clamp(0.18*error,-0.2*interval,0.2*interval);
        // Only absorb brief bursts. At sustained overload never accumulate
        // a growing backlog trying to fit two slots into one refresh.
        if (span < 2*refresh && original+2*refresh <= captured+target+0.004)
            span = 2*refresh;
        bool cadenceLimited = false;
        if (depth >= 3) {
            const double compressed = std::min(span,std::max(0.5*refresh,dt-0.004));
            // An isolated short capture must not undo the two-refresh budget.
            // Never stretch the original span (including sustained overload).
            const double floor = std::min(span,2.0*refresh);
            cadenceLimited = guardCadence && compressed < floor;
            span = cadenceLimited ? floor : compressed;
        }

        double start = original;
        if (depth==0 && original+0.5*span < ready + lead - 0.001 &&
            ready+lead+0.5*interval <= captured+maxDelay) {
            // Rebasing already corrects phase. Do not stretch the pair again.
            span = std::min(span,interval);
            start = ready+lead-0.5*span;
        }
        return {start,start+span,start>original,cadenceLimited};
    }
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

    // LSFG-style fractional Adaptive clock: keeps an absolute target-FPS output
    // clock across source intervals up to maxFactor (default 12x, supporting
    // 24->165, 30->165, 48->165, 60->165, 30->240, and fluctuating framerates).
    static FrameSchedule Adaptive(double start, double end, double hz,
                                  double& next, bool renderEndpoint,
                                  int maxFactor = kMaxAdaptiveFactor) {
        FrameSchedule result{};
        const int safeMax = std::clamp(maxFactor, 2, kMaxAdaptiveFactor);
        if (!std::isfinite(start) || !std::isfinite(end) || end <= start ||
            !std::isfinite(hz) || hz <= 0.0) { next = 0.0; return result; }
        const double period = 1.0 / hz;
        const double span = end - start;
        if (span > period * double(safeMax) + 1e-8) {
            next = 0.0;
            for (int slot = 1; slot <= safeMax; ++slot) {
                const double t = double(slot) / double(safeMax);
                result.frames[result.count++] = {
                    t, start + span * t, renderEndpoint || (slot < safeMax)
                };
            }
            return result;
        }
        // Symmetric real-frame snap window around `end` (up to 10% of source
        // interval, capped at 25% of an output period) so near-aligned ticks
        // (e.g. 59.94->120, 60->90, 30->50 with WGC jitter) reuse the real
        // frame at zero warp cost while keeping `pts = next` strictly uniform.
        const double snapMargin = renderEndpoint
            ? 0.0
            : std::min(0.10 * span, 0.25 * period);
        if (!std::isfinite(next) || next <= start + 1e-8 ||
            next > start + period + 0.25 * period + 1e-8)
            next = start + period;
        while (next <= end + snapMargin + 1e-8 &&
               result.count < static_cast<std::size_t>(safeMax)) {
            const bool exactEnd = std::abs(next - end) <= 1e-8;
            const bool endpoint = exactEnd || (!renderEndpoint && next >= end - snapMargin - 1e-8);
            const double rawT = (next - start) / span;
            result.frames[result.count++] = {
                endpoint ? 1.0 : std::clamp(rawT, 1e-6, 1.0 - 1e-6),
                exactEnd ? end : next,
                renderEndpoint || !endpoint };
            next += period;
        }
        return result;
    }

    static bool Superseded(const FrameSchedule& plan, size_t index, double now) {
        return index + 1 < plan.count && plan.frames[index+1].pts <= now;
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
    const int safeFactor = std::clamp(factor, 1, kMaxAdaptiveFactor);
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
