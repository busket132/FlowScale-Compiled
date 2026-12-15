// FlowScale — live statistics + HUD presentation state.
#pragma once
#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <mutex>
#include <vector>

namespace fs {

// Fixed-capacity ring of samples in seconds, with percentile queries.
class MetricRing {
public:
    explicit MetricRing(size_t capacity = 240) : buf_(capacity) {}

    void Push(double v) {
        buf_[head_] = v;
        head_ = (head_ + 1) % buf_.size();
        if (count_ < buf_.size()) ++count_;
    }
    void Clear() { head_ = 0; count_ = 0; }
    size_t Count() const { return count_; }

    // Percentile in 0..1 over the current window (approximate: partial sort copy).
    double Percentile(double p) const;
    double Mean() const;

private:
    std::vector<double> buf_;
    size_t head_ = 0, count_ = 0;
};

struct DurationSummary {
    uint64_t samples = 0;
    double averageMs = 0.0;
    double p50Ms = 0.0;
    double p95Ms = 0.0;
    double p99Ms = 0.0;
    double onePercentLowFps = 0.0;
};

// Fixed-bin duration distribution. It keeps whole-activation percentiles with
// bounded memory and constant-time updates, even during long sessions.
class DurationHistogram {
public:
    void Push(double seconds) {
        if (!std::isfinite(seconds) || seconds <= 0.0) return;
        const double actualSeconds = seconds;
        seconds = std::min(seconds, kMaxSeconds);
        const size_t index = std::min(
            static_cast<size_t>(seconds / kBucketSeconds), kBucketCount - 1);
        ++buckets_[index];
        ++samples_;
        totalSeconds_ += actualSeconds;
        lowIndex_ = std::min(lowIndex_, index);
        highIndex_ = std::max(highIndex_, index);
    }

    void Clear() {
        buckets_.fill(0);
        samples_ = 0;
        totalSeconds_ = 0.0;
        lowIndex_ = kBucketCount;
        highIndex_ = 0;
    }

    DurationSummary Summary() const {
        DurationSummary out;
        out.samples = samples_;
        if (!samples_) return out;
        out.averageMs = totalSeconds_ * 1000.0 / static_cast<double>(samples_);
        out.p50Ms = PercentileMs(0.50);
        out.p95Ms = PercentileMs(0.95);
        out.p99Ms = PercentileMs(0.99);

        uint64_t remaining = std::max<uint64_t>(
            1, static_cast<uint64_t>(std::ceil(static_cast<double>(samples_) * 0.01)));
        double fpsSum = 0.0;
        for (size_t i = highIndex_ + 1; i-- > lowIndex_ && remaining > 0;) {
            const uint64_t take = std::min(remaining, buckets_[i]);
            const double seconds = std::min(kMaxSeconds, (static_cast<double>(i) + 0.5) * kBucketSeconds);
            fpsSum += static_cast<double>(take) / seconds;
            remaining -= take;
        }
        const uint64_t tailSamples = std::max<uint64_t>(
            1, static_cast<uint64_t>(std::ceil(static_cast<double>(samples_) * 0.01)));
        out.onePercentLowFps = fpsSum / static_cast<double>(tailSamples);
        return out;
    }

    uint64_t Samples() const { return samples_; }

private:
    static constexpr double kBucketSeconds = 0.0001; // 0.1 ms resolution
    static constexpr double kMaxSeconds = 1.0;
    static constexpr size_t kBucketCount = 10001;

    double PercentileMs(double p) const {
        const uint64_t rank = std::max<uint64_t>(
            1, static_cast<uint64_t>(std::ceil(p * static_cast<double>(samples_))));
        uint64_t cumulative = 0;
        for (size_t i = lowIndex_; i <= highIndex_; ++i) {
            cumulative += buckets_[i];
            if (cumulative >= rank) {
                const double seconds = std::min(kMaxSeconds, (static_cast<double>(i) + 0.5) * kBucketSeconds);
                return seconds * 1000.0;
            }
        }
        return kMaxSeconds * 1000.0;
    }

    std::array<uint64_t, kBucketCount> buckets_{};
    uint64_t samples_ = 0;
    double totalSeconds_ = 0.0;
    size_t lowIndex_ = kBucketCount;
    size_t highIndex_ = 0;
};

struct ActivationStatsSummary {
    DurationSummary sourceFrameTime;
    DurationSummary outputFrameTime;
    DurationSummary captureToPresentLatency;
};

// Snapshot the present thread pushes to the UI/HUD once per interval.
struct HudState {
    float srcFps = 0;       // frames delivered by capture backend per second
    float consumedFps = 0;  // capture frames actually consumed by the present thread
    float droppedFps = 0;   // capture frames discarded by bounded queue per second
    float outFps = 0;       // successful swapchain Present submissions per second
    float genFps = 0;       // generated frames successfully submitted per second
    float repeatFps = 0;    // successful submissions that repeat the prior image
    float captureQueueDepth = 0; // current WGC queue occupancy (0..2)
    float outputQueueDepth = 0;   // ready playout frames waiting for presentation
    float outputQueueDroppedFps = 0; // stale output frames dropped per second
    float generationFailures = 0;
    float outputQueueTarget = 2;  // soft target for playout-delay feedback
    float outputQueueCapacity = 2; // hard ready-queue limit, includes burst reserve
    float dxgiFrameLimit = 1;      // separate DXGI outstanding-frame limit
    float latencyP50 = 0;   // capture->present ms
    float latencyP95 = 0;
    float source1LowFps = 0;
    float output1LowFps = 0;
    float sourceFrameAvgMs = 0;
    float sourceFrameP95Ms = 0;
    float sourceFrameP99Ms = 0;
    float outputFrameAvgMs = 0;
    float outputFrameP50Ms = 0;
    float outputFrameP95Ms = 0;
    float outputFrameP99Ms = 0;
    float sessionSeconds = 0;
    float flowGpuMs = 0;    // coarse flow + luma pyramid GPU time (EMA)
    float blendGpuMs = 0;   // one generated output pass GPU time (EMA)
    bool  extendedOverlay = false;
    bool  neuralActive = false;
    std::wstring fgLabel = L"Off";
    std::wstring qualityLabel;
    std::wstring status = L"Stopped";
};

class Stats {
public:
    // Present-thread side --------------------------------------------------
    void OnSourceFrame(double arrivalTime);
    void OnPresent(double submitTime);
    void OnFrameLatency(double seconds);

    // Clears every counter (new session). Atomic members make Stats
    // non-copy-assignable, so reset in place instead of `stats = Stats{}`.
    void Reset() {
        {
            std::lock_guard<std::mutex> g(ringMtx_);
            sourceFrameTimes_.Clear();
            outputFrameTimes_.Clear();
            captureToPresentLatencies_.Clear();
            lastSourceTime_ = 0.0;
            lastPresentTime_ = 0.0;
            cachedHudSummary_ = {};
            cachedSourceSamples_ = 0;
            cachedOutputSamples_ = 0;
            cachedLatencySamples_ = 0;
        }
        srcFps_.store(0.f, std::memory_order_relaxed);
        outFps_.store(0.f, std::memory_order_relaxed);
        genFps_.store(0.f, std::memory_order_relaxed);
        consumedFps_.store(0.f, std::memory_order_relaxed);
        droppedFps_.store(0.f, std::memory_order_relaxed);
        repeatFps_.store(0.f, std::memory_order_relaxed);
        captureQueueDepth_.store(0.f, std::memory_order_relaxed);
        outputQueueDepth_.store(0.f, std::memory_order_relaxed);
        outputQueueDroppedFps_.store(0.f, std::memory_order_relaxed);
        flowGpuMs_.store(0.f, std::memory_order_relaxed);
        blendGpuMs_.store(0.f, std::memory_order_relaxed);
    }

    // One-second rolling-window rates supplied by the present thread.
    void SetSrcFps(float fps)  { srcFps_.store(fps, std::memory_order_relaxed); }
    void SetOutFps(float fps)  { outFps_.store(fps, std::memory_order_relaxed); }
    void SetGenFps(float fps)  { genFps_.store(fps, std::memory_order_relaxed); }
    void SetConsumedFps(float fps) { consumedFps_.store(fps, std::memory_order_relaxed); }
    void SetDroppedFps(float fps)  { droppedFps_.store(fps, std::memory_order_relaxed); }
    void SetRepeatFps(float fps)   { repeatFps_.store(fps, std::memory_order_relaxed); }
    void SetCaptureQueueDepth(float depth) { captureQueueDepth_.store(depth, std::memory_order_relaxed); }
    void SetOutputQueueDepth(float depth) { outputQueueDepth_.store(depth, std::memory_order_relaxed); }
    void SetOutputQueueDroppedFps(float fps) { outputQueueDroppedFps_.store(fps, std::memory_order_relaxed); }
    void SetFlowGpuMs(float ms) { flowGpuMs_.store(ms, std::memory_order_relaxed); }
    void SetBlendGpuMs(float ms) { blendGpuMs_.store(ms, std::memory_order_relaxed); }

    // Reader side (UI/HUD) --------------------------------------------------
    HudState Snapshot() const;
    ActivationStatsSummary ActivationSummary() const;

private:
    mutable std::mutex ringMtx_;
    DurationHistogram sourceFrameTimes_;
    DurationHistogram outputFrameTimes_;
    DurationHistogram captureToPresentLatencies_;
    double lastSourceTime_ = 0.0;
    double lastPresentTime_ = 0.0;
    mutable ActivationStatsSummary cachedHudSummary_;
    mutable uint64_t cachedSourceSamples_ = 0;
    mutable uint64_t cachedOutputSamples_ = 0;
    mutable uint64_t cachedLatencySamples_ = 0;
    std::atomic<float> srcFps_{ 0 }, outFps_{ 0 }, genFps_{ 0 };
    std::atomic<float> consumedFps_{ 0 }, droppedFps_{ 0 };
    std::atomic<float> repeatFps_{ 0 }, captureQueueDepth_{ 0 };
    std::atomic<float> outputQueueDepth_{ 0 }, outputQueueDroppedFps_{ 0 };
    std::atomic<float> flowGpuMs_{ 0 }, blendGpuMs_{ 0 };
};

} // namespace fs
