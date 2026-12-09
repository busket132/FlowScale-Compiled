// FlowScale — live statistics + HUD presentation state.
#pragma once
#include <atomic>
#include <array>
#include <cmath>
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
    float outputQueueTarget = 2;  // desired ready-frame headroom, not the queue capacity
    float latencyP50 = 0;   // capture->present ms
    float latencyP95 = 0;
    float flowGpuMs = 0;    // coarse flow + luma pyramid GPU time (EMA)
    float blendGpuMs = 0;   // one generated output pass GPU time (EMA)
    bool  neuralActive = false;
    std::wstring fgLabel = L"Off";
    std::wstring status = L"Stopped";
};

class Stats {
public:
    // Present-thread side --------------------------------------------------
    void OnSourceFrame(double arrivalTime)      { std::lock_guard<std::mutex> g(ringMtx_); srcArrivals_.Push(arrivalTime); }
    void OnPresent(double submitTime)           { std::lock_guard<std::mutex> g(ringMtx_); presents_.Push(submitTime); }
    void OnFrameLatency(double seconds)         { std::lock_guard<std::mutex> g(ringMtx_); latency_.Push(seconds); }

    // Clears every counter (new session). Atomic members make Stats
    // non-copy-assignable, so reset in place instead of `stats = Stats{}`.
    void Reset() {
        {
            std::lock_guard<std::mutex> g(ringMtx_);
            srcArrivals_.Clear();
            presents_.Clear();
            latency_.Clear();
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

private:
    mutable std::mutex ringMtx_;
    MetricRing srcArrivals_{ 240 }, presents_{ 240 }, latency_{ 240 };
    std::atomic<float> srcFps_{ 0 }, outFps_{ 0 }, genFps_{ 0 };
    std::atomic<float> consumedFps_{ 0 }, droppedFps_{ 0 };
    std::atomic<float> repeatFps_{ 0 }, captureQueueDepth_{ 0 };
    std::atomic<float> outputQueueDepth_{ 0 }, outputQueueDroppedFps_{ 0 };
    std::atomic<float> flowGpuMs_{ 0 }, blendGpuMs_{ 0 };
};

} // namespace fs
