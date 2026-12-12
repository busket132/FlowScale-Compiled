#include "core/Stats.h"
#include <algorithm>
#include <numeric>

namespace fs {

double MetricRing::Percentile(double p) const {
    if (count_ == 0) return 0.0;
    std::vector<double> sorted;
    sorted.reserve(count_);
    const size_t start = (head_ + buf_.size() - count_) % buf_.size();
    for (size_t i = 0; i < count_; ++i) sorted.push_back(buf_[(start + i) % buf_.size()]);
    std::sort(sorted.begin(), sorted.end());
    const size_t idx = std::min(sorted.size() - 1,
                                static_cast<size_t>(std::clamp(p, 0.0, 1.0) * (sorted.size() - 1)));
    return sorted[idx];
}

double MetricRing::Mean() const {
    if (count_ == 0) return 0.0;
    double sum = 0;
    const size_t start = (head_ + buf_.size() - count_) % buf_.size();
    for (size_t i = 0; i < count_; ++i) sum += buf_[(start + i) % buf_.size()];
    return sum / static_cast<double>(count_);
}

void Stats::OnSourceFrame(double arrivalTime) {
    std::lock_guard<std::mutex> g(ringMtx_);
    if (lastSourceTime_ > 0.0 && arrivalTime > lastSourceTime_)
        sourceFrameTimes_.Push(arrivalTime - lastSourceTime_);
    lastSourceTime_ = arrivalTime;
}

void Stats::OnPresent(double submitTime) {
    std::lock_guard<std::mutex> g(ringMtx_);
    if (lastPresentTime_ > 0.0 && submitTime > lastPresentTime_)
        outputFrameTimes_.Push(submitTime - lastPresentTime_);
    lastPresentTime_ = submitTime;
}

void Stats::OnFrameLatency(double seconds) {
    std::lock_guard<std::mutex> g(ringMtx_);
    captureToPresentLatencies_.Push(seconds);
}

HudState Stats::Snapshot() const {
    HudState h;
    h.srcFps = srcFps_.load(std::memory_order_relaxed);
    h.outFps = outFps_.load(std::memory_order_relaxed);
    h.genFps = genFps_.load(std::memory_order_relaxed);
    h.consumedFps = consumedFps_.load(std::memory_order_relaxed);
    h.droppedFps = droppedFps_.load(std::memory_order_relaxed);
    h.repeatFps = repeatFps_.load(std::memory_order_relaxed);
    h.captureQueueDepth = captureQueueDepth_.load(std::memory_order_relaxed);
    h.outputQueueDepth = outputQueueDepth_.load(std::memory_order_relaxed);
    h.outputQueueDroppedFps = outputQueueDroppedFps_.load(std::memory_order_relaxed);
    h.flowGpuMs = flowGpuMs_.load(std::memory_order_relaxed);
    h.blendGpuMs = blendGpuMs_.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> g(ringMtx_);
        constexpr uint64_t kHudSummaryRefreshSamples = 30;
        if (sourceFrameTimes_.Samples() - cachedSourceSamples_ >= kHudSummaryRefreshSamples ||
            outputFrameTimes_.Samples() - cachedOutputSamples_ >= kHudSummaryRefreshSamples ||
            captureToPresentLatencies_.Samples() - cachedLatencySamples_ >= kHudSummaryRefreshSamples) {
            cachedHudSummary_ = { sourceFrameTimes_.Summary(), outputFrameTimes_.Summary(),
                                  captureToPresentLatencies_.Summary() };
            cachedSourceSamples_ = sourceFrameTimes_.Samples();
            cachedOutputSamples_ = outputFrameTimes_.Samples();
            cachedLatencySamples_ = captureToPresentLatencies_.Samples();
        }
        const DurationSummary& source = cachedHudSummary_.sourceFrameTime;
        const DurationSummary& output = cachedHudSummary_.outputFrameTime;
        const DurationSummary& latency = cachedHudSummary_.captureToPresentLatency;
        h.source1LowFps = static_cast<float>(source.onePercentLowFps);
        h.output1LowFps = static_cast<float>(output.onePercentLowFps);
        h.sourceFrameAvgMs = static_cast<float>(source.averageMs);
        h.sourceFrameP95Ms = static_cast<float>(source.p95Ms);
        h.sourceFrameP99Ms = static_cast<float>(source.p99Ms);
        h.outputFrameAvgMs = static_cast<float>(output.averageMs);
        h.outputFrameP50Ms = static_cast<float>(output.p50Ms);
        h.outputFrameP95Ms = static_cast<float>(output.p95Ms);
        h.outputFrameP99Ms = static_cast<float>(output.p99Ms);
        h.latencyP50 = static_cast<float>(latency.p50Ms);
        h.latencyP95 = static_cast<float>(latency.p95Ms);
    }
    return h;
}

ActivationStatsSummary Stats::ActivationSummary() const {
    std::lock_guard<std::mutex> g(ringMtx_);
    return { sourceFrameTimes_.Summary(), outputFrameTimes_.Summary(),
             captureToPresentLatencies_.Summary() };
}

} // namespace fs
