#pragma once
#include <cstdint>
#include <string>
#include <array>

namespace fs {

// Advanced GPU timing instrumentation for frame generation optimization
// Tracks individual compute shader stages with exponential moving averages
struct FrameGenMetrics {
    // Per-stage GPU time in milliseconds (EMA over 20 frames)
    float timeToY_ms = 0.0f;         // RGBA to Y conversion
    float timeLumaPyramid_ms = 0.0f; // Y half and quarter downsampling
    float timeCoarseFlow_ms = 0.0f;  // Coarse optical flow (1/4 res)
    float timeRefineFlow_ms = 0.0f;  // Refine optical flow (1/2 res)
    float timeBlend_ms = 0.0f;       // Warp and blend interpolation
    
    // Peak observed times (for diagnostics)
    float peakCoarse_ms = 0.0f;
    float peakRefine_ms = 0.0f;
    float peakBlend_ms = 0.0f;
    
    // Configuration snapshot
    int coarseR = 0;
    int refineR = 0;
    int gridStep = 0;
    uint32_t gridWidth = 0;
    uint32_t gridHeight = 0;
    
    // Timestamps for per-frame tracking
    uint64_t frameCount = 0;
    
    // Human-readable summary
    std::string Summary() const;
    float TotalFlowMs() const { return timeCoarseFlow_ms + timeRefineFlow_ms; }
    float TotalMs() const { return timeToY_ms + timeLumaPyramid_ms + 
                                  timeCoarseFlow_ms + timeRefineFlow_ms + timeBlend_ms; }
};

// Update EMA metric (smoothing factor ~0.95 for 20-frame window)
inline void UpdateEMA(float& ema, float sample, float alpha = 0.95f) {
    if (ema <= 0.0f) {
        ema = sample;
    } else {
        ema = ema * alpha + sample * (1.0f - alpha);
    }
}

} // namespace fs
