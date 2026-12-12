# FlowScale performance roadmap

## What the latest capture says

The attached 30-second PresentMon capture and activation log were collected at
2560x1440 with x2 Performance, Smooth pacing, and a 165 Hz VSync output:

- Input capture averaged about 42.8 FPS.
- FlowScale presented about 76.4 FPS, including about 36.9 generated FPS. That
  is below the 85.6 FPS expected from a steady 42.8 FPS x2 source.
- Output 1% low was about 29.4 FPS; output frame-time p95/p99 was
  19.65/24.45 ms.
- FlowScale shed 419 late or stale output frames (about 9/s). The log also
  recorded a 278.8 ms capture discontinuity.
- PresentMon reported the GPU near saturation (median utilization about 96%,
  p95 about 99%). The adapter-wide memory metric was around 7.9 GB on an 8 GB
  card; this value includes allocations from the game, desktop, and FlowScale.

This points to GPU headroom and occasional source/capture stalls as the main
limits. The two captures were not a controlled A/B, so these numbers establish
a baseline rather than prove the cause of every hitch.

## Applied in this revision

### Lower-cost 1440p Performance path

At source sizes of at least 2560x1440, Performance now skips its half-resolution
flow-refinement pass and increases the motion-vector grid spacing from 24 to 32
pixels. A 2560x1440 frame therefore estimates 3,600 vectors instead of 6,420,
about 44% fewer vector locations. Balanced and Quality keep their existing
refined paths.

This trades some motion-field detail for GPU headroom. It is intentionally
limited to Performance at high resolution, and must be checked against the
same scene and PresentMon metrics after rebuilding.

### Per-activation GPU timing

The final activation line now records the flow and blend GPU-time EMAs. This
will help distinguish flow-estimation cost from full-resolution interpolation
cost in future captures.

### Named presets

The app now has built-in presets for responsive x2 gaming, balanced/smooth x2
gaming, and smooth x2/x3 video. The plus button saves the current settings
under a name; Enter confirms and Escape cancels. User presets can be selected,
deleted, and scrolled through, and are saved independently of the active
application.

The old profile JSON array remains readable. Its saved settings become user
presets, while old process/title match rules are ignored. The new file format
stores a versioned presets array and does not serialize the capture target.

## Next improvements, in priority order

1. **NVIDIA Optical Flow Accelerator (best next throughput experiment).**
   RTX 3070 has dedicated optical-flow hardware. The current HLSL search uses
   the GPU's general shader cores, which compete with the game. NVIDIA's NVOFA
   API accepts D3D11 resources and provides hardware optical-flow vectors; an
   optional backend could replace the expensive vector search while retaining
   FlowScale's existing warp/blend stage. Keep the current HLSL path as the
   fallback for other vendors and drivers. This requires an SDK-backed,
   dynamically loaded integration and testing on the target GPU.
   [NVIDIA Optical Flow SDK guide](https://docs.nvidia.com/video-technologies/optical-flow-sdk/nvofa-programming-guide/index.html)
   · [NVIDIA application note](https://docs.nvidia.com/video-technologies/optical-flow-sdk/nvofa-application-note/index.html)

2. **Evaluate NVIDIA FRUC as a separate optional backend.** The SDK's FRUC
   library handles optical flow, consistency checks, interpolation and
   occlusion filling, and supports multiple interpolation timestamps. It may
   reduce more of the pipeline than raw NVOFA, but adds a vendor DLL and
   D3D11/CUDA resource-interoperability requirements. Prototype it behind a
   runtime capability check before making it a dependency.
   [NVIDIA FRUC programming guide](https://docs.nvidia.com/video-technologies/optical-flow-sdk/nvfruc-programming-guide/index.html)

3. **Reduce full-resolution blend cost.** The warp/blend pass still writes an
   output pixel for every source pixel. If the new timing shows blend is the
   dominant stage, optimize texture reads and memory traffic there before
   further reducing flow quality.

4. **Add adaptive quality with hysteresis.** Use sustained flow/blend timings
   and shed-rate measurements to switch down only after several overloaded
   windows, and restore quality only after sustained headroom. This should
   prevent oscillation and avoid reacting to single-frame spikes.

5. **Benchmark with a repeatable comparison.** Capture the same 30-second
   scene with identical resolution, source cap, monitor mode, preset, and
   background load. Compare capture/output 1% low, p95/p99 frame times,
   generated FPS, shed rate, capture-to-present latency, and the new flow/blend
   timings. Include FG Off as the control.

NVOFA is available on Turing and newer NVIDIA GPUs and is intended to run
independently from graphics/CUDA shader workloads. NVIDIA's FRUC guide describes
the additional interpolation and hole-filling stages; its SDK/runtime and
driver requirements still need to be verified for the target installation.
See the [NVOFA SDK read-me](https://docs.nvidia.com/video-technologies/optical-flow-sdk/read-me/index.html).


## Multi-scale optical-flow test iteration

Balanced and Quality now use the six-level coarse-to-fine estimator and a
reverse flow field for forward/backward consistency. Performance retains the
single-scale one-direction path. The pyramid's coarse result is treated as a
search prior rather than a hard confidence ceiling: finer levels can recover
from a weak coarse score, while retaining independent local match evidence.

Frame diagnostics now export separate uniqueness, texture, match, and prior
confidence maps and CSV columns. This is intended to show which matching term
is responsible for rejecting a region; confidence remains a heuristic score,
not a calibrated probability. The flow clamp is derived from the configured
pyramid search radius so the warp stage does not silently truncate valid
large-displacement vectors found by the estimator.


## Global motion prior and edge-aware low-texture flow (test iteration)

Balanced/Quality now fit robust forward/reverse affine scene-motion priors
from raw local flow before propagation. Low-texture flat cells may use a
confidence-weighted, edge-aware neighbourhood consensus; strong local matches
and edge regions are not overwritten. The warp stage considers the affine prior
only after local-flow validation fails and only when forward/reverse and
photometric checks agree. Runtime support is optional: shader compilation or
RGBA32F typed-UAV limitations disable the prior safely rather than preventing
FrameGen startup. The segment exporter records model fits, propagation
provenance, and fallback reason 7.

This remains an experimental path. It must be validated on the same scenes with
known translations, foreground motion, parallax, low-texture walls, strong
edges, and scene cuts. Higher warp coverage alone is not a success criterion;
object-boundary correctness and temporal stability take priority.
