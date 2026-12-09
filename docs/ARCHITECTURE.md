# Architecture

FlowScale is a display-side frame-generation pipeline: it never injects into a game.
It watches a window, and renders a processed stream into its own borderless topmost window.

```
                                   (present thread owns the D3D11 immediate context)
┌──────────┐  frames   ┌───────────────┐   ┌────────────────────────────────────────────┐
│  Game /  ├──────────►│  Capture       │   │              Present thread                │
│  Video   │  (GPU)    │  WGC per-window│──►│ 1. waitable swapchain tick (display cadence)│
│  player  │           │  DDA per-screen│   │ 2. Pacer: Real or Generated(t) this tick?   │
└──────────┘           └───────────────┘   │ 3. Real → copy newest frame, update history │
                                           │ 4. FrameGen flow passes (Generated ticks)   │
                                           │ 5. Output: copy or bilinear aspect-fit      │
                                           │ 6. HUD (D2D) → Present()                    │
                                           └───────────────┬────────────────────────────┘
                                                           ▼
                                              borderless flip-model swapchain
```

## Pipeline stages

### 1. Capture — `src/capture/`
Two interchangeable backends behind `ICapture`:

* **WGCCapture** — `Windows.Graphics.Capture` per-window capture using a free-threaded frame
  pool. This is the default for ordinary application/game windows. Frames arrive on a
  callback thread; the callback stores the newest surface reference and timestamp. D3D11
  processing remains on the present thread.
* **DDACapture** — DXGI Desktop Duplication for full-monitor targets or pre-19041 systems.
  Polled (non-blocking, 0 ms timeout) from the present thread each tick.

Both deliver textures on the FlowScale D3D11 device, so frames never round-trip through system
memory.

### 2. Output fitting — `src/gfx/Presenter.cpp`

Spatial upscalers are intentionally not part of the runtime path. When source and output
resolution/format match, the presenter uses `CopyResource`. Otherwise, a single pixel-shader
pass samples the source with a linear-clamp sampler and fits it proportionally inside the output
monitor, using black bars when aspect ratios differ. This is meant for browser windows and older
games where a size mismatch must be handled, not as a quality upscaler.

### 3. Frame generation — `src/framegen/`
Flow-based interpolation, no ML required:

1. `rgba_to_y` — luma extraction, downsampled into a mip-like pyramid (1/4, 1/2).
2. `flow_coarse` — 3×3 SAD search at 1/4 resolution over a ±search-radius window.
3. `flow_refine` — refine at 1/2 resolution, seeded by the coarse field;
   separable parabola sub-pixel fit around the best SAD match.
4. `warp_blend` — for each output pixel: sample the flow field bilinearly, warp the previous
   and current real frames to sub-frame position `t`, weight each side by occlusion confidence
   (luma disagreement, forward sample support), normalize, blend. Flow magnitude and blend
   weights are clamped ("artifact suppression").

Quality presets map to grid step / pyramid depth / search radius:

| Preset | Grid (src px) | Pyramid | Search radius | Sub-pixel |
|---|---:|---|---:|---|
| Performance | 16 | 1/4 | 6 | no |
| Balanced | 16 | 1/4 + 1/2 | 8 / 3 | yes |
| Quality | 16 | 1/4 + 1/2 | 10 / 4 | yes |

### 4. Neural experiments — `src/neural/`
The repository contains separate PyTorch training scripts and an optional ONNX Runtime inference
wrapper. The wrapper is not called by `Engine` or `FrameGen`; placing a model in `models/` does
not change runtime behavior. The active application always uses the flow-based generator. See
[NEURAL_ENGINE.md](NEURAL_ENGINE.md) for the experimental code and its current limitations.

### 5. Presentation — `src/gfx/Presenter.cpp`
Borderless `WS_POPUP` window covering the target monitor, SDR BGRA8 flip-discard swapchain,
`Scaling = NONE`, waitable object with **max frame latency = 1**. The present thread waits on
the swapchain object each tick, optionally applying a further FPS cap. The current Engine
requests the SDR path; HDR passthrough is not enabled in the application.

## Threading model

| Thread | Owns | Never touches |
|---|---|---|
| UI thread | Win32 window, hotkeys, profiles | D3D11 immediate context |
| Capture callback | Latest frame reference + timestamp | D3D11 immediate-context work |
| Present thread | D3D11 immediate context, swapchain, compute passes | UI message pump |

Settings and pacing state are protected by a mutex. The WGC callback publishes the newest
available surface; the present thread copies and processes it. Shutdown is coordinated with
`std::stop_token`. The pacing design buffers a source-frame pair before presenting the
interpolated interval, trading roughly one source-frame of latency for an available motion pair.

## Latency budget (HUD-verified)

```
game renders ──► compositor ──► capture arrives ──► present thread ticks ──► scanout
                                t_arrive            ≤ 1 tick later          + queue
```

The HUD reports the measured time between the newest captured-frame timestamp and a present
submission (p50 / p95). This number is an application-side measurement, not end-to-end
input-to-photon latency. The **predictive extrapolation** option can synthesize positions up
to `t = 1.5` beyond the newest real frame; it may increase artifacts on cuts or abrupt motion.

## Why per-window capture + topmost window

This is the Lossless Scaling trick, and it is public API surface: the game keeps rendering in
a (possibly minimized or occluded) window; we capture it directly and present our processed
copy fullscreen. No hooks, no driver installs, works with any renderer that produces a window.
