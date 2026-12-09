# FlowScale

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

**Open frame generation for Windows** — a free, open-source experiment built on Direct3D 11
compute shaders.

FlowScale captures a window (or an entire monitor), generates intermediate frames, and presents
them in a borderless window on the target monitor. Spatial processing is deliberately minimal:
matching-size frames are copied directly; mismatched sizes use one aspect-preserving bilinear fit.
There is no CAS/RCAS/Lanczos or general-purpose upscaler in the runtime path.

---

## Feature highlights

| Feature | FlowScale | Notes |
|---|---|---|
| Frame generation (flow-based, no ML) | ✅ x2 / x3 / x4 | Coarse-to-fine block-matching optical flow, occlusion-aware bidirectional warping |
| Neural frame interpolation | 🧪 experimental | Training and ONNX inference code exists, but it is not connected to the live capture/present path |
| Output fitting | ✅ minimal | Direct GPU copy at matching sizes; aspect-preserving bilinear fit otherwise |
| Per-game profiles | ✅ | Auto-matched by executable name or window title, stored as JSON |
| Latency HUD | ✅ | Live capture→present latency p50/p95, input/source FPS, generated FPS |
| Frame limiter + predictive motion | ✅ | Cap present rate, or extrapolate motion past the latest real frame for lower latency |
| D3D11 adapters | ✅ | NVIDIA / AMD / Intel where the required D3D11 typed-UAV formats are supported; discrete GPUs are preferred |

## About DLSS (please read)

You cannot legally or technically embed NVIDIA DLSS into a third-party program: the DLSS SDK is
proprietary, distributed under NDA, tied to NVIDIA's driver and to per-game integration. Any app
that "includes DLSS" outside the official path does not exist.

FlowScale gives you the **legal routes to the same class of results**:

1. **Flow-based frame interpolation** — the current runtime uses optical-flow estimation and
   occlusion-aware warping to synthesize intermediate frames.
2. **Experimental neural research** — the repository contains a separate ONNX runtime module and
   training scripts, but they are not currently connected to the main capture/presentation path.
   Do not assume a trained ONNX file is used by the app yet.

Low latency is treated as a first-class feature: max frame latency 1, waitable swapchain pacing,
zero-copy GPU capture, and a HUD that *measures* capture→present latency so you can verify it.

---

## Requirements

* Windows 10 20H1 (build 19041) or Windows 11
* GPU with D3D11 feature level 11.0+, `DriverConcurrentWrites` recommended
* To build locally: Visual Studio 2022 (C++ workload + C++/WinRT component) + CMake + vcpkg — see
  [docs/BUILDING.md](docs/BUILDING.md)
* **No local toolchain needed** — GitHub Actions compiles it for you (below)

## Compile it on GitHub (no Windows toolchain required)

The repo ships with GitHub Actions workflows that build, test and package everything on
GitHub's own Windows runners (free for public repositories):

1. **Push the repo to GitHub** (from the `FlowScale` folder):
   ```bash
   git init && git add -A && git commit -m "FlowScale initial import"
   git branch -M main
   git remote add origin https://github.com/<YOUR-USER>/FlowScale.git
   git push -u origin main
   ```
2. **Open the Actions tab** on your repo. A *CI* run starts automatically and builds three jobs:
   * `Windows x64 (standard)` — the app, shaders and math tests
   * `Windows x64 (ONNX neural)` — compiles the separate experimental neural module against
     official prebuilt ONNX Runtime; model inference is not yet wired into the live app
   * `Linux (portable math tests)` — the dependency-free pacing/optical-flow unit tests
3. **Download your exe:** open the finished run and scroll to *Artifacts* —
   `FlowScale-win64` / `FlowScale-win64-neural` each contain a runnable zip
   (`FlowScale.exe` + `shaders\` + `models\`). Unzip anywhere and run.
4. **Publish a release** when ready:
   ```bash
   git tag v0.1.0 && git push origin v0.1.0
   ```
   The *Release* workflow builds both variants and attaches
   `FlowScale-v0.1.0-win64.zip` and `FlowScale-v0.1.0-win64-neural.zip` to a GitHub Release
   with generated release notes.

The workflows are resilient to runner-image changes: vcpkg is a clone **pinned to a fixed
commit** (same commit as the manifest's `builtin-baseline`, binary-cached between runs), Ninja
is installed on demand, and `Ninja Multi-Config` is used so nothing depends on which Visual
Studio version the image ships.

## Quick start (after building)

1. Run `FlowScale.exe`. Pick a window from the drop-down.
2. Choose a frame-generation mode (x2/x3/x4; x2 is the default), set flow quality, and press **SCALE**.
3. A borderless topmost window takes over the target monitor; **Ctrl+Alt+S** stops,
   **Ctrl+Alt+G** cycles frame generation, **Ctrl+Alt+H** toggles the HUD.
4. Profiles save per-game. Output fitting is automatic and intentionally limited to bilinear.

> ⚠️ Anti-cheat: FlowScale never injects into games — it only captures like OBS does. Still, some
> online anti-cheats flag screen-capture or fullscreen-topmost overlays. Use offline/single-player
> first, exactly as you would with any capture-based tool.

## Documentation

* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — pipeline, threading model, latency budget
* [docs/BUILDING.md](docs/BUILDING.md) — build from source, step by step
* [docs/NEURAL_ENGINE.md](docs/NEURAL_ENGINE.md) — experimental neural training and ONNX code (not runtime-integrated)
* [docs/SHADERS.md](docs/SHADERS.md) — frame-generation shader passes
* [docs/ROADMAP.md](docs/ROADMAP.md) — v0.1 → v1.0 plan

## License

FlowScale code is MIT-licensed. Third-party notices (ONNX Runtime, nlohmann/json and other
remaining dependencies) are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
FlowScale is an original implementation; it contains no code from Lossless Scaling, NVIDIA DLSS,
or AMD FidelityFX binaries.
