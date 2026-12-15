# FlowScale

FlowScale is an external frame interpolator for Windows. It captures a game window, interpolates intermediate frames using Direct3D 11 compute shaders (`FlowMaskLite` neural HLSL or classic optical flow fallback), and presents them in a borderless overlay.

## Quick start

1. Use Windows 10 build 19041 or newer, a D3D11 feature level 11 GPU and a windowed or borderless game.
2. Extract the **FlowScale-win64** package. Keep the `shaders/framegen` directory beside `FlowScale.exe`.
3. *(Optional for Neural HLSL)* Place your trained `neural_hlsl_weights.bin` beside `FlowScale.exe` (or in `models/`). See [Model_training/README.md](Model_training/README.md) to train and export your own weights.
4. Start FlowScale. For a first run select **×2**, **Balanced** pacing, **75%** Flow scale, and leave **Neural HLSL (FlowMaskLite)** enabled.
5. Press **SCALE** and switch to the game during the two-second countdown (or toggle from the game with **Ctrl+Alt+S**).
6. Press **Ctrl+Alt+S** again to stop. **Ctrl+Alt+G** cycles generation modes and **Ctrl+Alt+H** toggles the overlay.

## Frame Generation settings

| Setting | What it does |
| --- | --- |
| **Multiplier** | `Off`, `×2`, `×3`, `×4`, or `Adaptive` (targets display refresh or FPS cap). |
| **Pacing** | `Responsive` (lowest latency), `Balanced`, or `Smooth` (extra buffering for uneven capture). |
| **Flow scale (`25% – 100%`)** | Internal neural motion-grid resolution (`100%` = `640×360`, `50%` = `320×180`, `25%` = `160×90`). Lower values run much faster on iGPUs or heavily loaded GPUs. |
| **Neural HLSL (FlowMaskLite)** | Runs the native FP16 (`min16float4`) neural pyramid once per real frame pair `(A, B)`, with per-frame `refine + warp`. Automatically falls back to classic optical flow if `neural_hlsl_weights.bin` is absent. |
| **Performance mode** | Skips the heaviest `1/2`-resolution neural block (`b2`) for ~3× faster inference using the same `neural_hlsl_weights.bin`. |
| **Save diagnostics on stop** | Exports captured frames, generated outputs and flow maps into `%LOCALAPPDATA%\FlowScale`. See [docs/FRAME_DIAGNOSTICS.md](docs/FRAME_DIAGNOSTICS.md). |

Keep a small GPU headroom (10–20%) on the rendering GPU, or offload FlowScale to a secondary GPU / iGPU via the **GPU** selector in the Output panel.

## Training your own neural weights (`Model_training`)

The full training pipeline is included in [`Model_training/`](Model_training/):
- `download_videos.py` — downloads 60 FPS gameplay & 3D/anime clips (auto-detects `cookies.txt`).
- `extract_triplets.py` — extracts clean `(frame0, frame1, frame2)` triplets.
- `train_triplets.py` — trains the 5-scale `FlowMaskLite` model with multi-scale gradient loss.
- `export_hlsl_weights.py` — exports `neural_hlsl_weights.bin` (`FSNW v3`) for `FlowScale.exe`.
- `RUN.ps1` — runs the entire pipeline end-to-end unattended.

See [Model_training/README.md](Model_training/README.md) for step-by-step instructions.

## Builds and releases

The **CI** workflow builds the standard Windows x64 package and an optional ONNX variant. Download **FlowScale-win64** from a successful Actions run.

For a local build, install Visual Studio 2022 with Desktop C++, C++/WinRT and a Windows SDK, CMake 3.24+ and vcpkg. Set `VCPKG_ROOT` and run from the repository root in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build.ps1
```

The script builds Release, runs the math and Shader Model 5 checks, and creates `dist\FlowScale-portable.zip`. See [docs/BUILDING.md](docs/BUILDING.md) for details.

## License

[MIT](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
