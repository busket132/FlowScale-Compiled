# FlowScale

FlowScale is an external frame interpolator for Windows. It captures a game window, estimates motion with Direct3D 11 compute shaders and presents intermediate frames in a borderless overlay.

## Quick start

1. Use Windows 10 build 19041 or newer, a D3D11 feature level 11 GPU and a windowed or borderless game.
2. Extract the standard **FlowScale-win64** package. Keep the entire `shaders/framegen` directory beside `FlowScale.exe`.
3. Start FlowScale. For a first run select **×2**, **Balanced** flow quality, **Low latency** pacing and **Auto** grid. Leave extra frames and diagnostic capture off.
4. Press **SCALE** and switch to the game during the two-second countdown. You can also start from the game with **Ctrl+Alt+S**.
5. Press **Ctrl+Alt+S** again to stop. **Ctrl+Alt+G** cycles generation modes and **Ctrl+Alt+H** toggles the overlay.

## Choosing a mode

| Setting | When to use it |
| --- | --- |
| Performance | Limited GPU headroom. One-way flow can miss thin objects and occlusions. |
| Balanced | Bidirectional motion checks with a prepared grid shared across interpolation phases. |
| Quality | Detailed motion estimation and camera-motion fitting. Allow extra GPU time. |
| Low latency | Shorter buffering, with dedicated pacing for fixed ×2. |
| Smooth | More buffering when capture intervals fluctuate. |
| Adaptive | Targets the selected output rate up to the monitor refresh rate. |

Keep the game frame rate stable and leave room for generation on the GPU. At 40 source FPS, ×2 schedules 80 outputs per second. The overlay counts accepted submissions. Actual display cadence depends on presentation mode, refresh rate and compositor behaviour.

Motion estimation can distort fine text, reflections and newly exposed surfaces. Enable **Save frame / flow diagnostics on stop** to investigate. The export includes captured images and can take several hundred MB. See [diagnostics](docs/FRAME_DIAGNOSTICS.md).

Named presets are selected manually. Presets, logs and diagnostic exports are stored in `%LOCALAPPDATA%\FlowScale`.

## Builds and releases

The **CI** workflow builds the standard Windows x64 package and an optional ONNX variant. Download **FlowScale-win64** from a successful Actions run and extract the package inside. The [ONNX module](docs/NEURAL_ENGINE.md) is experimental. Live interpolation uses optical flow in both builds.

For a local build, install Visual Studio 2022 with Desktop C++, C++/WinRT and a Windows SDK, CMake 3.24+ and vcpkg. Set `VCPKG_ROOT` and run from the repository root in PowerShell.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build.ps1
```

The script builds Release, runs the math and Shader Model 5 checks, and creates `dist\FlowScale-portable.zip`. See [build instructions](docs/BUILDING.md) for the neural build and Linux checks.

Before tagging, check both Windows artifacts and the Linux job. Extract the standard package into a clean folder, start and stop capture, switch profiles, and verify that a saved preset survives restart. A `v*` tag triggers publication of both ZIP files and `SHA256SUMS.txt`.

## License

[MIT](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
