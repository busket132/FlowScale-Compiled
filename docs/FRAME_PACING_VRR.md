# Frame pacing and VRR notes

## What the playout scheduler does

`FramePacingScheduler::BuildSegment` turns a pair of corrected source/output
endpoints into an ordered list of output deadlines. For an x2 segment it
creates one generated midpoint and the real right endpoint; x3/x4 and the
predictive x5 path use the same timeline. The interpolation parameter is
independent of the time at which the GPU finishes the optical-flow pass.

The engine still owns queue admission, GPU generation, late-frame shedding,
and adaptive playout delay. The scheduler only defines the segment's temporal
slots. This keeps interpolation math deterministic and unit-testable.

The segment timestamps use QPC seconds (the same monotonic time domain used by
capture and `Timer::Now`). A late consumer should discard stale queued samples
rather than replaying them in a burst.

## Display timing

The presenter first queries the target monitor's active timing through
`QueryDisplayConfig`. Its rational refresh value is preferred over
`DEVMODE.dmDisplayFrequency`, which is integer-valued on many systems. The
integer DEVMODE value remains a fallback if DisplayConfig is unavailable.

The measured refresh rate informs `RecommendedPlayoutDelay`; it does not force
the desktop into a different display mode. The output cadence remains based on
source timestamps and the configured generation factor.

## VRR-compatible presentation

The `Adaptive VRR (immediate + tearing)` option requests an unsynchronized
flip-model `Present(0, DXGI_PRESENT_ALLOW_TEARING)` when DXGI reports support.
The swap chain is created with `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING` and uses a
borderless popup window. If the driver rejects swapchain creation with that
flag, FlowScale retries without it. If a tearing `Present` is rejected at
runtime, FlowScale retries that frame with VSync and disables the path for the
rest of the session.

**DXGI does not provide a portable query that proves the monitor is currently
running VRR or reports its min/max VRR range.** `CheckFeatureSupport` reports
that the DXGI tearing feature is available; it is not proof that G-SYNC,
FreeSync, or Windows VRR is enabled in the driver/display control panel. The UI
therefore describes this as a VRR-compatible path, not as confirmed active VRR.

Actual variable refresh depends on the monitor, connection, GPU driver, OS
settings, application/window mode, and driver policy. Below the panel's VRR
minimum, Low Framerate Compensation behavior is controlled by the display and
driver, not by this scheduler.

## Validation

The pure-math test suite covers monotonic x2-x5 deadlines, factor clamping,
invalid endpoint rejection, and the existing interpolation/pacing math. The
Windows app itself must still be built and tested on Windows with a real
variable-refresh display.

Suggested capture matrix:

- 30 -> 60 output at 60, 144, and 165 Hz.
- 45 -> 90 output at 144 and 165 Hz.
- 30 -> 60 with source-frame jitter and intermittent GPU stalls.
- Compare VSync against the VRR-compatible mode with PresentMon, checking
  displayed frame intervals, dropped presents, and CPU/GPU queueing.
- Repeat with VRR disabled in the monitor/driver settings to verify fallback.

Do not infer displayed cadence from FlowScale's submitted FPS counter alone;
use present/display timing telemetry where available.

## API references

- [DXGI_PRESENT and ALLOW_TEARING requirements](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/dxgi-present)
- [Variable refresh rate displays](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/variable-refresh-rate-displays)
- [DXGI flip model and frame-latency waitable objects](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/for-best-performance--use-dxgi-flip-model)
- [DISPLAYCONFIG_PATH_TARGET_INFO refresh timing](https://learn.microsoft.com/en-us/windows/win32/api/wingdi/ns-wingdi-displayconfig_path_target_info)
