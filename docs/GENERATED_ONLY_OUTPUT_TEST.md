# Generated-only output test

`Generated-only output (test; no direct source presents)` is a diagnostic mode for isolating the frame-generation output path.

When enabled while frame generation is active:

- Captured source frames are still used to update FrameGen temporal history and optical flow.
- Captured source textures are not submitted directly to the Presenter.
- Every scheduled output slot is rendered by `FrameGen::GenerateInto`, including the right-endpoint slot (`t = 1.0`).
- The number and timestamps of output slots are unchanged. For example, the effective x5 path still schedules five outputs per source interval; the last output is rendered by FrameGen rather than copied from the capture texture.
- During startup and after a capture discontinuity, presentation waits until a valid pair of source frames is available. The mode falls back to direct source presentation only if frame generation is disabled or initialization fails.

This is an experimental diagnostic, not a quality improvement by itself. A generated endpoint at `t = 1.0` corresponds to the current source endpoint mathematically, but it is still rendered into a FrameGen-owned output texture. Compare the mode against normal output using the same clip, capture path, presentation mode, and multiplier.
