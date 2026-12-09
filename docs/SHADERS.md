# Frame-generation shaders

The runtime frame-generation passes are internal HLSL compute shaders under
`src/framegen/shaders/`. They are copied beside `FlowScale.exe` by CMake into
`shaders/framegen/` and compiled when Frame Generation starts.

The current runtime does not expose a user spatial-scaler shader plug-in or F5 hot reload.
Spatial output fitting is intentionally fixed to a single bilinear sampling pass in
`src/gfx/Presenter.cpp`; matching-size, matching-format frames use a direct GPU copy.

## Frame-generation passes

- `rgba_to_y.hlsl` converts each captured frame to a luma texture.
- `downsample2x.hlsl` builds the half- and quarter-resolution luma pyramid.
- `flow_coarse.hlsl` estimates coarse block-matching motion.
- `flow_refine.hlsl` refines the motion field with sub-pixel fitting.
- `warp_blend.hlsl` synthesizes a frame at the requested temporal position.

The shared constant-buffer layout is declared in `src/framegen/FrameGen.h`. Keep the HLSL
register bindings and `FgCb` layout synchronized when modifying these passes.
