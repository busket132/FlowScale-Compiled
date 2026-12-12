# Frame interpolation diagnostics

FlowScale can export one diagnostic source segment per activation. The capture is
intentionally opt-in because it performs synchronous GPU readback and writes
several full-resolution bitmaps.

## Enable

In **FRAME GENERATION**, enable **Capture frame / flow diagnostics (one segment)**
before starting capture. Frame generation must be enabled. The first valid pair
of consecutive captured frames is exported; later pairs are not captured during
the same activation. Turning the switch off and on again requests another pair.

For the cleanest interpolation experiment, also enable **Generated-only output**.
In that mode the captured frames are used as source A/B for optical flow, while
every scheduled output slot is rendered by FrameGen. The diagnostics exporter
writes the same interpolation positions; it also writes the generated endpoint
at `t=1.0` when generated-only output is active.

## Output location

The files are written below:

`%LOCALAPPDATA%\FlowScale\diagnostics\activation_<N>\segment_0001\`

The application log prints the full directory when the dump completes.

## Files

- `source_A.bmp`, `source_B.bmp`: the two captured source textures used by the
  optical-flow pair.
- `generated_XX_t_YYY.bmp`: every intermediate interpolation sample. The
  generated-only test additionally exports the `t=1.0` endpoint.
- `flow_vectors.bmp`: direction/magnitude visualization. Hue represents vector
  direction; brightness represents magnitude. Each flow-grid cell is expanded
  over its `gridStep` source-pixel region.
- `flow_confidence.bmp`: heatmap of the estimator confidence. Red is low,
  yellow is medium, and green is high confidence.
- `flow_vectors.csv`: forward per-grid-cell `dx`, `dy` (source pixels), final
  confidence, SAD, and decomposed uniqueness, texture, match, and prior terms.
- `confidence_uniqueness.bmp`, `confidence_texture.bmp`,
  `confidence_match.bmp`, `confidence_prior.bmp`: forward confidence components
  expanded to source resolution as grayscale maps.
- `t_<midpoint>_flow_valid.bmp`: pixels whose forward-flow confidence passed 0.12.
- `t_<midpoint>_consistency_valid.bmp`: pixels whose bidirectional gate passed. When
  bidirectional flow is disabled, that gate is not required and is marked valid
  for pixels that passed the forward-flow gate.
- `t_<midpoint>_photometric_valid.bmp`: pixels whose combined prediction confidence
  passed 0.20.
- `t_<midpoint>_warp_used.bmp`: pixels that actually used motion-compensated samples
  instead of `TemporalFallback` or an extrapolation fallback.
- `t_<midpoint>_fallback_reason.bmp`: green=warp used, red=forward-flow confidence,
  orange=bidirectional gate, blue=photometric/combined prediction gate,
  purple=extrapolation prediction rejected.
- `t_<midpoint>_decision_confidence.bmp`: RGB encodes forward-flow, forward/backward
  consistency and photometric confidence; alpha encodes combined prediction
  confidence.
- `t_<midpoint>_fallback_summary.csv`: pixel counts and percentages by decision path,
  plus mean confidence values.
- When bidirectional flow is active, matching `reverse_flow_vectors.*`,
  `reverse_flow_confidence.bmp`, and `reverse_confidence_*.bmp` files are also
  written for the reverse field used by the forward/backward consistency test.
- `frames.csv`: source capture timestamps, derived interpolation timestamps,
  playout deadlines, diagnostic render start/end timestamps, and output filenames.
- `segment_info.txt`: source/flow dimensions, grid step, estimator mode, search
  range, flow clamp, confidence policy, flow direction, and whether reverse
  flow is enabled.

The per-pixel decision maps are captured for the generated sample nearest
`t=0.5`; this keeps export size bounded while exposing the central interpolation
decision. `segment_info.txt` also records the active artifact-suppression value,
flow/bidirectional/combined confidence thresholds, photometric scale, search
radii and flow clamp.

Fallback reason codes are 0=warp used, 1=flow confidence gate, 2=bidirectional
gate (reverse-flow confidence or forward/backward consistency), 3=photometric /
combined prediction gate, and 4=extrapolation prediction rejected.

Timestamps are QPC-relative seconds from the running process; differences are
meaningful within the session, but values are not wall-clock timestamps.

## Notes

The export is synchronous and may cause a one-time hitch when the first valid
pair is dumped. It does not run on every frame. BMP files are uncompressed and
can consume additional disk space for one 1440p segment. Disable the switch after
capturing the sample. The flow confidence is the current estimator's internal
matching confidence, not a calibrated probability that a pixel is correct.
