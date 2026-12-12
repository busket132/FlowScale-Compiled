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
  flow is enabled. Current flow-calibration builds also record the grid-centre
  mapping, relative uniqueness scale, structure-tensor texture scale, prior
  vector filter and fixed-point warp sampling policy.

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

## Interpreting flow-calibration exports

The coarse-to-fine implementation uses each level's actual texture dimensions
when placing flow samples. A flow vector is evaluated at the centre of its
normalized grid cell, matching the coordinates used by `Texture2D.SampleLevel`
in the warp pass. This matters when dimensions are repeatedly ceil/floor
halved; a nominal `block * gridStep` coordinate is not equivalent to the
sampled cell centre.

Confidence components are diagnostics, not calibrated probabilities:

- uniqueness is measured once at the coarsest search as a relative SAD margin
  against a *spatially distinct* candidate. The same 3x3 neighborhood around
  the winning basin is suppressed so adjacent samples of one broad minimum do
  not masquerade as competing correspondences;
- this global uniqueness value is carried unchanged through finer levels;
- texture confidence uses the smaller eigenvalue of a local 2-D structure
  tensor, suppressing the aperture problem on one-dimensional edges;
- match confidence is refreshed from the local photometric SAD at every level;
- prior confidence records the carried global uniqueness and is not repeatedly
  multiplied/attenuated as the vector moves down the pyramid.

The coarser flow seed is selected from a five-sample cross vector medoid to
reduce the influence of isolated coarse-level outliers. The warp samples the
forward field once at the output coordinate, estimates the corresponding
current-frame source coordinate, then samples the field again at that source
coordinate. Reverse flow is checked at the corresponding previous-frame
source coordinate.
