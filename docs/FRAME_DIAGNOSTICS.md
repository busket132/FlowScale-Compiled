# Frame interpolation diagnostics

The detailed affine decision codes below apply to Quality. Performance and Balanced use a prepared motion grid. Check `pipeline` in `segment_info.txt` before comparing results.

| Code | Interpretation |
| --- | --- |
| 16 | Grid support missing or sample outside the image |
| 17 | Static pixel or rejected colour match |
| 18 | Protected screen-space detail |
| 19 | Local edge recovery accepted |

`runtime.txt` contains activation totals. `present.csv` and `pairs.csv` each retain up to 4096 recent rows. `slot_wait_ms` starts at the first unsuccessful eligible slot poll. `presenter_ms` includes blitting and optional overlay work. The time between capture and Present return excludes the game input pipeline and display scanout.

FlowScale can export one diagnostic source segment per activation. The capture is
intentionally opt-in because it performs synchronous GPU readback and writes
several full-resolution bitmaps.

## Enable

In **FRAME GENERATION**, enable **Save frame / flow diagnostics on stop**
before starting capture. Frame generation must be enabled. Leave the switch on until
stopping capture. The last pair in FrameGen is exported after playout stops
if it has a valid schedule. A reset or a mode change invalidates that pair.
The export may delay shutdown. Diagnostic render times refer to the replay.
The activation log counts accepted intermediate submissions separately from
rendered endpoints. Present acceptance does not guarantee scanout.

For the cleanest interpolation experiment, also enable **Generated-only output**.
In that mode the captured frames are used as source A/B for optical flow, while
every scheduled output slot is rendered by FrameGen. The diagnostics exporter
writes the same interpolation positions; it also writes the generated endpoint
at `t=1.0` when generated-only output is active.

## Output location

The files are written below:

`%LOCALAPPDATA%\FlowScale\diagnostics\activation_<N>\segment_0001\`

Each export reserves an unused directory, even after a restart. The application log prints the full path. The directory number can differ from the session counter.

## Files

- `source_A.bmp`, `source_B.bmp`: the two captured source textures used by the
  optical-flow pair.
- `generated_XX_t_YYY.bmp`: every intermediate interpolation sample. The
  generated-only test additionally exports the `t=1.0` endpoint.
- `flow_vectors.bmp`: direction/magnitude visualization. Hue represents vector
  direction; brightness represents magnitude. Each flow-grid cell is expanded
  over its `gridStep` source-pixel region.
- `flow_provenance.bmp`: identifies neighbour-propagated flow cells separately
  from direct local matches (when the optional propagation shader is available).
- `flow_confidence.bmp`: heatmap of the estimator confidence. Red is low,
  yellow is medium, and green is high confidence.
- `flow_vectors.csv`: forward per-grid-cell `dx`, `dy` (source pixels), final
  confidence, SAD, and decomposed uniqueness, 2D texture, match, and edge-strength terms.
- `confidence_uniqueness.bmp`, `confidence_texture.bmp`,
  `confidence_match.bmp`, `confidence_edge.bmp`: forward confidence components
  expanded to source resolution as grayscale maps. Edge strength is the square
  root of the maximum structure-tensor eigenvalue; it distinguishes flat patches
  from strong one-dimensional edges that must not receive a global prior.
- `global_motion_models.csv`: forward/reverse robust affine models, inlier support,
  confidence, residual, validity and spatial coverage. An invalid model is expected
  when the sample support is too clustered or too inconsistent.
- `segment_info.txt` also records whether the global-fit and propagation shaders
  were available at runtime, plus the edge-aware propagation path-luma barrier.
- `t_<midpoint>_flow_valid.bmp`: pixels whose forward-flow confidence passed 0.12.
- `t_<midpoint>_consistency_valid.bmp`: pixels whose bidirectional gate passed. When
  bidirectional flow is disabled, that gate is not required and is marked valid
  for pixels that passed the forward-flow gate.
- `t_<midpoint>_photometric_valid.bmp`: pixels whose combined prediction confidence
  passed 0.20.
- `t_<midpoint>_warp_used.bmp`: pixels that actually used motion-compensated samples
  instead of `TemporalFallback` or an extrapolation fallback.
- `t_<midpoint>_fallback_reason.bmp`: green=local warp, red=forward-flow confidence,
  orange=bidirectional gate, blue=photometric/combined prediction gate,
  purple=extrapolation rejected, cyan=global-motion-prior warp, gray=legacy
  unspecified global rejection. New global-prior rejects have separate colours for
  model quality, texture/edge protection, out-of-bounds coordinates,
  forward/backward disagreement, photometric mismatch and combined confidence.
- `t_<midpoint>_decision_confidence.bmp`: RGB encodes local-flow (or global-model
  aggregate score when the prior is attempted), forward/backward consistency and
  photometric confidence; alpha encodes the relevant per-pixel prediction score.
- `t_<midpoint>_fallback_summary.csv`: pixel counts and percentages by decision path,
  plus mean confidence values. The first confidence channel is labelled
  `local_flow_or_global_model_confidence` because its source depends on the decision path.
- When bidirectional flow is active, matching `reverse_flow_vectors.*`,
  `reverse_flow_confidence.bmp`, and `reverse_confidence_*.bmp` files are also
  written for the reverse field used by the forward/backward consistency test.
- `frames.csv`: source capture timestamps, derived interpolation timestamps,
  playout deadlines, diagnostic render start/end timestamps, and output filenames.
- `segment_info.txt`: source/flow dimensions, grid step, estimator mode, search
  range, flow clamp, confidence policy, flow direction, reverse-flow state,
  global-motion fit thresholds, sample stride, spatial coverage and edge gating.
  Current flow-calibration builds also record the grid-centre
  mapping, relative uniqueness scale, structure-tensor texture scale, prior
  vector filter and fixed-point warp sampling policy.

The per-pixel decision maps are captured for the generated sample nearest
`t=0.5`; this keeps export size bounded while exposing the central interpolation
decision. `segment_info.txt` also records the active artifact-suppression value,
flow/bidirectional/combined confidence thresholds, photometric scale, search
radii and flow clamp.

Fallback reason codes are 0=local warp used, 1=flow confidence gate, 2=bidirectional
gate (reverse-flow confidence or forward/backward consistency), 3=photometric /
combined prediction gate, 4=extrapolation prediction rejected, 5=global-motion-prior
warp used, 6=legacy unspecified global rejection, and 7=warp used a
neighbour-propagated local flow vector. Codes 8–13 split global-prior rejection into
model quality, texture/edge protection, out-of-bounds coordinates,
forward/backward disagreement, photometric mismatch, and combined per-pixel
confidence respectively. The `warp_used.bmp` mask includes codes 0, 5, and 7.

Timestamps are QPC-relative seconds from the running process; differences are
meaningful within the session, but values are not wall-clock timestamps.

## Notes

Codes 14 and 15 mark partial local and partial symmetric compensation.
Both count toward warp_used. Report them separately from full compensation
(codes 0, 5 and 7). The symmetric path only considers low-texture areas
after a failed affine round trip. It requires the two directions to agree
on the direction of travel, residual below 6 px, in-bounds coordinates,
and a smaller weighted absolute RGB difference. Its blend is capped at 75%.
The export runs synchronously on stop. BMP files are uncompressed and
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
- the fourth channel is now edge strength (the maximum structure-tensor
  eigenvalue), not prior confidence. Global uniqueness is carried in the flow
  texture itself and is not repeatedly multiplied/attenuated down the pyramid.

The coarser flow seed is selected from a five-sample cross vector medoid to
reduce the influence of isolated coarse-level outliers. The warp samples the
forward field once at the output coordinate, estimates the corresponding
current-frame source coordinate, then samples the field again at that source
coordinate. Reverse flow is checked at the corresponding previous-frame
source coordinate.

## Global motion and low-texture propagation

When the optional shaders are available, Balanced/Quality also export the
robust forward/reverse affine scene-motion models and provenance map. The
global model is fitted from raw local vectors before neighbour propagation,
so propagated vectors cannot reinforce their own model. During interpolation,
the prior is limited to low-texture, low-edge regions and must pass reverse
consistency and photometric checks. Aggregate model confidence is a separate
model-level gate; it is not multiplied into the per-pixel confidence product.
Global-prior rejection codes now distinguish model quality, texture/edge
protection, out-of-bounds coordinates, forward/backward disagreement,
photometric mismatch, and combined per-pixel confidence. The low-texture
propagation pass only changes weak flat cells; strong local vectors are
immutable anchors. See `GLOBAL_MOTION_PRIOR.md` for thresholds, fitting,
weighting, known limitations, and validation protocol.
