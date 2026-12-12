# Global motion prior and low-texture flow propagation

This iteration adds two conservative recovery paths for regions where the local
block matcher cannot produce a reliable vector. It does **not** replace local
optical flow, and it does not treat more accepted pixels as proof of better
interpolation.

## Pipeline order

For each source pair, Balanced/Quality now follow this order:

1. Build the luma pyramid and estimate the raw forward field (current B to
   previous A), including decomposed confidence terms.
2. Fit a robust affine scene-motion prior from the **raw** field. Samples below
   0.035 confidence are excluded. The deterministic RANSAC fit uses 64
   hypotheses, a 6 px robust scale, at least 16 inliers, and support in at
   least three image quadrants. Two Tukey IRLS rounds refine the selected model.
3. Run edge-aware neighbour propagation on the raw field. Local matches with
   confidence at least 0.12 are immutable anchors. Only cells with texture
   confidence below 0.25 and edge strength below 0.35 are eligible targets.
4. Copy the propagated forward field into the persistent presentation field.
5. Estimate the reverse A-to-B field independently, fit its own global model,
   and propagate it independently. The reverse field is used only for
   forward/backward validation; it cannot borrow the forward field's vectors.
6. During interpolation, a confident local vector wins. If local flow,
   forward/backward consistency, or photometric validation fails, the affine
   prior is considered only for low-texture, low-edge regions. The global prior
   must pass model-validity, spatial-coverage, reverse-consistency, and
   photometric checks. Otherwise the pixel uses the existing temporal fallback.
   The aggregate model score is checked once at model level (minimum 0.10); it
   is not multiplied into the per-pixel score. Each pixel is accepted using its
   own forward/backward consistency and photometric confidence.

Performance mode and single-scale paths retain their existing direct-flow
behaviour. Global fitting and propagation are optional runtime shader
capabilities: if a device/compiler cannot create them, FlowScale continues
with its raw optical-flow path rather than failing FrameGen initialization.

## Affine model

The model is affine in normalized image coordinates and predicts displacement
in source pixels:

```
dx = c0 + cx*x + cy*y
dy = d0 + dx*x + dy*y
```

It can represent dominant translation, rotation, scale and shear. It cannot
represent general perspective, depth-dependent parallax, rolling shutter, or
independently moving objects. These limits are why it is only a prior for flat
regions and must pass forward/reverse validation before use.

The fitting pass samples every second flow-grid cell. A spatially distributed
support check prevents a fit confined to one corner from being extrapolated
across the entire image. The GPU pass scores independent RANSAC hypotheses in
parallel in one 64-lane group; only the final two robust normal-equation rounds
are reduced by lane 0.

## Edge-aware neighbour propagation

Propagation uses raw, high-confidence local matches as anchors. A weak target
cell receives a weighted robust consensus from a radius-3 grid neighbourhood.
Weights combine:

- anchor confidence;
- target/anchor luma similarity;
- target/anchor edge-strength similarity;
- spatial distance;
- maximum adjacent luma jump along the grid path between target and anchor.

A Tukey biweight pass suppresses vectors that disagree with the local
consensus. The propagated confidence is capped at 0.35 and must still reach
0.12. The target's own texture and edge measurements are retained so later
stages can distinguish propagated estimates from direct matches. A provenance
texture records which vectors were propagated.

Propagation never overwrites a high-confidence local vector, a textured target,
or a strong one-dimensional edge. It does not spread vectors across a strong
luma boundary merely because the endpoints happen to have similar values.

## Diagnostics

The one-shot segment export includes:

- `global_motion_models.csv`: forward/reverse affine coefficients, confidence,
  inlier support, residual, validity, and quadrant coverage;
- `flow_vectors.csv` and reverse counterparts: direct/propagated vectors,
  final confidence and decomposed confidence channels;
- `flow_vectors.bmp`, confidence component maps, and `flow_provenance.bmp`;
- per-pixel decision maps: `flow_valid`, `consistency_valid`,
  `photometric_valid`, `warp_used`, `fallback_reason`, and confidence;
- `fallback_summary.csv`, including direct local warp, propagated-flow warp,
  global-prior warp and the different fallback rejection reasons;
- `segment_info.txt`: model/propagation thresholds, runtime shader availability,
  flow-grid geometry, search/clamp limits, and source/playout timestamps.

Reason code 5 denotes a validated global-motion-prior warp; code 7 denotes a
successful warp using a neighbour-propagated local vector. Global-prior rejects
are now split into reason codes 8–13: model quality, texture/edge protection,
out-of-bounds coordinates, forward/backward disagreement, photometric mismatch,
and insufficient combined per-pixel confidence. Code 6 is retained only as a
legacy/unspecified global rejection value.

The global model confidence in `global_motion_models.csv` is an aggregate fit
score incorporating support, consensus ratio, residual and spatial coverage.
It is not a calibrated probability that a particular pixel's motion is correct.
The runtime therefore uses it as a model-level eligibility gate (minimum 0.10),
then independently checks each target pixel. The per-pixel prediction score is
`forward_backward_consistency * photometric_confidence`, with minimums of 0.25
for consistency, 0.20 for photometric confidence, and 0.18 for their product.
This prevents a valid but imperfectly dominant global model (for example scores
0.1118 and 0.1407 with hundreds of inliers and full coverage) from being
mathematically rejected merely because its aggregate score is multiplied into
both local pixel checks a second time.

The confidence values remain heuristic matching scores, not calibrated
probabilities. The success criterion is correct object motion and temporal
coherence, not the percentage of pixels accepted by a gate.

## Known limitations and validation

- A single affine model cannot correctly describe a scene with strong parallax
  or multiple independently moving layers. In those areas local flow or
  fallback should win.
- Repetitive textures can still produce ambiguous local matches. Global motion
  is not permission to override a confident but independently moving object.
- A single capture pair cannot validate temporal stability. Compare successive
  pairs and inspect object boundaries, occlusions, and static UI.
- Global fitting runs once per source pair; flow propagation is a low-resolution
  pass over the flow grid. Measure its GPU cost on both the discrete GPU and
  integrated GPU before changing its radius or thresholds.
- The Linux development container can run CPU reference tests and C++ syntax
  checks, but not the Windows D3DCompiler or a real GPU. Windows CI compiles all
  runtime HLSL using `D3DCompile` (`cs_5_0`); runtime output still needs testing
  on actual adapters.

## Required test matrix

1. Pure translation, subpixel translation, rotation, zoom and shear with known
   ground-truth vectors.
2. A moving foreground object over a static background (dominant model must not
   absorb the foreground unless it is actually dominant and spatially broad).
3. Large parallax and depth discontinuities (global prior must be rejected or
   limited to safe flat patches).
4. Flat wall/sky regions adjacent to high-confidence textured anchors
   (propagation should fill only the same region).
5. Strong luma edges and similarly bright objects with different motion
   (path barrier and edge terms must prevent vector leakage).
6. Scene cuts and exposure changes (model confidence should collapse rather
   than create a full-screen false warp).

For every case, compare endpoint error, warped photometric error, flow
consistency, the per-pixel decision masks, output cadence, and visual artefacts.
