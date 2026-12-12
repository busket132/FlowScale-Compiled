# FlowScale optical-flow repair plan — v5

This plan is based on the uploaded `test/generated-only-output` v4 source,
its current HLSL implementation, and the user's `segment_0001` diagnostics.
The objective is to make intermediate images contain coherent motion, not to
maximize FPS or the percentage of pixels accepted by the warp gate. Confidence
thresholds are not reduced just to make the diagnostic look better.

## Evidence-backed problems in v4

1. **Recursive confidence decay.** Each finer pyramid level multiplied its
   local score by `lerp(0.65, 1.0, priorConfidence)`. Since the prior was itself
   an already attenuated score, confidence decayed repeatedly down the pyramid.
2. **Uniqueness measured in the wrong search window.** The refinement shaders
   selected the second-lowest SAD from a tiny residual window. Adjacent offsets
   commonly belong to the same broad minimum, so they are not independent
   competing correspondences. This made a valid match look ambiguous.
3. **Grid/texture coordinate mismatch.** Flow estimates used nominal block
   positions while the warp sampled the result using normalized texture
   coordinates. This introduced a half-cell positional error, amplified by
   repeated ceil/floor pyramid resizing.
4. **Weak texture test.** Scalar gradient energy did not distinguish a corner
   from a single edge, despite the aperture problem making edge-parallel
   motion ambiguous.
5. **Coarse outlier propagation.** A single bilinear prior sample could pull a
   finer level toward a neighbouring coarse outlier.
6. **Warp field sampling.** Forward flow was initially sampled at output UV,
   although it is anchored in the current-source image. Reverse flow must be
   checked at the matching previous-source coordinate.
7. **Insufficient regression coverage.** Existing CPU tests did not cover the
   exact normalized grid mapping, non-decaying pyramid confidence, structure
   tensor degeneracy, or uniqueness against a distinct second peak.

## Implemented in this iteration

### P0 — coordinate and sampling correctness

- Map coarse, pyramid, and half-resolution grid samples to the actual centres
  represented by the sampled flow textures, using each level's real dimensions.
- Reject patches that would require replicated border samples; store finite
  invalid-SAD sentinels compatible with RGBA16_FLOAT.
- Resample forward flow once at the estimated current-source coordinate and
  evaluate reverse flow at the corresponding previous-source coordinate.
- Use a five-sample cross-vector medoid to select the coarse seed, rather than
  blindly bilinearly averaging vectors across nearby motion boundaries.

### P1 — confidence semantics and calibration

- Replace absolute best/second SAD gaps with a relative margin.
- At the coarsest search only, measure uniqueness against a *spatially distinct*
  second candidate. Suppress the 3x3 neighbourhood around the winning basin so
  adjacent samples from the same smooth SAD minimum do not count as separate
  matches.
- Propagate this global uniqueness value through the pyramid. Recompute
  local structure-tensor texture and SAD match evidence at each finer level,
  but do not re-measure uniqueness from the small 3x3 residual search.
- Store global uniqueness explicitly in the flow texture's Z channel while
  retaining per-level confidence-component UAVs for one-shot diagnostics.
- Replace scalar gradient energy with the minimum eigenvalue of a local
  structure tensor. This rejects one-dimensional edge ambiguity while
  retaining corners and two-dimensional texture.
- Keep existing flow, forward/backward, and combined prediction thresholds.
  They will only be recalibrated after ground-truth and real-scene evidence.

### P2 — regression tests and engineering validation

- Add platform-independent tests for normalized grid-cell centres, relative
  uniqueness, distinct-peak suppression, tensor degeneracy, forward/backward
  confidence, and stable confidence across multiple refinement levels.
- Keep the existing translation recovery test.
- Run CMake/CTest, sanitizer builds, and the repository's Windows translation
  unit syntax check.
- Add a Windows CTest target that compiles every runtime shader as `cs_5_0`
  through the real D3DCompiler library. It does not need a GPU, but the app
  still needs runtime validation on an actual Windows adapter. This Linux
  environment has no FXC/DXC or Windows D3DCompiler.

## Hardware validation protocol

Use the same scene, source FPS, resolution, factor, output policy, processing
GPU, Artifact Suppression, and presentation mode before and after each change.
For each capture compare:

1. global uniqueness, texture, and match distributions separately;
2. `warp_used` and each exclusive fallback reason;
3. forward/reverse confidence and forward-backward consistency error;
4. generated BMPs at object edges, occlusions, and large camera pans;
5. capture cadence, output cadence, and capture-to-present latency separately.

A larger `warp_used` share is not by itself a success criterion. The warp must
track the correct object locations without double contours, disocclusion holes,
warping of static UI, or temporal jitter.

## Next stages (not claimed as implemented)

- Build a synthetic ground-truth clip suite for translations, subpixel motion,
  rotation, zoom, occlusion, brightness change, repetitive texture, and scene
  cuts. Score endpoint error and photometric error by region.
- If confidence remains low, add a census/gradient-orientation matching cost
  and compare it against SAD on the same ground-truth cases.
- Add direction-conditioned texture confidence where evidence shows that the
  minimum-eigenvalue aperture test is too conservative for edge-normal motion.
- Add explicit occlusion/disocclusion masks and edge-aware flow regularization
  only after the new forward/backward maps identify their failure regions.
- Consider a separate 3x3 median-vector filtering pass only if the five-sample
  medoid still allows spatial outliers and the GPU budget supports it.
- Add scene-cut detection and non-translational camera-motion handling.
- Calibrate confidence curves against ground truth; do not lower thresholds
  merely to raise the number of accepted pixels.
