# Global Motion Prior acceptance fix

## Observed failure

A diagnostic segment produced valid forward/reverse affine models with:

- forward confidence 0.111846, 460 inliers, 2.166 px mean residual, full coverage;
- reverse confidence 0.140737, 457 inliers, 2.074 px mean residual, full coverage.

The v6 shader then computed:

`prediction = min(modelConfidenceF, modelConfidenceR) * consistency * photometric`

and required `prediction >= 0.18`. Since the model-level confidence was 0.111846,
that product could never pass, even if both per-pixel checks were perfect. This
made the valid model unusable and collapsed every attempted global-prior warp
back to the temporal fallback.

## Revised decision policy

The model score is an aggregate fit/consensus statistic (support, inlier ratio,
residual and image coverage). It is now used once as an eligibility gate rather
than being multiplied into every pixel's score.

Model-level gates:

- forward and reverse models are both marked valid;
- each model covers at least 75% of the image quadrants;
- each model has at least 16 robust inliers;
- minimum forward/reverse aggregate confidence is at least 0.10.

Per-pixel gates:

- target is low-texture (`texture < 0.25`) and not a strong edge (`edge < 0.35`);
- both source coordinates are in bounds;
- forward/backward model consistency is at least 0.25;
- photometric confidence is at least 0.20;
- the product of consistency and photometric confidence is at least 0.18.

The model score is not included in the final per-pixel product. This is safe
only because model validity/support/coverage remain separate hard gates and
each pixel still has independent bidirectional and photometric rejection.

## Diagnostics

Global-prior fallback codes now distinguish:

- 8: model invalid or aggregate model quality below threshold;
- 9: texture/edge protection;
- 10: out-of-bounds source coordinates;
- 11: forward/backward model disagreement;
- 12: photometric mismatch;
- 13: combined per-pixel confidence below threshold.

Code 5 remains a successful global-prior warp. Code 6 is retained as a legacy
unspecified rejection code. The decision-confidence red channel is labelled
`local_flow_or_global_model_confidence` because it carries local confidence on
local-flow paths and aggregate model confidence on attempted global-prior paths.

## Validation

CPU policy tests cover the observed v6 scores and each individual rejection
reason. Debug, Release, ASan/UBSan, and Windows C++ translation-unit syntax
checks run locally. Runtime HLSL compilation is covered by the repository's
Windows D3DCompiler CI target; actual motion quality must still be measured on
hardware with a new diagnostic segment.
