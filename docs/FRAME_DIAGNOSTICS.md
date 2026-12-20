# FlowFastNet v10 • проверка контуров

В строке Neural HLSL выберите Guards. Режим действует до закрытия приложения, общий для всех GPU. В пресеты он не записывается. При загрузке FSNW другой версии тест недоступен.

1. Original — штатный шейдер.
2. No HUD Guard — отключена защита статичного интерфейса.
3. No Boundary — отключён выбор соседнего вектора на границе движения. Защита интерфейса остаётся включённой.
4. Both off — отключены обе проверки. Нейросеть, маска и коррекция цвета продолжают работать.

Включите Save frame / flow diagnostics on stop и остановите генерацию через Ctrl+Alt+S на проблемном движении. При наличии пары откройте compare.html в папке FlowScale → diagnostics → activation_N → segment_0001 внутри локальных данных приложения Windows (AppData/Local). На 1440p нужно около 127 МиБ для девяти BMP. При отсутствии валидной пары сохраняются только данные таймингов.

Для каждого режима используется одна и та же последняя пара при t=0.5 независимо от выбранной кратности. Это контрольная реконструкция, она может отличаться от фазы видимого дефекта при x3 или Adaptive. Цифрами 1–4 переключайте варианты. Сравните 1 и 2, затем 3 и 4 для оценки HUD. Сравните 2 и 4 для оценки выбора вектора без влияния HUD. Если дефект есть во всех вариантах, проверьте исходники 8 и 9, затем поток, маску и результат варпа.

- 5 — сила защиты HUD в штатной логике от чёрного до белого.
- 6 — замена вектора в штатной логике. Красный означает ближайший узел, зелёный — альтернативный, чёрный — без замены. Цвета не обозначают исходные кадры.
- 7 — оценка смещения B минус A до выбора узла. Красный и зелёный кодируют X и Y с нулём в 0.5 и диапазоном ±32 пикселя. Синий показывает длину с насыщением при 32 пикселях. Карта не измеряет ошибку движения.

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

## Pacing diagnostics v2

Enable diagnostics **before** capture and leave them on through **Stop**.
Timing files are written after playout, even without a valid last image pair.
Toggling diagnostics clears the detailed history. Compare `trace_start_qpc_s`
to `activation_start_qpc_s`: a later trace start means partial coverage.
The existing 4096-row tails in `present.csv` and `pairs.csv` remain independent.

- `runtime.txt` covers the activation. `planned_outputs` includes standalone
  sources (including startup) and all scheduled slots, even pre-dispatch skips.
  On a normal stop, planned = accepted + output drops + flushed + pending at
  stop. Only output drops count in `drops_per_1000_planned`; WGC drops are
  separate. The age P95 is B capture to successful Present return, all outputs,
  from the existing 0.1 ms histogram. Neither return timing nor age measures
  scanout or input latency. GPU times are EMAs, not individual GPU samples.
- `pacing_seconds.csv` keeps one compact row per occupied activation second,
  including startup. Seconds without events/polls are omitted. Plans are
  counted at scheduling, outcomes at decision/return; a per-second rate can
  straddle a boundary. Compare totals over the run or meaningful windows.
  Gap/age maxima use successful returns. Pair metrics use the CPU scheduling
  timestamp, not GPU completion. Signed capture deltas/offsets are retained.
  Pair fields without pairs and timing maxima without samples are zero.
  WGC drops are cumulative at the last sampled event, not output drops.
- `pacing_bursts.csv` retains the eight bursts with the most **terminal**
  drops; consecutive drops at most 100 ms apart belong to one burst. Per
  burst: up to 32 preceding events, then context through 100 ms after the
  last drop. Storage is bounded to the first 96 and last 64 rows including
  context. `burst_drops` counts all drops in the burst, even across omitted
  rows. Sort by `burst_first_s`, then `seq`; sequence gaps mark omitted
  context, and different windows may overlap. Do not sum these rows for
  activation totals. No drops means header only.

For a burst, join `pair` rows to outcomes by `capture_b_s` within a continuous
sequence. Pair `event_s` is CPU ready time, `deadline_s` its first scheduled
slot, `count` its planned slot count. Compare start/end, original start, dt
and pre-insert depth. For `accepted`, event time is the return; `submit_s`
precedes presenter work, including blit/overlay. All *_s event times are
absolute QPC seconds. A zero in an inapplicable field means unavailable.

**Direct drop reasons:** `late` removed a queue head when a newer deadline
was already due at admission; `capacity` evicted it on insertion;
`pre_dispatch` skipped generation because the following slot was already
due; `generation_failure` and `invalid` are separate errors. `next_pts_s`
gives the next deadline where available. Flush and stop are not drops.
A refused Present may be retried. Gate and DXGI miss counts are **polls**,
not lost frames or proof of root cause. Per-burst row poll fields describe
the last due poll and cumulative misses since the last successful return,
not necessarily the dropped slot. Check `poll_s`, `last_block_s`,
`last_miss_s`, `due`, `gate_until_s` (gate anchor + minimum interval)
and `waitable` (a missing waitable allows pass-through). No additional DXGI
poll, GPU readback or disk write is performed for this trace during playout.

### Low latency x2 comparison

The cadence guard applies only to Balanced quality, Low latency, fixed x2,
non-predictive, non-generated-only, without effective VSync.
`cadence_guard_eligible_pairs` counts eligible pairs; `cadence_limited_pairs`
counts actual corrections (`cadence_limited` in the CSVs). With depth >=3,
pressure may compress the pair no further than the smaller of its pre-pressure
span and two refresh periods. This does not increase the queue or guarantee
both deadlines can be met.

Build `g++ -std=c++20 -O2 tools/replay_low.cpp -o replay_low`, then run
`./replay_low pairs.csv 165.003` with a continuous Low latency x2 trace.
Compare **cadence vs rephase** at the same scale. All policies share a first
recorded pair, empty initial queue, identical capture/ready times and capacity six.
`recorded` only replays the stored deadlines. The 0.90 scale models the
uncapped gate alone; higher scales test tighter service constraints. Model
ages and gaps are in ms, using zero Presenter duration and no OS, GPU,
poll-delay or DXGI stalls. A retained suffix cannot replay earlier bursts.

### Future queue recovery (v2)

In the guard's configuration above, with **no explicit FPS cap**, a rapid
input-rate change can fill the queue before its first deadline. New pairs
can then repeatedly evict *future* slots, postponing the oldest survivor
even when the presenter is idle. After a real capacity eviction, if the old
head was still in the future at pair ready time and the queue is still full,
advance all surviving deadlines by one common amount. The first survivor
moves no earlier than the later of pair ready and the existing submit gate.
The next pair's anchor and the final dump follow the same shift. No frame
is inserted, no drop is hidden, and DXGI, the queue size and the gate are
unchanged. This cannot display two samples per capture above half refresh.

- `runtime.txt`: `pacing_trace_version=2 or later`, `queue_rephases` and the largest
  `max_queue_advance_ms`. The per-second count is in `pacing_seconds.csv`.
- `pacing_bursts.csv`: a `rephase` is **not** a drop. Its `deadline_s`
  and `next_pts_s` are the old/new head PTS *after* capacity eviction;
  `count` is the number of survivors. Pair rows retain the initial plan.
- `pairs.csv`: initial start/end plus `queue_advance_s` applied after
  insertion to all pending slots. Next original start = previous end minus
  previous advance. Later advances can change a still-queued slot again.
  `present.csv` uses actual final deadlines.
- Compare `cadence` (v1) against `rephase` (v2) in the replay, including
  `gap_max` in ms, total drops, capacity **and** late drops. Both v1 and v2
  input files are accepted. Append two optional numbers, e.g. `4 1`, to
  assume 4 ms per Presenter call and a 1 ms poll step for a sensitivity
  test. A simulated call may defer processing a recorded pair until return;
  this does not emulate WGC, actual GPU/DXGI waits or display scanout.

### Experimental host-start gate (v3)

Only for uncapped Balanced, Low latency, fixed x2, non-predictive, no
generated-only mode or effective VSync. In v2 the minimum interval starts
**after** the last accepted return. A 4 ms host call at 165 Hz therefore
costs at least 4 + 5.45 ms before the next call can start. In v3 start
the clock at entry to the last host call and require one **full** refresh
period (6.06 ms at 165 Hz) between starts. The same anchor limits recovery
of a future queue. Refused calls still have a start. A blocked poll is not a
call. The due check, waitable slot query, queue size and shaders are unchanged.
An explicit FPS cap or other mode keeps its previous return-based behavior.

`submit_s` is sampled before Presenter performs its blit/HUD and calls DXGI.
This does **not** guarantee spacing between actual DXGI Present invocations,
returns or scanouts. Call durations may vary. An earlier final return before
a capture stall may lengthen the biggest return gap. At zero service cost
the full period is stricter than the previous 0.90 period and may cost drops.

- `runtime.txt`: `pacing_trace_version=3`, `host_gate_attempts` (all host
  calls under the new policy), `min_host_start_gap_ms` (zero if no interval),
  and `early_host_starts` (expect zero). `pacing_bursts.csv` now includes
  `gate_anchor_s` and `gate_from_start` for the latest due poll. Keep
  `previous_return_s` for measuring return gaps, not the new gate.
- Build as above. Compare **rephase,0.900** (v2) with **host_start,1.000**
  (v3) on identical inputs, never two unrelated sessions. Run
  `./replay_low pairs.csv 165.003 4 1` for a constant cost, or
  `./replay_low pairs.csv 165.003 4 1 present.csv pacing_bursts.csv` for
  a sensitivity test with varying costs. Use files from one run only.
  The last file is optional. At each simulated start, take the duration of
  the nearest recorded accepted host call within 25 ms; outside coverage
  fall back to 4 ms. Duplicates by submit time are collapsed. Sampled calls
  can reuse a duration; `sampled_calls` is not unique source coverage.
  `min_host_start_ms` is the minimum interval between simulated starts.
  `returns_under_refresh` counts short return intervals, not dropped frames.
  These cost profiles cannot reproduce changes in GPU load, capture timing,
  DXGI backlog or the displayed image. The simulator drains its suffix;
  Windows can instead have pending outputs at stop.
- On Windows rerun the same moving scene and speed transitions, WGC,
  2560x1440 at 165 Hz, Immediate/Tearing and FPS cap off. Enable diagnostics
  before starting, stop after returning to the normal scene for 5 s, and
  compare all five timing files. Check slot misses, refusals, P95 source age
  and P99 return gap as well as drops per 1000 planned. Reject the experiment
  if stutter, latency or slot pressure gets worse. Revert with
  `git apply -R FlowScale-Host-Start.patch` on an unmodified patched tree.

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

## Prepared-grid exceptions (Balanced and Performance)

For `pipeline=prepared_grid`, `flow_vectors.csv` contains raw seeds, not the
filtered motion sampled during interpolation. In the decision BMP, RGBA
means support, forward/backward agreement, photo and final warp weight;
`photometric_valid.bmp` indicates weight >= 0.999, not the photo test alone.
The warp-used mask includes 0, 14, 19, 21, 23 and 24. Code 17 can mean a valid
but near-zero vector, not necessarily a static scene; 20 means a projection
received zero weight (photo or improvement rejection).

Balanced code **23** (`balanced_grid_hole_recovered`, RGB 110/185/45)
identifies a new two-sided recovery, distinct from 19. Only otherwise
uncompensated changes are eligible. At most three local vector hypotheses
are sampled, followed by two flanking comparisons for the strongest centre
match. Both source projections must be visible. The final overlay protections
take precedence. Unsupported, occluded or ambiguous pixels can still fall
back to the ordinary blend. A positive count confirms use, not correctness.

Balanced code **24** (`balanced_visibility_reconstructed`, RGB 245/180/60)
means a local moving/still visibility hypothesis made a bounded correction.
An existing nearby motion vector must explain one screen-space sample, with
independent colour support near it. Both endpoints must support the projected
moving colour; the still-layer alternative also requires a nearby stationary
witness. A low-confidence case retains the existing result. Weights taper to
avoid introducing an abrupt correction boundary. Code 24 is not a depth mask
or proof that a corrected pixel is right. Inspect held-out moving boundaries
and check shader GPU timings on the same input.

Check 16/17/20, 23 and 24 on changing pixels, not against the entire static
background. Use identical input and held-out reference phases to judge
double edges, false motion and HUD stability. The stop-time diagnostic
render is not a recording of displayed frames.

## Balanced two-layer probe (stop only)

In a Balanced diagnostic dump, `balanced_layers.csv` lists the actual prepared
primary vector and a separately tested secondary vector in source pixels
(B→A). The probe runs once at stop on the existing flow grid, not during
capture or frame generation. It does not change any output frame. The first
vector reflects live history and validation; the alternative is accepted
only when it and the primary each explain a separate connected pair of
samples. A valid secondary with displacement (0,0) means a stationary
candidate. Support is evidence of an alternate, not ground-truth visibility.
The `balanced_layer_probe` field reports whether that optional file was exported.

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

### Optional local-surface midpoint probe

`-DFLOWSCALE_SURFACE_PROBE=ON` is **an offline/Stop export only**, not a
quality preset. The CI standard job on the exact branch
`test/surface-separation` uses that flag and packages
`FlowScale-win64-surface-probe`; other branches retain their old defaults.
Do not enable it alongside the Contour A/B or RIFE quality experiments.

In standard Balanced, select fixed ×2 and enable frame diagnostics. Stop
during the problematic motion. The existing `generated_01_t_0.500.bmp` is
still the ordinary Balanced render. If exported, `surface_probe_t_0.500.bmp`
reuses the same A, B and prepared grid. It contains an experimental
projected foreground/background ownership result, not a captured display
frame or an accurate ground truth. `surface_probe_spans.csv` lists
zero-based half-open spans of accepted pixels, reason 26. Candidate pixels
can coincide with the old RGB. `segment_info.txt` reports the number of
accepted pixels whether or not the CSV reached its 32,768-span bound.

The extra dispatch, BMP and mask readback run only in the existing Stop
export. Runtime Present, output queue and ordinary diagnostic images are
unchanged. Count an export only when `surface_probe_export=exported`.

### Opt-in live local-surface A/B

On the exact `test/surface-separation-live` branch, standard Windows CI
builds `FlowScale-win64-surface-live-ab`. Other branches do not enable
`FLOWSCALE_SURFACE_LIVE_AB`. When the switch is ON it uses the same
`mainLocalSurfaceAB` entry as the Stop probe, only for the scheduled Balanced fixed ×2
midpoint (normal source endpoints, no predictive or generated-only mode).
It replaces, rather than adds to, the ordinary warp dispatch. Shader
compilation failure falls back to ordinary optical Balanced and logs a warning.

For a matched A/B, use the **Live Surface A/B (Balanced x2)** switch under
**Frame generation**; OFF uses the normal warp and ON requests live local
surfaces. It defaults to OFF on launch, is not saved in presets, and is
locked from countdown until Stop so one report never mixes the two modes.
The process can stay open between runs. No environment variable is read.
Use identical input, pacing, capture and diagnostic settings. Save the two
`runtime.txt` reports:
`surface_live_ab_midpoints_queued` must be positive for the experiment,
zero for baseline. "Queued" is not "displayed". GPU EMA is a smoothed
time, not a per-dispatch percentile. The ordinary Stop midpoint remains
the baseline; the comparison BMP remains the experimental shader.

The earlier live kernel `edge_gate_parallel_v1` skips the surface search only when
neither endpoint can pass its existing edge test. Otherwise it checks the
same six hypotheses in parallel and keeps the original order when resolving
their votes. No added fullscreen pass or playout readback. With diagnostics
enabled, that build compared RGB from the original serial shader and the fast
shader on the retained midpoint. Its expected `segment_info.txt` fields were
`surface_probe_fast_parity=checked` and
`surface_probe_fast_rgb_mismatch_pixels=0`. No extra comparison bitmap is
written. Test performance with `runtime.txt`, and report a nonzero mismatch
before treating the two shaders as interchangeable.

In the shared-search build, `shared_16x16_v1` replaces that live kernel.
It attempts one six-hypothesis search for a 16×16 region and reuses the same
two motions and phase boundary in a neighbouring 8×8 tile only when the
contour and both sides still match. Rejected tiles use the incumbent warp.
The Stop export now compares against `edge_gate_parallel_v1` and reports
`surface_probe_shared_reference_accepted`, `surface_probe_shared_retained`,
`surface_probe_shared_added` and `surface_probe_shared_rgb_changed_pixels`.
Unlike the parallelization-only change, exact RGB parity is not expected:
check coverage loss and new activations separately. No additional image is
written for this comparison.

### Ready queue versus DXGI

The extended HUD separates ready frames, the feedback target, the hard
capacity (including burst reserve), and the DXGI frame latency limit.
The last two are limits, not occupancy. At Stop, `runtime.txt` records
the policies in effect, the count at each ready depth immediately after
enqueue (indices 0 through 10), and the time from enqueue to the accepted
Present call's start (p95/p99). The new counters cover the period with
diagnostics enabled, not just the tail of `present.csv`. This is CPU-side
queue wait; it does not measure GPU completion or display scanout.

`replay_low --queue-caps pairs.csv 165 0.3 0.1` sweeps hard limits 2–6
using the HostStart policy on identical recorded pair inputs. The replay
does not emulate DXGI slot availability. Neither the new fields nor this
replay option changes the shipping queue policy.
