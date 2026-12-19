# Architecture

Status: the data foundation and the first synthetic data pipeline exist and are
tested: the schema (with instance masks), datasets, the segmentation interface,
the memory structure, metrics, and three Blender-rendered scenarios. A
classical segmenter, a tracker and two hand-written baselines exist. No
learned model or training loop exists yet. Nothing here demonstrates object permanence.

## Planned model design (decided)

The main approach is **object-centric and modular**:

```
RGB frame ──► Segmenter ──► visible Segments ──► Tracker + ObjectMemory ──► SequenceEstimate
 (pixels)     perception/    (mask, centroid,     tracking/, memory/          state_estimation/
              segmentation    bbox, features)      binds hidden objects
                                   ▲               to their occluder
         target query (frame-0 point) selects the target segment
```

1. **Perception: what is visible now.** A `Segmenter` turns each frame into
   `Segment`s (visible-pixel mask, normalized centroid, bbox, area, appearance
   features). Segmentation cannot see hidden objects. A segment's `segment_id`
   is a per-frame spatial index with no identity across frames.
2. **Target selection.** The user (or, in synthetic training, the ground truth
   at a frame where the target is visible and before any occlusion) gives a
   point. `select_segment_at` picks the segment under it.
3. **Tracking and memory: what still exists.** Segments are associated over
   time. When the target stops being visible, its memory slot is bound to the
   segment that covered it (the occluder) and follows that occluder. On
   reappearance, the prediction is checked against what is seen and updated.
   This "moves with its cover" behaviour is to be **learned or tested, not
   assumed**. A hand-written version is a baseline.
4. **Output.** For each tracked object and frame: position, visibility
   probability and confidence (`SequenceEstimate`). A heatmap output is still
   open, because a single regressed point averages between candidates when the
   model is uncertain.

**Rule: position is the primary output, and there are no container-specific
outputs.** A model predicts *where* an object is in image coordinates, never
"cup 1, 2 or 3". A choose-a-container head would fix the number of containers,
have no answer for objects hidden behind a screen, and build in the assumption
that hidden things are always inside something. Container choice is an
evaluation readout computed from the predicted position. If containment is ever
used in training, it may only be an optional auxiliary target that can be
switched off and whose effect is tested.

Why modular: memory and reasoning operate on object lists rather than pixels,
which should transfer better across appearance, object counts and the
sim-to-real gap (the segmenter can be swapped for real video). It also lets
"failed to see" be told apart from "failed to remember". This is a hypothesis
to test, not a known result.

**Segmenter plan:** start with a classical segmenter on synthetic data
(`ColorSegmenter`, implemented), then a learned or pretrained segmenter behind the same `Segmenter` interface.
Memory should be trained on realistic (noisy) segment input, not only on
perfect ground-truth masks.

**Comparison baselines:** (a) last-seen position; (b) hand-written
"follow the occluder"; (c) an end-to-end CNN + GRU on pixels with the frame-0
point as an extra input channel. These are the evidence for or against the
modular design.

**Simulation requirement:** the physics must be consistent with the ground
truth: an object under a container slides with it, and a lifted container
leaves the object behind.

## Layers and dependency rules

```
 configs/*.yaml ─────────────► scripts/  (thin CLIs: load config, seed, call library)
                                   │
        ┌──────────────────────────┴──────────────────────────┐
        ▼                                                     ▼
 simulation/                                          src/object_permanence/
  interface.py   SceneSpec, SimulationBackend           data/        schema, datasets, masks
  scenarios/     Scenario -> SceneSpec                  perception/  Segment, Segmenter
  blender/       bpy code (runs inside Blender)         tracking/    association, identity
        │                                               memory/      ObjectMemory
        │  writes                                       models/      PyTorch architectures
        ▼                                               state_estimation/  output types
 data/raw/…  frames (input)                             evaluation/  metrics, alignment, mask IoU
 data/annotations/…  JSON + masks (ground truth)        utils/       config, seeds
```

Rules (enforced by `tests/test_architecture.py` where possible):

1. `object_permanence` never imports `simulation`, `bpy`, `bmesh` or `mathutils`.
   The **only** contract between simulation and learning is the on-disk
   format in [dataset_format.md](dataset_format.md).
2. `bpy` is imported only under `simulation/blender/`, and never at package import time.
3. `object_permanence/data/annotations.py` uses only the standard library, so
   Blender's bundled Python can import it.
4. Scripts contain no research logic.

## Inputs, targets, ground truth

| Concept | Type | Who may use it |
|---|---|---|
| Model input | `data.Observation` (RGB frames + timestamps) | segmenter, tracking, memory, models |
| Target query | `data.query.TargetQuery`: frame-0 point of the target (from GT in synthetic data, a click on real video) | target selection only. It must come from a frame where the target is visible, before any occlusion |
| Ground truth | `data.SequenceAnnotation`, `Sample.masks` | training targets, evaluation, labelled oracle ablations |
| Model output | `state_estimation.SequenceEstimate` | evaluation |

**Oracle ablations:** segments built from ground-truth masks
(`segments_from_label_map(sample.masks[t], t)`) give a "perfect perception"
upper bound for testing memory in isolation. Results from oracle input must be
labelled as such and never reported as model performance. Label values are
discarded and segments are re-indexed spatially, so mask ids do not leak identity.

## Module responsibilities

### `simulation/`
* `interface.py`: `SceneSpec` (a complete, JSON-serializable sequence description)
  and `SimulationBackend.generate(spec, frames_dir, masks_dir) -> SequenceAnnotation`.
* `scenarios/`: `Scenario` (`sample_spec`, `entities`, `trajectories`) and
  `ShellGameScenario`: one ball, identical cups, cover, random swaps (including
  decoys) along collision-free arcs, reveal. Rule: a covered ball slides with its cup.
  `RollingScreenScenario` and `CupScreenScenario` add screens (see "Scenarios").
* `ground_truth.py` (host): turns raw render measurements into a validated
  annotation. Occlusion comes from pixel counts (see below).
* `blender/backend.py` (host, no `bpy`): writes a job JSON and runs
  `blender --background --factory-startup --python-exit-code 1 --python entry.py -- job.json`.
* `blender/entry.py` + `scene_builder`, `object_factory`, `container_factory`,
  `motion_generator`, `renderer` (inside Blender): place entities per frame,
  render RGB (Cycles, seeded, device from `render.device`), then masks (Workbench flat colours, no
  anti-aliasing) and per-object amodal renders. They import no project code
  outside `simulation/blender`. `png_io.py` writes exact 8-bit masks.

**Occlusion ground truth.** Per frame and object: `visible_px` from the full
mask and `amodal_px` from a render of the object alone. Amodal 0 → out of
frame; visible = amodal → visible; visible 0 → fully occluded; else partial.
No thresholds. The occluder is the entity whose pixels cover most of the
object's hidden region, i.e. the *visual* occluder. During a swap, a cup passing
in front can be the occluder of a ball sitting in another cup.

**Containment ground truth.** `container_id` is the container whose volume holds
the object's centre, computed from 3D poses and cup dimensions (`find_container`).
It uses neither pixels nor the scenario script, so it stays valid for other
scenarios and is empty behind a screen or once a cup is lifted off. Supported
container shape so far: the truncated-cone cup, in any orientation.

**Verified on generated data (5 sequences, 256×256):** projected centres match
mask centroids within 0.05 px; hidden frames have no ball mask pixels;
re-rendering from the seed reproduces frame pixels, masks and annotations exactly
(frames compared for one sequence). Frame *files* differ between runs because
Blender writes timestamps into PNG metadata, so compare pixels, not file hashes.

**Render speed and devices.** `render.device` is `OPTIX` by default (`CUDA` and `CPU` also
work). A missing GPU is an error, never a silent fallback. `workers` Blender processes run
in parallel. Measured on an RTX 5060 Laptop GPU and Ryzen 7 250: the RGB pass of an
82-frame sequence took 4.6 s on the GPU and 17.0 s on the CPU (masks: 5.8 s either way);
6 sequences took 115 s with 1 worker, 55 s with 4 and 52 s with 6.

* Masks, positions and occlusion labels are identical across devices and worker counts.
* CPU frames are pixel-reproducible. **GPU frames are not exactly:** two identical OptiX
  runs differed by one 8-bit level in 33 of 82 frames; GPU and CPU differ by at most 3.
* Each annotation records its device in `metadata.generator`. `synthetic_v0`, `_browncups`,
  `_heldout` and `_test` were rendered on the CPU.

The segmenter, tracker and evaluation are NumPy/OpenCV and run on the CPU. The evaluation
scripts process sequences in parallel (`--workers`); results do not depend on it.

### `object_permanence.data`
* `annotations.py`: GT schema v0.4.0 (incl. `mask_indices`, `container_id`, `screens`), validation, JSON I/O.
* `dataset.py`: `SequenceDataset`, `RenderedSequenceDataset` (frames, JSON and
  optional masks), `Observation` / `Sample`, `entity_mask`. Mask loading checks
  that values are declared and that hidden objects have no visible pixels.
* `query.py`: `TargetQuery`, `target_query` (refuses objects not fully visible in frame 0).
* `transforms.py`: stub. Geometric augmentations must also transform targets and masks.

### `object_permanence.perception`
* `segmentation.py`: `Segment`, the `Segmenter` interface, `segment_from_mask`,
  `segments_from_label_map`, `select_segment_at`.
* `color_segmenter.py`: `ColorSegmenter`, per-frame and training-free. Removes
  large border-reaching background colours and their shadows, separates vivid
  objects by hue, and splits overlapping objects at notches in their outline.
  Parameters: `configs/model/color_segmenter.yaml`. Assumes a plain background.
* `visual_encoder.py`: stub (features for learned segmenters / the end-to-end baseline).

### `object_permanence.tracking`, `memory`, `state_estimation`, `models`
* `memory/object_memory.py`: `ObjectMemory` / `MemorySlot`. Slots survive
  unobserved frames, and ids are never reused. `embedding` can hold segment features.
* `state_estimation/estimates.py`: `ObjectEstimate` → `FrameEstimate` → `SequenceEstimate`.
* `tracking/object_tracker.py`: `ObjectTracker` links segments into tracks stored in
  an `ObjectMemory`, using predicted position, shadow-tolerant colour and size
  (`tracking/assignment.py`: Hungarian matching). Tracks coast on their own velocity
  while several same-coloured ones share a segment, or when a segment has the wrong
  size. A lost target may be re-found anywhere by colour, including by taking over a
  track that was created after it was lost.
* `state_estimation/position_estimator.py`: the baselines `LastSeen` and
  `FollowOccluder`, and `estimate_sequence`, which runs them causally. They share
  everything except their assumption about hidden objects.
* The identity manager, memory manager and models are stubs.

### `object_permanence.evaluation`
* `metrics.py`: `AlignedSequence`, `Metric`, `PositionError(subset, unit, missing_penalty)`,
  `ContainerChoice(scope)`, `IdentitySwitches`.
* `evaluator.py`: `ground_truth_arrays`, `containment_arrays`, `align_with_mapping`, `Evaluator`,
  `default_metrics` (the standard metric set), `format_results`.
* `segmentation.py`: `mask_iou`, `match_segments_to_entities`,
  `SegmentationEvaluator` (perception quality; run `scripts/evaluate_segmenter.py`).
* Not yet implemented: tracking
  accuracy, re-identification, calibration, generalization breakdowns.

### `object_permanence.utils`
* `config.py`: project-root discovery, `resolve_path`, YAML loading with overrides.
* `parallel.py`: `map_parallel` (ordered multi-process map for per-sequence work).
* `reproducibility.py`: `seed_everything`, `derive_seed`, `make_rng`, `environment_info`.

## Scenarios

One config per scenario in `configs/simulation/`. Motion is scripted, not simulated by
a physics engine, and follows the same rules everywhere:

1. Objects never vanish, teleport or pass through each other.
2. A resting object stays put unless something moves it.
3. A cup resting on the table carries its ball. A raised cup leaves it behind.
4. A rolling ball keeps its speed and direction, also while hidden.
5. Screens carry nothing. They only block the view.
6. The target starts in plain view, and the video shows enough to infer where it went.

| Scenario (config) | What happens | Right assumption while hidden |
|---|---|---|
| `shell_game` (`default.yaml`) | a cup covers the ball; cups swap | moves with its cup |
| `rolling_screen` | the ball rolls behind a screen and out on the other side | keeps rolling |
| `cup_screen` | a cup carries the ball behind a low screen, rises, and is put down empty elsewhere; the screen then slides away | moves with the cup, then stays where the cup was lifted |

In both screen scenarios the sampler checks lines of sight and rejects a configuration in
which the ball would not be hidden (or revealed) when it should be. Occlusion labels
still come from rendered pixels only.

Randomized so far: colours, positions, speeds and durations, screen size, directions.
**Not** randomized yet: camera, lighting, ball and cup size, background; the screen
scenarios have one ball and at most one cup. In `cup_screen` the cup always leaves empty,
so a model could learn "a cup behind a screen loses its ball" without watching the lift.
Before training, add sequences in which the cup comes out still holding the ball.

## Segmenter results

`ColorSegmenter`, default parameters, IoU threshold 0.5, all visible entities.
Tuned by hand on `synthetic_v0` and `synthetic_v0_browncups` (8 sequences); scored
once on `synthetic_v0_heldout` (10 sequences, 1369 frames, generation `seed=1000`).

| Held-out group | Cases | Detected | Mean IoU | Merged | Centroid error |
|---|---|---|---|---|---|
| ball | 373 | 98.1% | 0.882 | 0.0% | 0.42 px |
| ball, touching another entity | 50 | 86.0% | 0.727 | 0.0% | 0.57 px |
| cup | 4107 | 99.1% | 0.906 | 0.9% | 1.09 px |
| cup, touching another entity | 284 | 87.7% | 0.790 | 13.7% | 2.25 px |

Extra segments per frame: 0.079. Centroid error covers detected cases only.

The held-out set has new seeds but the same scenario, camera, lighting and cup
palette. It does **not** show generalization to new scenes. Known failures: cups of
one colour lined up during a swap can merge or be cut wrongly for a few frames; the
shaded side of light cups is lost (IoU about 0.7, centroid shifted by a few pixels);
the last sliver of a ball under a lifting cup is missed. `synthetic_v0_heldout` has
now been seen: tune nothing on it, and use a fresh set after changing the segmenter.

## Baseline results

Hand-written rules, no learning. Run with `scripts/evaluate.py`; parameters in
`configs/model/tracking_baselines.yaml`. Coverage is 100% for every entry; no missing
penalty. Chance level for cup choice is 33.3%. Intervals are 95% Wilson.

**Version 2 (current)**, tuned on 58 sequences (`synthetic_v0`, `_browncups`, `_test`),
scored once on `synthetic_v0_test2` (50 sequences, `seed=4000`, rendered on the GPU):

| Baseline | Segments | Hidden error (px / diagonal) | Cup choice, hidden frames | Cup choice at reveal |
|---|---|---|---|---|
| `LastSeen` | `ColorSegmenter` | 35.8 / 0.099 | 51.9% | 16/50 (21-46%) |
| `FollowOccluder` | `ColorSegmenter` | 2.0 / 0.006 | 99.9% | 50/50 (93-100%) |
| `LastSeen` | *oracle, diagnostic* | 35.9 / 0.099 | 51.9% | 16/50 |
| `FollowOccluder` | *oracle, diagnostic* | 2.3 / 0.006 | 100% | 50/50 |

6217 frames; hidden error n = 4325, cup choice on hidden frames n = 4241. With our
segmenter the follow rule now does as well as with perfect masks, so segmentation no
longer limits this scenario.

**Version 1**, tuned on 8 sequences, scored once on `synthetic_v0_test` (50 sequences,
6415 frames, `seed=3000`, rendered on the CPU):

| Baseline | Segments | Hidden error (px / diagonal) | Cup choice, hidden frames | Cup choice at reveal |
|---|---|---|---|---|
| `LastSeen` | `ColorSegmenter` | 36.9 / 0.102 | 51.1% | 17/50 (22-48%) |
| `FollowOccluder` | `ColorSegmenter` | 4.3 / 0.012 | 98.6% | 48/50 (87-99%) |
| `LastSeen` | *oracle, diagnostic* | 37.1 / 0.103 | 51.3% | 17/50 |
| `FollowOccluder` | *oracle, diagnostic* | 2.4 / 0.007 | 100% | 50/50 (93-100%) |

Its failures came from the tracker handling imperfect segments, and led to version 2:

* `seq_000032` (wrong at reveal): a tinted shadow speck had become a track. When it
  vanished inside the cup, this was taken for a merge and the cup was left to coast. Now a
  merge needs a partner of plausible size and a segment that has grown.
* `seq_000049` (wrong at reveal): specks made the cup coast and lag; then all three cups
  formed one blob that no track claimed, so all were lost. Tracks inside an unclaimed blob
  now coast too.

`FollowOccluder` encodes the shell game's own rule ("a covered ball moves with its
cup"), so it is an upper reference for this scenario, not evidence of learned object
permanence. `identity_switches` is 0 by construction here, because the baselines
report a single object; it is not informative yet.

### Screen scenarios

Same baselines and parameters (version 2, not tuned on screens), scored on 50 sequences
each (`seed=1000`, GPU; `rolling_screen_v0_test`: 3640 frames, 1444 hidden;
`cup_screen_v0_test`: 8139 frames, 5645 hidden). Coverage 100%, no missing penalty.
Hidden error in px / diagonal:

| Baseline | Segments | `rolling_screen` | `cup_screen` |
|---|---|---|---|
| `LastSeen` | `ColorSegmenter` | 44.4 / 0.123 | 59.0 / 0.163 |
| `FollowOccluder` | `ColorSegmenter` | 44.4 / 0.123 | 35.9 / 0.099 |
| `LastSeen` | *oracle, diagnostic* | 44.4 / 0.123 | 59.0 / 0.163 |
| `FollowOccluder` | *oracle, diagnostic* | 44.4 / 0.123 | 37.5 / 0.103 |

* `rolling_screen`: the screen does not move, so following it equals staying put. In the
  last hidden frame both are 78 px off on average (best case 48 px).
* `cup_screen`, `FollowOccluder`: 10.7 px on hidden frames before the lift, 63.2 px once the
  cup has left. It follows the empty cup. The 10.7 px (2.0 px in the shell game) probably comes
  from the tracked centre shifting when only the cup's top shows above the screen; not verified.
* Perfect masks do not help, so the errors come from the rules, not from segmentation.
* Container choice is uninformative here: no container in `rolling_screen`, a single one
  in `cup_screen` (100% at a chance level of 100%).
* `ColorSegmenter` on these sets (IoU >= 0.5): screens detected 100%, balls 98.1% / 98.6%, cups 97.0%.

These sets have now been seen. Use a fresh seed to score anything tuned on them.

## Position-error definition

Defined once in `evaluation/metrics.py` and used everywhere:

* **Distance in pixels.** Normalized offsets are scaled by image width and
  height *before* the Euclidean norm, so x and y errors mean the same thing on
  non-square images. Euclidean distance is never taken on normalized x/y directly.
* **Two units:** `pixel`, and `diagonal` (pixel error / `sqrt(W² + H²)`), which is
  resolution-independent. Metric names: `position_error_{pixel|diagonal}/{subset}`.
* **Subsets by ground-truth occlusion status:** `all`, `visible`,
  `partially_occluded`, `fully_occluded`, `out_of_frame`, and `hidden`
  (`fully_occluded` + `out_of_frame`: no visible pixels, the core object-permanence case).
* **Coverage** (predicted / expected entries in the subset) is a required part of
  every position-error result. Missing predictions are never dropped silently:
  * default (`missing_penalty=None`): excluded from the mean, counted in
    `coverage` / `num_missing`;
  * optional `missing_penalty=p`: each missing entry counts as `p` image
    diagonals (`p × diagonal` pixels). There is no built-in value; any value
    used must be reported with the results.
* `identity_switches` also carries coverage (fraction of ground-truth entries with
  an associated track), because frames without predictions cannot produce
  switches: zero switches at low coverage is not a good result.
* `align_with_mapping` rejects estimates that contain the same frame twice.
* A subset with no ground-truth entries gives `NaN` (value and coverage), not 0.
  A subset with no predictions gives `NaN` value with coverage 0 (unless penalised).

## Container-choice definition

`container_choice/{hidden|reveal}` is a secondary metric that asks "which cup?":

* The chosen container is the one whose projected centre is nearest, in pixels,
  to the **predicted position**. It is correct if that is `container_id` (the
  holder), not `occluder_id` (what blocks the view). Exact ties count as wrong.
* `hidden` scores every frame where the object is contained with no visible
  pixels. `reveal` scores only the last such frame before each reappearance.
* Objects hidden without a container are not scored here. Position error covers them.
* Always reported with coverage, like position error. `accuracy_missing_as_wrong`
  counts missing predictions as errors. `missing_penalty` does not apply.
* Always compare with `chance_level` (1 / number of containers) and, in `hidden`,
  with the last-seen baseline: before the first swap that moves the ball's cup,
  a model that never updates its answer is still right.

## Open decisions

1. **Scenario diversity:** still needed: a resting object behind a moving screen, a cup
   that leaves a screen with its ball, several balls, varied cup counts, camera and lighting.
2. **Output head:** single point vs heatmap (never container-specific, see above).
3. **Next segmenter:** which learned or pretrained segmenter follows
   `ColorSegmenter` once backgrounds get cluttered.
4. **Amodal masks:** masks are currently visible-pixel (modal) only. Full
   object extent (amodal) masks could be added later as an extra target.
5. **Prediction ↔ GT association:** a fixed mapping (implemented) vs per-frame matching.
6. **Frame and mask storage:** PNG per frame (current) vs video or array chunks.
7. **Typed configs and dataset split manifests.**
