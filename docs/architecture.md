# Architecture

Status: the data foundation and the first synthetic data pipeline exist and are
tested: the schema (with instance masks), datasets, the segmentation interface,
the memory structure, metrics, and a Blender-rendered shell-game scenario. No
concrete segmenter, tracker, model or training loop exists yet. Nothing here
demonstrates object permanence.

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
   probability and confidence (`SequenceEstimate`). Planned additions (open):
   a heatmap or a container-choice output, because a single regressed point
   averages between candidates when the model is uncertain.

Why modular: memory and reasoning operate on object lists rather than pixels,
which should transfer better across appearance, object counts and the
sim-to-real gap (the segmenter can be swapped for real video). It also lets
"failed to see" be told apart from "failed to remember". This is a hypothesis
to test, not a known result.

**Segmenter plan:** start with a classical segmenter on synthetic data (colour
thresholding + connected components → label map → `segments_from_label_map`),
then a learned or pretrained segmenter behind the same `Segmenter` interface.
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
| Target query | frame-0 point of the target (from GT in synthetic data, a click on real video) | target selection only. It must come from a frame where the target is visible, before any occlusion |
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
* `ground_truth.py` (host): turns raw render measurements into a validated
  annotation. Occlusion comes from pixel counts (see below).
* `blender/backend.py` (host, no `bpy`): writes a job JSON and runs
  `blender --background --factory-startup --python-exit-code 1 --python entry.py -- job.json`.
* `blender/entry.py` + `scene_builder`, `object_factory`, `container_factory`,
  `motion_generator`, `renderer` (inside Blender): place entities per frame,
  render RGB (Cycles, CPU, seeded), then masks (Workbench flat colours, no
  anti-aliasing) and per-object amodal renders. They import no project code
  outside `simulation/blender`. `png_io.py` writes exact 8-bit masks.

**Occlusion ground truth.** Per frame and object: `visible_px` from the full
mask and `amodal_px` from a render of the object alone. Amodal 0 → out of
frame; visible = amodal → visible; visible 0 → fully occluded; else partial.
No thresholds. The occluder is the entity whose pixels cover most of the
object's hidden region, i.e. the *visual* occluder. During a swap, a cup passing
in front can be the occluder of a ball sitting in another cup. Which cup
*contains* the ball is a different quantity and is not annotated yet.

**Verified on generated data (5 sequences, 256×256):** projected centres match
mask centroids within 0.05 px; hidden frames have no ball mask pixels;
re-rendering from the seed reproduces frames, masks and annotations byte for byte.

### `object_permanence.data`
* `annotations.py`: GT schema v0.2.0 (incl. `mask_indices`), validation, JSON I/O.
* `dataset.py`: `SequenceDataset`, `RenderedSequenceDataset` (frames, JSON and
  optional masks), `Observation` / `Sample`, `entity_mask`. Mask loading checks
  that values are declared and that hidden objects have no visible pixels.
* `transforms.py`: stub. Geometric augmentations must also transform targets and masks.

### `object_permanence.perception`
* `segmentation.py`: `Segment`, the `Segmenter` interface, `segment_from_mask`,
  `segments_from_label_map`, `select_segment_at`. No concrete segmenter yet.
* `visual_encoder.py`: stub (features for learned segmenters / the end-to-end baseline).

### `object_permanence.tracking`, `memory`, `state_estimation`, `models`
* `memory/object_memory.py`: `ObjectMemory` / `MemorySlot`. Slots survive
  unobserved frames, and ids are never reused. `embedding` can hold segment features.
* `state_estimation/estimates.py`: `ObjectEstimate` → `FrameEstimate` → `SequenceEstimate`.
* The tracker, identity manager, memory manager, position estimator and
  models are stubs.

### `object_permanence.evaluation`
* `metrics.py`: `AlignedSequence`, `Metric`, `PositionError(subset, unit, missing_penalty)`,
  `IdentitySwitches`.
* `evaluator.py`: `ground_truth_arrays`, `align_with_mapping`, `Evaluator`,
  `default_metrics` (the standard metric set), `format_results`.
* `segmentation.py`: `mask_iou`, `match_segments_to_entities` (perception quality).
* Not yet implemented: container-choice accuracy at reappearance, tracking
  accuracy, re-identification, calibration, generalization breakdowns.

### `object_permanence.utils`
* `config.py`: project-root discovery, `resolve_path`, YAML loading with overrides.
* `reproducibility.py`: `seed_everything`, `derive_seed`, `make_rng`, `environment_info`.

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

## Open decisions

1. **Containment ground truth:** add an explicit "container holding the object"
   field (distinct from the visual occluder) for container-choice metrics.
2. **Output head:** single point vs heatmap vs container choice (or a combination).
3. **First concrete segmenter:** classical colour thresholding needs OpenCV
   connected components. Which learned or pretrained segmenter comes later.
4. **Amodal masks:** masks are currently visible-pixel (modal) only. Full
   object extent (amodal) masks could be added later as an extra target.
5. **Prediction ↔ GT association:** a fixed mapping (implemented) vs per-frame matching.
6. **Frame and mask storage:** PNG per frame (current) vs video or array chunks.
7. **Typed configs and dataset split manifests.**
