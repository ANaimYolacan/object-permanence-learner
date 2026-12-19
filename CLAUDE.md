# CLAUDE.md: Object Permanence Learner

## Project context
Research code that asks whether a model can maintain the **identity and
position of objects while they are invisible** (e.g. a ball hidden under a
moving cup). This is not a generic detection/tracking project. The central
evaluation is behaviour *during* occlusion and at reappearance. Synthetic
data comes from Blender. Real-world videos come later. See `README.md` for
the research questions and `docs/architecture.md` for the design.

Current status: data foundation plus the first synthetic pipeline (Blender
shell-game scenario with masks and pixel-derived occlusion ground truth). No
concrete segmenter, tracker, model or training exists yet.

Generating data: set `BLENDER_EXECUTABLE` (or `blender.executable` in the
simulation config), then `python scripts/generate_dataset.py`. Blender-dependent
tests are marked `blender` and skipped unless `BLENDER_EXECUTABLE` is set.

Planned model (decided): object-centric pipeline. A segmenter produces visible
segments, a frame-0 point selects the target segment, and tracking + memory
keep hidden objects alive by binding them to their occluder. Details are in
`docs/architecture.md`.

## Architecture overview
* `simulation/`: scene specs, scenarios, Blender backend. `bpy` is imported
  only under `simulation/blender/`.
* `src/object_permanence/`: the ML library (`data`, `perception`, `tracking`,
  `memory`, `models`, `state_estimation`, `evaluation`, `utils`).
* The on-disk dataset format (`docs/dataset_format.md`) is the **only**
  contract between simulation and learning. `object_permanence` must never
  import `simulation` or `bpy`.
* `configs/` holds YAML configs. `scripts/` holds thin CLIs. Generated data,
  checkpoints and `.blend` files are git-ignored.

## Coding conventions
* Python ≥ 3.11, type hints on public functions, PEP 8, docstrings that explain
  *why* and state units/coordinate frames.
* Normalized image coordinates, origin top-left, y down. World: metres, Z up.
* No hardcoded machine paths: use `utils.config.resolve_path` / `load_config`.
* Randomness only via explicit seeds (`seed_everything`, `derive_seed`, `make_rng`).
* Keep dependencies minimal. Ask before adding one.
* Prefer small, focused modules. Don't add abstractions or stub classes before they're needed.

## Testing requirements
* `python -m pytest`. All tests must pass before work is reported done.
* New behaviour comes with tests. Bug fixes get a regression test.
* Never weaken or delete a test to make it pass. If a test is wrong, say so explicitly.
* Tests use tiny hand-built fixtures, never large generated datasets.

## Data leakage prevention (non-negotiable)
* Models receive `Observation` only (frames and timestamps). Never pass a
  `SequenceAnnotation`, ground-truth masks, object ids, occlusion flags,
  occluder ids, entity attributes or metadata into `forward()` or into
  perception/tracking/memory at inference time.
* The **only** GT-derived input allowed is the target query: the target's
  position at a frame where it is visible and before any occlusion.
* Segmenters use pixels only. Segments built from GT masks are "oracle"
  ablations: always labelled as such and never reported as model performance.
* `segment_id` is per-frame and spatially ordered. Never make it carry identity
  across frames (e.g. by ordering segments by mask value).
* Training targets are derived from GT inside training code and used only in losses.
* Prediction↔GT association happens only in `object_permanence.evaluation`.
* Keep train/val/test splits disjoint by sequence. Generalization splits
  must hold out the stated factor (color, shape, container count, …) entirely.
* Do not tune hyperparameters on the test split.

## Research integrity
* Never fabricate results, datasets, metrics or completed features.
* Never claim object permanence has been achieved. Report numbers only from
  reproducible runs (config + seed + code state), with the evaluation subset named.
* Report failures and negative results as plainly as successes.
* Label anything not run as "not run" and anything not implemented as "not implemented".
* Never report position error or identity switches without their coverage. If a missing-prediction
  penalty is used, state its value. Compare models only at the same penalty setting.
* Use the metric definitions in `evaluation/metrics.py` (pixel / diagonal units,
  occlusion subsets). Do not compute ad-hoc distances on normalized coordinates.

## Workflow
* Implement features **incrementally**: one small, tested step at a time.
* **Ask before significant architectural changes** (layer boundaries, the
  dataset schema, the model I/O contract, new dependencies, directory structure).
* Schema changes require a version bump and updates to `docs/dataset_format.md`.
* Do not commit or push. The user handles version control.
