# Dataset format (schema version 0.4.0)

Implementation: `src/object_permanence/data/annotations.py` (schema, validation)
and `src/object_permanence/data/dataset.py` (loading).

## Directory layout

```
data/raw/<dataset_name>/<sequence_id>/000000.png      # model input (RGB frames)
                                     /000001.png ...
data/annotations/<dataset_name>/<sequence_id>.json    # ground truth (one file per sequence)
data/annotations/<dataset_name>/masks/<sequence_id>/000000.png ...   # GT instance masks (optional)
data/processed/<dataset_name>/...                     # derived/cached data (same layout)
```

* Frames are named with `frame_name_format` (default `{index:06d}.png`), where
  `index` is the annotation's `frame_index`.
* Sequences are discovered from the annotation files. File stem == `sequence_id`.
* Frames and ground truth are deliberately stored in separate trees.
* `data/annotations/<dataset_name>/generation_config.yaml` is a snapshot of the
  effective generation config plus library versions.

## Coordinate conventions

| Quantity | Convention |
|---|---|
| `position_image` | Normalized `(x, y)`. `(0,0)` is the top-left image corner and `(1,1)` the bottom-right. x points right, y points down. It is the projection of the entity's 3D centre and is **defined even while hidden**. It may fall outside `[0,1]` only when the entity is out of frame. |
| `position_world` | Metres, right-handed, Z up (Blender world frame). |
| `orientation_world` | Unit quaternion `(w, x, y, z)`. |
| `timestamp` | Seconds from the first frame. Strictly increasing. |

## JSON structure

```json
{
  "schema_version": "0.4.0",
  "sequence_id": "seq_000000",
  "fps": 30.0,
  "image_width": 256,
  "image_height": 256,
  "objects":    [{"entity_id": "ball",  "category": "sphere", "attributes": {"color_rgb": [1, 0, 0]}}],
  "containers": [{"entity_id": "cup_a", "category": "cup",    "attributes": {}}],
  "screens":    [{"entity_id": "screen", "category": "board", "attributes": {}}],
  "frames": [
    {
      "frame_index": 0,
      "timestamp": 0.0,
      "objects": [{
        "object_id": "ball",
        "position_image": [0.30, 0.60],
        "position_world": [0.30, 0.00, 0.05],
        "occlusion": "fully_occluded",
        "occluder_id": "cup_a",
        "visible_fraction": 0.0,
        "container_id": "cup_a"
      }],
      "containers": [{
        "container_id": "cup_a",
        "position_image": [0.30, 0.55],
        "position_world": [0.30, 0.00, 0.10],
        "orientation_world": [1, 0, 0, 0]
      }],
      "screens": [{
        "screen_id": "screen",
        "position_image": [0.70, 0.55],
        "position_world": [0.20, -0.10, 0.13],
        "orientation_world": [1, 0, 0, 0]
      }]
    }
  ],
  "mask_indices": {"ball": 1, "cup_a": 2, "screen": 3},
  "has_containment": true,
  "metadata": {"seed": 123, "scenario": "...", "generator": "..."}
}
```

`occlusion` is one of `visible`, `partially_occluded`, `fully_occluded` or `out_of_frame`.
For generated data it is derived from pixel counts (see `simulation/ground_truth.py`):
`visible` means no pixel of the object is covered by another entity (truncation
at the image border is not occlusion). `occluder_id` is the entity whose pixels
cover most of the object's hidden region: the visual occluder, which is not
necessarily the container holding it.
`visible_fraction` is optional (`null` if unknown).

## Containment (since 0.3.0, optional)

`container_id` is the container that **physically encloses** the object, or
`null` if none does. It is independent of visibility and of `occluder_id`:

| Situation | `occluder_id` | `container_id` |
|---|---|---|
| Ball in cup_2, nothing else in front | `cup_2` | `cup_2` |
| Ball in cup_2, cup_0 passes in front | `cup_0` | `cup_2` |
| Object behind a static screen | the screen | `null` |
| Cup lifted off, ball in the open | `null` | `null` |

* For generated data it is computed from 3D poses and container dimensions
  (`find_container` in `simulation/ground_truth.py`): the object's *centre* lies
  inside the container's volume. It does not use pixels or the scenario script.
  An object can therefore count as contained while a cup is still a little above
  the table and part of the object is visible.
* `has_containment` states whether `container_id` was annotated. If it is false
  or missing, `null` means **unknown**, and container metrics skip the sequence.
* It is ground truth for evaluation, never model input.

## Screens (since 0.4.0, optional)

A screen is an entity that **only blocks the view**. It never holds or carries an
object, so it can be an `occluder_id` but never a `container_id`, and it is not a
candidate in container-choice metrics. Screens may move. `screens` is empty or
missing when a sequence has none. The generated shape is an upright `board` with
attributes `width` (x), `height` (z) and `thickness` (y) in metres.

## Instance masks (since 0.2.0, optional)

* One single-channel PNG per frame (8- or 16-bit, loaded as `uint16`), named with
  `mask_name_format` (default `{index:06d}.png`), same size as the frames.
* Pixel value `0` = background. Value `v` = the entity whose `mask_indices` entry is `v`.
  `mask_indices` covers objects, containers and screens. Values must be unique and in `[1, 65535]`.
* Masks are **modal**: they contain only *visible* pixels. A fully occluded or
  out-of-frame object has no pixels. Loading checks this against `occlusion`,
  and rejects mask values that are not declared.
* A sequence without masks has an empty (or missing) `mask_indices`.
* Masks are ground truth. They are used to evaluate and train segmenters and
  for labelled oracle ablations. They are never model input.

## Validation rules (`SequenceAnnotation.validate()`)

* Major schema version matches. `fps`, `image_width` and `image_height` are positive.
* Entity ids are unique across objects, containers **and** screens (they share a namespace for `occluder_id`).
* `frame_index` runs 0..T-1 in order. Timestamps are finite and strictly increasing.
* **Every declared object, container and screen appears in every frame**, including
  while hidden. This is the ground truth that object permanence is evaluated against.
* All positions are finite. Visible objects have `position_image` in `[0,1]`.
* `occluder_id` is required for `partially_occluded`/`fully_occluded` and must not be set
  otherwise. It must name another known entity.
* `visible_fraction`, if given, is in `[0,1]` and is `0` for hidden objects.
* `container_id`, if set, names a declared container and requires `has_containment`.
* Container and screen orientations are unit quaternions (tolerance 1e-3).
* `mask_indices` keys are known entity ids. Values are unique, and `0` is reserved for background.

## What is model input

Only the frames and their timestamps, which `RenderedSequenceDataset` returns as
`sample.observation`, plus the target query (a frame-0 point of a visible target,
see `docs/architecture.md`). Everything in the JSON, and every mask, is ground
truth. Entity `attributes` and `metadata` exist to slice evaluation results
(e.g. unseen colors). They are not model features.

## Versioning

Bump the minor version for backward-compatible additions (new optional
fields), and the major version for breaking changes. Loading rejects a
different major version.

* 0.2.0: added optional `mask_indices` and per-frame instance masks. 0.1.x files
  still load and are treated as having no masks.
* 0.3.0: added optional `container_id` and `has_containment`. Older files still
  load, with containment unknown.
* 0.4.0: added optional `screens`. Older files still load, without screens.
