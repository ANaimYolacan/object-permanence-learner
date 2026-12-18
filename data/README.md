# data/

Generated and collected data lives here. **Its contents are git-ignored.**
Only this README and the `.gitkeep` placeholders are tracked.

| Directory | Contents |
|---|---|
| `raw/<dataset>/<sequence_id>/` | Rendered (or recorded) RGB frames: the model's only input. |
| `annotations/<dataset>/<sequence_id>.json` | Ground truth per sequence (schema in `docs/dataset_format.md`). Never a model input. |
| `processed/<dataset>/` | Derived data (resized frames, caches) produced by scripts, same layout. |

Rules:

* Every dataset must be reproducible from a config file and a seed. The
  generation config should be stored with the dataset (e.g. in each annotation's
  `metadata`).
* Do not edit generated data by hand. Regenerate it instead.
* Real-world recordings go under their own `<dataset>` name and are never mixed
  with synthetic sequences.
* Paths in configs are relative to the repository root (e.g. `data/raw/synthetic_v0`).
