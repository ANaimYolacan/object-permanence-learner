"""Generate synthetic sequences with a simulation backend.

Usage:
    python scripts/generate_dataset.py [--config configs/simulation/default.yaml]
        [--overwrite] [--workers N] [key=value ...]

Each sequence gets a seed derived from the config seed and its index, so
sequence i is the same whether 1 or 1000 sequences are generated, and however many
Blender processes (``--workers``) run at once. The
effective config is saved next to the annotations.
"""

from __future__ import annotations

import argparse
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

from object_permanence.data.annotations import save_annotation
from object_permanence.utils.config import load_config, parse_overrides, resolve_path, save_config
from object_permanence.utils.reproducibility import derive_seed, environment_info
from simulation.blender.backend import BlenderBackend
from simulation.scenarios import SCENARIOS

BACKENDS = {BlenderBackend.name: BlenderBackend}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/simulation/default.yaml")
    parser.add_argument("--overwrite", action="store_true", help="replace existing sequences")
    parser.add_argument("--workers", type=int, default=None, help="parallel Blender processes")
    parser.add_argument("overrides", nargs="*", help="dotted.key=value overrides")
    args = parser.parse_args()

    config = load_config(args.config, parse_overrides(args.overrides))
    scenario = SCENARIOS[config["scenario"]](config)
    backend = BACKENDS[config["backend"]].from_config(config)
    frames_root = resolve_path(config["frames_root"])
    annotations_root = resolve_path(config["annotations_root"])
    masks_root = resolve_path(config["masks_root"])
    annotations_root.mkdir(parents=True, exist_ok=True)
    save_config(
        {**config, "_environment": environment_info()},
        annotations_root / "generation_config.yaml",
    )

    base_seed = int(config["seed"])

    def generate(i: int) -> str:
        sequence_id = f"seq_{i:06d}"
        annotation_path = annotations_root / f"{sequence_id}.json"
        if annotation_path.exists() and not args.overwrite:
            return f"{sequence_id}: exists, skipping (use --overwrite to replace)"
        for stale in (frames_root / sequence_id, masks_root / sequence_id):
            shutil.rmtree(stale, ignore_errors=True)

        spec = scenario.sample_spec(sequence_id, derive_seed(base_seed, "sequence", i))
        started = time.time()
        annotation = backend.generate(spec, frames_root / sequence_id, masks_root / sequence_id)
        save_annotation(annotation, annotation_path)  # last, so it marks a complete sequence
        return (
            f"{sequence_id}: {spec.num_frames} frames, seed {spec.seed}, "
            f"{time.time() - started:.1f}s"
        )

    # Threads suffice: each one only waits for its own Blender process.
    workers = args.workers or int(config.get("workers", 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(generate, i) for i in range(int(config["num_sequences"]))]
        try:
            for future in futures:
                print(future.result(), flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
