"""Generate synthetic sequences with a simulation backend.

Usage:
    python scripts/generate_dataset.py --config configs/simulation/default.yaml [key=value ...]

Status: the config, seeding and output layout are in place, but no scenario or
backend is implemented yet, so this script only prints the generation plan.
"""

from __future__ import annotations

import argparse

from object_permanence.utils.config import load_config, parse_overrides, resolve_path
from object_permanence.utils.reproducibility import derive_seed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/simulation/default.yaml")
    parser.add_argument("overrides", nargs="*", help="dotted.key=value overrides")
    args = parser.parse_args()

    config = load_config(args.config, parse_overrides(args.overrides))
    base_seed = int(config["seed"])
    print(f"backend={config['backend']} scenario={config.get('scenario')}")
    print(f"frames    -> {resolve_path(config['frames_root'])}")
    print(f"annotations -> {resolve_path(config['annotations_root'])}")
    for i in range(int(config["num_sequences"])):
        print(f"  seq_{i:06d}: seed={derive_seed(base_seed, 'sequence', i)}")

    print("No scenario/backend implemented yet; nothing was generated.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
