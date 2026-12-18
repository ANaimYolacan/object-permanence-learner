"""Train a model (not implemented yet).

Training is intentionally deferred until the dataset format and evaluation
interfaces have been validated on generated data. This entry point only loads
and seeds the config so the CLI shape is fixed.
"""

from __future__ import annotations

import argparse

from object_permanence.utils.config import load_config, parse_overrides
from object_permanence.utils.reproducibility import seed_everything


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/model/baseline.yaml")
    parser.add_argument("overrides", nargs="*", help="dotted.key=value overrides")
    args = parser.parse_args()

    config = load_config(args.config, parse_overrides(args.overrides))
    seed_everything(int(config["seed"]), deterministic=bool(config.get("deterministic", False)))
    print(f"Training for model {config['name']!r} is not implemented yet.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
