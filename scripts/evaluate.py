"""Evaluate model predictions against ground truth (not implemented yet).

The metric and alignment interfaces exist in ``object_permanence.evaluation``;
what is still missing is a prediction file format and a trained model to
produce predictions.
"""

from __future__ import annotations

import argparse

from object_permanence.evaluation import default_metrics
from object_permanence.utils.config import load_config, parse_overrides


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/dataset/default.yaml")
    parser.add_argument(
        "--missing-penalty",
        type=float,
        default=None,
        help="error charged per missing prediction, in image diagonals (default: none)",
    )
    parser.add_argument("overrides", nargs="*", help="dotted.key=value overrides")
    args = parser.parse_args()

    load_config(args.config, parse_overrides(args.overrides))
    metrics = default_metrics(missing_penalty=args.missing_penalty)
    print("Available metrics:", ", ".join(m.name for m in metrics))
    print("No prediction source exists yet; nothing was evaluated.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
