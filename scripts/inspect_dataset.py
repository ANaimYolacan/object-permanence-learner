"""Summarize a dataset's ground-truth annotations (no frames are loaded).

Usage:
    python scripts/inspect_dataset.py --config configs/dataset/default.yaml
"""

from __future__ import annotations

import argparse
from collections import Counter

from object_permanence.data import OcclusionStatus, RenderedSequenceDataset
from object_permanence.utils.config import load_config, parse_overrides


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/dataset/default.yaml")
    parser.add_argument("overrides", nargs="*", help="dotted.key=value overrides")
    args = parser.parse_args()

    config = load_config(args.config, parse_overrides(args.overrides))
    dataset = RenderedSequenceDataset.from_config(
        config, validate=config.get("validate_annotations", True)
    )
    print(f"dataset: {config.get('name')}  ({dataset.annotations_root})")
    print(f"sequences: {len(dataset)}")
    if not len(dataset):
        return 0

    statuses: Counter[OcclusionStatus] = Counter()
    frames = 0
    for i in range(len(dataset)):
        annotation = dataset.load_annotation(i)
        frames += annotation.num_frames
        for frame in annotation.frames:
            statuses.update(o.occlusion for o in frame.objects)

    print(f"frames: {frames}")
    total = sum(statuses.values())
    for status in OcclusionStatus:
        share = statuses[status] / total if total else 0.0
        print(f"  object-frames {status.value:<20} {statuses[status]:>8}  ({share:.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
