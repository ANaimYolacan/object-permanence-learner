"""Evaluate the hand-written tracking baselines against ground truth.

Usage:
    python scripts/evaluate.py [--config configs/dataset/default.yaml]
        [--model configs/model/tracking_baselines.yaml] [--segments color|oracle]
        [--missing-penalty P] [--out outputs/results/name.json] [key=value ...]

Models see frames and the frame-0 target query only. ``--segments oracle`` is a
diagnostic that replaces the segmenter with ground-truth masks ("perfect
perception"); its numbers are NOT model performance.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from functools import partial

import cv2

from object_permanence.data import RenderedSequenceDataset
from object_permanence.data.query import target_query
from object_permanence.evaluation import (
    AlignedSequence,
    Evaluator,
    MetricResult,
    align_with_mapping,
    default_metrics,
    format_results,
)
from object_permanence.perception import ColorSegmenter, ColorSegmenterConfig, segments_from_label_map
from object_permanence.state_estimation.position_estimator import (
    TARGET_TRACK_ID,
    FollowOccluder,
    KeepRolling,
    LastSeen,
    estimate_sequence,
)
from object_permanence.tracking import TrackerConfig
from object_permanence.utils.config import (
    get_project_root,
    load_config,
    parse_overrides,
    resolve_path,
)
from object_permanence.utils.parallel import map_parallel
from object_permanence.utils.reproducibility import environment_info


def _code_state() -> dict[str, object]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, cwd=get_project_root(), check=False
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain"))}


def _as_dict(results: dict[str, MetricResult]) -> dict[str, object]:
    def clean(value: object) -> object:
        return None if isinstance(value, float) and math.isnan(value) else value

    return {
        name: {
            "value": clean(r.value),
            "count": r.count,
            "coverage": clean(r.coverage),
            "details": {k: clean(v) for k, v in r.details.items()},
        }
        for name, r in results.items()
    }


def _evaluate_sequence(
    index: int, config: dict, model: dict, segmenter_config: dict, oracle: bool
) -> list[tuple[str, str, AlignedSequence]]:
    """Run every baseline on one sequence: (baseline, object id, aligned predictions)."""
    cv2.setNumThreads(1)  # parallelism is across sequences
    tracker_config = TrackerConfig.from_mapping(model["tracker"])
    rules = {
        "last_seen": LastSeen,
        "follow_occluder": lambda: FollowOccluder(**model["follow_occluder"]),
        "keep_rolling": lambda: KeepRolling(**model["keep_rolling"]),
    }
    sample = RenderedSequenceDataset.from_config(config, load_masks=oracle)[index]
    annotation, frames = sample.annotation, sample.observation.frames
    if oracle:
        segments = [
            segments_from_label_map(mask, t, frame=frame)
            for t, (mask, frame) in enumerate(zip(sample.masks, frames, strict=True))
        ]
    else:
        segmenter = ColorSegmenter(ColorSegmenterConfig.from_mapping(segmenter_config["parameters"]))
        segments = [segmenter.segment(frame, t) for t, frame in enumerate(frames)]
    aligned = []
    for object_id in annotation.object_ids:
        query = target_query(annotation, object_id)
        for name, make_rule in rules.items():
            estimate = estimate_sequence(
                annotation.sequence_id, segments, query, make_rule(), tracker_config
            )
            result = align_with_mapping(estimate, annotation, {TARGET_TRACK_ID: object_id})
            aligned.append((name, object_id, result))
    return aligned


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/dataset/default.yaml")
    parser.add_argument("--model", default="configs/model/tracking_baselines.yaml")
    parser.add_argument("--segments", choices=("color", "oracle"), default="color")
    parser.add_argument(
        "--missing-penalty",
        type=float,
        default=None,
        help="error charged per missing prediction, in image diagonals (default: none)",
    )
    parser.add_argument("--workers", type=int, default=None, help="processes (default: CPU cores / 2)")
    parser.add_argument("--out", default=None, help="write results and per-sequence values as JSON")
    parser.add_argument("overrides", nargs="*", help="dotted.key=value dataset overrides")
    args = parser.parse_args()

    config = load_config(args.config, parse_overrides(args.overrides))
    model = load_config(args.model)
    segmenter_config = load_config(model["segmenter"])
    oracle = args.segments == "oracle"
    num_sequences = len(RenderedSequenceDataset.from_config(config))
    if num_sequences == 0:
        print("no sequences found")
        return 1
    totals: dict[str, Evaluator] = {}
    per_sequence: dict[str, dict[str, object]] = {}
    work = partial(
        _evaluate_sequence,
        config=config,
        model=model,
        segmenter_config=segmenter_config,
        oracle=oracle,
    )
    # Results arrive in sequence order, so metrics do not depend on --workers.
    for aligned in map_parallel(work, range(num_sequences), args.workers):
        for name, object_id, sequence in aligned:
            total = totals.setdefault(name, Evaluator(default_metrics(args.missing_penalty)))
            total.update(sequence)
            single = Evaluator(default_metrics(args.missing_penalty))
            single.update(sequence)
            key = f"{sequence.sequence_id}/{object_id}"
            per_sequence.setdefault(name, {})[key] = _as_dict(single.compute())

    label = " [ORACLE SEGMENTS: diagnostic, not model performance]" if oracle else ""
    print(f"{num_sequences} sequences from {config['annotations_root']}, segments: {args.segments}{label}")
    results = {name: evaluator.compute() for name, evaluator in totals.items()}
    for name, result in results.items():
        print(f"\n== {name}{label}\n{format_results(result)}")
    if args.out:
        out = resolve_path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "segments": args.segments,
            "oracle": oracle,
            "dataset": config,
            "model": model,
            "segmenter": segmenter_config,
            "code": _code_state(),
            "environment": environment_info(),
            "results": {name: _as_dict(r) for name, r in results.items()},
            "per_sequence": per_sequence,
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
