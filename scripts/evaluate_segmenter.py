"""Measure a segmenter against ground-truth instance masks.

Usage:
    python scripts/evaluate_segmenter.py [--segmenter configs/model/color_segmenter.yaml]
        [--config configs/dataset/default.yaml] [--overlay-dir outputs/segments] [key=value ...]

The segmenter sees only frames; masks are used for scoring. ``--overlay-dir``
writes a contact sheet per sequence of the frames with the worst cases.
"""

from __future__ import annotations

import argparse
from functools import partial

import cv2
import numpy as np

from object_permanence.data import RenderedSequenceDataset
from object_permanence.evaluation import SegmentationEvaluator, match_segments_to_entities
from object_permanence.perception import ColorSegmenter, ColorSegmenterConfig
from object_permanence.utils.config import load_config, parse_overrides, resolve_path
from object_permanence.utils.parallel import map_parallel
from object_permanence.utils.visualization import contact_sheet, draw_segments


def _evaluate_sequence(
    index: int, config: dict, parameters: dict, overlay_dir: str | None
) -> SegmentationEvaluator:
    cv2.setNumThreads(1)  # parallelism is across sequences
    sample = RenderedSequenceDataset.from_config(config, load_masks=True)[index]
    segmenter = ColorSegmenter(ColorSegmenterConfig.from_mapping(parameters))
    evaluator = SegmentationEvaluator()
    worst = []
    for t, frame in enumerate(sample.observation.frames):
        segments = segmenter.segment(frame, t)
        evaluator.update(segments, sample.masks[t], sample.annotation)
        if overlay_dir:
            matches = match_segments_to_entities(segments, sample.masks[t], sample.annotation)
            worst.append((min((m.iou for m in matches), default=1.0), t, segments))
    if overlay_dir:
        worst.sort(key=lambda item: item[:2])
        tiles = [draw_segments(sample.observation.frames[t], s) for _, t, s in worst[:8]]
        out = resolve_path(overlay_dir) / f"{sample.annotation.sequence_id}_worst.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), cv2.cvtColor(contact_sheet(tiles, 4), cv2.COLOR_RGB2BGR))
    return evaluator


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/dataset/default.yaml")
    parser.add_argument("--segmenter", default="configs/model/color_segmenter.yaml")
    parser.add_argument("--overlay-dir", default=None)
    parser.add_argument("--workers", type=int, default=None, help="processes (default: CPU cores / 2)")
    parser.add_argument("overrides", nargs="*", help="dotted.key=value dataset overrides")
    args = parser.parse_args()

    config = load_config(args.config, parse_overrides(args.overrides))
    num_sequences = len(RenderedSequenceDataset.from_config(config))
    work = partial(
        _evaluate_sequence,
        config=config,
        parameters=load_config(args.segmenter).get("parameters", {}),
        overlay_dir=args.overlay_dir,
    )
    evaluator = SegmentationEvaluator()
    for part in map_parallel(work, range(num_sequences), args.workers):
        evaluator.merge(part)

    print(f"{num_sequences} sequences, {evaluator.num_frames} frames, IoU threshold {evaluator.iou_threshold}")
    print(f"{'group':<18}{'cases':>7}{'detected':>10}{'mean IoU':>10}{'merged':>9}{'centroid px':>13}")
    for group, s in evaluator.compute().items():
        centroid = "n/a" if np.isnan(s.centroid_error_px) else f"{s.centroid_error_px:.2f}"
        print(f"{group:<18}{s.count:>7}{s.detection_rate:>10.1%}{s.mean_iou:>10.3f}"
              f"{s.merged_rate:>9.1%}{centroid:>13}")
    print(f"extra segments per frame: {evaluator.extra_segments_per_frame:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
