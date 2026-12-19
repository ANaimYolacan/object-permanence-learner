"""Write a contact sheet of frames with ground truth overlaid, for visual checks.

Usage:
    python scripts/visualize_sequence.py --sequence seq_000000 [--every 8]
        [--out outputs/overlays/seq_000000.png] [--config configs/dataset/default.yaml] [key=value ...]

Ball ring colour = occlusion status (green visible, yellow partial, red fully
occluded, magenta out of frame); cyan tint = ball mask pixels; grey crosses =
cup centres; grey squares = screen centres. Output goes under outputs/ (git-ignored).
"""

from __future__ import annotations

import argparse

import cv2

from object_permanence.data import RenderedSequenceDataset
from object_permanence.utils.config import load_config, parse_overrides, resolve_path
from object_permanence.utils.visualization import contact_sheet, draw_overlay


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/dataset/default.yaml")
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--every", type=int, default=8, help="use every n-th frame")
    parser.add_argument("--frames", type=str, default=None, help="comma-separated frame indices")
    parser.add_argument("--columns", type=int, default=6)
    parser.add_argument("--out", default=None)
    parser.add_argument("overrides", nargs="*", help="dotted.key=value overrides")
    args = parser.parse_args()

    config = load_config(args.config, parse_overrides(args.overrides))
    dataset = RenderedSequenceDataset.from_config(config, load_masks=True)
    sample = dataset[dataset.sequence_ids.index(args.sequence)]
    annotation = sample.annotation
    if args.frames:
        indices = [int(i) for i in args.frames.split(",")]
    else:
        indices = list(range(0, annotation.num_frames, args.every))
    tiles = [
        draw_overlay(sample.observation.frames[t], annotation.frames[t], sample.masks[t], annotation)
        for t in indices
    ]
    out = resolve_path(args.out or f"outputs/overlays/{args.sequence}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(contact_sheet(tiles, args.columns), cv2.COLOR_RGB2BGR))
    print(f"wrote {out} ({len(indices)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
