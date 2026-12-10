#!/usr/bin/env python3
"""Select the most useful 5% of ID images (stratified, sharpness-ranked).

Criterion: Laplacian variance (focus measure) per image - sharper images
carry more anatomical detail for representation learning. Top 5% per class
are COPIED to a subset tree mirroring the expected folder layout, plus a
manifest CSV with scores. No existing files are touched.
"""
import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

SRC = Path("Datasets/CXR/TB_Chest_Radiography_Database")
DST = Path("Datasets/CXR_subset_5pct/TB_Chest_Radiography_Database")
FRACTION = 0.05
EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")


def sharpness_pil(path):
    img = Image.open(path).convert("L").resize((256, 256))
    edge = img.filter(ImageFilter.FIND_EDGES)
    return float(np.asarray(edge, dtype=np.float32).var())


def parse_args():
    parser = argparse.ArgumentParser(
        description="Select the sharpest FRACTION of each class into a subset tree.")
    parser.add_argument("--src", type=Path, default=SRC,
                        help=f"source TB database (default: {SRC})")
    parser.add_argument("--dst", type=Path, default=DST,
                        help=f"destination class tree (default: {DST})")
    parser.add_argument("--fraction", type=float, default=FRACTION,
                        help=f"per-class fraction to keep (default: {FRACTION})")
    parser.add_argument("--dry-run", action="store_true",
                        help="report the selection without copying or writing files")
    return parser.parse_args()


def main():
    args = parse_args()
    rows = []
    for cls in ("Normal", "Tuberculosis"):
        files = [f for f in (args.src / cls).iterdir() if f.suffix in EXTS]
        scored = sorted(((sharpness_pil(f), f) for f in files), reverse=True)
        n = max(1, int(len(scored) * args.fraction))
        print(f"{cls}: {len(scored)} -> top {n} by sharpness")
        for score, f in scored[:n]:
            rows.append({"class": cls, "file": f.name, "sharpness": f"{score:.2f}"})
            if args.dry_run:
                continue
            dest = args.dst / cls / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
    if args.dry_run:
        print(f"Dry run: {len(rows)} images would be copied to {args.dst}")
        return
    with open(args.dst.parent / "subset_manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["class", "file", "sharpness"])
        w.writeheader()
        w.writerows(rows)
    print(f"Total: {len(rows)} images -> {args.dst} + manifest")


if __name__ == "__main__":
    main()
