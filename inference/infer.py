"""Inference without ground truth: every PNG in --input -> label image (16-bit) + counts.csv."""
import argparse
import csv
from pathlib import Path

import joblib
import numpy as np
import skimage.io as io
import torch

from evaluation.predict import load_model, predict_probs
from evaluation.watershed_classifier import delivered_labels
from train.dataset import IMG_H, IMG_W, GreenEvalDataset

ROOT= Path(__file__).resolve().parent
RUN = ROOT/"runs/cresunet_light"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("/data/input"))
    parser.add_argument("--output", type=Path, default=Path("/data/output"))
    args = parser.parse_args()

    paths = sorted(args.input.glob("*.png"))
    if not paths:
        raise SystemExit(f"No PNG images in {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)

    model, mean, std, _, norm = load_model(RUN / "best.pt", "cpu")
    classifier = joblib.load(RUN / "object_classifier" / "classifier.joblib")
    empty = np.zeros((IMG_H, IMG_W), dtype=np.uint8)  # no annotations

    rows = []
    for path in paths:
        img = io.imread(path)
        if img.shape != (IMG_H, IMG_W, 3):
            raise SystemExit(f"{path.name}: expected {(IMG_H, IMG_W, 3)}, got {img.shape}")
        data = GreenEvalDataset(img[None], empty[None], [path.name], mean, std, norm=norm)
        probs, _ = predict_probs(model, data, "cpu")
        labels, _ = delivered_labels(probs[0].astype(np.float32), img, empty.astype(int), 0, classifier)
        io.imsave(args.output / f"{path.stem}_labels.png", labels.astype(np.uint16), check_contrast=False)
        rows.append((path.name, int(labels.max())))
        print(f"{path.name}: {rows[-1][1]} cells", flush=True)

    with open(args.output / "counts.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "cells"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
