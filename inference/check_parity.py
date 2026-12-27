'''Original pipeline (PyTorch + joblib) vs web pipeline (ONNX + meta.json) on the test images.
python -m inference.check_parity [--limit 5]'''
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import skimage.io as io
import torch

from evaluation.predict import load_model
from evaluation.watershed_classifier import delivered_labels
from inference.pipeline import preprocess, run

parser = argparse.ArgumentParser()
parser.add_argument("--images_dir", type=Path, default=Path("data/green/test/images"))
parser.add_argument("--limit", type=int)
args = parser.parse_args()

RUN = Path("runs/cresunet_light")
meta = json.loads(Path("web/meta.json").read_text())
model = load_model(RUN / "best.pt", torch.device("cpu"))[0]
classifier = joblib.load(RUN / "object_classifier" / "classifier.joblib")
session = ort.InferenceSession("web/model.onnx", providers=["CPUExecutionProvider"])
onnx_prob = lambda x: session.run(None, {"image": x})[0][0, 0]

paths = sorted(args.images_dir.glob("*.png"))[:args.limit]
assert paths, f"no png in {args.images_dir}"
total, different = 0, []
for i, path in enumerate(paths):
    img = io.imread(path)
    with torch.no_grad():
        prob = torch.sigmoid(model(torch.from_numpy(preprocess(img, meta))))[0, 0].numpy()
    prob = prob.astype(np.float16).astype(np.float32)
    original = delivered_labels(prob, img, np.zeros(img.shape[:2], int), i, classifier)[0]
    web, count = run(img, onnx_prob, meta)
    total += count
    if not np.array_equal(original, web):
        different.append((path.name, int(original.max()), count))
    print(f"{path.name}: {count} cells")
print(f"total {total} | images that differ: {len(different)} {different}")
