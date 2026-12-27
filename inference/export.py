'''best.pt + classifier.joblib → web/model.onnx + web/meta.json.   python -m inference.export'''
import json
from pathlib import Path

import joblib
import torch

from evaluation.predict import load_model

RUN, OUT = Path("runs/cresunet_light"), Path("web")

OUT.mkdir(exist_ok=True)
model, mean, std, _, norm = load_model(RUN / "best.pt", torch.device("cpu"))
assert norm == "global", norm
net = torch.nn.Sequential(model, torch.nn.Sigmoid()).eval()
torch.onnx.export(net, torch.zeros(1, 3, 64, 64), OUT / "model.onnx",   # traced small: full size runs out of memory
                  input_names=["image"], output_names=["prob"], opset_version=17, dynamo=False,
                  dynamic_axes={"image": {2: "h", 3: "w"}, "prob": {2: "h", 3: "w"}})

scaler, logistic = (step for _, step in joblib.load(RUN / "object_classifier" / "classifier.joblib").steps)
meta = {"mean": float(mean), "std": float(std),
        "classifier": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                       "coef": logistic.coef_[0].tolist(), "intercept": float(logistic.intercept_[0])}}
(OUT / "meta.json").write_text(json.dumps(meta, indent=2))
print("saved", *OUT.iterdir())
