'''Adopted pipeline on one image, without ground truth and without torch / scikit-learn (runs in the browser too).'''
import numpy as np
from skimage.segmentation import relabel_sequential

from evaluation.object_classifier import keep_objects
from evaluation.object_features import label_objects
from evaluation.postprocess import predict_labels

SHAPE = (1200, 1600, 3)
# same values as evaluation/watershed_classifier.py (check_parity.py verifies the result)
MIN_DISTANCE, MIN_AREA, THRESHOLD = 20, 300, 0.51


class Logistic:
    '''StandardScaler + LogisticRegression from their saved numbers.'''
    def __init__(self, p):
        self.mean, self.scale, self.coef = (np.array(p[k]) for k in ("mean", "scale", "coef"))
        self.intercept = p["intercept"]

    def predict_proba(self, X):
        z = (X - self.mean) / self.scale @ self.coef + self.intercept
        p = 1 / (1 + np.exp(-z))
        return np.stack([1 - p, p], axis=1)


def preprocess(img, meta):
    '''uint8 RGB image → float32 (1, 3, H, W), normalized as in training.'''
    if img.dtype != np.uint8 or img.shape != SHAPE:
        raise ValueError(f"expected an 8-bit RGB image of 1600×1200 px, got {img.dtype} {img.shape}")
    if np.median(img.max(axis=2)) == 0:
        raise ValueError("black background (median 0): the object features are undefined")
    x = (img.astype(np.float32) / 255.0 - np.float32(meta["mean"])) / np.float32(meta["std"])
    return x.transpose(2, 0, 1)[None].copy()


def postprocess_cells(prob, img, classifier):
    '''Probability map (H, W) → label image of the cells (0 = background, 1..N).'''
    prob = prob.astype(np.float16).astype(np.float32)   # same rounding as evaluation/predict.py
    lab = predict_labels(prob, 0.5, min_distance=MIN_DISTANCE, min_area=MIN_AREA)
    table = label_objects(lab, prob, img, np.zeros_like(lab))   # empty ground truth
    if len(table) == 0:
        return lab
    keep = keep_objects(classifier, table, THRESHOLD)
    kept = np.arange(1, len(table) + 1)[keep]
    return relabel_sequential(np.where(np.isin(lab, kept), lab, 0))[0]


def run(img, predict_prob, meta):
    '''img → (labels, count). predict_prob: (1, 3, H, W) → probabilities (H, W).'''
    prob = predict_prob(preprocess(img, meta))
    labels = postprocess_cells(prob, img, Logistic(meta["classifier"]))
    return labels, int(labels.max())
