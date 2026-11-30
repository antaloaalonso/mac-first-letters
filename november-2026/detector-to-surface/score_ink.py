"""Recompute stroke AUCs and angular correlations from the review packet's unmarked reader outputs."""

import argparse
from pathlib import Path
import numpy as np
import cv2
from scipy import ndimage
from scipy.stats import rankdata
from helical_surface import ROOT


def auc(signal, ink, mask):
    obs = signal[mask].astype("d")
    positive = ink[mask]
    n = int(positive.sum())
    b = len(positive) - n
    if not n or not b:
        raise ValueError("Need both stroke and paper")
    return float((rankdata(obs)[positive].sum(dtype="d") - n * (n + 1) / 2) / (n * b))


def evaluate(case, predictions):
    root = ROOT / "examples" / case
    scores = np.load(predictions, allow_pickle=False)
    geo = np.load(root / "surface.npz")
    mask = geo["valid"].copy()
    if case.startswith("306B"):
        witness = np.load(root / "published-ct.npz")["human_tracing"].astype(bool)
        distance = ndimage.distance_transform_edt(~witness)
        ink = ndimage.distance_transform_edt(witness) > 1.3
        check = mask & (ink | ((distance > 4) & (distance < 31)))
        print("306B AUC against the published stroke tracing")
        for name in ["listed", "raw", "angular_a", "angular_b"]:
            print(f"  {name}: {auc(scores[name], ink, check):.3f}")
    else:
        y, x = np.indices(mask.shape)
        mask &= (
            (x > 18) & (y > 18) & (x < mask.shape[1] - 18) & (y < mask.shape[0] - 18)
        )

    def detail(a):
        a = a.astype("f")
        local = cv2.GaussianBlur(a, (0, 0), 6 if case.startswith("306B") else 5)
        return (a - local)[mask]

    cc = np.corrcoef(detail(scores["angular_a"]), detail(scores["angular_b"]))[0, 1]
    print(f"{case} disjoint-angle ink-detail correlation {cc:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["125", "306B", "306B-TO"])
    p.add_argument("--predictions", type=Path)
    a = p.parse_args()
    evaluate(a.case, a.predictions or ROOT / "examples" / a.case / "unmarked-ink.npz")
