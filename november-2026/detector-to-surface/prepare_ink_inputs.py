"""Convert a physical reconstruction to matched uint8 reader inputs using a fixed CT-only grayscale calibration."""

import argparse
from pathlib import Path
import numpy as np
from helical_surface import ROOT


def prepare(case, reconstruction, output):
    folder = ROOT / "examples" / case
    reference = np.load(folder / "published-ct.npz")
    gold = reference["ct"].astype("f")
    q = np.load(reconstruction)
    raw = q["reconstruction"].astype("f")
    split = q["angular_subsets"].astype("f")
    if raw.shape != gold.shape or split.shape != (2, *gold.shape):
        raise ValueError("The included CT calibration has a different geometry")
    y, x = np.indices(gold.shape[1:])
    size = 16 if case == "125" else 14
    hold = (
        ((x // size + 2 * (y // size)) % 4 == 0)
        if case == "125"
        else ((y // size + 2 * (x // size)) % 4 == 0)
    )
    geometry = q["valid"].astype(bool)
    ok = (
        np.isfinite(raw)
        & np.isfinite(split).all(0)
        & (q["weights"].min(0) > 10)
        & geometry[None]
    )
    tr = ok & ~hold[None]
    if case.startswith("306B"):
        tr &= abs(np.arange(gold.shape[0])[:, None, None] - 12) > 5
    if tr.sum() < 400:
        raise ValueError("Too few real CT measurements in the calibration area")
    beta = np.linalg.lstsq(np.c_[raw[tr], np.ones(tr.sum())], gold[tr], rcond=None)[0]

    def convert(a):
        return np.rint(np.clip(np.nan_to_num(beta[0] * a + beta[1]), 0, 255)).astype(
            "u1"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        listed=gold.astype("u1"),
        raw=convert(raw),
        angular_a=convert(split[0]),
        angular_b=convert(split[1]),
        valid=geometry,
        calibration=beta,
    )
    print(f"{case}: calibrated {tr.sum()} native CT values on the included surface.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["125", "306B", "306B-TO"])
    p.add_argument("reconstruction", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    prepare(a.case, a.reconstruction, a.output)
