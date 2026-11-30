"""Verify partial reconstructions against independent interpolation and the actual public detector bytes."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from helical_surface import (
    ROOT,
    Detector,
    cases,
    coordinates,
    filter_detector,
    backproject_view,
)


def verify_fixture(name, case, online):
    root = ROOT / "examples" / name
    fixture = np.load(root / "detector-fixture.npz", allow_pickle=False)
    poses = json.loads((root / "fixture-poses.json").read_text())
    coords = coordinates(case, fixture["xyz"], fixture["n"], np.arange(-12, 13))
    detector = Detector(case) if online else None
    worst = 0.0
    for j, pose in enumerate(poses):
        raw = fixture[f"raw_{j}"]
        if hashlib.sha256(raw.tobytes()).hexdigest() != pose["raw_sha256"]:
            raise ValueError("Stored detector bytes changed")
        if detector is not None:
            y0, x0 = pose["row0"], pose["col0"]
            live = detector.rows(5, pose["frame"], y0, y0 + raw.shape[0])[:, ::-1][
                :, x0 : x0 + raw.shape[1]
            ]
            if not np.array_equal(live, raw):
                raise ValueError(
                    f"Detector values differ for {name}, frame {pose['frame']}"
                )
        strip = filter_detector(
            raw,
            fixture[f"dark_{j}"],
            fixture[f"flat0_{j}"],
            fixture[f"flat1_{j}"],
            pose["time_fraction"],
        )
        s, w = backproject_view(case, coords, strip, pose)
        use = w > 0.999
        expected = fixture["scipy_expected"][j][use].astype("d")
        actual = s[use].astype("d")
        if len(actual) < 100 or expected.std() == 0:
            raise ValueError(
                "Fixture contains insufficient physically measured samples"
            )
        error = float(np.sqrt(np.mean((actual - expected) ** 2)) / expected.std())
        worst = max(worst, error)
        if error > 0.05 or np.corrcoef(expected, actual)[0, 1] < 0.995:
            raise ValueError(f"Independent interpolation disagrees for {name}: {error}")
    print(
        f"{name}: {len(poses)} measured views passed. Largest normalized interpolation error {worst:.4f}."
    )


def compare_phase(name, out):
    expected = np.load(ROOT / "examples" / name / "phase-zero-reference.npz")
    state = json.loads((out / "run.json").read_text())
    if state["case"] != name or state["phases"] != [0]:
        raise ValueError("Provide a phase-0 run for the same case")
    z = np.load(out / "projection-surface.npz")
    y, x = expected["yx"]
    ref = expected["signal"].astype("d")
    cut = np.s_[:, y : y + ref.shape[1], x : x + ref.shape[2]]
    actual = z["reconstruction"][cut].astype("d")
    weight = z["weights"].sum(0)[cut]
    delta = float(np.max(abs(weight - expected["weights"])))
    err = float(np.sqrt(np.mean((actual - ref) ** 2)) / np.std(ref))
    corr = float(np.corrcoef(actual.ravel(), ref.ravel())[0, 1])
    if err > 0.025 or delta > 1.05 or corr < 0.999:
        raise ValueError(
            f"Published-input phase check failed: normalized error {err}, weight gap {delta}, correlation {corr}"
        )
    print(
        f"{name}: real phase-0 result reproduced, correlation {corr:.6f}, normalized error {err:.5f}, maximum view-weight difference {delta:.3f}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also reread the exact archived exposure pixels from S3",
    )
    parser.add_argument("--phase-output", type=Path)
    parser.add_argument("--case", choices=["125", "306B", "306B-TO"])
    args = parser.parse_args()
    for k, case in cases().items():
        if args.case and k != args.case:
            continue
        verify_fixture(k, case, args.live)
    if args.phase_output:
        if not args.case:
            parser.error("--phase-output requires --case")
        compare_phase(args.case, args.phase_output)
