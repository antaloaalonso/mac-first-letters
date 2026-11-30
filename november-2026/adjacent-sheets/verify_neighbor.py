"""Run the withheld PHerc. 1203 check from disk and read back both exported meshes."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json, subprocess, sys
import numpy as np, tifffile
from continue_neighbor import reconstruct

ROOT = Path(__file__).resolve().parent


def main():
    file = ROOT / "examples/adjacent-1203/profiles.npz"
    with np.load(file, allow_pickle=False) as fixture, TemporaryDirectory() as t:
        folder = Path(t)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "continue_neighbor.py"),
                str(file),
                str(folder),
                "--verified-only",
            ],
            check=True,
            capture_output=True,
        )
        report = json.loads((folder / "measurements.json").read_text())
        assert report["heldout_primary_observable"] == 275
        assert report["heldout_primary_within_20um"] == 274
        assert report["raw_verified"] == 1107
        with np.load(folder / "support.npz") as support:
            for side in ["listed", "fine"]:
                xyz = np.stack(
                    [tifffile.imread(folder / side / (a + ".tif")) for a in "xyz"], -1
                )
                mask = (xyz > 0).all(2)
                assert not (mask & ~support["verified"]).any() and mask.sum() > 850
                expected = (
                    fixture[side + "_xyz"]
                    + fixture[side + "_normal_vox_per_um"]
                    * support[side + "_um"][..., None]
                )
                np.testing.assert_allclose(
                    xyz[mask], expected[mask], rtol=0, atol=0.002
                )
                assert np.all(xyz[~mask] == -1)
        constrained_dir = folder / "constrained"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "continue_neighbor.py"),
                str(file),
                str(constrained_dir),
                "--verified-only",
                "--constrain-to-material",
            ],
            check=True,
            capture_output=True,
        )
        constrained = json.loads((constrained_dir / "measurements.json").read_text())
        assert constrained["heldout_primary_observable"] == 366
        assert constrained["heldout_primary_within_20um"] == 365
        assert constrained["raw_verified"] == 1385
        with np.load(constrained_dir / "support.npz") as constrained_support:
            for side in ["listed", "fine"]:
                output = np.stack(
                    [
                        tifffile.imread(constrained_dir / side / (axis + ".tif"))
                        for axis in "xyz"
                    ],
                    -1,
                )
                mask = (output > 0).all(2)
                assert (
                    mask.sum() > 1000
                    and not (mask & ~constrained_support["verified"]).any()
                )
                expected = (
                    fixture[side + "_xyz"]
                    + fixture[side + "_normal_vox_per_um"]
                    * constrained_support[side + "_um"][..., None]
                )
                np.testing.assert_allclose(
                    output[mask], expected[mask], rtol=0, atol=0.002
                )
        # No CT-evidenced anchor must produce empty geometry on either side.
        empty = {k: fixture[k] for k in fixture.files}
        empty["valid"] = np.zeros_like(empty["valid"])
        for dr in [-1, 1]:
            zero, metrics = reconstruct(empty, dr)
            assert not zero["joint"].any() and metrics["raw_verified"] == 0
        print(
            "Native mesh readback passed for both scans. Held-out raw material agreement 274/275 normally and 365/366 with the material constraint."
        )


if __name__ == "__main__":
    main()
