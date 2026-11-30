"""Reconstruct and reopen the native four-scan example. Optionally re-read selected rays from the public CT data."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from recover_multiscan_surface import connected_quads, recover
from surface_sampler import Sampler

CASE = Path(__file__).resolve().parent / "examples/four-scan-paris4/case.json"


def offline():
    _, quads = connected_quads(np.ones((2,3), bool), np.array([[0.,65.,65.],[20.,40.,55.]]))
    np.testing.assert_equal(quads, [[False, True]])
    with TemporaryDirectory() as root:
        dest = Path(root) / "surfaces"
        r = recover(CASE, dest)
        assert r["last_observable_on_prior"] == 601
        assert r["all_before_last"]["points"] == 4067
        assert r["exported"]["points"] == 448
        np.testing.assert_allclose(r["exported"]["complete_area_mm2"], 0.087433445, rtol=0.00002)
        with np.load(dest / "support.npz") as z:
            valid = z["directly_measured"]
            assert np.array_equal(valid, z["supported_by_scan"].all(0))
        faces = []
        for side in ["lower-depth", "higher-depth"]:
            coords = np.stack([tifffile.imread(dest / side / (c + ".tif")) for c in "xyz"], axis=2)
            assert np.all(coords[~valid] == -1)
            assert np.isfinite(coords[valid]).all() and np.all(coords[valid] > 0)
            with (dest / side / "surface.ply").open("rb") as source:
                header = []
                for _ in range(22):
                    line = source.readline().decode("ascii").strip()
                    header.append(line)
                    if line == "end_header":
                        break
                assert header[-1] == "end_header"
                nv = int(next(s for s in header if s.startswith("element vertex ")).split()[-1])
                nf = int(next(s for s in header if s.startswith("element face ")).split()[-1])
                assert nf == 86
                vertices = np.fromfile(source, "<f4", 3*nv).reshape(-1,3)
                triangles = np.fromfile(source, dtype=[("n","u1"),("ix","<i4",(3,))], count=nf)
                assert len(triangles) == nf and not source.read(1)
                assert (triangles["n"] == 3).all() and np.all((triangles["ix"] >= 0) & (triangles["ix"] < nv))
                assert {tuple(v) for v in vertices} <= {tuple(v) for v in coords[valid]}
            faces.append(coords)
        thickness = np.linalg.norm((faces[1] - faces[0])[valid], axis=1) * 2.4
        assert np.all((thickness > 21.5) & (thickness < 231))
    print("Reloaded both native tifxyz meshes and both 86-triangle PLY surfaces. Four scans agree at 448 of 601 observable positions, covering 0.087433 mm² in complete triangles.")


def live():
    spec = json.loads(CASE.read_text())
    for scan in spec["acquisitions"]:
        errors = []
        with np.load(CASE.parent / scan["profiles"]) as f, Sampler(scan["source"], workers=4) as rd:
            depths = f["depth_um"]
            field = f["ct"]
            for ray in scan["check_rays"]:
                y, x = ray["yx"]
                p = np.asarray(ray["origin_xyz"]) + depths[:, None] * np.asarray(ray["xyz_per_um"])
                result = np.rint(rd.gather(p))
                errors.extend((result - field[y, x].astype(float)).tolist())
        if not errors or np.max(np.abs(errors)) > 1:
            raise AssertionError(f"Live CT verification failed for {scan['name']}")
        print(f"{scan['name']} verified {len(errors)} signed native CT samples. Maximum grayscale difference {max(map(abs, errors)):.0f}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Also fetch native CT values from the source URLs.")
    if parser.parse_args().live:
        live()
    else:
        offline()
