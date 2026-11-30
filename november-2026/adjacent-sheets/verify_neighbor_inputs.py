"""Check native-mesh coordinates on the real example and both depth conventions on an offline affine fixture."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import tifffile
from prepare_neighbor_profiles import geometry, prepare

ROOT = Path(__file__).resolve().parent


def main():
    ex = ROOT / "examples/adjacent-1203"
    config = json.loads((ex / "prepare.json").read_text())
    calculated = geometry(config, ex, None)
    with np.load(ex / "profiles.npz", allow_pickle=False) as real:
        assert np.array_equal(real["valid"], calculated["valid"])
        used = real["valid"]
        for k in [
            "listed_xyz",
            "fine_xyz",
            "listed_normal_vox_per_um",
            "fine_normal_vox_per_um",
        ]:
            np.testing.assert_allclose(
                real[k][used], calculated[k][used], rtol=0, atol=0.003
            )
    with TemporaryDirectory() as tmp:
        t = Path(tmp)
        z, y, x = np.indices((64, 64, 64))
        a = np.uint8((x + 2 * y + z) % 240)
        b = np.uint8((2 * z + x) % 240)
        config = dict(
            shape_yx=[4, 5],
            origin_mesh_uv=[1, 1],
            step_in_mesh_nodes=0.5,
            grid_origin_yx=[40, 70],
            listed_to_fine_xyz=[
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, -1, 63],
                [0, 0, 0, 1],
            ],
        )
        v, u = np.indices((6, 7), dtype="f")
        p = np.stack([25 + u, 25 + v, 30 + np.zeros_like(u)], 2)
        for side in ["listed", "fine"]:
            dir0 = t / side
            dir0.mkdir()
            q = p.copy()
            if side == "fine":
                q[..., 2] = 63 - p[..., 2]
            for j, k in enumerate("xyz"):
                tifffile.imwrite(dir0 / (k + ".tif"), q[..., j])
            (dir0 / "meta.json").write_text(
                json.dumps(dict(type="seg", format="tifxyz", scale=[1, 1]))
            )
            sub = dict(mesh=side, native_voxel_um=50)
            for key, v0 in [("ct", a), ("surface", b)]:
                file = f"{side}-{key}.npy"
                np.save(t / file, v0[::-1] if side == "fine" else v0)
                sub[key] = dict(array=file, native_voxels_per_array_voxel=1)
            config[side] = sub
        path = t / "config.json"
        path.write_text(json.dumps(config))
        dest = t / "case.npz"
        report = prepare(path, dest, [1, 1, 3, 2], 1)
        assert report["measurable"] == 6
        with np.load(dest) as out:
            assert tuple(out["grid_origin_yx"]) == (41, 71)
            assert np.all(out["fine_normal_vox_per_um"][..., 2] < 0)
            assert np.array_equal(out["listed_ct"], out["fine_ct"])
            assert np.array_equal(out["listed_surface"], out["fine_surface"])
            assert int(np.ptp(out["listed_ct"][0, 0])) > 20
    print(
        "Native coordinates match the real PHerc. 1203 fixture. Reflected-frame and subwindow readback passed."
    )


if __name__ == "__main__":
    main()
