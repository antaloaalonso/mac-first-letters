"""Rebuild the two legacy Diamond CT fixtures directly from the dataset provider."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import map_coordinates

from native_box_batch import read_boxes
from surface_sampler import Sampler

EXAMPLES = Path(__file__).resolve().parent / "examples"


def registered_rays(folder, points, normals):
    pose = json.loads((folder / "diamond-registration.json").read_text())
    matrix = np.asarray(pose["matrix"])
    residual = np.asarray(pose["coef"])
    origins = (points @ matrix[:3, :3].T + matrix[:3, 3]
               + (points - pose["center"]) * .0024 / 4 @ residual[1:] + residual[0])
    directions = normals @ (matrix[:3, :3].T + .0024 / 4 * residual[1:]) / 2.4
    return origins, directions


def surface_profiles(folder, reader):
    with np.load(folder / "geometry.npz") as geom:
        origins, normals = registered_rays(folder, geom["xyz"], geom["n"])
        mask = geom["valid"].copy()
    with np.load(folder / "April.npz") as measurements:
        depth = measurements["depth_um"]
    ends = np.stack([origins + normals * t for t in (depth[0], depth[-1])])
    mask &= (ends.min(0) > 2).all(2) & (ends.max(0) < reader.shape[::-1] - 4).all(2)
    ct = np.zeros((*mask.shape, len(depth)), dtype=np.uint8)
    for y in range(0, mask.shape[0], 9):
        tiles, boxes = [], []
        for x in range(0, mask.shape[1], 12):
            sl = np.s_[y:y+9, x:x+12]
            use = mask[sl]
            if not use.any():
                continue
            coords = origins[sl][use, None] + normals[sl][use, None] * depth[None, :, None]
            lo = np.floor(coords.min((0, 1))).astype(int) - 1
            hi = np.ceil(coords.max((0, 1))).astype(int) + 2
            tiles.append((sl, use, coords, lo))
            boxes.append((lo[::-1], hi[::-1]))
        for raw, (sl, use, coords, lo) in zip(read_boxes(reader, boxes), tiles):
            sampled = map_coordinates(raw, (coords-lo)[..., ::-1].reshape(-1, 3).T,
                                      order=1, prefilter=False)
            ct[sl][use] = sampled.reshape(use.sum(), len(depth))
    return dict(ct=ct, valid=mask, depth_um=depth)


def winding_profiles(folder, reader):
    with np.load(folder / "crossings.npz") as mesh:
        origins, normals = registered_rays(folder, mesh["xyz_um"].astype(float)/2.4,
                                          mesh["n"].astype(float))
    depth = np.asarray(json.loads((folder/"case.json").read_text())["depth_um"], dtype="f")
    coords = origins[:, None] + normals[:, None] * depth[None, :, None]
    valid = ((coords >= 1) & (coords < reader.shape[::-1]-2)).all(2)
    values = np.zeros(valid.shape, dtype=np.uint8)
    groups = np.floor(origins/48).astype(int)
    for ids in np.array_split(np.lexsort(groups.T), max(1, len(origins)//850)):
        observed = valid[ids]
        block = values[ids].copy()
        block[observed] = np.rint(reader.gather(coords[ids][observed])).clip(0,255)
        values[ids] = block
    return dict(values=values, valid=valid)


if __name__ == "__main__":
    for name, build in [("winding-paris4", winding_profiles), ("four-scan-paris4", surface_profiles)]:
        folder = EXAMPLES / name
        target = folder / "Diamond.npz"
        if target.exists():
            continue
        case = json.loads((folder / "case.json").read_text())
        source = next(a["source"] for a in case["acquisitions"] if a["name"] == "Diamond")
        with Sampler(source, workers=6) as reader, TemporaryDirectory(dir=folder) as tmp:
            result = build(folder, reader)
            draft = Path(tmp) / target.name
            np.savez_compressed(draft, **result)
            draft.replace(target)
        print(f"Reconstructed {target.relative_to(EXAMPLES)}", flush=True)
