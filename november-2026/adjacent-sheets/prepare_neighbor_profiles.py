"""Prepare paired physical CT/recto profiles from two registered tifxyz meshes and native CT arrays."""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import tifffile
from scipy import ndimage

from native_box_batch import read_boxes
from surface_sampler import Sampler


def load_mesh(folder):
    axes = [tifffile.imread(folder / f"{axis}.tif") for axis in "xyz"]
    if len({a.shape for a in axes}) != 1 or axes[0].ndim != 2:
        raise ValueError(f"XYZ coordinate planes must share a 2D grid: {folder}")
    scale = np.asarray(
        json.loads((folder / "meta.json").read_text())["scale"], dtype="d"
    )
    if scale.shape != (2,) or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError(f"Invalid tifxyz XY scale in {folder}")
    return np.stack(axes, axis=-1).astype("f"), scale


def geometry(config, directory, window):
    listed, ls = load_mesh(directory / config["listed"]["mesh"])
    fine, fs = load_mesh(directory / config["fine"]["mesh"])
    if listed.shape != fine.shape:
        raise ValueError("The registered native meshes must use the same UV grid")
    matrix = np.asarray(config["listed_to_fine_xyz"], dtype="d")
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or abs(np.linalg.det(matrix[:3, :3])) < 1e-9
    ):
        raise ValueError("Specify a nonsingular listed-to-fine native XYZ affine")
    step = float(config["step_in_mesh_nodes"])
    pitch = float(config["listed"]["native_voxel_um"])
    if min(step, pitch) <= 0 or not np.isfinite([step, pitch]).all():
        raise ValueError(
            "Positive finite sampling and native voxel pitches are required"
        )
    h, w = map(int, config["shape_yx"])
    l, t, width, height = (0, 0, w, h) if window is None else window
    if min(l, t) < 0 or min(width, height) < 1 or l + width > w or t + height > h:
        raise ValueError("Window must lie inside the configured output grid")
    uv = np.asarray(config["origin_mesh_uv"], dtype="f")
    y, x = np.mgrid[t : t + height, l : l + width].astype("f")
    u, v = uv[0] + step * x, uv[1] + step * y
    remap = lambda a: cv2.remap(a.astype("f"), u, v, cv2.INTER_LINEAR)
    present = np.isfinite(listed).all(2) & (listed > 0).all(2)
    v0 = ndimage.binary_erosion(present)
    valid_fine = np.isfinite(fine).all(2) & (fine > 0).all(2)
    if not v0.any():
        raise ValueError("The primary mesh contains no interior tissue")
    nearest = ndimage.distance_transform_edt(
        ~v0, return_distances=False, return_indices=True
    )
    base = listed[tuple(nearest)]
    normals = np.cross(np.gradient(base, axis=1), np.gradient(base, axis=0))
    normals /= np.maximum(1e-7, np.linalg.norm(normals, axis=2, keepdims=True))
    n = remap(normals)
    length = np.linalg.norm(n, axis=2, keepdims=True)
    good = (remap(v0) > 0.999) & (remap(valid_fine) > 0.999) & (length[..., 0] > 1e-3)
    n /= np.maximum(1e-7, length)
    origin = np.asarray(config.get("grid_origin_yx", [0, 0]), dtype="i8")
    # Transfer displacement vectors with the actual affine. Recomputing a cross product
    # independently in a reflected secondary frame reverses physical depth.
    return dict(
        valid=good,
        depth_um=np.arange(-140, 141, dtype="f") * 4.681,
        grid_origin_yx=origin + [t, l],
        listed_xyz=remap(base),
        fine_xyz=remap(fine),
        listed_normal_vox_per_um=(n / pitch).astype("f"),
        fine_normal_vox_per_um=n @ matrix[:3, :3].T / pitch,
        listed_mesh_scale=ls / step,
        fine_mesh_scale=fs / step,
    )


def sample_volume(source, directory, points, normals, depth_um, valid, workers):
    # Array coordinates always refer to centers at the requested pyramid level.
    ratio = float(source["native_voxels_per_array_voxel"])
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("Invalid array/native scale")
    center = (points + 0.5) / ratio - 0.5
    direction = normals / ratio
    url = source["array"]
    network = url.startswith(("https://", "http://"))
    context = (
        Sampler(url, workers=workers, request_cost=16384, max_ranges=8)
        if network
        else nullcontext(np.load(directory / url, mmap_mode="r", allow_pickle=False))
    )
    result = np.zeros((*valid.shape, len(depth_um)), dtype="u1")
    with context as array:
        if len(array.shape) != 3 or array.dtype != np.dtype("u1"):
            raise ValueError("The calibrated readout expects a uint8 ZYX volume")
        a = center + direction * depth_um[0]
        b = center + direction * depth_um[-1]
        shape = np.asarray(array.shape[::-1])
        measured = (
            valid
            & (np.minimum(a, b) > 2).all(2)
            & (np.maximum(a, b) < shape - 3).all(2)
        )
        for y in range(0, len(valid), 24):
            boxes = []
            jobs = []
            for x in range(0, valid.shape[1], 24):
                sl = np.s_[y : y + 24, x : x + 24]
                use = measured[sl]
                if not use.any():
                    continue
                c = center[sl][use]
                n = direction[sl][use]
                ext = np.concatenate([a[sl][use], b[sl][use]])
                lo = np.floor(ext.min(0)).astype(int) - 2
                hi = np.ceil(ext.max(0)).astype(int) + 3
                boxes.append((lo[::-1], hi[::-1]))
                jobs.append((sl, use, c, n, lo))
            for i in range(0, len(boxes), 6):
                batch = boxes[i : i + 6]
                data = (
                    read_boxes(array, batch)
                    if network
                    else [
                        array[tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))]
                        for lo, hi in batch
                    ]
                )
                for volume, (sl, use, c, n, lo) in zip(data, jobs[i : i + 6]):
                    xyz = c[:, None] + n[:, None] * depth_um[None, :, None] - lo
                    result[sl][use] = ndimage.map_coordinates(
                        volume,
                        xyz[..., ::-1].transpose(2, 0, 1),
                        order=1,
                        prefilter=False,
                    )
    return result, measured


def prepare(config_file, output, window=None, workers=6):
    config = json.loads(config_file.read_text())
    directory = config_file.resolve().parent
    product = geometry(config, directory, window)
    geometry_valid = product["valid"].copy()
    for side in ["listed", "fine"]:
        for kind in ["ct", "surface"]:
            data, measured = sample_volume(
                config[side][kind],
                directory,
                product[side + "_xyz"],
                product[side + "_normal_vox_per_um"],
                product["depth_um"],
                geometry_valid,
                workers,
            )
            product[side + "_" + kind] = data
            product["valid"] &= measured
    if not product["valid"].any():
        raise ValueError("No jointly measurable profiles in the requested field")
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        file = Path(tmp) / "profiles.npz"
        np.savez_compressed(file, **product)
        os.replace(file, output)
    return dict(
        shape=list(product["valid"].shape),
        measurable=int(product["valid"].sum()),
        output=str(output),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--window",
        nargs=4,
        type=int,
        metavar=("LEFT", "TOP", "WIDTH", "HEIGHT"),
        help="Optional subwindow on the configured output grid",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    print(json.dumps(prepare(args.config, args.output, args.window, args.workers)))


if __name__ == "__main__":
    main()
