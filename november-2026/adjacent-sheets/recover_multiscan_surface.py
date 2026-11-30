"""Locate a separated neighboring sheet in registered CT profiles and export its directly supported native boundaries."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from continue_neighbor import depth_components, material_intervals


def read_measurement(path, shape, depths=None):
    with np.load(path, allow_pickle=False) as data:
        ct = data["ct"]
        valid = data["valid"].astype(bool)
        z = data["depth_um"]
    if valid.shape != shape or ct.shape != (*shape, len(z)) or z.ndim != 1 or len(z) < 9:
        raise ValueError(f"Incompatible profile dimensions in {path}")
    steps = np.diff(z)
    if np.any(~np.isfinite(z)) or steps[0] <= 0 or not np.allclose(steps, steps[0], atol=0.001):
        raise ValueError(f"Expected evenly spaced increasing depths in {path}")
    if depths is not None and not np.allclose(z, depths, atol=0.001):
        raise ValueError(f"Acquisitions must use the same physical depths in {path}")
    if not np.issubdtype(ct.dtype, np.number):
        raise ValueError(f"CT samples must be numerical in {path}")
    quality = valid & np.all(np.isfinite(ct), axis=2) & (np.ptp(ct.astype('f'), axis=2) > 22)
    return material_intervals(ct, z, 0.46), quality, z


def connected_quads(valid, depth):
    labels = depth_components(valid, depth)
    a, b, c, d = labels[:-1, :-1], labels[:-1, 1:], labels[1:, 1:], labels[1:, :-1]
    cells = (a > 0) & (a == b) & (a == c) & (a == d)
    u, v, w, x = depth[:-1, :-1], depth[:-1, 1:], depth[1:, 1:], depth[1:, :-1]
    # A distant path around a folded region can join two vertices into one component
    # even when their shared local edge jumps to different material.
    largest_step = np.maximum.reduce([abs(u-v), abs(v-w), abs(w-x), abs(x-u)])
    return labels, cells & (largest_step < 52)


def write_triangles(path, xyz, cells, voxel_um):
    yy, xx = np.where(cells)
    corners = np.stack([np.ravel_multi_index((yy+dy, xx+dx), xyz.shape[:2])
                        for dy, dx in [(0,0), (0,1), (1,1), (1,0)]], axis=1)
    used, indices = np.unique(corners.ravel(), return_inverse=True)
    quads = indices.reshape(-1, 4)
    triangles = np.concatenate([quads[:, [0,1,2]], quads[:, [0,2,3]]], axis=0)
    faces = np.empty(len(triangles), dtype=[("count", "u1"), ("vertices", "<i4", (3,))])
    faces["count"] = 3
    faces["vertices"] = triangles
    header = ["ply", "format binary_little_endian 1.0",
              f"comment xyz in primary native voxels, {voxel_um:g} micrometres per voxel",
              f"element vertex {len(used)}", "property float x", "property float y", "property float z",
              f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header"]
    with path.open("wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        xyz.reshape(-1, 3)[used].astype("<f4").tofile(stream)
        faces.tofile(stream)


def mesh_area(xyz, valid, depth, voxel_um):
    labels, cells = connected_quads(valid, depth)
    a, b, c, d = xyz[:-1, :-1], xyz[:-1, 1:], xyz[1:, 1:], xyz[1:, :-1]
    areas = 0.5 * (voxel_um / 1000) ** 2 * (
        np.linalg.norm(np.cross(b - a, c - a), axis=2) + np.linalg.norm(np.cross(c - a, d - a), axis=2)
    )
    by_component = np.bincount(labels[:-1, :-1][cells], weights=areas[cells], minlength=1)
    return dict(points=int(valid.sum()), complete_area_mm2=float(by_component.sum()),
                largest_component_mm2=float(by_component.max()))


def recover(case_path, output, minimum=None):
    case_path = Path(case_path)
    base = case_path.parent
    spec = json.loads(case_path.read_text())
    measurements = spec["acquisitions"]
    names = [entry["name"] for entry in measurements]
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("Provide at least two uniquely identified independent acquisitions.")
    minimum = len(names) if minimum is None else minimum
    if not 2 <= minimum <= len(names):
        raise ValueError("Required acquisition count exceeds the available measurements.")
    voxel = float(spec["primary_voxel_um"])
    pitch = float(spec["parent_mesh_pitch_um"])
    if min(voxel, pitch) <= 0 or not np.isfinite([voxel, pitch]).all():
        raise ValueError("Physical sampling units must be finite and positive.")
    neighbor = {"inward": 2, "outward": 0}[spec["direction"]]
    with np.load(base / spec["geometry"], allow_pickle=False) as geom:
        xyz, normal, parent = geom["xyz"], geom["n"], geom["valid"].astype(bool)
    if xyz.shape != (*parent.shape, 3) or normal.shape != xyz.shape or min(parent.shape) < 2:
        raise ValueError("Supply equally shaped xyz and unit-direction fields on a 2D parent mesh.")
    length = np.linalg.norm(normal, axis=2)
    if not np.all(np.isfinite(xyz[parent])) or not np.allclose(length[parent], 1, atol=.02):
        raise ValueError("Measured parent geometry must contain finite coordinates and unit physical directions.")
    first, quality, depth = read_measurement(base / measurements[0]["profiles"], parent.shape)
    primary = parent & quality & np.isfinite(first[neighbor]).all(2)
    support = [primary]
    observable = [parent & quality & np.isfinite(first[1]).all(2)]
    for entry in measurements[1:]:
        edges, measured, _ = read_measurement(base / entry["profiles"], parent.shape, depth)
        parent_seen = parent & measured & np.isfinite(edges[1]).all(2)
        parent_error = np.max(np.abs(edges[1] - first[1]), axis=2)
        neighbor_error = np.max(np.abs(edges[neighbor] - first[neighbor]), axis=2)
        support.append(primary & parent_seen & (parent_error <= 27) & (neighbor_error <= 24))
        observable.append(parent_seen)
    votes = np.count_nonzero(support, axis=0)
    chosen = primary & (votes >= minimum)
    middle = first[neighbor].mean(axis=2)
    midpoint_xyz = xyz + normal * np.nan_to_num(middle)[..., None] / voxel
    all_prior = np.logical_and.reduce(support[:-1])
    results = dict(primary=names[0], acquisitions=names, required=minimum,
                   per_acquisition_support={name:int(mask.sum()) for name, mask in zip(names, support)},
                   all_before_last=mesh_area(midpoint_xyz, all_prior, middle, voxel),
                   last_observable_on_prior=int((all_prior & observable[-1]).sum()),
                   all_acquisitions=mesh_area(midpoint_xyz, np.logical_and.reduce(support), middle, voxel),
                   exported=mesh_area(midpoint_xyz, chosen, middle, voxel))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Output path already exists: {output}")
    with TemporaryDirectory(dir=output.parent) as td:
        temporary = Path(td) / "surface"
        temporary.mkdir()
        components, quads = connected_quads(chosen, middle)
        for side, index in [("lower-depth", 0), ("higher-depth", 1)]:
            folder = temporary / side
            folder.mkdir()
            face = xyz + normal * np.nan_to_num(first[neighbor, :, :, index])[..., None] / voxel
            for axis, letter in enumerate("xyz"):
                tifffile.imwrite(folder / (letter+".tif"), np.where(chosen, face[..., axis], -1).astype("f"), compression="deflate")
            write_triangles(folder / "surface.ply", face, quads, voxel)
            meta = dict(type="seg", format="tifxyz", scale=[voxel / pitch] * 2,
                        native_primary=names[0], depth_boundary=side, direction=spec["direction"])
            (folder / "meta.json").write_text(json.dumps(meta, indent=2))
        np.savez_compressed(temporary / "support.npz", votes=votes.astype(np.min_scalar_type(len(names))),
                            directly_measured=chosen, supported_by_scan=np.stack(support),
                            depth_component=components, connected_quads=quads)
        (temporary / "measurements.json").write_text(json.dumps(results, indent=2))
        temporary.rename(output)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--min-scans", type=int, help="Number of supporting scans including the primary. Default is all scans.")
    args = parser.parse_args()
    print(json.dumps(recover(args.case, args.output, args.min_scans), indent=2))
