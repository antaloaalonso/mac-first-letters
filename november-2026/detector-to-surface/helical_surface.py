"""Reconstruct a local flattened papyrus surface from original BM18 helical detector exposures."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import RawIOBase
import json
from pathlib import Path
from tempfile import TemporaryFile
import threading

import cv2
import h5py
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from scipy import fft, ndimage
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
LOCAL = threading.local()


def http():
    if not hasattr(LOCAL, "session"):
        session = requests.Session()
        retry = Retry(
            total=4, backoff_factor=0.3, status_forcelist=[429, 500, 502, 503, 504]
        )
        session.mount("https://", HTTPAdapter(max_retries=retry))
        LOCAL.session = session
    return LOCAL.session


def read_range(url, start, end):
    with http().get(
        url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(15, 75)
    ) as reply:
        expected = f"bytes {start}-{end}/"
        if reply.status_code != 206 or not reply.headers.get(
            "Content-Range", ""
        ).startswith(expected):
            raise IOError(f"Unconfirmed byte range from {url}")
        data = reply.content
    if len(data) != end - start + 1:
        raise IOError("Short detector read")
    return data


class RemoteHeader(RawIOBase):
    """Seekable HDF5 file header. Detector images are read separately by explicit byte range."""

    def __init__(self, url):
        self.url = url
        reply = http().head(url, timeout=30)
        reply.raise_for_status()
        self.size = int(reply.headers["Content-Length"])
        self.position = 0
        self.blocks = {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def readinto(self, destination):
        target = memoryview(destination)
        n = min(len(target), max(0, self.size - self.position))
        done = 0
        while done < n:
            block, offset = divmod(self.position, 65536)
            if block not in self.blocks:
                lo = block * 65536
                self.blocks[block] = read_range(
                    self.url, lo, min(self.size, lo + 65536) - 1
                )
            source = self.blocks[block]
            take = min(n - done, len(source) - offset)
            target[done : done + take] = source[offset : offset + take]
            self.position += take
            done += take
        return n


class Detector:
    def __init__(self, case):
        self.case = case
        self.width, self.height = case["detector_wh"]

    def url(self, scan, shard):
        return self.case["detector_url"].format(scan=scan, shard=shard)

    @lru_cache(maxsize=512)
    def chunks(self, scan, shard):
        with h5py.File(RemoteHeader(self.url(scan, shard)), "r") as file:
            data = file[self.case["dataset"]]
            if data.chunks != (1, self.height, self.width) or data.dtype != np.dtype(
                "<u2"
            ):
                raise ValueError(
                    "Example expects one uncompressed little-endian 16-bit plane per HDF5 chunk"
                )
            table = [
                data.id.get_chunk_info_by_coord((j, 0, 0)) for j in range(data.shape[0])
            ]
            if any(c.size != 2 * self.width * self.height for c in table):
                raise ValueError("Unexpected detector chunk size")
            return [c.byte_offset for c in table]

    def rows(self, scan, frame, lo, hi):
        shard, j = divmod(int(frame), self.case["frames_per_file"])
        start = self.chunks(scan, shard)[j] + lo * 2 * self.width
        data = read_range(
            self.url(scan, shard), start, start + (hi - lo) * 2 * self.width - 1
        )
        return np.frombuffer(data, "<u2").reshape(hi - lo, self.width)

    def motors(self):
        with (
            TemporaryFile() as buffer,
            http().get(
                self.case["scan_metadata_url"], stream=True, timeout=90
            ) as reply,
        ):
            reply.raise_for_status()
            for data in reply.iter_content(1 << 20):
                buffer.write(data)
            buffer.seek(0)
            with h5py.File(buffer, "r") as file:
                angles = file["5.1/measurement/mrsrot"][:].astype("f")
                stage = file["5.1/instrument/positioners/mrsz"][:].astype("f")
        if len(angles) != len(stage):
            raise ValueError("Motor series disagree in length")
        return angles, stage

    def reference(self, scan):
        frames = self.case["reference_frames"]
        with ThreadPoolExecutor(3) as pool:
            parts = list(pool.map(lambda i: self.rows(scan, i, 0, self.height), frames))
        return np.median(parts, axis=0).astype("u2")


def coordinates(case, xyz, normals, depth):
    points = (
        xyz[None] + np.asarray(depth, dtype="f")[:, None, None, None] * normals[None]
    )
    shift = np.asarray(case["fine_xy_shift"], dtype="f")
    affine = cv2.invertAffineTransform(
        np.asarray(case["affine_level3_to_published"], dtype="d")
    )
    u = (points[..., :2] - shift + 0.5) / 8 - 0.5
    raw_xy = (
        u @ affine[:, :2].astype("f").T + affine[:, 2].astype("f") + 0.5
    ) * 8 - 0.5
    raw_xy -= np.asarray(case["coarse_center_xy"], dtype="f")
    shape = points.shape[:-1]
    x = raw_xy[..., 0].reshape(-1, shape[-1])
    y = raw_xy[..., 1].reshape(x.shape)
    z = (points[..., 2] - case["reference_native_z"]).reshape(x.shape)
    return x, y, z, shape


def filter_detector(raw, dark, flat_before, flat_after, time):
    dark = dark.astype("f")
    flat = flat_before.astype("f") * (1 - time) + flat_after.astype("f") * time
    attenuation = -np.log(
        np.clip((raw.astype("f") - dark) / np.maximum(1, flat - dark), 0.012, 1.55)
    )
    attenuation -= attenuation.mean(1, keepdims=True)
    radius = min(25, attenuation.shape[1] // 5)
    attenuation[:, :radius] *= np.linspace(0, 1, radius)
    attenuation[:, -radius:] *= np.linspace(1, 0, radius)
    width = fft.next_fast_len(attenuation.shape[1] * 2)
    f = fft.rfftfreq(width).astype("f")
    kernel = np.abs(f) * np.exp(-2 * np.pi**2 * 0.9**2 * f**2)
    return fft.irfft(
        fft.rfft(attenuation, width, axis=1) * kernel[None], width, axis=1
    )[:, : attenuation.shape[1]].copy()


def backproject_view(case, coords, strip, pose):
    x, y, z, shape = coords
    angle = np.deg2rad(np.float32(pose["angle_deg"]))
    r = -x * np.cos(angle) + y * np.sin(angle)
    delta = z - pose["stage_offset_vox"]
    v = ((case["detector_wh"][1] - 1) / 2 + delta - pose["row0"]).astype("f")
    u = (case["detector_axis"] + r - pose["col0"]).astype("f")
    signal = cv2.remap(strip, u, v, cv2.INTER_LINEAR)
    valid = (
        (np.abs(delta) <= case["half_turn_height_vox"])
        & (u >= 1)
        & (u < strip.shape[1] - 2)
        & (v >= 0)
        & (v < strip.shape[0] - 1)
    )
    weights = np.clip(0.5 + r / 80, 0, 1) * valid
    return (signal * weights).reshape(shape), weights.reshape(shape)


def cases():
    return json.loads((ROOT / "cases.json").read_text())


def mesh_geometry(directory, bounds, native_um, sample_um):
    import tifffile

    data = np.stack(
        [tifffile.imread(directory / (name + ".tif")) for name in "xyz"], axis=2
    ).astype("f")
    scale = np.asarray(
        json.loads((directory / "meta.json").read_text())["scale"], dtype="d"
    )
    if len(scale) != 2 or (scale <= 0).any() or sample_um <= 0:
        raise ValueError("Mesh and lateral sample spacing must be positive")
    height, width = data.shape[:2]
    left, top, right, bottom = bounds if bounds else (0, 0, width - 1, height - 1)
    if not (0 <= left < right <= width - 1 and 0 <= top < bottom <= height - 1):
        raise ValueError("Bounds must lie inside the original mesh coordinates")
    valid = np.isfinite(data).all(2) & (data > 0).all(2)
    if not valid.any():
        raise ValueError("No observed papyrus in the input mesh")
    filled = data[
        tuple(
            ndimage.distance_transform_edt(
                ~valid, return_distances=False, return_indices=True
            )
        )
    ]
    n = np.cross(np.gradient(filled, axis=1), np.gradient(filled, axis=0))
    n /= np.maximum(1e-7, np.linalg.norm(n, axis=2, keepdims=True))
    u = np.arange(left, right, sample_um * scale[0] / native_um, dtype="d").astype("f")
    v = np.arange(top, bottom, sample_um * scale[1] / native_um, dtype="d").astype("f")
    x, y = np.meshgrid(u, v)
    sample = lambda a: cv2.remap(a.astype("f"), x, y, cv2.INTER_LINEAR)
    normals = sample(n)
    normals /= np.maximum(1e-7, np.linalg.norm(normals, axis=2, keepdims=True))
    return sample(filled), normals, sample(ndimage.binary_erosion(valid)) > 0.995


def run(
    case_name,
    output,
    phases,
    geometry=None,
    mesh=None,
    bounds=None,
    sample_um=None,
    zarr_output=False,
):
    case = cases()[case_name]
    detector = Detector(case)
    lateral_um = (
        sample_um if sample_um is not None else case["lateral_example_pitch_um"]
    )
    if mesh is not None:
        xyz, normals, valid = mesh_geometry(
            mesh, bounds, case["native_pitch_um"], lateral_um
        )
    else:
        src = Path(geometry) if geometry else ROOT / case["geometry"]
        geom = np.load(src, allow_pickle=False)
        xyz, normals, valid = (
            geom["xyz"].astype("f"),
            geom["n"].astype("f"),
            geom["valid"].astype(bool),
        )
    if (
        xyz.ndim != 3
        or xyz.shape[-1] != 3
        or normals.shape != xyz.shape
        or valid.shape != xyz.shape[:2]
    ):
        raise ValueError(
            "Geometry needs aligned H×W×3 coordinates and normals, and an H×W mask"
        )
    magnitude = np.linalg.norm(normals, axis=2)
    valid &= (
        np.isfinite(xyz).all(2)
        & (xyz > 0).all(2)
        & np.isfinite(magnitude)
        & (magnitude > 0.99)
        & (magnitude < 1.01)
    )
    if not valid.any():
        raise ValueError("No valid native surface points with unit normals")
    if not valid.all():
        nearest = tuple(
            ndimage.distance_transform_edt(
                ~valid, return_distances=False, return_indices=True
            )
        )
        xyz = xyz[nearest]
        normals = normals[nearest]
    depth = np.arange(-12, 13, dtype="f")
    coords = coordinates(case, xyz, normals, depth)
    x, y, z, shape = coords
    angles, stage = detector.motors()
    middle = round(case["turn"] * case["views_per_turn"])
    dz = (stage - stage[middle]) / (case["native_pitch_um"] / 1000)
    half = case["half_turn_height_vox"]
    frame = np.flatnonzero((dz >= z.min() - half - 14) & (dz <= z.max() + half + 14))
    theta = np.deg2rad(angles[frame])
    extrema = np.stack(
        [
            -a * np.cos(theta) + b * np.sin(theta)
            for a in [x.min(), x.max()]
            for b in [y.min(), y.max()]
        ]
    )
    lo, hi = extrema.min(0), extrema.max(0)
    use = (
        (hi > -43)
        & (lo < detector.width - case["detector_axis"] - 24)
        & np.isin(frame % 32, phases)
    )
    frame, lo, hi = frame[use], lo[use], hi[use]
    if not len(frame):
        raise ValueError("No measured detector angles cover this case")
    dark, flat0, flat1 = [detector.reference(i) for i in [2, 3, 7]]
    output.mkdir(exist_ok=True, parents=True)
    signal = np.zeros((2, *shape), "f")
    weight = np.zeros_like(signal)
    used = 0
    class_lookup = {k: i % 2 for i, k in enumerate(sorted(phases))}
    mid = (detector.height - 1) / 2

    def fetch(i):
        j = int(frame[i])
        delta = float(dz[j])
        v0 = max(0, int(np.floor(mid + z.min() - delta)) - 1, round(mid - half) - 2)
        v1 = min(
            detector.height,
            int(np.ceil(mid + z.max() - delta)) + 2,
            round(mid + half) + 3,
        )
        l = max(0, int(np.floor(case["detector_axis"] + lo[i])) - 96)
        r = min(detector.width, int(np.ceil(case["detector_axis"] + hi[i])) + 97)
        if v0 >= v1 or r - l < 12:
            return None
        native = detector.rows(5, j, v0, v1)
        orig = slice(detector.width - r, detector.width - l)
        take = lambda a: a[v0:v1, orig][:, ::-1]
        strip = filter_detector(
            native[:, ::-1][:, l:r],
            take(dark),
            take(flat0),
            take(flat1),
            j / (len(stage) - 1),
        )
        pose = dict(angle_deg=float(angles[j]), stage_offset_vox=delta, row0=v0, col0=l)
        return j, strip, pose, native.nbytes

    with ThreadPoolExecutor(6) as pool:
        for first in range(0, len(frame), 12):
            for item in pool.map(fetch, range(first, min(first + 12, len(frame)))):
                if item is None:
                    continue
                j, strip, pose, size = item
                s, w = backproject_view(case, coords, strip, pose)
                split = class_lookup[j % 32] if len(phases) > 1 else (j // 32) % 2
                signal[split] += s
                weight[split] += w
                used += size
    total = weight.sum(0)
    splits = np.divide(
        signal,
        weight,
        out=np.full_like(signal, np.nan),
        where=(weight > 0) & valid[None, None],
    )
    full = np.divide(
        signal.sum(0),
        total,
        out=np.full_like(total, np.nan),
        where=(total > 0) & valid[None],
    )
    np.savez_compressed(
        output / "projection-surface.npz",
        reconstruction=full,
        angular_subsets=splits,
        weights=weight,
        depth_um=depth * case["native_pitch_um"],
        valid=valid,
    )
    if zarr_output:
        import zarr

        for name, stack in [
            ("combined", full),
            ("angular-a", splits[0]),
            ("angular-b", splits[1]),
        ]:
            group = zarr.open_group(output / (name + ".zarr"), mode="w", zarr_format=2)
            group.create_array("0", data=stack, chunks=(len(depth), 128, 128))
            group.attrs["multiscales"] = [
                dict(
                    version="0.4",
                    axes=[dict(name=a, type="space", unit="micrometer") for a in "zyx"],
                    datasets=[
                        dict(
                            path="0",
                            coordinateTransformations=[
                                dict(
                                    type="scale",
                                    scale=[
                                        case["native_pitch_um"],
                                        lateral_um,
                                        lateral_um,
                                    ],
                                ),
                                dict(
                                    type="translation",
                                    translation=[
                                        float(depth[0] * case["native_pitch_um"]),
                                        0,
                                        0,
                                    ],
                                ),
                            ],
                        )
                    ],
                )
            ]
    (output / "run.json").write_text(
        json.dumps(
            dict(
                case=case_name,
                detector_frames=len(frame),
                detector_bytes=used,
                phases=phases,
                source=case["scan_metadata_url"],
                input_positions=int(valid.sum()),
                positions_with_measured_depth_stack=int(
                    (valid & (total > 0).all(0)).sum()
                ),
                positions_with_both_angular_subsets=int(
                    (valid & (weight > 0).all((0, 1))).sum()
                ),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["125", "306B", "306B-TO"])
    parser.add_argument("output", type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--geometry", type=Path)
    inputs.add_argument(
        "--mesh",
        type=Path,
        help="Standard tifxyz directory in the source scan's native coordinates",
    )
    parser.add_argument(
        "--bounds",
        type=float,
        nargs=4,
        metavar=("U0", "V0", "U1", "V1"),
        help="Half-open rectangle in full-resolution mesh coordinates",
    )
    parser.add_argument("--xy-um", type=float, help="Lateral sampling in micrometres")
    parser.add_argument(
        "--zarr",
        action="store_true",
        help="Also write OME-Zarr stacks for the combined and disjoint views",
    )
    parser.add_argument(
        "--phases", default="0", help="Comma-separated angle classes 0–31, or all"
    )
    args = parser.parse_args()
    phases = (
        list(range(32))
        if args.phases == "all"
        else sorted(set(map(int, args.phases.split(","))))
    )
    if not phases or any(x < 0 or x > 31 for x in phases):
        parser.error("Use phase numbers 0 through 31")
    if args.bounds and not args.mesh:
        parser.error("--bounds requires --mesh")
    run(
        args.case,
        args.output,
        phases,
        args.geometry,
        args.mesh,
        args.bounds,
        args.xy_um,
        args.zarr,
    )
