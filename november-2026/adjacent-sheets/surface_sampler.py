"""Sample arbitrary points and surface-normal profiles from a remote Zarr v2 CT array."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import itertools, json, threading, time
import os
from tempfile import NamedTemporaryFile
from pathlib import Path
import numpy as np
import requests
from numcodecs import get_codec


@dataclass
class Traffic:
    chunks: int = 0
    requests: int = 0
    payload_bytes: int = 0
    requested_voxels: int = 0
    missing_chunks: int = 0
    full_responses: int = 0
    partial_responses: int = 0

    def add(self, other):
        for key in vars(self):
            setattr(self, key, getattr(self, key) + getattr(other, key))


def byte_intervals(indices, itemsize, chunk_bytes, request_cost=65536, max_ranges=4):
    """Minimize transferred bytes plus a configurable request cost, subject to a range-count cap.

    The caller supplies sorted unique flat indices. Splitting a gap is beneficial exactly
    when the skipped bytes exceed one extra request's cost, so split the largest such gaps.
    End offsets in the result are exclusive.
    """
    if max_ranges < 1 or request_cost < 0:
        raise ValueError("Use a positive range limit and nonnegative request cost")
    if len(indices) == 0:
        return []
    starts = indices.astype("i8", copy=False) * itemsize
    if (
        starts[0] < 0
        or starts[-1] + itemsize > chunk_bytes
        or np.any(starts[1:] <= starts[:-1])
    ):
        raise ValueError("Expected sorted, distinct, in-chunk offsets")
    gaps = np.diff(starts) - itemsize
    cuts = np.flatnonzero(gaps > request_cost)
    if len(cuts) > max_ranges - 1:
        cuts = cuts[np.argsort(-gaps[cuts], kind="stable")[: max_ranges - 1]]
    cuts = np.sort(cuts) + 1
    groups = np.split(starts, cuts)
    return [(int(g[0]), int(g[-1]) + itemsize) for g in groups]


class Sampler:
    """Trilinear CT sampling in array-level XYZ coordinates. The array on disk is ordered ZYX."""

    def __init__(
        self, url, *, workers=8, mode="adaptive", request_cost=65536, max_ranges=4
    ):
        if (
            mode not in {"adaptive", "full"}
            or workers < 1
            or max_ranges < 1
            or request_cost < 0
        ):
            raise ValueError("Invalid sampling settings")
        self.url = url.rstrip("/") + "/"
        r = requests.get(self.url + ".zarray", timeout=(10, 45))
        r.raise_for_status()
        m = r.json()
        if (
            m.get("zarr_format") != 2
            or len(m["shape"]) != 3
            or m["order"] != "C"
            or m.get("filters")
        ):
            raise ValueError(
                "A C-order 3D Zarr v2 array without additional filters is required"
            )
        self.dtype = np.dtype(m["dtype"])
        if self.dtype.kind not in "uif" or self.dtype.itemsize > 8:
            raise ValueError("Expected scalar numeric CT")
        self.shape = np.asarray(m["shape"], dtype=np.int64)
        self.ch = np.asarray(m["chunks"], dtype=np.int64)
        self.grid = (self.shape + self.ch - 1) // self.ch
        self.bytes = int(self.ch.prod()) * self.dtype.itemsize
        self.sep = m.get("dimension_separator", ".")
        self.compressor = m.get("compressor")
        self.fill = m.get("fill_value", 0) or 0
        if isinstance(self.fill, str):
            self.fill = float(self.fill)
        self.request_cost = request_cost
        self.max_ranges = max_ranges
        self.mode = mode
        self.traffic = Traffic()
        self.local = threading.local()
        self.pool = ThreadPoolExecutor(workers)
        self.sessions = []
        self.lock = threading.Lock()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pool.shutdown(wait=True)
        for s in self.sessions:
            s.close()

    def get(self, url, span, traffic):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            with self.lock:
                self.sessions.append(self.local.session)
        headers = {"Accept-Encoding": "identity"}
        if span is not None:
            headers["Range"] = f"bytes={span[0]}-{span[1] - 1}"
        for attempt in range(4):
            traffic.requests += 1
            try:
                r = self.local.session.get(url, headers=headers, timeout=(12, 70))
                traffic.payload_bytes += len(r.content)
                if r.status_code == 404:
                    return None, False
                r.raise_for_status()
                if r.status_code == 206:
                    if (
                        span is None
                        or len(r.content) != span[1] - span[0]
                        or r.headers.get("Content-Range", "")
                        != f"bytes {span[0]}-{span[1] - 1}/{self.bytes}"
                    ):
                        raise OSError("Invalid partial chunk response")
                    traffic.partial_responses += 1
                    return r.content, True
                if r.status_code != 200:
                    raise OSError(f"Unexpected chunk response {r.status_code}")
                traffic.full_responses += 1
                return r.content, False
            except (requests.RequestException, OSError):
                if attempt == 3:
                    raise
                time.sleep(0.3 * 2**attempt)

    def chunk_values(self, job):
        code, indices = job
        cell = np.unravel_index(code, tuple(self.grid))
        url = self.url + self.sep.join(str(i) for i in cell)
        traffic = Traffic(chunks=1, requested_voxels=len(indices))
        values = np.empty(len(indices), self.dtype)
        spans = (
            [None]
            if self.mode == "full" or self.compressor
            else byte_intervals(
                indices,
                self.dtype.itemsize,
                self.bytes,
                self.request_cost,
                self.max_ranges,
            )
        )
        for span in spans:
            if span == (0, self.bytes):
                span = None
            payload, partial = self.get(url, span, traffic)
            if payload is None:
                values.fill(self.fill)
                traffic.missing_chunks = 1
                break
            if not partial:
                raw = (
                    get_codec(self.compressor).decode(payload)
                    if self.compressor
                    else payload
                )
                if len(raw) != self.bytes:
                    raise OSError("Unexpected decoded chunk size")
                values[:] = np.frombuffer(raw, dtype=self.dtype)[indices]
                break
            lo, hi = span
            start, end = np.searchsorted(
                indices, [lo // self.dtype.itemsize, hi // self.dtype.itemsize]
            )
            values[start:end] = np.frombuffer(payload, dtype=self.dtype)[
                indices[start:end] - lo // self.dtype.itemsize
            ]
        return values, traffic

    def gather(self, xyz, *, outside=0.0):
        xyz = np.asarray(xyz, dtype=np.float64)
        if xyz.shape[-1:] != (3,):
            raise ValueError("The last axis must contain XYZ coordinates")
        out = np.full(xyz.shape[:-1], outside, dtype=np.float64)
        q = xyz.reshape(-1, 3)[:, ::-1]
        good = np.isfinite(q).all(1) & (q >= 0).all(1) & (q <= self.shape - 1).all(1)
        if not good.any():
            return out
        pos = q[good]
        base = np.floor(pos).astype(np.int64)
        frac = pos - base
        # Group all interpolation corners by chunk and byte location. Coalesce duplicate voxel reads across rays.
        keys = []
        weights = []
        nodes = []
        for off in itertools.product((0, 1), repeat=3):
            d = np.array(off)
            weight = np.prod(np.where(d, frac, 1 - frac), axis=1)
            nonzero = np.flatnonzero(weight > 0)
            if not len(nonzero):
                continue
            c = np.minimum(base[nonzero] + d, self.shape - 1)
            block = np.ravel_multi_index((c // self.ch).T, tuple(self.grid))
            voxel = np.ravel_multi_index((c % self.ch).T, tuple(self.ch))
            keys.append(block * self.ch.prod() + voxel)
            weights.append(weight[nonzero])
            nodes.append(nonzero)
        order, inverse = np.unique(np.concatenate(keys), return_inverse=True)
        codes = order // self.ch.prod()
        div = np.r_[0, np.flatnonzero(np.diff(codes)) + 1, len(order)]
        jobs = [
            (int(codes[l]), order[l:r] % self.ch.prod())
            for l, r in zip(div[:-1], div[1:])
        ]
        samples = np.empty(len(order), self.dtype)
        for l, r, (v, traffic) in zip(
            div[:-1], div[1:], self.pool.map(self.chunk_values, jobs)
        ):
            samples[l:r] = v
            self.traffic.add(traffic)
        out.ravel()[good] = np.bincount(
            np.concatenate(nodes),
            weights=np.concatenate(weights) * samples[inverse],
            minlength=len(pos),
        )
        return out


def read_chart(path):
    import tifffile

    g = np.stack(
        [tifffile.imread(Path(path) / (s + ".tif")) for s in "xyz"], -1
    ).astype("d")
    if g.ndim != 3 or min(g.shape[:2]) < 3:
        raise ValueError(
            "Supply 2D tifxyz maps with at least three vertices on each axis"
        )
    m = np.isfinite(g).all(-1) & (g >= 0).all(-1) & (g != 0).any(-1)
    return g, m


def profile_chart(
    sampler, grid, valid, offsets_um, pitch_um, level, *, stride=1, batch=40000
):
    """Sample at supplied mesh vertices. A profile requires a complete 3 × 3 neighborhood for its physical normal."""
    from scipy.ndimage import binary_erosion

    pitch = np.asarray(pitch_um, "d")
    if (
        pitch.size not in (1, 3)
        or not np.isfinite(pitch).all()
        or (pitch <= 0).any()
        or level < 0
        or stride < 1
    ):
        raise ValueError("Invalid voxel pitch, level, or chart stride")
    physical = grid * pitch
    n = np.cross(np.gradient(physical, axis=1), np.gradient(physical, axis=0))
    mag = np.linalg.norm(n, axis=-1)
    m = binary_erosion(valid, np.ones((3, 3), bool)) & (mag > 1e-6)
    n /= np.maximum(1e-12, mag)[..., None]
    g = grid[::stride, ::stride]
    n = n[::stride, ::stride]
    m = m[::stride, ::stride]
    offsets = np.asarray(offsets_um, "d")
    if not len(offsets) or not np.isfinite(offsets).all() or batch < len(offsets):
        raise ValueError("Invalid depth vector or batch size")
    y, x = np.where(m)
    values = np.zeros((len(offsets), *m.shape), sampler.dtype)
    supported = np.zeros(values.shape, bool)
    step = batch // len(offsets)
    for start in range(0, len(y), step):
        s = (y[start : start + step], x[start : start + step])
        xyz = g[s][None] + offsets[:, None, None] * n[s][None] / pitch
        points = (xyz + 0.5) / (2**level) - 0.5
        result = sampler.gather(points)
        inside = ((points >= 0) & (points <= sampler.shape[::-1] - 1)).all(-1)
        if sampler.dtype.kind in "iu":
            result = np.rint(result)
        values[:, s[0], s[1]] = result.astype(sampler.dtype)
        supported[:, s[0], s[1]] = inside
    return values, supported


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mesh", type=Path)
    cli.add_argument(
        "volume", help="Public Zarr v2 volume URL; the numeric level is appended"
    )
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--voxel-um",
        type=float,
        nargs="+",
        required=True,
        help="One isotropic or three level-zero pitches in XYZ order",
    )
    cli.add_argument("--offsets-um", type=float, nargs="+", required=True)
    cli.add_argument("--level", type=int, default=0)
    cli.add_argument("--stride", type=int, default=1)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--max-ranges", type=int, default=4)
    cli.add_argument(
        "--request-cost",
        type=int,
        default=65536,
        help="Per-request cost in equivalent bytes",
    )
    cli.add_argument("--mode", choices=["adaptive", "full"], default="adaptive")
    a = cli.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    grid, valid = read_chart(a.mesh)
    with Sampler(
        a.volume.rstrip("/") + "/" + str(a.level),
        workers=a.workers,
        mode=a.mode,
        request_cost=a.request_cost,
        max_ranges=a.max_ranges,
    ) as sampler:
        data, support = profile_chart(
            sampler, grid, valid, a.offsets_um, a.voxel_um, a.level, stride=a.stride
        )
        stats = asdict(sampler.traffic)
    # Publish the finished file atomically and preserve any already-existing output.
    tmp = None
    try:
        with NamedTemporaryFile(dir=a.output.parent, delete=False) as f:
            tmp = Path(f.name)
            np.savez_compressed(
                f,
                ct=data,
                valid=support,
                offsets_um=np.asarray(a.offsets_um),
                source=a.volume,
                level=a.level,
                voxel_um=a.voxel_um,
                mesh=str(a.mesh),
                stride=a.stride,
                traffic_json=json.dumps(stats),
            )
        os.link(tmp, a.output)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
