"""Continue an adjacent papyrus lamina from measured gaps in two co-registered acquisitions.

Input CT and recto-probability profiles must already sample the same physical rays.
Geometry uses native XYZ voxels. Depth and normal offsets are in micrometres.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import tifffile
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components


def material_intervals(profile, depth_um, fraction):
    T = depth_um
    DT = float(T[1] - T[0])
    smooth = ndimage.gaussian_filter1d(profile.astype("f"), 1.25, axis=2)
    a, b = np.percentile(smooth, [10, 88], axis=2)
    span = b - a
    scaled = (smooth - a[..., None]) / np.maximum(1, span)[..., None]
    dense = ndimage.binary_closing(
        scaled > fraction, structure=np.ones((1, 1, 3), bool)
    )
    res = np.full((3, *a.shape, 2), np.nan, "f")
    for y, x in zip(*np.where(span > 17)):
        v = dense[y, x]
        ed = np.diff(np.r_[False, v, False].astype("i1"))
        l, r = np.where(ed == 1)[0], np.where(ed == -1)[0] - 1
        usable = (
            (l > 2)
            & (r < len(T) - 3)
            & ((r - l + 1) * DT >= 22)
            & ((r - l + 1) * DT <= 230)
        )
        l, r = l[usable], r[usable]
        dist = np.maximum(0, np.maximum(T[l], -T[r]))
        parents = np.where(dist < 27)[0]
        if len(parents) != 1:
            continue
        j = parents[0]
        res[1, y, x] = [T[l[j]] - DT / 2, T[r[j]] + DT / 2]
        for direction in [-1, 1]:
            i = j + direction
            if not 0 <= i < len(l):
                continue
            # Break if other material sits in the gap. Short holes within one thick sheet do not count.
            low, high = (r[i], l[j]) if direction < 0 else (r[j], l[i])
            valley = scaled[y, x, low : high + 1] < 0.28
            q = np.diff(np.r_[False, valley, False].astype("i1"))
            lengths = np.where(q == -1)[0] - np.where(q == 1)[0]
            if (
                max(lengths, default=0) * DT < 27
                or np.count_nonzero(dense[y, x, low + 1 : high]) > 2
            ):
                continue
            if abs(np.mean(T[[l[i], r[i]]])) > 595:
                continue
            res[1 + direction, y, x] = [T[l[i]] - DT / 2, T[r[i]] + DT / 2]
    return res


def depth_components(mask, delta):
    h, w = mask.shape
    ids = np.arange(h * w).reshape(h, w)
    links = []
    for ax in [0, 1]:
        a, b = (
            (np.s_[:-1, :], np.s_[1:, :]) if ax == 0 else (np.s_[:, :-1], np.s_[:, 1:])
        )
        m = mask[a] & mask[b] & (np.abs(delta[a] - delta[b]) < 52)
        links.append((ids[a][m], ids[b][m]))
    i, j = (np.concatenate(k) for k in zip(*links))
    n = h * w
    adj = sparse.coo_matrix((np.ones(len(i), "u1"), (i, j)), shape=(n, n))
    _, z = connected_components(adj, directed=False)
    z = z.reshape(h, w) + 1
    z[~mask] = 0
    return z


def follow_peaks(m7, depth_um, edges, train, direction):
    T = depth_um
    field = ndimage.gaussian_filter1d(m7.astype("f"), 1.3, axis=2)
    depth = T[None, None, :]
    sign = direction * depth
    valid = (sign >= 70) & (sign <= 525)
    within = (
        (depth >= edges[..., 0, None] - 9) & (depth <= edges[..., 1, None] + 9) & valid
    )
    local = np.where(within, field, -1)
    anchor = local.argmax(2)
    good = train & (local.max(2) > 50)
    if not good.any():
        return np.zeros(train.shape, dtype="f"), good.copy(), good
    # Ignore individual ambiguous edge peaks near interleaved layers when fitting the surrounding sheet.
    bootstrap = ndimage.distance_transform_edt(
        ~good, return_distances=False, return_indices=True
    )
    seed = T[anchor][tuple(bootstrap)]
    seed = ndimage.median_filter(seed, size=5)
    good &= abs(T[anchor] - seed) < 50

    def smooth(x, m, sigma):
        w = ndimage.gaussian_filter(m.astype("f"), sigma)
        s = ndimage.gaussian_filter(np.where(m, x, 0).astype("f"), sigma)
        return s / np.maximum(w, 0.00001), w

    prior, weight = smooth(T[anchor], good, 5)
    near = ndimage.distance_transform_edt(~good)
    supported = (weight > 0.017) & (near < 17)
    peaks = field == ndimage.maximum_filter1d(field, 7, axis=2)
    picked = None
    for it in range(5):
        distance = np.abs(depth - prior[..., None])
        ok = valid & peaks & (distance < 78) & (field >= 35)
        quality = np.where(ok, field / 255 - 0.0095 * distance, -10.0)
        index = quality.argmax(2)
        picked = T[index]
        meas = supported & (quality.max(2) > -0.12)
        if it < 4:
            close = meas & (abs(picked - prior) < 36)
            guide, w = smooth(picked, close, 2.2)
            prior = np.where(w > 0.14, 0.6 * guide + 0.4 * prior, prior)
            prior = np.where(good, 0.20 * prior + 0.80 * T[anchor], prior)
    return picked, meas, good


def fit_inside_material(field, surface_volume, depth_um, interval, measured):
    """Correct a recto estimate when a separable CT interval contradicts its depth."""
    lower, upper = interval[..., 0], interval[..., 1]
    outside = np.maximum(0, np.maximum(lower - field, field - upper))
    repair = measured & np.isfinite(lower) & (upper > lower) & (outside > 9.362)
    smoothed = ndimage.gaussian_filter1d(surface_volume.astype("f"), 1.3, axis=2)
    inside = (depth_um >= lower[..., None]) & (depth_um <= upper[..., None])
    peaks = smoothed == ndimage.maximum_filter1d(smoothed, 7, axis=2)
    scores = np.where(inside & peaks, smoothed, -1)
    strongest = depth_um[scores.argmax(2)]
    recovered = np.where(scores.max(2) >= 35, strongest, 0.5 * (lower + upper))
    return np.where(repair, recovered, field), repair


def reconstruct(z, direction, constrain_to_material=False):
    depth = np.asarray(z["depth_um"], dtype="f")
    valid = np.asarray(z["valid"], dtype=bool)
    if (
        depth.ndim != 1
        or len(depth) < 12
        or not np.allclose(np.diff(depth), np.diff(depth)[0], rtol=1e-4)
        or np.diff(depth)[0] <= 0
        or depth[0] >= 0
        or depth[-1] <= 0
    ):
        raise ValueError(
            "Use an equally spaced increasing physical depth axis spanning zero"
        )
    if not np.isclose(np.diff(depth)[0], 4.681, atol=0.02):
        raise ValueError(
            "This calibrated protocol uses 4.681 micrometre depth sampling"
        )
    key = 0 if direction == -1 else 2
    intervals = {}
    for side in ["listed", "fine"]:
        ct = np.asarray(z[side + "_ct"])
        m7 = np.asarray(z[side + "_surface"])
        if ct.shape != (*valid.shape, len(depth)) or m7.shape != ct.shape:
            raise ValueError(
                "The four profile arrays must share a lateral and depth grid"
            )
        intervals[side] = material_intervals(ct, depth, 0.46)
    la, fa = intervals["listed"], intervals["fine"]
    seed = (
        valid
        & (np.max(np.abs(la[1] - fa[1]), axis=2) <= 27)
        & (np.max(np.abs(la[key] - fa[key]), axis=2) <= 23.5)
    )
    y, x = np.indices(valid.shape)
    origin = z["grid_origin_yx"] if "grid_origin_yx" in z else [0, 0]
    hold = (((y + origin[0]) // 16 + 2 * ((x + origin[1]) // 16)) % 4) == 0
    picks = {}
    measured = {}
    for side in ["listed", "fine"]:
        picks[side], measured[side], _ = follow_peaks(
            z[side + "_surface"], depth, intervals[side][key], seed & ~hold, direction
        )
    changed = {}
    if constrain_to_material:
        for side in ["listed", "fine"]:
            picks[side], changed[side] = fit_inside_material(
                picks[side],
                z[side + "_surface"],
                depth,
                intervals[side][key],
                measured[side],
            )
    joint = (
        valid
        & measured["listed"]
        & measured["fine"]
        & (abs(picks["listed"] - picks["fine"]) <= 23.5)
    )

    def outside(offset, edge):
        return np.maximum(0, np.maximum(edge[..., 0] - offset, offset - edge[..., 1]))

    el = outside(picks["listed"], la[key])
    ef = outside(picks["listed"], fa[key])
    primary = valid & measured["listed"] & (el <= 9.362)
    test = primary & hold & np.isfinite(ef)
    verified = primary & joint & (ef <= 20)
    labels = depth_components(joint, picks["listed"])
    summary = dict(
        material_constraint=bool(constrain_to_material),
        corrected_positions={side: int(mask.sum()) for side, mask in changed.items()},
        joint_candidates=int(joint.sum()),
        raw_verified=int(verified.sum()),
        heldout_primary_observable=int(test.sum()),
        heldout_primary_within_20um=int((test & (ef <= 20)).sum()),
        heldout_primary_missing_fine_interval=int(
            (primary & hold & ~np.isfinite(ef)).sum()
        ),
    )
    return dict(
        joint=joint,
        verified=verified,
        labels=labels,
        heldout=test,
        listed_um=picks["listed"],
        fine_um=picks["fine"],
    ), summary


def write_mesh(z, result, side, destination, measured_only):
    folder = destination / side
    folder.mkdir(parents=True, exist_ok=True)
    p = np.asarray(z[side + "_xyz"], dtype="f")
    n = np.asarray(z[side + "_normal_vox_per_um"], dtype="f")
    if p.shape != (*result["joint"].shape, 3) or n.shape != p.shape:
        raise ValueError("Specify native XYZ and voxels per micrometre for every ray")
    d = result[side + "_um"]
    q = p + n * d[..., None]
    use = result["verified" if measured_only else "joint"].copy()
    for ax in range(2):
        a, b = (
            (np.s_[:-1, :], np.s_[1:, :]) if ax == 0 else (np.s_[:, :-1], np.s_[:, 1:])
        )
        jump = (abs(d[a] - d[b]) > 52) & use[a] & use[b]
        use[a] &= ~jump
        use[b] &= ~jump
    q[~use] = -1
    for i, axis in enumerate("xyz"):
        tifffile.imwrite(folder / (axis + ".tif"), q[..., i], compression="deflate")
    (folder / "meta.json").write_text(
        json.dumps(
            dict(type="seg", format="tifxyz", scale=z[side + "_mesh_scale"].tolist()),
            indent=2,
        )
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("profiles", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--side", choices=["minus", "plus"], default="minus")
    cli.add_argument(
        "--verified-only",
        action="store_true",
        help="Export only points also certified by independent raw material intervals.",
    )
    cli.add_argument(
        "--constrain-to-material",
        action="store_true",
        help="When a measured adjacent interval contradicts the estimated recto, move to a probability peak inside that interval, or its midpoint if none is visible.",
    )
    args = cli.parse_args()
    with np.load(args.profiles, allow_pickle=False) as z:
        result, summary = reconstruct(
            z, -1 if args.side == "minus" else 1, args.constrain_to_material
        )
        args.output.mkdir(parents=True, exist_ok=True)
        for side in ["listed", "fine"]:
            write_mesh(z, result, side, args.output, args.verified_only)
        np.savez_compressed(args.output / "support.npz", **result)
    (args.output / "measurements.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
