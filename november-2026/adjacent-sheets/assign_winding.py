"""Assign sampled points to physical windings using bound material in independent CT scans and ray–triangle crossings."""
import argparse
import json
from pathlib import Path

import numpy as np

from continue_neighbor import material_intervals


def match_crossings(edges, supporting_scans, ray, distances, winding, agrees):
    """Compare all intersected triangles, including those with unknown or inconsistent winding labels."""
    n = edges.shape[1]
    if edges.shape != (*supporting_scans.shape, 2):
        raise ValueError("Each scan and ray needs both material boundaries.")
    if not all(a.shape == ray.shape for a in [distances, winding, agrees]):
        raise ValueError("Crossing arrays must have equal lengths.")
    if np.any((ray < 0) | (ray >= n)) or not np.isfinite(distances).all():
        raise ValueError("Invalid ray index or signed triangle depth.")
    best = np.full(n, np.inf)
    runner_up = np.full(n, np.inf)
    label = np.full(n, -1, dtype=int)
    if not len(ray):
        return label, best, runner_up
    lo, hi = edges[:, ray, 0], edges[:, ray, 1]
    missed_by = np.maximum(0, np.maximum(lo - distances, distances - hi))
    cost = np.max(np.where(supporting_scans[:, ray], missed_by, 0), axis=0)
    ordered = np.lexsort((cost, ray))
    rr = ray[ordered]
    first = np.flatnonzero(np.r_[True, rr[1:] != rr[:-1]])
    chosen = ordered[first]
    best[ray[chosen]] = cost[chosen]
    has_second = first + 1 < len(rr)
    second_indices = first[has_second] + 1
    same_ray = rr[second_indices] == rr[second_indices - 1]
    second = ordered[second_indices[same_ray]]
    runner_up[ray[second]] = cost[second]
    accepted = agrees[chosen] & (winding[chosen] >= 0) & (cost[chosen] <= 20)
    accepted &= runner_up[ray[chosen]] >= cost[chosen] + 28
    chosen = chosen[accepted]
    label[ray[chosen]] = winding[chosen].astype(int)
    return label, best, runner_up


def run(example, destination):
    example = Path(example)
    spec = json.loads(example.read_text())
    base = example.parent
    edges, observed = [], []
    depths = None
    for name in spec["acquisitions"]:
        with np.load(base / name["profiles"], allow_pickle=False) as z:
            p, v = z["values"], z["valid"]
            d = z["depth_um"] if "depth_um" in z else np.asarray(spec["depth_um"])
        if p.ndim != 2 or v.shape != p.shape or p.shape[1] != d.size:
            raise ValueError("Expected signed profiles and observation masks in ray, depth order.")
        if d.ndim != 1 or len(d) < 9 or d[1] <= d[0] or not np.allclose(np.diff(d), d[1]-d[0], atol=.001):
            raise ValueError("Depths must be evenly spaced and increase in micrometres.")
        if depths is not None and (depths.shape != d.shape or not np.allclose(depths, d, atol=.001)):
            raise ValueError("The profiles must share one physical depth grid.")
        depths = d
        e = material_intervals(p[:, None, :], d, .46)[1, :, 0]
        edges.append(e)
        observed.append(v.all(1) & np.isfinite(e).all(1) & (np.ptp(p.astype('f'), axis=1) > 22))
    if len(edges) < 2 or len({a['name'] for a in spec['acquisitions']}) != len(edges):
        raise ValueError("Provide at least two independently identified acquisitions.")
    edges = np.stack(edges)
    observed = np.stack(observed)
    matches = observed & observed[0] & (np.max(abs(edges - edges[0]), axis=2) <= 24)
    with np.load(base / spec["crossings"], allow_pickle=False) as z:
        ray, distance = z["ray"], z["delta_um"]
        label, best, other = match_crossings(edges, matches, ray, distance, z["winding"], z["agree"])
        marked = z["marked"].astype(bool)
    votes = matches.sum(0)
    label[votes < len(edges)] = -1
    report = {}
    for name, subset in [("fixed_mark", marked), ("surrounding_paper", ~marked)]:
        selected = subset & (votes == len(edges))
        unique = selected & (label >= 0)
        keys, counts = np.unique(label[unique], return_counts=True)
        report[name] = dict(total=int(subset.sum()), material=int(selected.sum()), assigned=int(unique.sum()),
                            winding_counts={str(int(k)):int(v) for k,v in zip(keys, counts)})
    np.savez_compressed(destination, winding=label, votes=votes, material_bounds_um=edges[0],
                        nearest_miss_um=best, alternative_miss_um=other)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path)
    parser.add_argument('output', type=Path, help="Destination .npz for named rays and material bounds")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != '.npz':
        parser.error("Supply a new .npz output path.")
    print(json.dumps(run(args.case, args.output), indent=2))
