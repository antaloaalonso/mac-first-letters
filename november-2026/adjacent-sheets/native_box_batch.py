"""Read a collection of sparse CT boxes, coalescing shared voxel requests within each Zarr chunk."""

from collections import defaultdict
import itertools
import numpy as np


def read_boxes(sampler, boxes):
    # Bounds are half-open ZYX at the selected pyramid level. No padding is implicit.
    output = []
    jobs = defaultdict(list)
    for i, (lo, hi) in enumerate(boxes):
        lo, hi = np.asarray(lo, "i8"), np.asarray(hi, "i8")
        if (
            lo.shape != (3,)
            or hi.shape != (3,)
            or np.any(lo < 0)
            or np.any(hi > sampler.shape)
            or np.any(hi <= lo)
        ):
            raise ValueError("Each box must be a non-empty, in-array ZYX region")
        output.append(np.empty(tuple(hi - lo), sampler.dtype))
        for cell in itertools.product(
            *(
                range(int(start), int(end) + 1)
                for start, end in zip(lo // sampler.ch, (hi - 1) // sampler.ch)
            )
        ):
            origin = np.asarray(cell) * sampler.ch
            a = np.maximum(origin, lo)
            b = np.minimum(origin + sampler.ch, hi)
            local = tuple(slice(int(l), int(r)) for l, r in zip(a - origin, b - origin))
            dest = tuple(slice(int(l), int(r)) for l, r in zip(a - lo, b - lo))
            jobs[int(np.ravel_multi_index(cell, sampler.grid))].append((i, local, dest))

    def read(job):
        cell, parts = job
        idx = []
        for _, sl, _ in parts:
            z, y, x = np.ogrid[sl]
            idx.append((((z * sampler.ch[1]) + y) * sampler.ch[2] + x).ravel())
        indices, inverse = np.unique(np.concatenate(idx), return_inverse=True)
        vals, traffic = sampler.chunk_values((cell, indices))
        start = 0
        for (i, sl, dest), keys in zip(parts, idx):
            n = len(keys)
            output[i][dest] = vals[inverse[start : start + n]].reshape(
                tuple(a.stop - a.start for a in sl)
            )
            start += n
        return traffic

    for t in sampler.pool.map(read, jobs.items()):
        sampler.traffic.add(t)
    return output
