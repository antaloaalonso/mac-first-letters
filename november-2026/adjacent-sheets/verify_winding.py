"""Check winding attribution on real CT profiles and on ambiguous crossing geometries."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from assign_winding import match_crossings, run

ROOT = Path(__file__).resolve().parent


def main():
    with TemporaryDirectory() as work:
        output = Path(work) / 'assigned.npz'
        result = run(ROOT / 'examples/winding-paris4/case.json', output)
        mark = result['fixed_mark']
        assert mark == dict(total=1100, material=511, assigned=277,
                            winding_counts={'12':5, '13':259, '14':13})
        with np.load(output) as saved:
            assert len(saved['winding']) == 3500
            assert np.all(saved['winding'][saved['votes'] < 4] == -1)
    # A competing unlabelled triangle or a second nearby crossing of the same labelled turn
    # prevents a unique assignment. A fully missing ray stays unassigned.
    edges = np.zeros((4, 4, 2))
    edges[:, :, 1] = 30
    support = np.ones((4, 4), bool)
    ray = np.array([0, 0, 1, 1, 2, 2])
    distance = np.array([10., 75., 10., 14., 10., 17.])
    labels = np.array([13, 12, 13, -2, 13, 13])
    agreed = np.array([True, True, True, False, True, True])
    label, _, _ = match_crossings(edges, support, ray, distance, labels, agreed)
    np.testing.assert_array_equal(label, [13, -1, -1, -1])
    print("Four independent acquisitions assign 277 of 1,100 marked rays to one winding. 259 map to W13. Unknown and competing crossings stay unresolved.")


if __name__ == '__main__':
    main()
