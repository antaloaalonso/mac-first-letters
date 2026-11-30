# Checking scroll ink against the original X-ray exposures

This package reconstructs a small surface directly from the original ESRF BM18 helical projections. It also reconstructs the surface separately from two disjoint sets of detector exposures. A proposed ink feature can then be tested with the same reader on each reconstruction. The examples use a newly examined site on PHerc. 125 and a published positive control on PHerc. 306B.

## Reproduce the measurements

Use Python 3.12 and install the dependencies in an isolated environment. The reconstruction runs on a CPU.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
python verify.py --live
```

The offline check uses fifteen real detector windows, the corresponding dark and flat measurements, and independent SciPy interpolation references. The live check fetches the relevant original HDF5 byte ranges from the public archive and compares the detector values exactly. Only the live check needs internet access.

To reconstruct one angular class of the included real surface and compare it to a separately saved research run, use the following commands.

```sh
python helical_surface.py 125 output-125 --phases 0
python verify.py --case 125 --phase-output output-125
python helical_surface.py 306B output-306B --phases 0
python verify.py --case 306B --phase-output output-306B
```

One angular class is a reproducibility test. For the full exposure count, supply `--phases all`. The full PHerc. 125 measurement transferred approximately 7.05 GB of transient detector rows. The detector stacks are processed in memory and discarded. The saved output contains the combined surface, the two angular subsets, their sample weights, signed depth coordinates in micrometres, and a geometry mask. Missing measurements are represented by NaN. The underlying detector files remain on the public server.

## Inputs and limits

The three entries in `cases.json` contain the exact public detector paths, beamline geometry, pixel spacing, helical stage anchor and fitted coordinate transformations. The included surfaces have XYZ coordinates in native CT voxel units, corresponding unit normals, and an observed position mask. To use another local surface in the same calibrated region, supply an NPZ with the same `xyz`, `n` and `valid` arrays through `--geometry`. The detector and pose are calibrated locally. A substantially different height, a different scroll, a surface outside the measured half-acquisition aperture, or a changed CT coordinate frame needs a new calibration. Inspect the two sample-weight arrays before interpreting any new surface.

The reconstruction corrects each exposure using the median of three real frames from each of the dark, initial flat and final flat series. It interpolates the two flat measurements in time, applies a ramp filter with a 0.9-pixel Gaussian, and samples the filtered exposure at the projected coordinates of each signed surface point. A helical height window selects a single turn per depth. A taper combines complementary angles near the rotation axis. The full run separates alternating frame phases into two groups. The groups share the specimen and calibration. Agreement tests a feature against different underlying measurements.

## Scientific results

| Example | Measurement | Result |
| --- | --- | --- |
| PHerc. 125 candidate | Fine CT texture on the flattened surface, disjoint angular subsets | Correlation 0.938 |
| PHerc. 125 candidate | Local ink-reader scores, disjoint angular subsets | Correlation 0.809 |
| PHerc. 306B published alpha–iota | Traced strokes versus nearby paper, locally rendered published CT | AUC 0.945 |
| PHerc. 306B published alpha–iota | Same test, direct full projection reconstruction | AUC 0.859 |
| PHerc. 306B published alpha–iota | Same test, disjoint angular groups | AUC 0.875 and 0.846 |

The PHerc. 125 image contains an unresolved mark. The PHerc. 306B control covers the central band of two previously read letters. The letter tracing is used to score ink predictions. The backprojection itself uses the detector metadata, CT geometry and measured X-rays. The code in this archive reproduces the physical surfaces. The ink figures and their numerical results are supplied separately from the neural model weights. [PHerc. 125 results](evidence/125-metrics.json) · [PHerc. 306B control results](evidence/306B-metrics.json) · [Source and licence information](SOURCES.md)

## Recompute the ink checks

The included `unmarked-ink.npz` files preserve the forward-order model scores. These quick checks compare the scores with the published tracing or calculate their disjoint-angle correlations.

```sh
python score_ink.py 125
python score_ink.py 306B
```

To rerun an ink model, start from the full reconstruction of the same case. The preparation step calibrates detector intensities using features of the listed CT. It keeps the two angular subsets distinct.

```sh
python prepare_ink_inputs.py 306B output-306B/projection-surface.npz inputs-306B.npz
python rerun_ink.py 306B inputs-306B.npz measured-scores.npz --device mps \
  --ahn-source PATH_TO_V8IN_LOADER --ahn-weights PATH_TO_HN4_S0_FINAL \
  --villa-source PATH_TO_VILLA/vesuvius/src --trace-weights PATH_TO_V3B_BEST_PTH
python score_ink.py 306B --predictions measured-scores.npz
```

For PHerc. 125, use `prepare_ink_inputs.py 125` with the corresponding files. Then supply `--studio-source` for the directory containing Studio’s `inference.py` and `--studio-weights` for its released safetensors checkpoint. The optional ink adapter needs PyTorch, tifffile, Zarr and the dependencies of the selected upstream reader. The physical reconstruction and offline checks use the smaller `requirements.txt` environment. [PHerc. 125 unmarked views](evidence/125-reader.jpg) · [PHerc. 306B positive control](evidence/306B-reader.jpg) · [Reader sources](SOURCES.md)

## Use the standard tifxyz and OME-Zarr formats

A cropped native tifxyz mesh for PHerc. 125 is included. This command reconstructs the same physical window through the standard mesh input and writes separate OME-Zarr volumes for the combined and two angular views.

```sh
python helical_surface.py 125 output-mesh --mesh examples/125/tifxyz \
  --bounds 2.625 2.625 25.125 15.625 --xy-um 18.724 --phases 0 --zarr
python verify.py --case 125 --phase-output output-mesh
```

Bounds are half-open and measured in the original mesh’s node coordinates. The native input supplies its normal direction through the ordering of the x, y and z coordinate planes. All three OME-Zarr arrays use signed depth as their first axis and micrometres for physical scaling. Their values are backprojected detector intensities. Use the grayscale preparation step for neural readers expecting uint8 CT. The cropped example reproduces all 18,720 corresponding positions of the original scientific input. [Coordinate and normal check](examples/125/tifxyz-check.json)

## A second published word held out from development

Case `306B-TO` covers the central stroke band of a different word, tau–omicron. The 16-class direct reconstruction scored AUC 0.947 against the published tracing. Its separate angular subsets scored 0.928 and 0.918, compared with 0.967 for the locally rendered listed CT. To reproduce this coverage, use `--phases 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30`. The same preparation and scoring commands accept `306B-TO`. [Withheld-word images](evidence/306B-TO-reader.jpg) · [Source measurements](evidence/306B-TO-metrics.json)
