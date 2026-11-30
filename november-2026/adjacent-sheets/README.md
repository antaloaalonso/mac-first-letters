# Follow adjacent papyrus through two CT acquisitions

This CPU tool starts from a registered tifxyz mesh in each acquisition of the same scroll. It looks along matched physical rays for a separate piece of papyrus, follows the recto-surface predictions beyond the clear air gaps, and exports a new tifxyz mesh in each scan’s native coordinates. It also exports a mask of positions where both raw scans resolve the actual material boundaries. The two outputs let an ink detector use the wider surface while a reader inspects the evidence for the location of a particular stroke.

## Run the PHerc. 1203 example

Use Python 3.12 and install the libraries listed in `requirements.txt`. From the extracted folder, run the following commands.

```sh
python verify_neighbor_inputs.py
python verify_neighbor.py
python continue_neighbor.py examples/adjacent-1203/profiles.npz output --constrain-to-material --verified-only
```

Open `output/listed` or `output/fine` in a tifxyz viewer. The complete offline example uses real data from 3,111 measurable profiles. With the raw-material correction enabled, 1,385 locations are independently confirmed. Among the spatially withheld positions accepted by the primary scan, 365 of 366 measurable positions fall within 20 µm of the adjacent material in the finer scan. Another 31 have no measurable fine-scan interval. Omitting `--verified-only` exports the wider candidate surface, with the distinction retained in `support.npz`. [Raw CT transect](evidence/paired-material.jpg)

## Rebuild the input from public scan data

```sh
python prepare_neighbor_profiles.py examples/adjacent-1203/prepare.json rebuilt.npz
python continue_neighbor.py rebuilt.npz rebuilt-paper --constrain-to-material --verified-only
```

The configuration names both native meshes, the primary-to-secondary XYZ affine, and the four public CT and recto-model arrays. The mesh coordinates are native XYZ voxels, the displacement vectors are native voxels per physical micrometre and the array-level scaling is explicit for each source. A fresh live download reproduced all 3,496,764 saved CT and surface-model values exactly and produced the same 1,385 confirmed positions. [Live four-array readback](examples/adjacent-1203/live-readback.json)

The preparation command accepts HTTP Zarr v2 array levels or local uint8 ZYX NumPy volumes. Its `--window LEFT TOP WIDTH HEIGHT` option preserves the full-grid holdout blocks. This protocol was tested at 93.62 µm lateral sampling and 4.681 µm depth sampling. The source manifest credits the starting mesh to Jeff and David Chen’s published repository and identifies the Vesuvius Challenge scans and surface predictions. [Input configuration](examples/adjacent-1203/prepare.json) · [Data provenance](examples/adjacent-1203/source.json)

## What changed on the scroll

On the larger negative-depth field, 3,939 of 4,163 measurable held-out positions met the 20 µm tolerance after the raw-data correction. The original continued field met it at 2,834 positions, and a fixed depth at 2,293. Using a raw material midpoint wherever possible and falling back to the continued field reached 3,928. Most of the accuracy gain comes from using the independently visible material interval. Following the recto probability peak chooses a position within that interval for rendering. The corrected method also increased complete raw-confirmed area from 0.193 to 0.264 cm² on one side and from 0.055 to 0.121 cm² on the other. Spatially neighboring measurements are correlated. [Matched-position comparisons](evidence/raw-snap-baseline.json) · [Coverage and displacement tests](evidence/raw-certificate.json)

The initial wider surfaces made 2.70 and 2.01 cm² accessible outside the normal-ray comparisons with 229 meshes in this research workspace. The search recovered structures in both CT acquisitions. Their images have not yielded ten identifiable characters. Compression, delamination, incomplete scan coverage and mismatched surface probabilities can leave holes or join the wrong interval. Inspect the raw transects and the exported support mask wherever the distinction affects a reading. [First surface comparison](evidence/minus-prior-rays.json) · [Second surface comparison](evidence/plus-prior-rays.json)

## Recover paper using three or more registered scans

The Paris 4 example starts at the last labelled winding, W10. A crossing of the independently labelled W11 sets the direction towards the center. In each scan, the program samples the same physical ray and locates both edges of the parent, a gap, and both edges of the inward material. It uses the primary scan for the final surface position and records which other acquisitions independently resolve the same boundaries. Each exported tifxyz coordinate lies at a directly measured position. The two boundaries use the same physical grid. Each also has a binary PLY mesh with explicit triangle connectivity. A direct local depth limit prevents triangles from crossing a discontinuity just because another route connects the surrounding points. [Four-scan input specification and source URLs](examples/four-scan-paris4/case.json)

From this directory, run the following commands. The first command obtains the historical profiles directly from the provider. The final command re-reads a small set of physical profiles from the original public CT arrays and requires internet access.

```sh
python fetch_diamond.py
python verify_multiscan.py
python recover_multiscan_surface.py examples/four-scan-paris4/case.json paris4-recovered
python verify_multiscan.py --live
```

The April, June and 2019 acquisitions agree at 4,067 locations in this selected field. The March 137 keV scan could independently resolve the parent at 601 of those positions and matched the inward interval at 448. The fully measured triangles span 0.0874 mm² across all four acquisitions. This location was chosen for high-energy coverage and was already known to contain some inward material. An overlaid physical section shows the parent and neighboring boundaries separately in all four scans. [Raw cross-sections with matched boundaries](examples/four-scan-paris4/modern-section.jpg)

Those counts describe this particular field. A numerical winding identity and a transcription of the inward material remain open. [Original four-acquisition measurements](examples/four-scan-paris4/measurements.json)

For another scroll, provide a parent XYZ grid in the primary scan's native voxel coordinates, unit vectors that define increasing physical depth, and registered CT profiles along those rays. The acquisitions share a uniform depth grid measured in micrometres. Each profile archive contains the three-dimensional `ct` array in row, column, depth order, a two-dimensional boolean `valid` mask and the one-dimensional `depth_um` coordinates. The supplied thresholds use 8-bit CT intensities. The program writes both faces, the direct-support mask, per-scan evidence and the area of complete triangles. Set `--min-scans` to adjust how many independent acquisitions each exported point must satisfy.

## Assign a mark to its winding

On Paris 4 a compact mark repeats in the April and June 78 keV acquisitions, the separate 137 keV scan, the historical 54 keV reconstruction, and the original historical TIFFs. Nearest mesh triangles split the mark between three windings. The second Paris 4 example compares each actual triangle crossing with both physical boundaries measured in every supporting CT acquisition. It keeps ambiguously labelled triangles and second crossings of the same winding as competitors. [Unmarked images](examples/winding-paris4/modern-scans.jpg) · [Input data and source scans](examples/winding-paris4/case.json)

```sh
python fetch_diamond.py
python verify_winding.py
python assign_winding.py examples/winding-paris4/case.json winding-assignments.npz
```

Of 1,100 sampled positions in the fixed mark, 511 have a matching material interval in all four acquisitions. The program assigns one winding to 277. Winding 13 accounts for 259, winding 12 for five and winding 14 for 13. Another 2,400 surrounding positions provide a local control. The output preserves unresolved rays, signed material edges, the number of supporting scans and the separation from competing geometry. These measurements locate part of a single mark. Its neighboring letters and its interpretation remain open.
