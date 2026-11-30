# A candidate reading below the printed text of PHerc. Paris 4

**Vesuvius Challenge · November 2026 · Antonio Alonso-Stepanov**

In **column −12, line 18**, I propose a Greek verb ending five lines below the last line transcribed for this column in the 2024 edition. The lower strokes are already visible in released images. My contribution is a specific reading tested against **the same scribe’s handwriting, three independent CT acquisitions, and the physical sheet**. The beginning of the word is unclear, so a longer compound remains possible. Priority relative to other readers is unknown.

**What another team can use.** Start with registered CT scans to [recover a neighboring sheet and export its mesh](adjacent-sheets/README.md). If original detector exposures are available, [reconstruct a candidate surface from two separate groups of X-rays](detector-to-surface/README.md) and compare the strokes. Both tools run on a CPU. The worked examples below cover Paris 4, PHerc. 1203, 306B and 125.

![The same line of running text in the publicly released April and June 2026 ink images](paris4-line18/released-line18.jpg)

The proposed reading is at the right end. Gaps are visible in the June image. I aligned a published occurrence in column −3 using beta and the final nu. **The other seven letter positions matched better at the predicted location than at all ten displaced positions in each scan.** Of 195 positions tested on line 18, 92 passed the sheet-assignment criteria and 87 of those landed on winding 41. This is running text. The separate winding-13 lead below concerns the title search. [Source images, coordinates and scale](paris4-line18/location.json) · [2024 edition](https://www.iris.unina.it/handle/11588/985203)

## Do the letter strokes repeat in separate X-rays?

![Top row shows the published tau and omicron and their tracing. Bottom row shows the tested band reconstructed from each of two disjoint exposure groups.](detector-to-surface/evidence/306B-tau-omicron-comparison.png)

**Read the top row first.** Liam Warner and Nicola Bodill reported these letters. The amber bars at the edges mark the vertical extent of the band I reconstructed. In the two lower panels, look for the upright of tau on the left and the curved side of omicron on the right. Some strokes remain faint or broken. The two reconstructions use the same grayscale range.

I used the tracing to score the result. In group A, a randomly chosen traced stroke pixel scored above a nearby paper pixel **92.8%** of the time; in group B, **91.8%** (AUC, with ties counted at half weight). The separate reconstructions let another researcher check whether the underlying X-rays reproduce a proposed stroke. The same test on the published **ΑΙ (alpha–iota)** pair scored 0.875 and 0.846. [Alpha–iota images](detector-to-surface/evidence/306B-reader.jpg) · [Tau–omicron measurements](detector-to-surface/evidence/306B-TO-metrics.json) · [Original discovery and credits](detector-to-surface/SOURCES.md)

## Which sheet carries the Paris 4 mark?

A mark in PHerc. Paris 4 appeared in four independent CT acquisitions, yet the nearest mesh triangles placed parts of its outline on three windings. Measuring the papyrus around each point resolved 277 assignments. **259 belong to winding 13**, five to winding 12 and thirteen to winding 14. The mark measures 1.17 × 0.75 mm. Its interpretation and the scroll’s title remain open.

![Unmarked images of the same position in three ESRF acquisitions](adjacent-sheets/examples/winding-paris4/modern-scans.jpg)

The bright central feature is shown at matching physical coordinates. Dark teal marks missing measurements. Each view spans approximately 4.05 × 2.86 mm. The 137 keV image defined the outline. Its held-out test against the standardized 2019 Diamond acquisition gave 0.953 stroke-versus-nearby-paper AUC. A separate read of the original 2019 TIFFs gave 0.869 and beat all nine eligible displaced comparisons. The two historical checks use one acquisition. [Frozen outline](adjacent-sheets/examples/winding-paris4/fixed.json) · [Original TIFF scores](adjacent-sheets/examples/winding-paris4/original-tiff-transfer.json)

## Follow the lead

Use the September normalized spiral mesh `20260926044226-spiral-output-generation-19` in PHerc. Paris 4. The center of the 55 winding-13 positions with corroborating 3D ink response is **(u, v) = (56669.81, 431.69)**. At these positions the response peaks a median **46 µm below the nominal mesh**, near one measured boundary of the sheet. The four-scan test started with 1,100 marked sample positions. All four scans resolved corresponding material at 511, and 277 had sufficient clearance over every competing crossing to receive a winding assignment. Another 2,400 nearby paper positions provide a local comparison. [Exact mesh and scan sources](adjacent-sheets/examples/winding-paris4/case.json) · [Depth and normal convention](adjacent-sheets/examples/winding-paris4/observed-ink-depth.json) · [Counts and controls](adjacent-sheets/examples/winding-paris4/physical-attribution.json)

## Reproduce the result

From this directory, use Python 3.12. The first command after installation downloads the small historical CT regions needed for the Paris 4 examples. The calculation runs on a CPU.

```sh
cd adjacent-sheets
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_diamond.py
python verify_winding.py
python assign_winding.py examples/winding-paris4/case.json my-winding-assignments.npz
```

The output preserves unresolved rays and their competing distances. To recover a surface for rendering, run the following command from the same directory.

```sh
python recover_multiscan_surface.py examples/four-scan-paris4/case.json my-paris4-surfaces
```

## What the tools recover

| Scroll | Experiment | Measured result |
| --- | --- | --- |
| PHerc. 1203 | Predict neighboring material in one scan, check it in another | In the broader held-out test, 55.1% of fixed-spacing estimates landed within 20 µm. Using the measured material interval raised this to 94.6%. Its midpoint alone reached 94.4%. |
| Paris 4, inside winding 10 | Export both boundaries of a previously proposed inward interval as tifxyz and triangular PLY meshes | A fourth scan confirmed 448 of 601 positions at which it could resolve the parent. Fully supported triangles cover 0.0874 mm². |
| PHerc. 306B | Reconstruct a published tau–omicron control from two disjoint groups of original X-ray exposures | AUC against the published tracing was 0.928 and 0.918 in the two reconstructions. Liam Warner and Nicola Bodill discovered the letters. |
| PHerc. 125 | Repeat a candidate ink reconstruction using disjoint detector views | The fine CT detail correlated at 0.938 and the ink-reader detail at 0.809. The mark remains unresolved. |

![Cross-sections of the same piece of papyrus inside winding 10 in three ESRF acquisitions](adjacent-sheets/examples/four-scan-paris4/modern-section.jpg)

Cyan traces the parent sheet and orange the separate inward material. Traces stop at gaps in the four-scan evidence. Coordinates in exported tifxyz and PLY files use the primary volume’s native voxel frame. The detector toolkit takes a flattened surface back to the original beamline exposures and writes combined and disjoint-angle OME-Zarr volumes. [Surface reconstruction, inputs and baselines](adjacent-sheets/README.md) · [Detector reconstruction and verification](detector-to-surface/README.md)

## Credits and reuse

Code in this contribution uses the repository’s MIT licence. Dataset-derived examples and figures retain the upstream data terms. The newer CT scans are from *Vesuvius Challenge – CT Scans of Herculaneum Papyri* (Angelotti and colleagues), including synchrotron acquisitions at ESRF. The original Paris 4 Diamond data are from EduceLab-Scrolls, © EduceLab / University of Kentucky (Parsons, Parker, Chapman, Hayashida and Seales, 2023). The public code fetches legacy CT samples from the provider. The images above use the modern ESRF acquisitions. [Vesuvius Challenge data terms and citations](https://scrollprize.org/data#licenses) · [EduceLab-Scrolls paper](https://doi.org/10.48550/arXiv.2304.02084) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) · [Detector, tracing and model credits](detector-to-surface/SOURCES.md)
