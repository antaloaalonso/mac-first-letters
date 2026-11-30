"""Optional inference adapter for the published Studio and A-hn/TRACE readers."""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import cv2
import numpy as np
import torch


def ahn_forward(net, stack, device):
    from ink8um.inference import coverage_mask, tile_positions, gkern

    points = tile_positions(coverage_mask(stack), 64, 32)
    weights = gkern(64, 1)
    weights = (weights / weights.max()).astype("f")
    result = np.zeros(stack.shape[:2], "f")
    denominator = np.zeros_like(result)
    with torch.inference_mode():
        for first in range(0, len(points), 5):
            batch = points[first : first + 5]
            tiles = np.stack(
                [stack[y : y + 64, x : x + 64].transpose(2, 0, 1) for x, y in batch]
            )
            tensor = (
                torch.from_numpy(tiles.copy()).to(device=device, dtype=torch.float32)[
                    :, None
                ]
                / 255
            )
            logits = net(tensor)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            if isinstance(logits, dict):
                logits = logits.get("logits", next(iter(logits.values())))
            if logits.ndim == 5:
                logits = logits.squeeze(2)
            prob = torch.sigmoid(logits)
            if prob.shape[-2:] != (64, 64):
                prob = torch.nn.functional.interpolate(
                    prob, size=(64, 64), mode="bilinear", align_corners=False
                )
            values = prob[:, 0].detach().cpu().numpy()
            for (x, y), value in zip(batch, values):
                result[y : y + 64, x : x + 64] += weights * value
                denominator[y : y + 64, x : x + 64] += weights
    return result / np.maximum(1e-6, denominator)


def main(a):
    q = np.load(a.inputs)
    out = {}
    torch.set_num_threads(2)
    device = torch.device(a.device)
    if a.case == "125":
        sys.path.insert(0, str(a.studio_source))
        from inference import load_model, predict

        net = load_model(a.studio_weights, a.device)
    else:
        sys.path[:0] = [str(a.ahn_source), str(a.villa_source)]
        from ink8um import InkDetector
        from vesuvius.ink_detection.inference import infer
        import tifffile, zarr

        net = InkDetector.from_pretrained(str(a.ahn_weights)).to(device).eval()
    for label in ["listed", "raw", "angular_a", "angular_b"]:
        data = q[label]
        height, width = data.shape[1:]
        vol = np.stack(
            [
                cv2.resize(
                    v[::-1] if a.case.startswith("306B") else v,
                    None,
                    fx=2,
                    fy=2,
                    interpolation=cv2.INTER_LINEAR,
                )
                for v in data
            ]
        )
        vol = np.pad(vol, ((0, 0), (48, 48), (48, 48)), mode="reflect")
        with TemporaryDirectory() as temp:
            td = Path(temp)
            small = lambda v: cv2.resize(
                v[48:-48, 48:-48].astype("f"),
                (width, height),
                interpolation=cv2.INTER_AREA,
            )
            if a.case == "125":
                values = predict(
                    net,
                    np.ascontiguousarray(vol[4:20]),
                    td / "studio.npy",
                    a.device,
                    3,
                    "fp32",
                    64,
                    "hann",
                )
                result = small(values)
                if result.max() <= 1.001:
                    result *= 255
                out[label] = result.clip(0, 255).astype("u1")
            else:
                st = np.ascontiguousarray(np.moveaxis(np.minimum(vol[:-1], 200), 0, 2))
                ah = small(ahn_forward(net, st, device) * 255)
                zp = td / "input.zarr"
                g = zarr.open_group(zp, mode="w", zarr_format=2)
                g.create_array("0", data=vol, chunks=(25, 128, 128), compressors=None)
                tif = td / "trace.tif"
                args = infer.normalize_inference_paths(
                    infer.parse_args(
                        [
                            str(zp),
                            str(a.trace_weights),
                            str(tif),
                            "--direction",
                            "both",
                            "--overlap",
                            ".5",
                            "--blend-mode",
                            "hann",
                            "--batch-size",
                            "3",
                            "--num-workers",
                            "0",
                            "--no-compile",
                        ]
                    )
                )
                model = infer.configure_model(args)
                model = replace(model, model=model.model.to(device).eval())
                infer.infer_single_zarr(
                    args=args,
                    input_zarr=zp,
                    configured_model=model,
                    device=device,
                    output_tiff=tif,
                    layer_direction="forward",
                )
                tt = small(tifffile.imread(tif))
                out[label] = ((ah / 255) * (tt / 255))[::-1].astype("f2")
    a.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(a.output, **out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["125", "306B", "306B-TO"])
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    for k in [
        "studio-source",
        "studio-weights",
        "ahn-source",
        "ahn-weights",
        "villa-source",
        "trace-weights",
    ]:
        p.add_argument("--" + k, type=Path)
    a = p.parse_args()
    required = (
        ["studio_source", "studio_weights"]
        if a.case == "125"
        else ["ahn_source", "ahn_weights", "villa_source", "trace_weights"]
    )
    if any(getattr(a, k) is None for k in required):
        p.error("Missing required reader code or weights")
    main(a)
