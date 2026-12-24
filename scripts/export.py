"""Export a PyTorch model to ONNX and OpenVINO (FP32) and check both give the same fingerprints.

Example: python -m scripts.export --arch osnet_x1_0 --weights models/weights/osnet_x1_0_market1501.pth --name osnet_x1_0
"""
import argparse
import json
from pathlib import Path

import numpy as np
import openvino
import torch

from src.data import ROOT, load_split
from src.evaluate import normalise
from src.preprocess import load_photo
from src.runtimes import load_weights, onnx_runner, openvino_runner, pytorch_runner


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arch", default="osnet_x1_0")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--size", type=int, nargs=2, default=[256, 128], help="height width")
    args = parser.parse_args()

    folder = ROOT / "models" / "exported"
    folder.mkdir(parents=True, exist_ok=True)
    onnx_path, ov_path = folder / f"{args.name}.onnx", folder / f"{args.name}.xml"
    network = load_weights(args.arch, args.weights)
    torch.onnx.export(network, (torch.zeros(2, 3, *args.size),), str(onnx_path), input_names=["photos"],
                      output_names=["features"], dynamic_shapes=({0: torch.export.Dim("batch")},),
                      external_data=False)
    openvino.save_model(openvino.convert_model(onnx_path), ov_path, compress_to_fp16=False)

    photos = np.stack([load_photo(p.path, *args.size) for p in load_split("train")[::100]])
    expected = normalise(pytorch_runner(network, 6)(photos))
    result = {"photos_checked": len(photos)}
    for runtime, run in {"onnxruntime": onnx_runner(onnx_path, 6), "openvino": openvino_runner(ov_path, 6)}.items():
        for batch in (1, 8):
            got = normalise(np.concatenate([run(photos[i:i + batch]) for i in range(0, len(photos), batch)]))
            result[f"{runtime}_batch{batch}_min_cosine"] = float((got * expected).sum(1).min())
    result["passed"] = all(v > 0.999 for k, v in result.items() if k.endswith("cosine"))
    (ROOT / "results" / f"export_{args.name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit("Exported model does not match PyTorch")


if __name__ == "__main__":
    main()
