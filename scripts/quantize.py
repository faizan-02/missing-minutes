"""Make INT8 versions of an exported ONNX model, calibrated on training photos only.

Example: python -m scripts.quantize --onnx models/exported/osnet_x0_5.onnx --settings int8 int8_safe int8_safe_pc
"""
import argparse
import tempfile
from pathlib import Path

import numpy as np
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from src.data import load_split
from src.preprocess import load_photo
from src.runtimes import onnx_runner

SETTINGS = {
    "int8": {},  # ONNX Runtime defaults
    "int8_safe": {"reduce_range": True},  # 7-bit weights, cannot overflow on CPUs without VNNI
    "int8_safe_pc": {"reduce_range": True, "per_channel": True},
    # Unsigned activations let ONNX Runtime convert every convolution, which the default does not
    "int8_u8": {"activation_type": QuantType.QUInt8},
    "int8_u8_safe_pc": {"activation_type": QuantType.QUInt8, "reduce_range": True, "per_channel": True},
}


class TrainingPhotos(CalibrationDataReader):
    def __init__(self, size):
        photos = load_split("train")[::43]  # 301 photos, evenly spread over the identities
        self.batches = ({"photos": np.stack([load_photo(p.path, *size)])} for p in photos)

    def get_next(self):
        return next(self.batches, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    args = parser.parse_args()

    size = onnx_runner(args.onnx, 1).size
    with tempfile.TemporaryDirectory() as folder:
        prepared = Path(folder) / "prepared.onnx"
        quant_pre_process(str(args.onnx), str(prepared), skip_symbolic_shape=True)
        for setting in args.settings:
            output = args.onnx.with_name(f"{args.onnx.stem}_{setting}.onnx")
            quantize_static(str(prepared), str(output), TrainingPhotos(size), **SETTINGS[setting])
            print(output.name, output.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    main()
