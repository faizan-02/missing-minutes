"""Turn a folder of person photos into fingerprints (512 numbers per photo).

python fingerprint.py --input photos/ --output fingerprints.csv
python fingerprint.py --input photos/ --output fingerprints.npy
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime

from src.preprocess import load_photo

MODEL = Path(__file__).resolve().parent / "models" / "osnet_x0_25.onnx"
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_model(path=MODEL, threads=1):
    """Returns a function: one prepared photo in, one fingerprint of length 1 out."""
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name

    def fingerprint(photo):
        features = session.run(None, {name: photo[None]})[0][0]
        return features / max(float(np.linalg.norm(features)), 1e-12)
    return fingerprint


def fingerprint_folder(folder, model):
    """Returns file names (relative to the folder), fingerprints, and the number of files skipped."""
    names, fingerprints, skipped = [], [], 0
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in PHOTO_TYPES):
        name = path.relative_to(folder).as_posix()
        try:
            photo = load_photo(path)
        except Exception as error:  # a damaged photo can fail in many ways; never stop the whole run
            print(f"Warning: skipped {name}: {error}", file=sys.stderr)
            skipped += 1
            continue
        names.append(name)
        fingerprints.append(model(photo))
    return names, np.array(fingerprints, dtype=np.float32), skipped


def save(output, names, fingerprints):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".npy":
        np.save(output, fingerprints)
        names_file = output.with_suffix(".names.txt")  # line N names the photo in row N
        names_file.write_text("\n".join(names) + "\n", encoding="utf-8")
        return f"{output} and {names_file}"
    with open(output, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["filename", *(f"f{i}" for i in range(fingerprints.shape[1]))])
        for name, row in zip(names, fingerprints):
            writer.writerow([name, *(f"{x:.7g}" for x in row)])
    return str(output)


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Turn a folder of person photos into fingerprints.")
    parser.add_argument("--input", type=Path, required=True, help="folder with photos (subfolders are included)")
    parser.add_argument("--output", type=Path, required=True, help="a .csv or .npy file")
    parser.add_argument("--threads", type=int, default=1, help="processor threads for the model (default 1)")
    args = parser.parse_args(arguments)
    if not args.input.is_dir():
        parser.error(f"{args.input} is not a folder")
    if args.output.suffix.lower() not in {".csv", ".npy"}:
        parser.error("--output must end in .csv or .npy")

    model = load_model(threads=args.threads)
    start = time.perf_counter()
    names, fingerprints, skipped = fingerprint_folder(args.input, model)
    seconds = time.perf_counter() - start
    if not names:
        print(f"No usable photos in {args.input} ({skipped} skipped). Nothing was written.", file=sys.stderr)
        return 1
    saved = save(args.output, names, fingerprints)
    print(f"{len(names)} fingerprints saved to {saved} ({skipped} files skipped)")
    print(f"{len(names) / seconds:.1f} photos per second (reading, preparing and fingerprinting)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
