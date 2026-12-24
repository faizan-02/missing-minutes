"""Measure re-identification accuracy on Market-1501 (Rank-1, Rank-5, mAP).

Examples:
python -m src.evaluate --onnx models/exported/osnet_x0_5.onnx --name osnet_x0_5
python -m src.evaluate --arch osnet_x1_0 --weights models/weights/osnet_x1_0_market1501.pth --name baseline_pytorch
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.data import DEFAULT_DATA, ROOT, load_split
from src.preprocess import load_photo
from src.runtimes import load_weights, onnx_runner


def score(distances, query_ids, query_cams, gallery_ids, gallery_cams):
    """Standard single-query protocol. Smaller distance means more similar.

    Gallery photos of the same person from the same camera are ignored.
    Distractors (person 0) stay in and count as wrong answers.
    Junk (person -1) must already be removed, as load_split does.
    """
    first_hits, average_precisions = [], []
    for row, person, camera in zip(distances, query_ids, query_cams):
        order = np.argsort(row, kind="stable")
        ignored = (gallery_ids[order] == person) & (gallery_cams[order] == camera)
        correct = (gallery_ids[order] == person)[~ignored]
        if not correct.any():
            continue  # this person appears in no other camera
        hits = np.flatnonzero(correct)
        first_hits.append(hits[0])
        average_precisions.append(np.mean(np.arange(1, len(hits) + 1) / (hits + 1)))
    first_hits = np.array(first_hits)
    return {
        "rank1": 100 * float(np.mean(first_hits < 1)),
        "rank5": 100 * float(np.mean(first_hits < 5)),
        "mAP": 100 * float(np.mean(average_precisions)),
        "queries_scored": len(first_hits),
    }


def euclidean(a, b):
    """Squared Euclidean distance; squaring does not change the ranking."""
    return (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T


def normalise(features):
    return features / np.linalg.norm(features, axis=1, keepdims=True)


def embed(model, paths, size=(256, 128), batch=8, workers=6, hide_head=False):
    """Run `model` (numpy batch in, numpy features out) over photo files, in order.

    One single-threaded worker per physical core is faster than one model using all cores.
    This is only for getting accuracy results sooner. Speed is measured in benchmark.py.
    """
    def run(start):
        if start % (batch * 250) == 0:
            print(f"  {start}/{len(paths)}", flush=True)
        return model(np.stack([load_photo(p, *size, hide_head) for p in paths[start:start + batch]]))

    with ThreadPoolExecutor(workers) as pool:
        return np.concatenate(list(pool.map(run, range(0, len(paths), batch))))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arch", default="osnet_x1_0")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", type=Path, help="PyTorch weights, used with --arch")
    source.add_argument("--onnx", type=Path, help="exported model, run in ONNX Runtime")
    parser.add_argument("--name", required=True, help="result is saved as results/accuracy_NAME.json")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--blur-heads", action="store_true")
    args = parser.parse_args()

    size = (256, 128)
    if args.onnx:
        model = onnx_runner(args.onnx, threads=1)  # embed() already runs one worker per core
        size = model.size
    else:
        import torch
        torch.set_num_threads(1)
        network = load_weights(args.arch, args.weights)

        def model(batch):
            with torch.inference_mode():
                return network(torch.from_numpy(batch)).numpy()

    start = time.perf_counter()
    query, gallery = load_split("query", args.data), load_split("gallery", args.data)
    features = embed(model, [p.path for p in query + gallery], size, hide_head=args.blur_heads)
    cache = ROOT / "data" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / f"{args.name}.npy", features)

    q, g = features[:len(query)], features[len(query):]
    labels = [np.array(x) for x in ([p.person for p in query], [p.camera for p in query],
                                    [p.person for p in gallery], [p.camera for p in gallery])]
    result = {
        "name": args.name, "model_file": (args.onnx or args.weights).name, "input_size": size, "heads_blurred": args.blur_heads,
        "runtime": "onnxruntime" if args.onnx else "pytorch",
        "query_images": len(q), "gallery_images": len(g), "feature_size": features.shape[1],
        "euclidean_raw": score(euclidean(q, g), *labels),
        "cosine_normalised": score(-normalise(q) @ normalise(g).T, *labels),
        "seconds": round(time.perf_counter() - start, 1),
    }
    output = ROOT / "results" / f"accuracy_{args.name}.json"
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
