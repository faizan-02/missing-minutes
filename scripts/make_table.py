"""Build the single before/after table from the JSON results. Run: python -m scripts.make_table"""
import json

from src.data import ROOT

RESULTS = ROOT / "results"
BEFORE, AFTER = "osnet_x1_0", "osnet_x0_25"


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def main():
    speed = {(r["model"], r["threads"]): r for r in read("speed_final")["results"]}
    size = {r["model"]: r["size_mb"] for r in read("variants")["variants"]}
    lines = ["| | Rank-1 | mAP | mAP, heads blurred | Photos/s, end to end | p95 latency | Size | Speed-up |",
             "|---|---|---|---|---|---|---|---|"]
    for label, model in (("Before: OSNet x1.0, ONNX Runtime, FP32", BEFORE),
                         ("After: OSNet x0.25, ONNX Runtime, FP32", AFTER)):
        accuracy = read(f"accuracy_{model}")["cosine_normalised"]
        blurred = read(f"accuracy_{model}_blurred")["cosine_normalised"]
        s = speed[model, 1]
        lines.append(f"| {label} | {accuracy['rank1']:.1f} | {accuracy['mAP']:.1f} | {blurred['mAP']:.1f} "
                     f"| {s['end_to_end']['photos_per_second']:.1f} | {s['end_to_end']['latency_ms_p95']:.1f} ms "
                     f"| {size[model]:.1f} MB | {s['speed_up']:.1f}x |")
    pytorch = read("speed_pytorch")
    runs = {(r["runtime"], r["threads"]): r["end_to_end"]["photos_per_second"] for r in pytorch["results"]}
    computer = read("speed_final")["computer"]
    six = [speed[m, 6]["end_to_end"]["photos_per_second"] for m in (BEFORE, AFTER)]
    lines += ["", f"Measured on a laptop ({computer['cpu'].strip()}), 1 thread, 1 photo at a time. It is not the real "
              "camera computer. Accuracy: Market-1501 test set, cosine similarity.", "",
              f"With 6 threads: {six[0]:.1f} before and {six[1]:.1f} photos/s after, a speed-up of only "
              f"{speed[AFTER, 6]['speed_up']:.1f}x.", "",
              f"The same OSNet x1.0 in PyTorch, 1 thread: {runs['pytorch', 1]:.1f} photos/s, against "
              f"{runs['onnxruntime', 1]:.1f} in ONNX Runtime in the same run. This gain is not counted in the speed-up."]
    table = "\n".join(lines) + "\n"
    (RESULTS / "table.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
