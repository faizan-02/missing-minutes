"""Measure speed fairly: every configuration in random order, repeated over several rounds.

Each batch is timed in two parts, preparing (decode + resize + normalise) and model, so
model-only and end-to-end speeds come from the same run.

Examples:
python -m src.benchmark --name baseline_sweep
python -m src.benchmark --name variants --batches 1 --onnx models/exported/osnet_x1_0.onnx models/exported/osnet_x0_5.onnx
With --onnx, the first model is the baseline that speed-ups are measured against.
"""
import argparse
import json
import platform
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import psutil

from src.data import ROOT, load_split
from src.preprocess import load_photo
from src.runtimes import load_weights, onnx_runner, openvino_runner, pytorch_runner

BASELINE = ("osnet_x1_0", ROOT / "models/weights/osnet_x1_0_market1501.pth", ROOT / "models/exported/osnet_x1_0")


def powershell(command):
    try:
        done = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True)
    except FileNotFoundError:  # not Windows: leave the detail empty, the measurement still works
        return "unknown"
    return done.stdout.strip()


def describe_computer():
    battery = psutil.sensors_battery()
    modes = {"ded574b5-45a0-4f42-8737-46345c09c238": "best performance",
             "961cc777-2547-4f9d-8174-7d86181b8a7a": "best power efficiency",
             "00000000-0000-0000-0000-000000000000": "balanced"}
    mode = powershell(r"(Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes')"
                      ".ActiveOverlayAcPowerScheme")
    return {
        "cpu": powershell("(Get-CimInstance Win32_Processor).Name"),
        "cores": psutil.cpu_count(logical=False), "logical_processors": psutil.cpu_count(),
        "windows": platform.version(), "python": platform.python_version(),
        "libraries": {n: version(n) for n in ("torch", "onnxruntime", "openvino", "numpy", "pillow")},
        "plugged_in": battery.power_plugged if battery else None,
        "windows_power_mode": modes.get(mode, mode),
        "other_programs_cpu_percent_before": psutil.cpu_percent(interval=3),
        "free_memory_mb_before": psutil.virtual_memory().available // 2**20,
    }


def measure(run, size, paths, batch, threads, pool, seconds):
    """Time batches for `seconds`. Returns preparation and model time for each batch."""
    fetch = pool.map if threads > 1 else map
    batches = [paths[i:i + batch] for i in range(0, len(paths) - batch + 1, batch)]

    def prepare(path):
        return load_photo(path, *size)

    def one(i):
        start = time.perf_counter()
        photos = np.stack(list(fetch(prepare, batches[i % len(batches)])))
        ready = time.perf_counter()
        run(photos)
        return ready - start, time.perf_counter() - ready

    for i in range(3):  # warm up, not counted
        one(i)
    times, start, cpu = [], time.perf_counter(), time.process_time()
    while time.perf_counter() - start < seconds or len(times) < 3:
        times.append(one(len(times)))
    cores_used = (time.process_time() - cpu) / (time.perf_counter() - start)
    return np.array(times), cores_used


def summarise(batch, rounds):
    """Speed is the median over rounds. Latency is per batch, pooled over all rounds."""
    result = {"cores_used": round(float(np.median([c for _, c in rounds])), 2)}
    everything = np.concatenate([t for t, _ in rounds])
    for name, pick in {"model_only": lambda t: t[:, 1], "end_to_end": lambda t: t.sum(1)}.items():
        speeds = [batch * len(t) / pick(t).sum() for t, _ in rounds]
        median = float(np.median(speeds))
        result[name] = {
            "photos_per_second": round(median, 1),
            "rounds": [round(float(s), 1) for s in speeds],
            "spread_percent": round(100 * (max(speeds) - min(speeds)) / median, 1),
            "latency_ms_median": round(1000 * float(np.median(pick(everything))), 2),
            "latency_ms_p95": round(1000 * float(np.percentile(pick(everything), 95)), 2),
        }
    result["batches_timed"] = len(everything)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="saved as results/speed_NAME.json")
    parser.add_argument("--runtimes", nargs="+", default=["pytorch", "onnxruntime", "openvino"])
    parser.add_argument("--onnx", nargs="+", type=Path, help="compare these models in ONNX Runtime instead")
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 6])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8, 16])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=1.5, help="per configuration and round")
    parser.add_argument("--heat", type=float, default=60, help="seconds of full load before timing starts")
    args = parser.parse_args()

    computer = describe_computer()
    print(json.dumps(computer, indent=2), flush=True)
    arch, weights, exported = BASELINE
    if args.onnx:
        load = {path.stem: lambda threads, path=path: onnx_runner(path, threads) for path in args.onnx}
    else:
        make = {
            "pytorch": lambda threads: pytorch_runner(load_weights(arch, weights), threads),
            "onnxruntime": lambda threads: onnx_runner(exported.with_suffix(".onnx"), threads),
            "openvino": lambda threads: openvino_runner(exported.with_suffix(".xml"), threads),
        }
        load = {runtime: make[runtime] for runtime in args.runtimes}
    runs = {(name, t): load[name](t) for name in load for t in args.threads}
    sizes = {key: getattr(run, "size", (256, 128)) for key, run in runs.items()}
    configs = [(name, t, b) for name, t in runs for b in args.batches]
    paths = [p.path for p in load_split("train")[::50]]
    for path in paths:  # read once, so disk speed does not affect the first configuration
        load_photo(path)

    rounds, order = {c: [] for c in configs}, random.Random(0)
    with ThreadPoolExecutor(max(args.threads)) as pool:
        # A cool laptop is faster at first. Camera computers run all day, so measure it hot.
        hottest = max(runs, key=lambda key: key[1])
        measure(runs[hottest], sizes[hottest], paths, 1, hottest[1], pool, args.heat)
        for number in range(args.rounds):
            order.shuffle(configs)
            for name, t, b in configs:
                rounds[name, t, b].append(measure(runs[name, t], sizes[name, t], paths, b, t, pool, args.seconds))
            print(f"round {number + 1}/{args.rounds} done", flush=True)

    results = []
    for name, t, b in sorted(configs, key=lambda c: (c[1], list(load).index(c[0]), c[2])):
        result = {"model": name if args.onnx else arch, "runtime": "onnxruntime" if args.onnx else name,
                  "threads": t, "batch": b, **summarise(b, rounds[name, t, b])}
        if args.onnx:  # compare within each round, so slow drift cancels out
            base = summarise(b, rounds[args.onnx[0].stem, t, b])["end_to_end"]["rounds"]
            ratios = [x / y for x, y in zip(result["end_to_end"]["rounds"], base)]
            result["speed_up"] = round(float(np.median(ratios)), 2)
            result["speed_up_range"] = [round(min(ratios), 2), round(max(ratios), 2)]
        results.append(result)
    print(f"{'model / runtime':34} thr batch | model/s  e2e/s spread%  p95 ms cores speed-up")
    for x in results:
        e = x["end_to_end"]
        print(f"{x['model'] if args.onnx else x['runtime']:34} {x['threads']:3} {x['batch']:5} | "
              f"{x['model_only']['photos_per_second']:7} {e['photos_per_second']:6} {e['spread_percent']:7} "
              f"{e['latency_ms_p95']:7} {x['cores_used']:5} {x.get('speed_up', '')} {x.get('speed_up_range', '')}")
    output = ROOT / "results" / f"speed_{args.name}.json"
    output.write_text(json.dumps({"computer": computer, "heat_seconds": args.heat,
                                  "rounds": args.rounds, "seconds": args.seconds,
                                  "results": results}, indent=2))
    print("saved", output.relative_to(ROOT))


if __name__ == "__main__":
    main()
