"""Stress tests for the baseline and final model: camera pairs, and a queue simulation.

Uses the fingerprints cached by src.evaluate, so run that first for both models.
Run: python -m scripts.stress
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import ROOT, load_split
from src.evaluate import normalise, score

RESULTS = ROOT / "results"
MODELS = {"baseline": "osnet_x1_0", "final": "osnet_x0_25"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOURS = {"baseline": "#257de0", "final": "#00b894"}
CAPACITY = 30  # photos per second the camera computer manages today (from the assignment)
SECONDS, STEP = 600, 0.1


def camera_pairs():
    """Search from one camera into one other camera, for every ordered pair."""
    query, gallery = load_split("query"), load_split("gallery")
    q_ids, q_cams = np.array([p.person for p in query]), np.array([p.camera for p in query])
    g_ids, g_cams = np.array([p.person for p in gallery]), np.array([p.camera for p in gallery])
    result = {}
    for label, model in MODELS.items():
        features = normalise(np.load(ROOT / "data" / "cache" / f"{model}.npy"))
        distances = -features[:len(query)] @ features[len(query):].T
        pairs = []
        for a in range(1, 7):
            for b in range(1, 7):
                if a != b:
                    q, g = q_cams == a, g_cams == b
                    pairs.append({"from": a, "to": b, **score(distances[np.ix_(q, g)], q_ids[q], q_cams[q],
                                                             g_ids[g], g_cams[g])})
        ranked = sorted(pairs, key=lambda p: p["rank1"])
        result[label] = {"model": model, "pairs": pairs, "worst": ranked[0], "best": ranked[-1],
                         "median_rank1": float(np.median([p["rank1"] for p in pairs]))}
        print(label, "pairs: worst", ranked[0], "\n  best", ranked[-1], "\n  median Rank-1", result[label]["median_rank1"])
    return result


def plot_pairs(result):
    figure, panels = plt.subplots(1, 2, figsize=(9.5, 4.6), dpi=150)
    for axes, (label, data) in zip(panels, result.items()):
        grid = np.full((6, 6), np.nan)
        for p in data["pairs"]:
            grid[p["from"] - 1, p["to"] - 1] = p["rank1"]
        axes.imshow(grid, cmap="Blues", vmin=40, vmax=115)
        for (row, col), value in np.ndenumerate(grid):
            if not np.isnan(value):
                axes.text(col, row, f"{value:.0f}", ha="center", va="center", fontsize=10,
                          color="white" if value > 88 else INK)
        axes.set_title(f"{label.capitalize()} model", loc="left", fontsize=11, color=INK)
        axes.set(xticks=range(6), yticks=range(6), xticklabels=range(1, 7), yticklabels=range(1, 7),
                 xlabel="To camera", ylabel="From camera")
        axes.tick_params(length=0, colors=MUTED)
        axes.spines[:].set_visible(False)
    figure.suptitle("Rank-1 (%) depends strongly on the camera pair", x=0.02, ha="left", fontsize=12, color=INK)
    figure.tight_layout()
    figure.savefig(RESULTS / "camera_pairs.png")


def simulate_queue(capacity, seed=0):
    """Photos waiting after each time step. Arrivals are random around 120/s, with bursts of 150/s."""
    times = np.arange(0, SECONDS, STEP)
    rate = np.where(times % 120 >= 90, 150, 120)  # the last 30 s of every 2 minutes is a burst
    arrivals = np.random.default_rng(seed).poisson(rate * STEP)
    waiting, backlog = 0.0, []
    for new in arrivals:
        waiting = max(0.0, waiting + new - capacity * STEP)
        backlog.append(waiting)
    return times, np.array(backlog)


def queue():
    speed = {(r["model"], r["threads"]): r["speed_up"]
             for r in json.loads((RESULTS / "speed_final.json").read_text())["results"]}
    cases = {"baseline": 1.0, "final": speed[MODELS["final"], 1],
             "final_if_only_the_6_thread_speed_up_applied": speed[MODELS["final"], 6]}
    result, curves = {}, {}
    for label, speed_up in cases.items():
        capacity = CAPACITY * speed_up
        times, backlog = simulate_queue(capacity)
        curves[label] = (times, backlog)
        result[label] = {"speed_up": speed_up, "capacity_per_second": round(capacity, 1),
                         "largest_backlog_photos": round(float(backlog.max())),
                         "backlog_at_end_photos": round(float(backlog[-1])),
                         "longest_wait_seconds": round(float(backlog.max() / capacity), 2)}
        print("queue", label, result[label])

    figure, panels = plt.subplots(1, 2, figsize=(9.5, 4), dpi=150)
    for axes, label in zip(panels, ("baseline", "final")):
        times, backlog = curves[label]
        axes.plot(times / 60, backlog, color=COLOURS[label], linewidth=2 if label == "baseline" else 0.8)
        axes.set_title(f"{label.capitalize()}: {result[label]['capacity_per_second']:.0f} photos/s", loc="left",
                       fontsize=11, color=INK)
        axes.set(xlabel="Minutes", ylabel="Photos waiting", ylim=(0, None), xlim=(0, 10))
        axes.yaxis.set_major_formatter("{x:,.0f}")
        axes.grid(color=GRID, linewidth=0.7)
        axes.tick_params(length=0, colors=MUTED)
        axes.spines[:].set_visible(False)
    figure.suptitle("Simulated queue at 120 photos/s with bursts of 150 (note the different scales)",
                    x=0.02, ha="left", fontsize=12, color=INK)
    figure.tight_layout()
    figure.savefig(RESULTS / "queue.png")
    return result


def main():
    pairs = camera_pairs()
    plot_pairs(pairs)
    (RESULTS / "stress.json").write_text(json.dumps({"camera_pairs": pairs, "queue": queue()}, indent=2))


if __name__ == "__main__":
    main()
