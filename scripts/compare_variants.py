"""Join the speed and accuracy results, apply the selection rule from NOTES.md, and plot them.

Rule: highest mAP among variants at least 4.5x faster than the baseline, end to end, 1 thread.
Run: python -m scripts.compare_variants
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import ROOT

RESULTS = ROOT / "results"
REQUIRED = 4.5
COLOURS = {"x1_0": "#257de0", "x0_5": "#f47230", "x0_25": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def collect():
    rows = {}
    for name in ("speed_variants", "speed_variants_int8_u8"):
        for r in json.loads((RESULTS / f"{name}.json").read_text())["results"]:
            if r["threads"] != 1 or r["model"] in rows:
                continue
            accuracy = json.loads((RESULTS / f"accuracy_{r['model']}.json").read_text())["cosine_normalised"]
            rows[r["model"]] = {
                "model": r["model"], "rank1": round(accuracy["rank1"], 2), "mAP": round(accuracy["mAP"], 2),
                "speed_up": r["speed_up"], "speed_up_range": r["speed_up_range"],
                "photos_per_second": r["end_to_end"]["photos_per_second"],
                "size_mb": round((ROOT / f"models/exported/{r['model']}.onnx").stat().st_size / 1e6, 2)}
    return sorted(rows.values(), key=lambda r: -r["speed_up"])


def plot(rows, chosen):
    figure, axes = plt.subplots(figsize=(9, 5.5), dpi=150)
    figure.patch.set_facecolor("#ffffff")
    axes.set_facecolor("#ffffff")
    axes.axvspan(REQUIRED, 10, color="#f3f3f3", zorder=0)
    axes.text(REQUIRED + 0.08, 86.1, f"fast enough ({REQUIRED}x or more)", color=MUTED, fontsize=9)
    labels = {"osnet_x1_0": ("x1.0 (baseline)", (9, 5)), "osnet_x0_5": ("x0.5", (9, 5)),
              "osnet_x0_25": ("x0.25", (9, 5)), "osnet_x0_5_192x96": ("x0.5, 192x96", (9, 3)),
              "osnet_x0_25_192x96": ("x0.25, 192x96", (-8, 10))}
    for r in rows:
        width = "x1_0" if "x1_0" in r["model"] else "x0_5" if "x0_5" in r["model"] else "x0_25"
        int8 = "int8" in r["model"]
        axes.scatter(r["speed_up"], r["mAP"], s=75, marker="s" if int8 else "o", linewidths=1.6, zorder=3,
                     facecolor="#ffffff" if int8 else COLOURS[width], edgecolor=COLOURS[width])
        if r["model"] in labels:
            text, offset = labels[r["model"]]
            if r["model"] == chosen["model"]:
                text += " (chosen)"
            axes.annotate(text, (r["speed_up"], r["mAP"]), xytext=offset, textcoords="offset points",
                          color=INK, fontsize=9, fontweight="bold" if "chosen" in text else "normal",
                          ha="right" if offset[0] < 0 else "left")
    handles = [axes.scatter([], [], s=60, color=c, label=f"OSNet {k.replace('_', '.')}") for k, c in COLOURS.items()]
    handles += [axes.scatter([], [], s=60, color=MUTED, label="FP32"),
                axes.scatter([], [], s=60, marker="s", facecolor="#ffffff", edgecolor=MUTED, label="INT8")]
    axes.legend(handles=handles, frameon=False, fontsize=9, loc="upper right")
    axes.set(xlim=(0, 10), ylim=(65, 87), xlabel="Speed-up over the baseline (end to end, 1 thread, ONNX Runtime)",
             ylabel="Accuracy (mAP, %)")
    axes.set_title("Smaller models give the speed; INT8 falls short on this processor", loc="left",
                   color=INK, fontsize=12)
    axes.grid(color=GRID, linewidth=0.7)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED, length=0)
    axes.spines[:].set_visible(False)
    figure.tight_layout()
    figure.savefig(RESULTS / "variants.png")


def main():
    rows = collect()
    fast_enough = [r for r in rows if r["speed_up"] >= REQUIRED]
    chosen = max(fast_enough, key=lambda r: r["mAP"]) if fast_enough else None
    print(f"{'variant':34} rank1   mAP  speed-up  photos/s   MB")
    for r in rows:
        print(f"{r['model']:34} {r['rank1']:5} {r['mAP']:5} {r['speed_up']:8}x {r['photos_per_second']:9} {r['size_mb']:5}")
    print("chosen by the rule:", chosen and chosen["model"])
    (RESULTS / "variants.json").write_text(json.dumps({"required_speed_up": REQUIRED, "chosen": chosen,
                                                       "variants": rows}, indent=2))
    plot(rows, chosen or {"model": None})


if __name__ == "__main__":
    main()
