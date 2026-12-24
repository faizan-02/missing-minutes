"""Can the walking times be trusted? A simulation where the true answers are known.

Real fingerprints, invented walks: people pass camera A, walk, and most reach camera B.
The set-up and the definition of "reliable" are in NOTES.md, Phase 7.
Needs the fingerprints cached by src.evaluate. Run: python -m scripts.walking_time
"""
import json
import math
from collections import defaultdict
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import ROOT, load_split
from src.evaluate import normalise

RESULTS = ROOT / "results"
MODELS = {"baseline": "osnet_x1_0", "final": "osnet_x0_25", "final, heads blurred": "osnet_x0_25_blurred",
          "baseline, unseen place": "osnet_x1_0_msmt17", "final, unseen place": "osnet_x0_25_msmt17"}
CROWDS = {"quiet": 2, "normal": 8, "busy": 20}  # people per minute at camera A
WINDOW = (30, 600)  # seconds
MEDIAN_WALK, TAIL, NEVER_ARRIVE = 180, 0.5, 0.2
SLOWDOWN, STUCK_EXTRA, STUCK_SHARE = 60, 600, 0.1
STRANGER_SHARE, LONG_WINDOW = 1 / 3, (30, 1800)
SEEDS, MAX_WRONG, LINKS = 20, 0.05, 59


def photos_by_person_and_camera():
    index = defaultdict(lambda: defaultdict(list))
    for i, p in enumerate(load_split("query") + load_split("gallery")):
        if p.person > 0:
            index[p.person][p.camera].append(i)
    return index


def simulate(rng, index, people, a, b, per_minute, slowdown=0, stuck=False, strangers=False):
    """One session. Returns the photo of each person at A and B, the times, and who reached B."""
    n = len(people)
    walk = MEDIAN_WALK * np.exp(rng.normal(0, TAIL, n))
    slowed = rng.random(n) < 0.5
    walk = walk + slowdown * slowed
    is_stuck = rng.random(n) < STUCK_SHARE
    if stuck:
        walk = walk + STUCK_EXTRA * is_stuck
    leave_a = rng.uniform(0, 60 * n / per_minute, n)
    reached = np.flatnonzero(rng.random(n) >= NEVER_ARRIVE)
    photo_a = np.array([rng.choice(index[p][a]) for p in people])
    photo_b = np.array([rng.choice(index[p][b]) for p in people])[reached]
    # gaps[i, j]: walking time if person i at A is the j-th arrival at B
    gaps = (leave_a + walk)[reached][None, :] - leave_a[:, None]
    if strangers:  # these people are seen at B but never passed A
        gaps[rng.random(n) < STRANGER_SHARE] = np.nan
    return {"walk": walk, "slowed": slowed, "stuck": is_stuck, "reached": reached,
            "photo_a": photo_a, "photo_b": photo_b, "gaps": gaps}


def match(similarity, gaps, threshold, window=WINDOW):
    """Mutual best match inside the time window, above the threshold. Returns row and column numbers."""
    allowed = (gaps >= window[0]) & (gaps <= window[1]) & (similarity >= threshold)
    score = np.where(allowed, similarity, -np.inf)
    best_b, best_a = score.argmax(1), score.argmax(0)
    rows = np.arange(len(score))
    keep = (best_a[best_b] == rows) & np.isfinite(score[rows, best_b])
    return rows[keep], best_b[keep]


def slower_p_value(slow, other):
    """Mann-Whitney test (normal approximation; times are continuous, so there are no ties)."""
    n, m = len(slow), len(other)
    if min(n, m) < 5:
        return 1.0, 0.0
    ranks = np.argsort(np.argsort(np.concatenate([slow, other]))) + 1
    u = ranks[:n].sum() - n * (n + 1) / 2
    z = (u - n * m / 2) / math.sqrt(n * m * (n + m + 1) / 12)
    return math.erfc(abs(z) / math.sqrt(2)), z


def measure(session, rows, cols):
    """Compare what the system would report with the truth."""
    reported = session["gaps"][rows, cols]
    passed_a = ~np.isnan(session["gaps"]).all(1)
    walkers = session["reached"][passed_a[session["reached"]]]
    truth = session["walk"][walkers]
    right = session["reached"][cols] == rows
    arrived = np.isin(rows, session["reached"])
    close = arrived & (np.abs(reported - session["walk"][rows]) <= 0.1 * session["walk"][rows])
    p, z = slower_p_value(reported[session["slowed"][rows]], reported[~session["slowed"][rows]])
    stuck_walkers = session["stuck"][walkers].sum()
    out = {"matches": len(rows), "walkers": len(truth), "right": int(right.sum()), "personal_ok": int(close.sum()),
           "detected": bool(p < 0.05 and z > 0), "any_alarm": bool(p < 0.05),
           "stuck_walkers": int(stuck_walkers), "stuck_right": int((right & session["stuck"][rows]).sum())}
    out["times"], out["true_times"] = reported, truth
    if len(rows) >= 5:
        personal = np.abs(reported - session["walk"][rows])[arrived]
        out.update(median_error=float(np.median(reported) - np.median(truth)),
                   p90_error=float(np.percentile(reported, 90) - np.percentile(truth, 90)),
                   median_true=float(np.median(truth)), p90_true=float(np.percentile(truth, 90)),
                   personal_error=float(personal.mean()) if len(personal) else None)
        slow, other = reported[session["slowed"][rows]], reported[~session["slowed"][rows]]
        if min(len(slow), len(other)) >= 5:
            out["measured_slowdown"] = float(np.median(slow) - np.median(other))
    return out


def summarise(sessions):
    total = {k: sum(s[k] for s in sessions) for k in ("matches", "walkers", "right", "personal_ok")}
    usable = [s for s in sessions if "median_error" in s]
    out = {"sessions": len(sessions), "sessions_with_5_matches": len(usable),
           "matches_per_session": round(total["matches"] / len(sessions), 1),
           "walkers_correctly_matched_percent": round(100 * total["right"] / total["walkers"], 1),
           "matches_wrong_percent": round(100 * (1 - total["right"] / max(1, total["matches"])), 1),
           "personal_times_within_10_percent": round(100 * total["personal_ok"] / max(1, total["matches"]), 1),
           "personal_mean_abs_error_s": round(float(np.mean([s["personal_error"] for s in usable
                                                             if s["personal_error"] is not None])), 1)}
    for name in ("median", "p90"):
        errors = np.array([s[f"{name}_error"] for s in usable])
        true = np.array([s[f"{name}_true"] for s in usable])
        out[f"{name}_bias_s"] = round(float(errors.mean()), 1)
        out[f"{name}_typical_abs_error_s"] = round(float(np.median(np.abs(errors))), 1)
        out[f"{name}_error_range_90_percent_s"] = [round(float(x), 1) for x in np.percentile(errors, [5, 95])]
        # A session with too few matches gives no usable answer, so it counts as a failure
        out[f"{name}_sessions_within_10_percent"] = round(
            100 * float((np.abs(errors) < 0.1 * true).sum()) / len(sessions), 1)
    return out


def pooled_median_ok(sessions, size):
    """Percent of medians within 10% of the truth when `size` sessions of one camera pair are combined."""
    groups = [sessions[i:i + size] for i in range(0, len(sessions), size)]  # SEEDS sessions per pair, in order
    ok = [abs(np.median(np.concatenate([s["times"] for s in g])) / np.median(np.concatenate(
        [s["true_times"] for s in g])) - 1) < 0.1 for g in groups]
    return {"matches": round(sum(s["matches"] for s in sessions) / len(groups)), "within_10_percent": round(
        100 * float(np.mean(ok)), 1)}


def choose_threshold(features, index, people, pairs):
    """Lowest threshold with at most 5% wrong matches in a normal crowd, on the tuning half."""
    found = []
    for a, b in pairs:
        for seed in range(5):
            rng = np.random.default_rng([99, a, b, seed])
            s = simulate(rng, index, people[a, b], a, b, CROWDS["normal"])
            similarity = features[s["photo_a"]] @ features[s["photo_b"]].T
            rows, cols = match(similarity, s["gaps"], -1)
            found.append(np.stack([similarity[rows, cols], s["reached"][cols] == rows], 1))
    found = np.concatenate(found)
    grid = np.arange(0.2, 1.0, 0.01)
    wrong = np.array([1 - k[:, 1].mean() if len(k := found[found[:, 0] >= t]) >= 50 else np.nan for t in grid])
    passing = np.flatnonzero(wrong <= MAX_WRONG)
    best = passing[0] if len(passing) else int(np.nanargmin(wrong))
    return round(float(grid[best]), 2), round(100 * float(wrong[best]), 1)


def plot(rows):
    """Normal crowd with strangers: error of the median, and how often a real slowdown is noticed."""
    rows = [r for r in rows if r["crowd"] == "normal"][::-1]
    ink, muted, places = "#191919", "#666666", np.arange(len(rows))
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150, sharey=True)
    for y, r in zip(places, rows):
        left.plot(r["median_error_range_90_percent_s"], [y, y], color="#84b9f3", linewidth=4, solid_capstyle="round")
        left.scatter(r["median_bias_s"], y, color="#257de0", s=55, zorder=3)
        right.barh(y, r["slowdown_detected_percent"], height=0.5, color="#257de0")
        right.text(r["slowdown_detected_percent"] + 1.5, y, f"{r['slowdown_detected_percent']:.0f}%", va="center",
                   fontsize=9, color=ink)
    left.axvline(0, color=muted, linewidth=0.8, zorder=0)
    left.set_title("Error in the median time", loc="left", fontsize=10, color=ink)
    left.set(yticks=places, yticklabels=[r["matcher"] for r in rows], xlabel="Seconds (dot: average, bar: 90% of sessions)")
    right.set_title("Sessions where a 60 s slowdown is noticed", loc="left", fontsize=10, color=ink)
    right.set(xlim=(0, 100), xlabel="% of sessions")
    for axes in (left, right):
        axes.grid(axis="x", color="#e6e6e6", linewidth=0.7)
        axes.set_axisbelow(True)
        axes.tick_params(length=0, colors=muted)
        axes.spines[:].set_visible(False)
    figure.tight_layout()
    figure.savefig(RESULTS / "walking_time.png")


def main():
    index = photos_by_person_and_camera()
    features = {label: normalise(np.load(ROOT / "data" / "cache" / f"{m}.npy")) for label, m in MODELS.items()}
    everyone = np.random.default_rng(0).permutation(sorted(index))
    halves = {"tune": set(everyone[::2].tolist()), "test": set(everyone[1::2].tolist())}
    pairs = list(combinations(range(1, 7), 2))
    people = {half: {(a, b): sorted(p for p in ids if a in index[p] and b in index[p]) for a, b in pairs}
              for half, ids in halves.items()}
    sizes = [len(p) for p in people["test"].values()]
    print("test people per camera pair:", min(sizes), "to", max(sizes))

    thresholds = {}
    for label in MODELS:
        thresholds[label], wrong = choose_threshold(features[label], index, people["tune"], pairs)
        print(f"threshold {label}: {thresholds[label]} (wrong on tuning half {wrong}%)")

    sessions = defaultdict(list)  # (scenario, crowd, matcher) -> one entry per session
    scenarios = {"normal walk": {}, "one group slowed": {"slowdown": SLOWDOWN}, "some people stuck": {"stuck": True},
                 "stuck, 30-minute window": {"stuck": True}, "strangers": {"strangers": True},
                 "strangers, one group slowed": {"strangers": True, "slowdown": SLOWDOWN}}
    for scenario, change in scenarios.items():
        window = LONG_WINDOW if "30-minute" in scenario else WINDOW
        for crowd, per_minute in CROWDS.items():
            for a, b in pairs:
                for seed in range(SEEDS):
                    rng = np.random.default_rng([1, a, b, seed])  # same people and times for every scenario
                    s = simulate(rng, index, people["test"][a, b], a, b, per_minute, **change)
                    scores = {k: (f[s["photo_a"]] @ f[s["photo_b"]].T, thresholds[k]) for k, f in features.items()}
                    scores["random"] = rng.random(s["gaps"].shape), 0
                    truth = np.zeros(s["gaps"].shape)
                    truth[s["reached"], np.arange(len(s["reached"]))] = 1
                    scores["perfect"] = truth, 0.5
                    for matcher, (similarity, threshold) in scores.items():
                        sessions[scenario, crowd, matcher].append(measure(s, *match(similarity, s["gaps"], threshold, window)))

    matchers = ["perfect", *MODELS, "random"]
    table = []
    for crowd in CROWDS:
        for m in matchers:
            plain, slowed = sessions["normal walk", crowd, m], sessions["one group slowed", crowd, m]
            stuck = sessions["some people stuck", crowd, m]
            shifts = [s["measured_slowdown"] for s in slowed if "measured_slowdown" in s]
            table.append({"crowd": crowd, "matcher": m, **summarise(plain),
                          "slowdown_detected_percent": round(100 * np.mean([s["detected"] for s in slowed]), 1),
                          "false_alarm_percent": round(100 * np.mean([s["any_alarm"] for s in plain]), 1),
                          "measured_slowdown_s": round(float(np.mean(shifts)), 1) if shifts else None,
                          "stuck_people_found_percent": round(100 * sum(s["stuck_right"] for s in stuck)
                                                              / sum(s["stuck_walkers"] for s in stuck), 1),
                          "stuck_p90_bias_s": summarise(stuck)["p90_bias_s"]})

    strangers = [{"crowd": crowd, "matcher": m, **summarise(sessions["strangers", crowd, m]),
                  "slowdown_detected_percent": round(100 * np.mean(
                      [s["detected"] for s in sessions["strangers, one group slowed", crowd, m]]), 1)}
                 for crowd in CROWDS for m in matchers]
    plot(strangers)
    long_window = []
    for m in matchers:
        group = sessions["stuck, 30-minute window", "normal", m]
        long_window.append({"matcher": m, "stuck_people_found_percent": round(
            100 * sum(s["stuck_right"] for s in group) / sum(s["stuck_walkers"] for s in group), 1),
            "matches_wrong_percent": summarise(group)["matches_wrong_percent"],
            "p90_bias_s": summarise(group)["p90_bias_s"]})
    pooling = {m: {str(size): pooled_median_ok(sessions["normal walk", "normal", m], size) for size in (1, 5, 10)}
               for m in matchers}

    chain = {f"{100 * p:g}%": 100 * p**LINKS for p in (0.8, 0.9, 0.95, 0.99, 0.999)}
    measured = {r["matcher"]: {"per_link_percent": r["walkers_correctly_matched_percent"],
                               "all_59_links_percent": 100 * (r["walkers_correctly_matched_percent"] / 100)**LINKS}
                for r in table if r["crowd"] == "normal" and r["matcher"] in MODELS}
    result = {"test_people_per_pair": [min(sizes), max(sizes)], "thresholds": thresholds, "table": table,
              "with_strangers": strangers, "stuck_with_30_minute_window": long_window, "pooling": pooling,
              "chain_59_links_percent": chain, "chain_measured": measured,
              "per_link_needed_for_50_percent": round(100 * 0.5**(1 / LINKS), 2)}
    (RESULTS / "walking_time.json").write_text(json.dumps(result, indent=2))

    for title, rows in (("NO STRANGERS", table), ("WITH STRANGERS", strangers)):
        print(f"{title}\ncrowd  matcher                 matches found% wrong% | median bias ok% | p90 bias ok% | person ok%"
              " | slowdown found%")
        for r in rows:
            print(f"{r['crowd']:7}{r['matcher']:24}{r['matches_per_session']:6}"
                  f"{r['walkers_correctly_matched_percent']:7}{r['matches_wrong_percent']:7} |{r['median_bias_s']:6}"
                  f"{r['median_sessions_within_10_percent']:6} |{r['p90_bias_s']:7}{r['p90_sessions_within_10_percent']:6}"
                  f" |{r['personal_times_within_10_percent']:6} |{r['slowdown_detected_percent']:6}")
    print("stuck, 10-minute window:", [(r["matcher"], r["stuck_people_found_percent"], r["stuck_p90_bias_s"])
                                       for r in table if r["crowd"] == "normal"])
    print("stuck, 30-minute window:", *long_window, "pooling:", *pooling.items(), sep="\n  ")
    print("chain:", {k: f"{v:.3g}%" for k, v in chain.items()}, "\nmeasured:", measured)


if __name__ == "__main__":
    main()
