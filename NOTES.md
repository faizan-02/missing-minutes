# Experiment log

## Phase 1: setup and data (2026-12-23)

**Source.** Market-1501 v15.09.15, from the Google Drive link on the authors' page:
https://zheng-lab-anu.github.io/Project/project_reid.html
SHA-256 of the zip: `416bb77b5a2449b32e936f623cbee58becf1a9e7e936f36380cb8f9ab928fe96`

**Licence.** No formal licence file is in the zip. Its `readme.txt` says:
"This dataset should be used for research only. Please DO NOT distribute or use it for commercial purpose."
It also asks users to cite Zheng et al., "Person Re-identification Meets Image Search", 2015.
Consequences: `data/` and `results/contact_sheet.png` (which contains dataset photos) are ignored by git.
A real building deployment would need different data and permission.

**Counts** (`results/dataset.json`, from `python -m src.data`):

| Split | Files | Junk (-1) | Without junk | Distractors (0000) | Identities |
|---|---|---|---|---|---|
| train | 12,936 | 0 | 12,936 | 0 | 751 |
| query | 3,368 | 0 | 3,368 | 0 | 750 |
| gallery | 19,732 | 3,819 | 15,913 | 2,798 | 750 |

**Correction to the brief.** The brief expects 19,732 gallery images after dropping junk.
19,732 is the count before dropping it; 15,913 remain. The data is complete: the dataset's
own readme also gives 19,732 for the whole folder. Junk is ignored in scoring, so this does
not affect Rank-1 or mAP.

**Problem found.** 24 files (6 query, 18 gallery) end in `.jpg.jpg`. The first strict filename
pattern rejected them. The loader now accepts them, and a test covers this.

## Phase 2: baseline accuracy (2026-12-23)

**Model.** OSNet x1.0, Market-1501 weights from the Torchreid model zoo (MIT licence, Kaiyang Zhou).
`src/osnet.py` is copied unchanged from commit f8cd150, with the licence at the top.
Weights SHA-256: `2809d3227f7d078f6045f7feb874a34d0684f0e0057b264b99adccf7d4519154`

**Result** (`results/accuracy_baseline_pytorch.json`; 3,368 queries, 15,913 gallery photos):

| | Rank-1 | Rank-5 | mAP |
|---|---|---|---|
| Published | 94.2 | - | 82.6 |
| Ours, same method (Euclidean, raw features) | 94.36 | 97.83 | 82.55 |
| Ours, cosine (L2-normalised features) | 94.24 | 97.80 | 83.57 |

**Decision, fixed before testing any faster model.** Use the Euclidean row only to check against
the published numbers. Use the cosine row for every before/after comparison, because
`fingerprint.py` will output normalised fingerprints.

**Problems found.**
- The weights use PyTorch's old file format, which safe loading refuses. Unrestricted loading can run
  code hidden in a file, so the loader only allows the four names plain weights need.
- The first evaluation set-up managed about 20 photos/s in a short trial. Six single-thread workers
  reached about 40, with the same features. These are rough trial figures, not benchmark results.
- For Phase 3: only about 2.4 GB of RAM was free, mostly because of VS Code and Chrome, and Windows was
  on the Balanced power plan. Close other programs before benchmarking.

## Phase 3: baseline speed (2026-12-24)

**Rule, written before running.** Chosen runtime = ONNX Runtime or OpenVINO, whichever has the higher
end-to-end photos/s at 1 thread, comparing each at its best batch size. Batch size = the smallest one
within 5% of that runtime's best 1-thread speed (small batches mean less waiting).

**Export check** (`results/export_osnet_x1_0.json`): on 130 training photos, the lowest cosine similarity
to PyTorch is above 0.9999998 for both ONNX Runtime and OpenVINO, at batch sizes 1 and 8.

**Choice: ONNX Runtime, batch size 1.** In the sweep (`results/speed_baseline_sweep.json`), the best
1-thread end-to-end speeds were 45.6 photos/s for ONNX Runtime and 43.2 for OpenVINO, both at batch 4.
ONNX Runtime at batch 1 gave 44.7, within 5% of its best, so the rule picks batch 1.
The margin over OpenVINO is only about 5%, and OpenVINO is faster with 6 threads. We keep the rule because
1 thread is the main result.

**Baseline** (`results/speed_baseline.json`; batch 1, 5 rounds of 4 s, after 60 s of heat-up):

| Runtime | Threads | Model only, photos/s | End to end, photos/s | Median / p95 latency, end to end | Spread (max-min) |
|---|---|---|---|---|---|
| **ONNX Runtime** | **1** | **46.8** | **44.2** | **22.6 / 24.9 ms** | **4.8%** |
| OpenVINO | 1 | 44.0 | 41.7 | 23.6 / 26.4 ms | 5.6% |
| PyTorch | 1 | 22.9 | 22.2 | 44.9 / 49.7 ms | 3.7% |
| ONNX Runtime | 6 | 93.3 | 78.2 | 13.4 / 15.0 ms | 12.0% |
| OpenVINO | 6 | 113.4 | 93.2 | 10.6 / 13.2 ms | 13.4% |
| PyTorch | 6 | 28.9 | 27.5 | 36.7 / 40.6 ms | 8.9% |

Processor time confirms that the 1-thread runs really used one core (`cores_used` is 1.0 to 1.03).

**Problems found.**
- Without heat-up, 6-thread speed fell almost every round as the laptop got hot (ONNX Runtime 87, 82, 81,
  79, 78; `results/speed_baseline_no_heatup.json`). The benchmark now runs at full load for 60 s first.
- After that, the 6-thread spread is still 12 to 13% for ONNX Runtime and OpenVINO, just over the 10% target.
  It comes from one slow round each (69.0 against about 78; 81.9 against about 93). The cause was not
  confirmed; other programs such as Chrome were open. The median is reported.
- All runs were in Windows "best power efficiency" mode, plugged in. The benchmark records the mode.
  Every before/after comparison must use the same mode, so Phase 4 re-measures the baseline in the same run.
- Photos are read from memory after a first pass, and Market-1501 photos are only 64x128 pixels. Decoding
  larger camera images would take longer.

## Phase 4: make it faster (2026-12-24)

**Variant list and rule, written before any Phase 4 result.** All in ONNX Runtime, batch size 1.

| Input | Models | Versions of each |
|---|---|---|
| 256x128 | x1.0, x0.5, x0.25 | FP32, INT8 default, INT8 safe, INT8 safe per channel |
| 192x96 | x0.5, x0.25 | FP32, INT8 safe per channel |

- INT8 default: ONNX Runtime's default static quantization settings.
- INT8 safe: the same with `reduce_range` (7-bit weights), the overflow protection from trap 4.
- INT8 safe per channel: also gives each channel its own scale. OSNet has many depthwise layers, which often
  lose accuracy with one shared scale.
- Calibration uses about 300 training photos and no test photos.
- The brief tries 192x96 only on the best variant. Fixing the 192x96 list in advance avoids picking it by test score.

**Rule:** the highest mAP (cosine) among variants at least 4.5x faster than x1.0 FP32, end to end, 1 thread.
The speed-up is the median of the per-round ratios, with baseline and variant measured in the same round.
All models, including the baseline, use the same photo preparation code.

**Amendment, made after the speed results but before any Phase 4 accuracy result.** Every INT8 variant was
slower than its FP32 version. With ONNX Runtime's default signed activations, 57 of the 187 convolutions in
x0.5 stay unconverted and hundreds of format conversions are added. Unsigned activations (`QUInt8`) convert all
187. To give INT8 a fair chance, six variants are added: x1.0, x0.5 and x0.25 at 256x128, each as
`int8_u8` (no overflow protection) and `int8_u8_safe_pc` (overflow protection, per channel). The rule is unchanged.

**All variants** (`results/variants.json`, plot in `results/variants.png`; 1 thread, end to end):

| Variant | Rank-1 | mAP | Speed-up | MB |
|---|---|---|---|---|
| x0_25_192x96 | 86.25 | 66.84 | 9.14x | 1.54 |
| x0_25 | 91.48 | 77.39 | 5.99x | 1.54 |
| x0_5_192x96 | 89.46 | 73.12 | 4.69x | 3.24 |
| x0_25_192x96_int8_safe_pc | 86.64 | 66.58 | 4.55x | 1.07 |
| x0_25_int8_u8_safe_pc | 91.12 | 76.75 | 3.65x | 1.07 |
| x0_25_int8_u8 | 90.47 | 75.44 | 3.61x | 1.01 |
| x0_25_int8_safe_pc | 91.15 | 76.75 | 3.14x | 1.07 |
| x0_25_int8_safe | 89.82 | 74.16 | 3.03x | 1.01 |
| x0_25_int8 | 90.59 | 75.45 | 3.00x | 1.01 |
| x0_5 | 92.90 | 81.26 | 2.82x | 3.24 |
| x0_5_192x96_int8_safe_pc | 87.35 | 69.48 | 2.80x | 1.56 |
| x0_5_int8_u8_safe_pc | 92.04 | 78.93 | 2.44x | 1.55 |
| x0_5_int8_u8 | 91.27 | 78.19 | 2.40x | 1.45 |
| x0_5_int8 | 91.24 | 78.18 | 1.73x | 1.45 |
| x0_5_int8_safe_pc | 92.07 | 78.93 | 1.69x | 1.56 |
| x0_5_int8_safe | 88.27 | 70.53 | 1.67x | 1.45 |
| x1_0_int8_u8 | 93.08 | 80.84 | 1.25x | 3.0 |
| x1_0_int8_u8_safe_pc | 93.88 | 82.61 | 1.24x | 3.21 |
| x1_0 | 94.24 | 83.57 | 1.00x | 9.37 |
| x1_0_int8_safe | 92.13 | 77.89 | 0.78x | 3.0 |
| x1_0_int8 | 92.96 | 80.83 | 0.77x | 3.0 |
| x1_0_int8_safe_pc | 93.97 | 82.62 | 0.77x | 3.21 |

The `int8_u8` rows come from a second speed run (`results/speed_variants_int8_u8.json`), each compared with the
baseline in its own run. That run was slower overall: the laptop had just finished 45 minutes of accuracy tests.
x0.25 FP32 measured 5.99x in the first run and 5.38x in the second; x0.5 at 192x96 measured 4.69x and 4.31x.

**Chosen by the rule: OSNet x0.25, FP32, 256x128.** Cost against the baseline: 2.76 points of Rank-1 and 6.17 of mAP.

**Final head-to-head** (`results/speed_final.json`; 5 rounds of 4 s after 60 s of heat-up, new photo preparation):

| Model | Threads | Model only, photos/s | End to end, photos/s | p95 latency | Speed-up (range over rounds) |
|---|---|---|---|---|---|
| x1_0 | 1 | 41.8 | 39.9 | 27.63 ms | 1.0x (1.0 to 1.0) |
| x0_25 | 1 | 314.1 | 240.9 | 5.45 ms | 6.04x (5.95 to 6.16) |
| x1_0 | 6 | 78.3 | 69.1 | 16.24 ms | 1.0x (1.0 to 1.0) |
| x0_25 | 6 | 347.8 | 233.3 | 5.29 ms | 3.37x (3.35 to 3.44) |

**What did not work**
- INT8 with ONNX Runtime's default settings made every model slower than its own FP32 version.
- INT8 with unsigned activations helped only x1.0 (1.25x). x0.5 and x0.25 were still slower than their FP32
  versions. This processor has no VNNI instructions, which INT8 speed normally depends on.
- Overflow protection alone (`reduce_range`) lowered accuracy (x0.5: 78.18 to 70.53 mAP). It only helped when
  combined with per-channel scales (78.93). So the loss seen here is mainly from coarse scales, not overflow.
- 192x96 input is fast but costs a lot of accuracy (x0.25: 77.39 to 66.84 mAP). The models were trained at 256x128.
- With 6 threads the speed-up is only 3.37x, below 4x. A small model gains little from splitting one photo's work
  over six cores, while the baseline gains more. The 4x claim is therefore for 1 thread only.

**Photo preparation.** It took about a quarter of x0.25's time. Handling one colour channel at a time cut it from
about 1.02 to 0.70 ms per photo in a quick trial (not a saved result), with differences below 1e-6. The baseline uses
it too. Accuracy of the baseline and the chosen model was measured again with the new code and did not change. The other
variants were measured with the old code; they could not overtake the choice, because those with higher mAP reach at
most 2.82x.

**Limit.** The variant was picked using test-set mAP, by a rule fixed in advance. With 22 variants the chosen score could
still be slightly flattering, although its published mAP (75.0, Euclidean) matches ours (74.94).

## Phase 5: skipped (2026-12-24)

Optional in the brief. The speed target was already met, so distillation to recover accuracy was not tried.
It is the first thing to try if more accuracy is needed.

## Phase 6: stress tests (2026-12-24)

**Set-up, written before running.** Models: baseline (x1.0) and final (x0.25), both FP32 in ONNX Runtime, cosine.
- Head blur: strong Gaussian blur on the top 18% of every query and gallery photo, before resizing.
- Camera pairs: queries from one camera, gallery limited to one other camera, for all 30 ordered pairs.
- Unseen place: weights trained on MSMT17, tested on Market-1501. Added for x0.25 as well as x1.0, because
  x0.25 is the model that would be used.
- Queue: 10 minutes, random (Poisson) arrivals averaging 120/s, with a 30 s burst averaging 150/s every 2 minutes.

**Accuracy under stress** (`results/accuracy_*_blurred.json`, `results/accuracy_*_msmt17.json`; cosine, Rank-1 / mAP):

| | Normal | Heads blurred | Unseen place (trained on MSMT17) |
|---|---|---|---|
| Baseline x1.0 | 94.24 / 83.57 | 90.47 / 75.80 | 66.48 / 40.03 |
| Final x0.25 | 91.48 / 77.39 | 86.79 / 69.14 | 59.83 / 33.63 |

Check against the model zoo, Euclidean: x1.0 from MSMT17 gives 66.33 / 37.37 (published 66.6 / 37.5) and
x0.25 gives 59.77 / 31.01 (published 59.9 / 31.0).

1. **Head blur** costs the final model 4.7 points of Rank-1 and 8.3 of mAP, so part of its accuracy came from heads
   and hair. The blur also covers background beside the head, so it is somewhat harsher than real face blurring.
   The models were not retrained on blurred photos.
2. **Camera pairs** (`results/stress.json`, `results/camera_pairs.png`): the final model's Rank-1 runs from 79.0
   (camera 5 to 1) to 92.9 (camera 3 to 2), so one average hides weak links. Searching one camera at a time is not
   the same task as the standard test, so these figures are not directly comparable with 91.48.
3. **Unseen place:** in a place it was not trained on, the final model finds the right person first only about 60% of
   the time. This is the most realistic guide to a new building without local training data.
4. **Queue** (`results/stress.json`, `results/queue.png`): after 10 minutes the baseline has 58,693 photos waiting and
   still growing; the final model never has more than 15 waiting (0.08 s).

**Limit of the queue result.** It assumes the camera computer gains the same 6.04x as this laptop does on 1 thread. If it
only gained the 6-thread ratio (3.37x, about 101 photos/s), it would not keep up: 16,037 photos would be waiting after
10 minutes. This has to be measured on the real camera computer.

## Phase 7: can the walking times be trusted? (2026-12-24)

**Set-up, written before running** (`scripts/walking_time.py`):
- One real photo per person at camera A and one at camera B, from the test identities. All camera pairs are used, so
  no easy pair is picked. Half of the identities set the threshold; the other half give the results.
- True walking time: median 180 s with a long tail (log-normal, sigma 0.5). 20% never reach camera B.
- Crowds: quiet 2, normal 8, busy 20 people per minute. 20 random seeds per camera pair.
- Time window: 30 to 600 s. Match = mutual best inside the window and similarity above the threshold.
- Threshold for each model: the lowest one with at most 5% wrong matches in a normal crowd, on the tuning half.
- Slowdown test: a random half of the people (as if they used another entrance) take 60 s longer. Detected = the two
  groups differ with p < 0.05 (Mann-Whitney) and the slowed group is slower. False alarms: same test, no slowdown.
- Stuck test (added): 10% of people take 10 minutes longer. How many appear in the results at all?
- Extra matchers (added): perfect matching (the ceiling), and models with blurred heads or trained in another place.

**What counts as reliable, fixed in advance:** a session's median or 90th percentile is reliable if the error is under
10% of the true value in at least 90% of sessions, AND the matcher detects the slowdown clearly more often than random
matching. One person's time is reliable if at least 95% of reported times are within 10% of the truth.

**Additions, made after seeing the first run.** The set-up above and the definition of "reliable" did not change.
- Strangers: one third of the people never pass camera A but do appear at camera B. The first set-up had none, which
  is too kind, because in a building people also join from other places. Thresholds are not re-tuned.
- Long window: the stuck test again with a 30-minute window. With a 10-minute window, a 10-minute delay is always
  lost, so the first stuck result (0% found) was guaranteed by the set-up.
- Pooling: medians over 5 or 10 sessions of the same camera pair, to see whether more matches repair a noisy median.

**Results** (`results/walking_time.json`, `results/walking_time.png`; 300 simulated sessions per row, 15 camera pairs x 20
seeds; 79 to 328 test people per pair). Normal crowd, with strangers:

| Matcher | Matches per session | Real walkers matched | Matches wrong | Median within 10% | 90th percentile within 10% | Personal times within 10% | Slowdown noticed |
|---|---|---|---|---|---|---|---|
| Perfect | 112 | 99.2% | 0.0% | 100.0% | 97.3% | 100.0% | 88.0% |
| Baseline | 112 | 93.4% | 6.2% | 99.3% | 84.3% | 93.9% | 85.3% |
| Final | 111 | 90.8% | 7.6% | 97.3% | 81.0% | 92.6% | 83.0% |
| Final, heads blurred | 107 | 86.7% | 8.9% | 95.3% | 70.0% | 91.3% | 79.3% |
| Baseline, unseen place | 30 | 25.2% | 5.4% | 61.7% | 54.0% | 94.9% | 35.7% |
| Final, unseen place | 14 | 11.6% | 5.1% | 39.3% | 28.0% | 95.0% | 14.0% |
| Random | 76 | 1.1% | 98.3% | 3.3% | 0.3% | 7.4% | 2.3% |

Quiet and busy crowds give the same picture. All rows are in the JSON file.

**What it means, using the definition fixed in advance**
- **Median of many people: reliable** for a model trained on the same cameras, even with blurred heads (at least 95.3% of
  sessions within 10% in every crowd, against 0.7 to 13.3% for random matching).
- **In an unseen place: not reliable per session** (39 to 42% for the final model). The cause is too few matches, not a
  large bias (0.5 to 4.5 s). Without strangers, combining 10 sessions (about 208 matches) gave 96.7%. Those sessions
  reuse the same people, so this is encouraging but not proof. Thresholds also needed labelled local photos.
- **Slowest 10% (90th percentile): not reliable.** It passes without strangers (at least 92.7%), but not with them.
- **One person's time: not reliable** once strangers are present (91.3% within 10%, below the 95% needed). Without
  strangers it does pass in our set-up, which goes against the starting hypothesis in the brief.
  The 95.0% for the unseen place comes from a strict threshold that leaves 88% of people without any time.
- **Stuck people disappear.** With a 10-minute window, nobody delayed by 10 minutes is ever reported, and the 90th
  percentile is 248 s too low. A 30-minute window finds 86.0% of them, with 3.0% wrong matches (no strangers).
- **Random matching reports a believable but wrong median** (about 100 s too long) and notices a 60 s slowdown no more
  often than chance. A plausible-looking median proves nothing by itself.
- **Following one person through 59 links:** at 95% per link 4.85% of people are followed all the way, at 99% 55.3%.
  With the final model's measured 89.9% it is 0.19%. A 50% chance needs 98.83% per link.

**Limits.** Walks are invented; only the photos are real. Walking time does not depend on clothing here, so any bias from
people who are easy to match is not measured. Each person has one photo per camera and there are at most 328 people per
pair. In the first set-up the threshold search ended at the lowest value tried (0.2) for the locally trained models, so
the threshold did almost nothing. Re-tuning it with strangers present could reduce wrong matches.

## Phase 8: the command and the table (2026-12-25)

- `fingerprint.py` needs only `requirements-fingerprint.txt` (no PyTorch). `requirements.txt` is for repeating the
  measurements. The table is `results/table.md`, built by `scripts/make_table.py`.
- **Fresh-install test:** only the files git would share (78 files, no dataset files) were copied to two new folders,
  each with a new Python 3.11 environment made with uv. Quick start: 198 photos and one damaged file gave 198
  fingerprints and one warning, at 244.0 photos/s. The fingerprints matched the evaluated ones (cosine above 0.9999998).
  Full install: 19 tests passed; the one that needs the dataset was skipped (it passes in the main folder).
  Both tests ran on this laptop. No second computer was tried.
- **PyTorch speed measured again** (`results/speed_pytorch.json`), because the Phase 3 figure used another power mode
  and the older photo preparation: 24.3 photos/s, against 45.8 for ONNX Runtime in the same run.
- **The final comparison was repeated** (`results/speed_final_repeat.json`), because the baseline ran at 39.9 photos/s in
  the Phase 4 run and at 45.8 now. The repeat gave 45.4 before and 295.5 after: 6.57x (rounds 5.94 to 6.61), and 3.54x with
  6 threads. Speeds in photos/s depend on the laptop's condition, probably heat; the ratio is steadier. The table keeps
  the first and lower result, 6.04x.

## Phase 9: report and final review (2026-12-25)

REPORT.md was checked number by number against `results/`. Problems found in the review, and what was done:
- The report first quoted 86% of stuck people found with a 30-minute window. That figure is for visible heads, while the
  text around it is about blurred heads. It now gives the matching 80% (79.7).
- The README did not say how to rebuild all variants. The commands are there now; they were dry-run, not run in full.
- `src/benchmark.py` would have crashed on a computer without PowerShell. It now records "unknown" instead.

Limits that remain:
- Everything ran on one laptop. The speed-up on the real camera computer is unknown.
- The stuck-people result comes from the set-up without strangers.
- A few figures in this log come from quick trials and have no results file. They are marked as rough or trial figures,
  or describe a diagnosis. None of them is used in the report or the table.
