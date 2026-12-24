# The Missing Minutes

Turns photos of people into fingerprints, so the same person can be recognised at different cameras from the
whole body. The aim is to measure walking times through a building.

- One-page report: [REPORT.md](REPORT.md)
- Before/after result: [results/table.md](results/table.md)
- Experiment log, including what failed: [NOTES.md](NOTES.md)

## Quick start (Windows, Python 3.11)

Run these in PowerShell, in this folder:

```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-fingerprint.txt
.venv\Scripts\python fingerprint.py --input photos/ --output fingerprints.csv
```

Replace `photos/` with your own folder of photos, each showing one person from head to toe. If Python 3.11 is not
installed, get it from python.org, or use [uv](https://docs.astral.sh/uv/) for the first line:
`uv venv --python 3.11 --seed .venv`

The CSV has one row per photo: the filename and 512 numbers. To compare two photos, multiply their numbers pairwise
and add them up: closer to 1 means more alike. Use `--output fingerprints.npy` for a NumPy file; the matching
filenames go into `fingerprints.names.txt`. Damaged photos are skipped with a warning.

## Reproducing the measurements

Install everything first: `.venv\Scripts\python -m pip install -r requirements.txt`
(this adds PyTorch and OpenVINO). The tests then run with `.venv\Scripts\python -m pytest`.

### Dataset

Download Market-1501 from https://zheng-lab-anu.github.io/Project/project_reid.html
and extract it so that `data/Market-1501-v15.09.15/query` exists. Research use only; do not redistribute.

```
.venv\Scripts\python -m src.data
```

### Baseline accuracy (about 8 minutes)

```
.venv\Scripts\python scripts/download_weights.py
.venv\Scripts\python -m src.evaluate --arch osnet_x1_0 --weights models/weights/osnet_x1_0_market1501.pth --name baseline_pytorch
```

### Baseline speed (about 3 minutes; close other programs and plug in first)

```
.venv\Scripts\python -m scripts.export --arch osnet_x1_0 --weights models/weights/osnet_x1_0_market1501.pth --name osnet_x1_0
.venv\Scripts\python -m src.benchmark --name baseline --batches 1 --seconds 4
```

### All variants (about an hour)

Run after the two baseline steps. This rebuilds every model, including the ones tested in an unseen place.

```
$py = ".venv\Scripts\python"
foreach ($w in "x0_5", "x0_25") {
  & $py -m scripts.export --arch "osnet_${w}" --weights "models/weights/osnet_${w}_market1501.pth" --name "osnet_${w}"
  & $py -m scripts.export --arch "osnet_${w}" --weights "models/weights/osnet_${w}_market1501.pth" --name "osnet_${w}_192x96" --size 192 96
  & $py -m scripts.quantize --onnx "models/exported/osnet_${w}_192x96.onnx" --settings int8_safe_pc
}
foreach ($w in "x1_0", "x0_5", "x0_25") { & $py -m scripts.quantize --onnx "models/exported/osnet_${w}.onnx" }
foreach ($w in "x1_0", "x0_25") {
  & $py -m scripts.export --arch "osnet_${w}" --weights "models/weights/osnet_${w}_msmt17.pth" --name "osnet_${w}_msmt17"
}
$models = Get-ChildItem models/exported/*.onnx
foreach ($m in $models) { & $py -m src.evaluate --onnx $m.FullName --name $m.BaseName }
```

Speed. The first model listed is the baseline. The unsigned INT8 models are measured in a second run:

```
$base = "models/exported/osnet_x1_0.onnx"
$first = ($models | Where-Object { $_.Name -notmatch "msmt17|int8_u8" -and $_.BaseName -ne "osnet_x1_0" }).FullName
$second = ($models | Where-Object { $_.Name -match "int8_u8" }).FullName
& $py -m src.benchmark --name variants --batches 1 --heat 45 --onnx $base $first
& $py -m src.benchmark --name variants_int8_u8 --batches 1 --heat 45 --onnx $base $second
& $py -m src.benchmark --name final --batches 1 --seconds 4 --onnx $base models/exported/osnet_x0_25.onnx
& $py -m scripts.compare_variants
```

### Stress tests

```
foreach ($w in "x1_0", "x0_25") {
  & $py -m src.evaluate --onnx "models/exported/osnet_${w}.onnx" --blur-heads --name "osnet_${w}_blurred"
}
& $py -m scripts.stress
```

### Walking-time simulation (about a minute)

Run the variants and stress tests above first.

```
.venv\Scripts\python -m scripts.walking_time
```

### Before/after table

```
.venv\Scripts\python -m src.benchmark --name pytorch --runtimes pytorch onnxruntime --batches 1 --seconds 4
.venv\Scripts\python -m scripts.make_table
```

## Credits

- Model: OSNet by Kaiyang Zhou, [Torchreid](https://github.com/KaiyangZhou/deep-person-reid), MIT licence.
- Dataset: Zheng et al., "Person Re-identification Meets Image Search", 2015.
