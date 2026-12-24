"""Load Market-1501 and parse its filenames.

Example: 0002_c1s1_000451_03.jpg = person 2, camera 1, sequence 1, frame 451.
Person 0 is a distractor (a wrong answer that stays in the gallery).
Person -1 is junk (ignored by the standard protocol).

Run `python -m src.data` to print the counts and save a contact sheet.
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "Market-1501-v15.09.15"
SPLITS = {"train": "bounding_box_train", "query": "query", "gallery": "bounding_box_test"}
JUNK, DISTRACTOR = -1, 0
NAME = re.compile(r"^(-1|\d{4})_c(\d)s(\d)_(\d+)_(\d+)(?:\.jpg)+$")  # a few real files end in .jpg.jpg


@dataclass(frozen=True)
class Photo:
    path: Path
    person: int
    camera: int
    sequence: int
    frame: int


def parse_name(path):
    path = Path(path)
    match = NAME.match(path.name)
    if not match:
        raise ValueError(f"Not a Market-1501 filename: {path.name}")
    person, camera, sequence, frame, _box = map(int, match.groups())
    return Photo(path, person, camera, sequence, frame)


def load_split(split, root=DEFAULT_DATA, keep_junk=False):
    folder = Path(root) / SPLITS[split]
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} not found. See README.md for the download step.")
    photos = [parse_name(p) for p in sorted(folder.glob("*.jpg"))]
    return photos if keep_junk else [p for p in photos if p.person != JUNK]


def summarise(split, root=DEFAULT_DATA):
    everything = load_split(split, root, keep_junk=True)
    people = Counter(p.person for p in everything)
    return {
        "files_in_folder": len(everything),
        "junk": people[JUNK],
        "images_without_junk": len(everything) - people[JUNK],
        "distractors": people[DISTRACTOR],
        "identities": len(set(people) - {JUNK, DISTRACTOR}),
        "cameras": sorted({p.camera for p in everything}),
    }


def contact_sheet(photos, output, people=5, seed=0):
    """One row per person, one column per camera."""
    by_person = defaultdict(dict)
    for photo in photos:
        if photo.person > 0:
            by_person[photo.person].setdefault(photo.camera, photo)
    cameras = sorted({p.camera for p in photos})
    most = max(len(seen) for seen in by_person.values())
    candidates = sorted(pid for pid, seen in by_person.items() if len(seen) == most)
    chosen = sorted(random.Random(seed).sample(candidates, people))

    width, height, gap, left, top = 128, 256, 8, 70, 24
    sheet = Image.new("RGB", (left + len(cameras) * (width + gap), top + people * (height + gap)), "white")
    draw = ImageDraw.Draw(sheet)
    for col, camera in enumerate(cameras):
        draw.text((left + col * (width + gap), 6), f"camera {camera}", fill="black")
    for row, pid in enumerate(chosen):
        y = top + row * (height + gap)
        draw.text((6, y + height // 2), f"ID {pid}", fill="black")
        for col, camera in enumerate(cameras):
            if camera in by_person[pid]:
                with Image.open(by_person[pid][camera].path) as image:
                    sheet.paste(image.convert("RGB").resize((width, height)), (left + col * (width + gap), y))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()

    summary = {split: summarise(split, args.data) for split in SPLITS}
    for split, counts in summary.items():
        print(split, counts)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "dataset.json").write_text(json.dumps(summary, indent=2))
    chosen = contact_sheet(load_split("gallery", args.data), results / "contact_sheet.png")
    print("contact sheet: results/contact_sheet.png, people", chosen)


if __name__ == "__main__":
    main()
