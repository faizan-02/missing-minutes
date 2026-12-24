import csv

import numpy as np
import pytest
from PIL import Image

from fingerprint import fingerprint_folder, load_model, main
from src.data import DEFAULT_DATA, load_split


@pytest.fixture
def photos(tmp_path):
    folder = tmp_path / "photos"
    (folder / "door 2").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name in ("b.jpg", "a.PNG", "door 2/c.jpg"):
        Image.fromarray(rng.integers(0, 256, (128, 64, 3), dtype=np.uint8)).save(folder / name)
    Image.new("L", (30, 90), 128).save(folder / "grey.png")
    (folder / "notes.txt").write_text("not a photo")
    return folder


def test_csv(photos, tmp_path, capsys):
    assert main(["--input", str(photos), "--output", str(tmp_path / "new" / "out.csv")]) == 0
    rows = list(csv.reader(open(tmp_path / "new" / "out.csv", encoding="utf-8")))
    assert [r[0] for r in rows] == ["filename", "a.PNG", "b.jpg", "door 2/c.jpg", "grey.png"]
    numbers = np.array([r[1:] for r in rows[1:]], dtype=float)
    assert numbers.shape == (4, 512)
    np.testing.assert_allclose(np.linalg.norm(numbers, axis=1), 1, atol=1e-5)
    assert "photos per second" in capsys.readouterr().out


def test_npy_matches_names(photos, tmp_path):
    assert main(["--input", str(photos), "--output", str(tmp_path / "out.npy")]) == 0
    assert np.load(tmp_path / "out.npy").shape == (4, 512)
    assert len((tmp_path / "out.names.txt").read_text(encoding="utf-8").splitlines()) == 4


def test_damaged_files_are_skipped(photos, tmp_path, capsys):
    (photos / "broken.jpg").write_bytes(b"this is not a photo")
    (photos / "empty.jpg").touch()
    (photos / "cut.jpg").write_bytes((photos / "b.jpg").read_bytes()[:1500])
    assert main(["--input", str(photos), "--output", str(tmp_path / "out.npy")]) == 0
    assert np.load(tmp_path / "out.npy").shape == (4, 512)
    warnings = capsys.readouterr().err
    assert all(name in warnings for name in ("broken.jpg", "empty.jpg", "cut.jpg"))


def test_empty_folder(tmp_path, capsys):
    (tmp_path / "nothing").mkdir()
    assert main(["--input", str(tmp_path / "nothing"), "--output", str(tmp_path / "out.csv")]) == 1
    assert "No usable photos" in capsys.readouterr().err
    assert not (tmp_path / "out.csv").exists()


def test_wrong_arguments(photos, tmp_path):
    for bad in (["--input", str(tmp_path / "missing"), "--output", "x.csv"],
                ["--input", str(photos), "--output", "x.txt"]):
        with pytest.raises(SystemExit):
            main(bad)


@pytest.mark.skipif(not DEFAULT_DATA.is_dir(), reason="needs the Market-1501 dataset")
def test_same_person_scores_higher_than_different_people(tmp_path):
    """20 people, one photo from each of two cameras."""
    seen = {}
    for p in load_split("query"):
        seen.setdefault(p.person, {}).setdefault(p.camera, p)
    people = [list(cameras.values())[:2] for cameras in seen.values() if len(cameras) > 1][::30][:20]
    for i, pair in enumerate(people):
        for side, photo in zip("AB", pair):
            (tmp_path / f"{side}{i:02}.jpg").write_bytes(photo.path.read_bytes())
    _, f, _ = fingerprint_folder(tmp_path, load_model())
    similarity = f[:20] @ f[20:].T
    same, different = np.diag(similarity), similarity[~np.eye(20, dtype=bool)]
    assert same.mean() > different.mean() + 0.2
    assert (similarity.argmax(1) == np.arange(20)).mean() >= 0.8
