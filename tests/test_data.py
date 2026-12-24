import pytest

from src.data import load_split, parse_name


def test_parse_normal_name():
    p = parse_name("0002_c1s1_000451_03.jpg")
    assert (p.person, p.camera, p.sequence, p.frame) == (2, 1, 1, 451)


def test_parse_junk_and_distractor():
    assert parse_name("-1_c3s2_000101_01.jpg").person == -1
    assert parse_name("0000_c6s3_094992_02.jpg").person == 0


def test_bad_name_is_rejected():
    with pytest.raises(ValueError):
        parse_name("holiday.jpg")


def test_junk_dropped_and_distractor_kept(tmp_path):
    folder = tmp_path / "bounding_box_test"
    folder.mkdir()
    for name in ("-1_c1s1_000001_00.jpg", "0000_c1s1_000001_00.jpg", "0005_c2s1_000001_00.jpg", "Thumbs.db"):
        (folder / name).touch()
    assert [p.person for p in load_split("gallery", tmp_path)] == [0, 5]
    assert len(load_split("gallery", tmp_path, keep_junk=True)) == 3


def test_double_suffix_in_real_dataset():
    assert parse_name("1488_c1s6_023021_00.jpg.jpg").person == 1488
