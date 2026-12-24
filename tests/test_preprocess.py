import numpy as np
from PIL import Image

from src.preprocess import MEAN, STD, blur_head, load_photo


def test_matches_textbook_formula(tmp_path):
    pixels = np.random.default_rng(0).integers(0, 256, (64, 40, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(tmp_path / "photo.png")
    resized = Image.fromarray(pixels).resize((96, 192), Image.Resampling.BILINEAR)
    expected = ((np.asarray(resized, dtype=np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)
    result = load_photo(tmp_path / "photo.png", 192, 96)
    assert result.shape == (3, 192, 96) and result.dtype == np.float32
    np.testing.assert_allclose(result, expected, atol=2e-6)


def test_blur_changes_only_the_head():
    pixels = np.random.default_rng(0).integers(0, 256, (100, 50, 3), dtype=np.uint8)
    result = np.asarray(blur_head(Image.fromarray(pixels.copy())))
    assert (result[18:] == pixels[18:]).all()
    assert result[:18].std() < pixels[:18].std() / 4
