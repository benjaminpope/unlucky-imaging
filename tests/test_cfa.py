import numpy as np
import pytest
import torch

from unlucky_imaging import cfa

PATTERNS = ('RGGB', 'GRBG', 'GBRG', 'BGGR')
COLOURS = (200.0, 100.0, 50.0)


def _constant_mosaic(pattern, shape=(12, 14)):
    masks = cfa.channel_masks(pattern, shape)
    return sum(masks[c] * COLOURS[c] for c in range(3))


@pytest.mark.parametrize('pattern', PATTERNS)
def test_masks_partition_the_sensor(pattern):
    m = cfa.channel_masks(pattern, (10, 12))
    assert m.shape == (3, 10, 12) and m.dtype == np.float32
    np.testing.assert_array_equal(m.sum(axis=0), 1.0)
    assert set(np.unique(m)) == {0.0, 1.0}
    assert m[0].sum() == m[2].sum() == 30 and m[1].sum() == 60      # R, B one in four; G two in four


@pytest.mark.parametrize('pattern', PATTERNS)
def test_masks_have_the_named_colour_at_each_site(pattern):
    m = cfa.channel_masks(pattern, (6, 6))
    channel = {'R': 0, 'G': 1, 'B': 2}
    for i, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        assert (m[channel[pattern[i]], dy::2, dx::2] == 1).all()


def test_masks_known_layout():
    m = cfa.channel_masks('RGGB', (2, 2))
    np.testing.assert_array_equal(m[0], [[1, 0], [0, 0]])
    np.testing.assert_array_equal(m[1], [[0, 1], [1, 0]])
    np.testing.assert_array_equal(m[2], [[0, 0], [0, 1]])


def test_unknown_pattern_is_rejected():
    for bad in ('RGBG', 'rggb', ''):
        with pytest.raises(ValueError):
            cfa.channel_masks(bad, (4, 4))
        with pytest.raises(ValueError):
            cfa.pattern_at(bad, 0, 0)


@pytest.mark.parametrize('pattern', PATTERNS)
@pytest.mark.parametrize('y0', [0, 1, 2, 3])
@pytest.mark.parametrize('x0', [0, 1, 2, 3])
def test_pattern_at_matches_slicing_the_masks(pattern, y0, x0):
    full = cfa.channel_masks(pattern, (8, 8))
    crop = full[:, y0:y0 + 2, x0:x0 + 2]
    letters = np.array(list('RGB'))[crop.argmax(axis=0)].ravel()
    assert cfa.pattern_at(pattern, y0, x0) == ''.join(letters)


@pytest.mark.parametrize('pattern', PATTERNS)
def test_pattern_at_even_offsets_keep_pattern(pattern):
    assert cfa.pattern_at(pattern, 0, 0) == pattern
    assert cfa.pattern_at(pattern, 4, 6) == pattern
    assert cfa.pattern_at('RGGB', 1, 0) == 'GBRG' and cfa.pattern_at('RGGB', 0, 1) == 'GRBG'
    assert cfa.pattern_at('RGGB', 1, 1) == 'BGGR'


@pytest.mark.parametrize('pattern', PATTERNS)
def test_green_superpixel_of_constant_scene(pattern):
    out = cfa.green_superpixel(_constant_mosaic(pattern), pattern)
    assert out.shape == (6, 7) and out.dtype == np.float32
    np.testing.assert_allclose(out, COLOURS[1])


@pytest.mark.parametrize('pattern', PATTERNS)
def test_green_superpixel_averages_the_two_green_pixels(pattern):
    img = np.random.default_rng(0).random((3, 8, 10)).astype(np.float32)
    g = img * cfa.channel_masks(pattern, (8, 10))[1]
    expected = 0.5 * g.reshape(3, 4, 2, 5, 2).sum(axis=(2, 4))     # the two G pixels of each 2x2 cell
    np.testing.assert_allclose(cfa.green_superpixel(img, pattern), expected, rtol=1e-6)


@pytest.mark.parametrize('pattern', PATTERNS)
def test_superpixel_rgb_of_constant_scene(pattern):
    out = cfa.superpixel_rgb(_constant_mosaic(pattern), pattern)
    assert out.shape == (6, 7, 3)
    for c in range(3):
        np.testing.assert_allclose(out[..., c], COLOURS[c])
    assert cfa.superpixel_rgb(np.stack([_constant_mosaic(pattern)] * 2), pattern).shape == (2, 6, 7, 3)


def test_bin2():
    out = cfa.bin2(np.full((3, 8, 10), 7, np.uint8))
    assert out.shape == (3, 4, 5) and out.dtype == np.float32
    np.testing.assert_allclose(out, 7.0)
    np.testing.assert_allclose(cfa.bin2(np.arange(16.0).reshape(4, 4)), [[2.5, 4.5], [10.5, 12.5]])
    assert cfa.bin2(np.ones((5, 7))).shape == (2, 3)           # odd edge row/column dropped


@pytest.mark.parametrize('pattern', PATTERNS)
def test_bilinear_demosaic_constant_scene_is_constant_everywhere(pattern):
    out = cfa.bilinear_demosaic(_constant_mosaic(pattern), pattern)
    assert out.shape == (3, 12, 14) and torch.is_tensor(out)
    for c in range(3):
        np.testing.assert_allclose(out[c].numpy(), COLOURS[c], rtol=1e-6)      # periodic edges: no border effects
    batch = cfa.bilinear_demosaic(np.stack([_constant_mosaic(pattern)] * 2), pattern)
    assert batch.shape == (2, 3, 12, 14)


@pytest.mark.parametrize('pattern', PATTERNS)
def test_bilinear_demosaic_keeps_samples_and_is_exact_on_linear_ramps(pattern):
    yy, xx = np.mgrid[:12, :14].astype(np.float32)
    planes = np.stack([0.3 * yy + 0.7 * xx + 5, -0.2 * yy + 0.4 * xx + 50, 0.5 * yy - 0.1 * xx + 20])
    masks = cfa.channel_masks(pattern, (12, 14))
    out = cfa.bilinear_demosaic((planes * masks).sum(axis=0), pattern).numpy()
    for c in range(3):
        keep = masks[c] > 0
        np.testing.assert_allclose(out[c][keep], planes[c][keep], rtol=1e-5)     # measured samples untouched
    np.testing.assert_allclose(out[:, 2:-2, 2:-2], planes[:, 2:-2, 2:-2], atol=1e-3)   # interior: linear ramps exact
