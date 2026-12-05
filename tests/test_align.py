"""Tests of the rigid output-channel alignment (atmospheric dispersion correction)."""
import numpy as np

from unlucky_imaging.align import align_channels, measure_shift, shift_image


def planet(n=128, seed=0):
    """Band-limited disc with stripes: same features in every channel, different contrast and brightness."""
    y, x = np.indices((n, n)) - n / 2
    r = np.hypot(y, x)
    disc = 1 / (1 + np.exp((r - 35) / 1.2))
    out = []
    for c in range(3):
        bands = 1 + (0.1 + 0.1 * c) * np.sin(2 * np.pi * y / 11) + 0.1 * np.cos(2 * np.pi * x / 13)
        out.append(100 * (0.6 + 0.3 * c) * disc * bands)
    return np.stack(out)


def test_shift_image_matches_known_offset():
    img = planet()[1]
    moved = shift_image(img, 2.3, -1.6)
    back = shift_image(moved, -2.3, 1.6)
    assert np.abs(back - img)[20:-20, 20:-20].max() < 1e-4 * img.max()


def test_measure_and_align_recover_subpixel_dispersion():
    rng = np.random.default_rng(1)
    img = planet()
    true = np.array([[1.37, -0.62], [0.0, 0.0], [-2.21, 0.88]])  # (dy, dx) of R, G, B from G
    dispersed = np.stack([shift_image(img[c], *true[c]) for c in range(3)])
    dispersed += rng.normal(0, 1.0, dispersed.shape)              # ~1 % noise
    aligned, shifts = align_channels(dispersed, ref=1)
    assert np.abs(shifts - true).max() < 0.02
    # After alignment each channel matches the undisturbed one to the noise level
    for c in range(3):
        assert np.sqrt(((aligned[c] - img[c])[20:-20, 20:-20] ** 2).mean()) < 1.5


def test_measure_shift_handles_whole_pixel_offsets():
    img = planet()[1]
    mask = img > 0.1 * img.max()
    dy, dx = measure_shift(shift_image(img, -6.4, 4.9), img, mask)
    assert abs(dy + 6.4) < 0.01 and abs(dx - 4.9) < 0.01


def test_measure_shift_degenerate_zero_division_guard():
    rng = np.random.default_rng(9)
    ref = planet(64)[1]
    mask = ref > 0.1 * ref.max()
    # Zero image, non-dyadic constant (12.1), dyadic constant, zero ref, and empty mask return (0.0, 0.0)
    for bad_img, bad_ref, m in (
        (np.zeros_like(ref), ref, mask),
        (np.full_like(ref, 12.1), ref, mask),
        (np.full_like(ref, -3.7), ref, mask),
        (rng.normal(0.0, 1.0, ref.shape), np.zeros_like(ref), np.ones_like(mask, dtype=bool)),
        (ref, ref, np.zeros_like(mask, dtype=bool)),
    ):
        assert measure_shift(bad_img, bad_ref, m) == (0.0, 0.0)

    # Scale-homogeneous guards preserve sub-pixel alignment across tiny (1e-15) and large (1e9) scales
    shifted = shift_image(ref, 1.4, -0.85)
    for scale_img, scale_ref in ((1e-15, 1e-15), (1e9, 1e9), (1e6, 1.0)):
        dy, dx = measure_shift(scale_img * shifted, scale_ref * ref, mask)
        assert abs(dy - 1.4) < 0.02 and abs(dx + 0.85) < 0.02
