"""Tests for Fourier ring correlation (FRC) square crops, Hann-ENBW thresholds, and shift gating."""
import csv
import json
import math

import numpy as np
import pytest

from unlucky_imaging.align import shift_image
from unlucky_imaging.frc import compare_halves, crossing, frc_curve, frc_thresholds, planet_box


def test_planet_box_isotropic_square_expansion_and_clamping():
    # Elongated feature (height 8 px, width 48 px) expands vertically to an isotropic square crop
    img = np.zeros((96, 96), dtype=np.float64)
    img[44:52, 24:72] = 100.0
    y0, y1, x0, x1 = planet_box(img, level=0.1, margin=8)
    assert (y1 - y0) == (x1 - x0) == 64
    assert 0 <= y0 <= 44 and 52 <= y1 <= 96
    assert 0 <= x0 <= 24 and 72 <= x1 <= 96

    # Feature near edge clamps cleanly to image bounds while remaining square
    edge_img = np.zeros((96, 96), dtype=np.float64)
    edge_img[4:12, 20:68] = 100.0
    ey0, ey1, ex0, ex1 = planet_box(edge_img, level=0.1, margin=8)
    assert ey0 == 0 and (ey1 - ey0) == (ex1 - ex0) == 64

    # Rectangular image smaller than target square side clamps cleanly to image height
    rect = np.zeros((40, 96), dtype=np.float64)
    rect[15:25, 16:80] = 100.0
    ry0, ry1, rx0, rx1 = planet_box(rect, level=0.1, margin=8)
    assert (ry0, ry1) == (0, 40) and 0 <= rx0 < rx1 <= 96


def test_frc_thresholds_hann_enbw_and_array_crossing():
    n = np.array([1, 8, 36, 90, 225], dtype=float)
    noise_3sig, half_bit = frc_thresholds(n)
    assert noise_3sig.shape == half_bit.shape == n.shape
    assert np.all((noise_3sig > 0.0) & (noise_3sig <= 1.0))
    assert np.all((half_bit > 0.1715) & (half_bit <= 1.0))
    # Monotonically decreasing as ring pixel count grows
    assert np.all(np.diff(half_bit) < 0.0)

    # Spot-check exact van Heel & Schatz (2005) Section 2 formula at n = 225 -> n_eff = 225 / 2.25 = 100
    assert half_bit[-1] == pytest.approx((0.2071 + 0.19102) / (1.2071 + 0.09102), rel=1e-12)
    assert noise_3sig[-1] == pytest.approx(0.3, rel=1e-12)

    # Monte Carlo verification on 300 Hann-windowed 64x64 white-noise pairs:
    # empirical 3*std(FRC) matches 3 / sqrt(n_eff) across interior/outer rings (r >= 8)
    rng = np.random.default_rng(314)
    mc = np.array([frc_curve(rng.normal(0.0, 1.0, (64, 64)), rng.normal(0.0, 1.0, (64, 64)))[1]
                   for _ in range(300)])
    _, _, n64 = frc_curve(np.zeros((64, 64)), np.zeros((64, 64)))
    theo_3s, _ = frc_thresholds(n64)
    emp_3s = 3.0 * np.std(mc, axis=0)
    np.testing.assert_allclose(emp_3s[8:], theo_3s[8:], rtol=0.18)

    # Identical noiseless halves stay at FRC = 1.0 above half_bit (returning NaN, not false DC ring 1)
    yy, xx = np.indices((64, 64), dtype=np.float64) - 32.0
    img = np.exp(-0.5 * (np.hypot(yy, xx) / 6.0) ** 2) + 0.05 * np.cos(0.7 * xx)
    freq, fr, n_ring = frc_curve(img, img)
    _, hb = frc_thresholds(n_ring)
    assert math.isnan(crossing(freq, fr, hb))


def test_compare_halves_pure_32x32_white_noise_no_shift_overfitting(tmp_path):
    # Pure 32x32 white noise must NEVER trigger 2-DoF shift registration (alignment_shift == [0.0, 0.0])
    for seed in range(10):
        rng = np.random.default_rng(500 + seed)
        a = rng.normal(0.0, 1.0, (1, 32, 32)).astype(np.float32)
        b = rng.normal(0.0, 1.0, (1, 32, 32)).astype(np.float32)
        me = rng.normal(0.0, 0.5, (1, 32, 32)).astype(np.float32)
        mo = rng.normal(0.0, 0.5, (1, 32, 32)).astype(np.float32)
        np.savez(tmp_path / 'even.npz', object=a, target=a, mean=me, cutoff_cycles_per_px=np.array([0.35]))
        np.savez(tmp_path / 'odd.npz', object=b, target=b, mean=mo, cutoff_cycles_per_px=np.array([0.35]))
        summary = compare_halves(tmp_path / 'even.npz', tmp_path / 'odd.npz', out_dir=tmp_path,
                                 plot=(seed == 0), log=lambda *_: None)
        assert summary['alignment_shift'] == [0.0, 0.0]

    assert 'f_half_bit' in summary['channels']['mono']
    with open(tmp_path / 'frc.csv', newline='') as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) > 0
    assert 'half_bit' in rows[0] and 'noise_3sigma' in rows[0]
    # Negative noise fluctuations in frc_full must stay bounded in [-1, 1]
    full_vals = [float(r['mono_frc_full']) for r in rows]
    assert all(-1.0 <= v <= 1.0 for v in full_vals)
    saved_json = json.loads((tmp_path / 'frc.json').read_text())
    assert saved_json['alignment_shift'] == [0.0, 0.0]
    assert 'f_half_bit' in saved_json['channels']['mono']
    assert (tmp_path / 'frc.png').exists()

    # Genuine shifted planet registers accurately and restores high FRC
    yy, xx = np.indices((64, 64), dtype=np.float64) - 32.0
    planet = (100.0 / (1.0 + np.exp((np.hypot(yy, xx) - 15.0) / 1.2))
              * (1.0 + 0.25 * np.sin(2.0 * math.pi * yy / 7.0)))
    planet_shifted = shift_image(planet, 1.3, -0.75)
    np.savez(tmp_path / 'ep.npz', object=planet[None].astype(np.float32),
             target=planet[None].astype(np.float32), mean=planet[None].astype(np.float32),
             cutoff_cycles_per_px=np.array([0.35]))
    np.savez(tmp_path / 'op.npz', object=planet_shifted[None].astype(np.float32),
             target=planet_shifted[None].astype(np.float32), mean=planet_shifted[None].astype(np.float32),
             cutoff_cycles_per_px=np.array([0.35]))
    sum_pl = compare_halves(tmp_path / 'ep.npz', tmp_path / 'op.npz', out_dir=tmp_path,
                            plot=False, log=lambda *_: None)
    np.testing.assert_allclose(sum_pl['alignment_shift'], [1.3, -0.75], atol=0.03)
