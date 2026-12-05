"""Resolution check by Fourier ring correlation (FRC) between two independent reconstructions.

Deconvolving the even- and odd-numbered frames separately gives two images with independent
noise. Their FRC, the correlation coefficient of their Fourier transforms within rings of equal
spatial frequency, is close to 1 where both images show the same (real) detail and falls towards
0 where noise dominates. The frequency where it drops below 1/7 is a common, if conventional,
estimate of the finest scale reliably restored. Because each half has half the frames, the FRC
expected for the full-data image is higher: 2 FRC / (1 + FRC) (the signal-to-noise ratio
doubles).

The images are cropped to the planet's bounding box and apodized with a Hann window before the
Fourier transform. Frequencies are reported in cycles/px and in units of each channel's
diffraction cutoff D/lambda.
"""
import csv
import json
import math
import pathlib

import numpy as np
from scipy.ndimage import binary_dilation

from .align import measure_shift, shift_image

CHANNEL_NAMES = {1: ('mono',), 3: ('R', 'G', 'B')}


def frc_curve(a, b):
    """FRC of two equal-shape 2-D images in rings one Fourier pixel wide.

    Returns (freq, frc, n): ring centre frequency in cycles/px (up to 0.5), the FRC, and the
    number of Fourier pixels in each ring.
    """
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    A = np.fft.fft2((a - (a * win).sum() / win.sum()) * win)
    B = np.fft.fft2((b - (b * win).sum() / win.sum()) * win)
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing='ij'))
    df = 1.0 / min(h, w)
    nb = int(np.floor(0.5 / df))
    sel = f < nb * df
    ring = np.floor(f[sel] / df).astype(int)
    num = np.bincount(ring, (A * np.conj(B)).real[sel], nb)
    da = np.bincount(ring, (np.abs(A) ** 2)[sel], nb)
    db = np.bincount(ring, (np.abs(B) ** 2)[sel], nb)
    n = np.bincount(ring, minlength=nb)
    return (np.arange(nb) + 0.5) * df, num / np.sqrt(da * db + 1e-300), n


def frc_thresholds(n):
    """Return (noise_3sigma, half_bit) FRC threshold curves for rings of `n` Fourier pixels,
    accounting for the 2-D Hann window noise-equivalent bandwidth (ENBW = 1.5^2 = 2.25)
    following Section 2 of van Heel & Schatz (2005): a full 2-D FFT ring of `n` pixels (0 < f < 0.5)
    contains n/2 conjugate pairs x 2 real components = n real degrees of freedom (`n_eff` after
    windowing), so pure-noise standard deviation is 1 / sqrt(n_eff)."""
    enbw_2d = 2.25
    n_eff = np.maximum(np.asarray(n, dtype=float) / enbw_2d, 1.0)
    inv_sqrt_n = 1.0 / np.sqrt(n_eff)
    noise_3sigma = np.minimum(1.0, 3.0 * inv_sqrt_n)
    half_bit = (0.2071 + 1.9102 * inv_sqrt_n) / (1.2071 + 0.9102 * inv_sqrt_n)
    return noise_3sigma, half_bit


def crossing(freq, curve, threshold, smooth=3):
    """First frequency (linear interpolation, after a running mean over `smooth` rings and
    skipping the lowest ring) where the curve falls below threshold; NaN if it never does."""
    work = np.asarray(curve, dtype=float).copy()
    if work.size > 1:
        work[0] = work[1]
    c = np.convolve(np.pad(work, smooth // 2, mode='edge'), np.ones(smooth) / smooth, mode='valid')
    thr = np.broadcast_to(np.asarray(threshold, dtype=float), c.shape)
    below = np.nonzero(c[1:] < thr[1:])[0]
    if below.size == 0:
        return float('nan')
    i = int(below[0]) + 1
    d0, d1 = float(c[i - 1] - thr[i - 1]), float(c[i] - thr[i])
    if d0 <= 0.0:
        return float(freq[i - 1])
    if not (np.isfinite(d0) and np.isfinite(d1)) or abs(d0 - d1) < 1e-30:
        return float(freq[i])
    return float(freq[i - 1] + d0 / (d0 - d1) * (freq[i] - freq[i - 1]))


def planet_box(img, level=0.1, margin=8):
    """Square-expanded bounding box (y0, y1, x0, x1) of pixels brighter than level * max, plus a
    margin, clamped to image bounds so the 2-D Hann window is isotropic."""
    img = np.asarray(img, dtype=float)
    h, w = img.shape
    peak = float(img.max())
    yy, xx = np.nonzero(img > level * peak) if peak > 0.0 else (np.array([], int), np.array([], int))
    if yy.size == 0:
        y0, y1, x0, x1 = 0, h, 0, w
    else:
        y0 = max(int(yy.min()) - margin, 0)
        y1 = min(int(yy.max()) + margin + 1, h)
        x0 = max(int(xx.min()) - margin, 0)
        x1 = min(int(xx.max()) + margin + 1, w)
    bh, bw = y1 - y0, x1 - x0
    side = max(bh, bw)
    if bh < side:
        if side >= h:
            y0, y1 = 0, h
        else:
            y0 = max(0, y0 - (side - bh) // 2)
            y1 = y0 + side
            if y1 > h:
                y1 = h
                y0 = h - side
    if bw < side:
        if side >= w:
            x0, x1 = 0, w
        else:
            x0 = max(0, x0 - (side - bw) // 2)
            x1 = x0 + side
            if x1 > w:
                x1 = w
                x0 = w - side
    return y0, y1, x0, x1


def _estimate_half_shift(ref_2d: np.ndarray, mov_2d: np.ndarray, z_min: float = 6.0) -> tuple[float, float]:
    """Significance-gated 2-DoF translation registration of `mov_2d` onto `ref_2d`.

    Only refines sub-pixel shift when the peak normalized FFT cross-correlation z-score is >= z_min,
    preventing 2-DoF shift overfitting on pure noise crops.
    """
    bh, bw = ref_2d.shape
    max_shift = min(8, bh // 4, bw // 4)
    if max_shift < 1:
        return 0.0, 0.0
    r0 = ref_2d - float(ref_2d.mean())
    m0 = mov_2d - float(mov_2d.mean())
    denom = float(np.linalg.norm(r0) * np.linalg.norm(m0))
    if not np.isfinite(denom) or denom <= 1e-12:
        return 0.0, 0.0
    xc_norm = np.fft.ifft2(np.fft.fft2(m0) * np.conj(np.fft.fft2(r0))).real / denom
    yy_f = np.fft.fftfreq(bh) * bh
    xx_f = np.fft.fftfreq(bw) * bw
    win_sel = (np.abs(yy_f)[:, None] <= max_shift) & (np.abs(xx_f)[None, :] <= max_shift)
    z_peak = float(np.max(xc_norm[win_sel])) * math.sqrt(r0.size)
    if not np.isfinite(z_peak) or z_peak < z_min:
        return 0.0, 0.0

    reg_mask = ref_2d > (float(ref_2d.min()) + 0.05 * float(np.ptp(ref_2d)))
    reg_mask = binary_dilation(reg_mask, iterations=4)
    if int(reg_mask.sum()) < 16:
        reg_mask = np.ones_like(ref_2d, dtype=bool)
    try:
        dy, dx = measure_shift(mov_2d, ref_2d, reg_mask, max_shift=max_shift)
    except np.linalg.LinAlgError:
        return 0.0, 0.0
    if not (np.isfinite(dy) and np.isfinite(dx)) or max(abs(dy), abs(dx)) > max_shift:
        return 0.0, 0.0
    return float(dy), float(dx)


def compare_halves(even_npz, odd_npz, out_dir=None, key='object', threshold=1.0 / 7.0, plot=True, log=print):
    """FRC between the even- and odd-frame reconstructions written by `deconvolve`.

    key: 'object' (restored object) or 'target'. The ideal-telescope filter of the target is
    rotationally symmetric, so it nearly cancels in the FRC; 'object' is the default.
    Writes frc.csv, frc.json and (if plot) frc.png to out_dir; returns the summary dict.
    """
    even_npz, odd_npz = pathlib.Path(even_npz), pathlib.Path(odd_npz)
    out_dir = pathlib.Path(out_dir) if out_dir else even_npz.parent
    e, o = np.load(even_npz), np.load(odd_npz)
    A = np.asarray(e[key], dtype=np.float64)
    B_raw = np.asarray(o[key], dtype=np.float64)
    cut = np.asarray(e['cutoff_cycles_per_px'], float)
    cut_max = np.asarray(e['cutoff_max_cycles_per_px'], float) if 'cutoff_max_cycles_per_px' in e else cut
    names = CHANNEL_NAMES.get(A.shape[0], tuple(str(i) for i in range(A.shape[0])))
    joint_mean = 0.5 * (np.asarray(e['mean'], dtype=np.float64).mean(0)
                        + np.asarray(o['mean'], dtype=np.float64).mean(0))
    y0, y1, x0, x1 = planet_box(joint_mean)

    ref_2d = (np.asarray(e['target'], np.float64).mean(0) if 'target' in e else A.mean(0))[y0:y1, x0:x1]
    mov_2d = (np.asarray(o['target'], np.float64).mean(0) if 'target' in o else B_raw.mean(0))[y0:y1, x0:x1]
    dy, dx = _estimate_half_shift(ref_2d, mov_2d)
    if abs(dy) > 1e-6 or abs(dx) > 1e-6:
        B = np.stack([shift_image(B_raw[c], -dy, -dx) for c in range(B_raw.shape[0])])
    else:
        B = B_raw
    sh_clean = [0.0 if abs(dy) < 1e-9 else round(dy, 5), 0.0 if abs(dx) < 1e-9 else round(dx, 5)]

    curves = {}
    summary = {
        'key': key,
        'threshold': threshold,
        'box_yx': [int(y0), int(y1), int(x0), int(x1)],
        'alignment_shift': sh_clean,
        'channels': {},
    }
    noise_3sigma = half_bit = None
    for c, name in enumerate(names):
        freq, fr, n = frc_curve(A[c, y0:y1, x0:x1], B[c, y0:y1, x0:x1])
        if half_bit is None:
            noise_3sigma, half_bit = frc_thresholds(n)
        # Spearman-Brown full-dataset SNR projection applies for fr >= 0; keep negative noise
        # fluctuations unamplified inside [-1, 0) rather than diverging as fr -> -1.
        full = np.where(fr >= 0.0, 2.0 * fr / np.maximum(1.0 + fr, 1e-12), np.maximum(fr, -1.0))
        curves[name] = (fr, full)
        f_half = crossing(freq, fr, threshold)
        f_full = crossing(freq, full, threshold)
        f_half_bit = crossing(freq, fr, half_bit)
        summary['channels'][name] = dict(
            cutoff=float(cut[c]),
            cutoff_max=float(cut_max[c]),
            f_half=f_half,
            f_full=f_full,
            f_half_bit=f_half_bit,
            f_half_over_cutoff=f_half / cut[c],
            f_full_over_cutoff=f_full / cut[c],
            f_half_bit_over_cutoff=f_half_bit / cut[c],
        )
        extra_cut = f', c(lambda_min)={cut_max[c]:.3f}' if abs(cut_max[c] - cut[c]) > 1e-6 else ''
        log(f'{name}: FRC = {threshold:.3f} at {f_half:.3f} cycles/px ({f_half / cut[c]:.2f} c_eff{extra_cut}) '
            f'for the halves, {f_full:.3f} cycles/px ({f_full / cut[c]:.2f} c_eff) expected for all frames')

    with open(out_dir / 'frc.csv', 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['freq_cycles_per_px', 'n_pixels', 'half_bit', 'noise_3sigma']
                    + [f'{nm}_{k}' for nm in names for k in ('frc_halves', 'frc_full')])
        for i in range(len(freq)):
            wr.writerow([f'{freq[i]:.5f}', int(n[i]), f'{half_bit[i]:.5f}', f'{noise_3sigma[i]:.5f}']
                        + [f'{curves[nm][k][i]:.5f}' for nm in names for k in (0, 1)])
    (out_dir / 'frc.json').write_text(json.dumps(summary, indent=1))
    if plot:
        _plot(out_dir / 'frc.png', freq, curves, cut, names, threshold, cut_max=cut_max,
              half_bit=half_bit, noise_3sigma=noise_3sigma)
    return summary


def _plot(path, freq, curves, cut, names, threshold, cut_max=None, half_bit=None, noise_3sigma=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = {'R': 'tab:red', 'G': 'tab:green', 'B': 'tab:blue', 'mono': 'k'}
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    has_broadband = False
    for c, nm in enumerate(names):
        col = colors.get(nm, None)
        ax.plot(freq, curves[nm][0], color=col, lw=1.5, label=f'{nm}: even vs odd halves')
        ax.plot(freq, curves[nm][1], color=col, lw=1, ls='--', label=f'{nm}: expected, all frames')
        ax.axvline(cut[c], color=col, lw=0.8, ls=':')
        if cut_max is not None and abs(cut_max[c] - cut[c]) > 1e-6:
            ax.axvline(cut_max[c], color=col, lw=0.8, ls='-.', alpha=0.7)
            has_broadband = True
    if half_bit is not None:
        ax.plot(freq, half_bit, color='0.45', lw=0.9, ls=':', label='half-bit threshold')
    if noise_3sigma is not None:
        ax.plot(freq, noise_3sigma, color='0.65', lw=0.8, ls='-.', label='3σ white noise')
    ax.axhline(threshold, color='0.5', lw=0.8)
    ax.text(0.005, threshold + 0.02, f'{threshold:.3f}', color='0.4', fontsize=8)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(-0.1, 1.02)
    cutoff_note = ('dotted: c_eff, dash-dot: c(λ_min)' if has_broadband
                   else 'dotted: diffraction cutoff D/λ per channel')
    ax.set_xlabel(f'spatial frequency [cycles/px]  ({cutoff_note})')
    ax.set_ylabel('Fourier ring correlation')
    ax.legend(fontsize=8, ncol=2 if len(names) > 1 else 1)
    fig.savefig(path, dpi=130)
    plt.close(fig)
