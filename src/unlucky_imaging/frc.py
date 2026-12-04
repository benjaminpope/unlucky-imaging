"""Resolution check by Fourier ring correlation (FRC) between two independent reconstructions.

Deconvolving the even- and odd-numbered frames (or alternating temporal blocks of frames via
`block_size > 1` on high-fps speckle bursts) separately gives two images with independent noise.
Their FRC, the correlation coefficient of their Fourier transforms within rings of equal spatial
frequency, is close to 1 where both images show the same (real) detail and falls towards 0 where
noise dominates. The frequency where it drops below 1/7 is a common, if conventional, estimate of
the finest scale reliably restored. Because each half has half the frames, the FRC expected for the
full-data image is higher: 2 FRC / (1 + FRC) (the signal-to-noise ratio doubles).

The images are cropped to the target's bounding box and apodized with a Hann window before the
Fourier transform. Frequencies are always reported in cycles per native camera pixel (scaling
fine-grid frequencies by `oversample` when `s > 1`) and in units of each channel's diffraction
cutoff D/lambda.
"""
import csv
import json
import pathlib

import numpy as np

CHANNEL_NAMES = {1: ('mono',), 3: ('R', 'G', 'B')}


def frc_curve(a, b, oversample: int = 1):
    """FRC of two equal-shape 2-D images in rings one Fourier pixel wide.

    Returns (freq, frc, n): ring centre frequency in cycles per native pixel (up to `0.5 * oversample`),
    the FRC, and the number of Fourier pixels in each ring.
    """
    s = int(oversample)
    if s < 1:
        raise ValueError(f'oversample must be >= 1, got {oversample}')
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
    return (np.arange(nb) + 0.5) * df * s, num / np.sqrt(da * db + 1e-300), n


def crossing(freq, curve, threshold, smooth=3):
    """First frequency (linear interpolation, after a running mean over `smooth` rings and
    skipping the lowest ring) where the curve falls below threshold; NaN if it never does."""
    c = np.convolve(np.pad(curve, smooth // 2, mode='edge'), np.ones(smooth) / smooth, mode='valid')
    below = np.nonzero(c[1:] < threshold)[0]
    if below.size == 0:
        return float('nan')
    i = below[0] + 1
    d0, d1 = float(c[i - 1] - threshold), float(c[i] - threshold)
    if not (np.isfinite(d0) and np.isfinite(d1)) or abs(d0 - d1) < 1e-30:
        return float(freq[i])
    return float(freq[i - 1] + d0 / (d0 - d1) * (freq[i] - freq[i - 1]))


def planet_box(img, level=0.1, margin=8):
    """Bounding box (y0, y1, x0, x1) of pixels brighter than level * max, plus a margin."""
    h, w = img.shape
    yy, xx = np.nonzero(img > level * img.max())
    if yy.size == 0:
        return 0, h, 0, w
    return (max(int(yy.min()) - margin, 0), min(int(yy.max()) + margin + 1, h),
            max(int(xx.min()) - margin, 0), min(int(xx.max()) + margin + 1, w))


def compare_halves(even_npz, odd_npz, out_dir=None, key='object', threshold=1.0 / 7.0, plot=True, log=print):
    """FRC between the even- and odd-frame reconstructions written by `deconvolve`.

    key: 'object' (restored object) or 'target'. The ideal-telescope filter of the target is
    rotationally symmetric, so it nearly cancels in the FRC; 'object' is the default.
    Writes frc.csv, frc.json and (if plot) frc.png to out_dir; returns the summary dict.
    """
    even_npz, odd_npz = pathlib.Path(even_npz), pathlib.Path(odd_npz)
    out_dir = pathlib.Path(out_dir) if out_dir else even_npz.parent
    e, o = np.load(even_npz), np.load(odd_npz)
    A, B = e[key], o[key]
    s = int(e['oversample']) if 'oversample' in e else max(1, A.shape[-2] // e['mean'].shape[-2])
    cut = np.asarray(e['cutoff_cycles_per_px'], float)
    cut_max = np.asarray(e['cutoff_max_cycles_per_px'], float) if 'cutoff_max_cycles_per_px' in e else cut
    names = CHANNEL_NAMES.get(A.shape[0], tuple(str(i) for i in range(A.shape[0])))

    y0_n, y1_n, x0_n, x1_n = planet_box(e['mean'].mean(0))
    y0, y1, x0, x1 = s * y0_n, s * y1_n, s * x0_n, s * x1_n
    if s > 1:
        hf, wf = A.shape[-2], A.shape[-1]
        min_h, min_w = min(32 * s, hf), min(32 * s, wf)
        if (y1 - y0) < min_h:
            cy = (y0 + y1) // 2
            y0 = max(0, min(cy - min_h // 2, hf - min_h))
            y1 = y0 + min_h
        if (x1 - x0) < min_w:
            cx = (x0 + x1) // 2
            x0 = max(0, min(cx - min_w // 2, wf - min_w))
            x1 = x0 + min_w

    curves = {}
    summary = {
        'key': key,
        'threshold': threshold,
        'oversample': s,
        'box_yx': [int(y0), int(y1), int(x0), int(x1)],
        'channels': {},
    }
    for c, name in enumerate(names):
        freq, fr, n = frc_curve(A[c, y0:y1, x0:x1], B[c, y0:y1, x0:x1], oversample=s)
        denom_full = 1.0 + fr
        full = np.where(denom_full > 1e-12, 2.0 * fr / np.where(denom_full > 1e-12, denom_full, 1.0), -1.0)
        curves[name] = (fr, full)
        f_half, f_full = crossing(freq, fr, threshold), crossing(freq, full, threshold)
        summary['channels'][name] = dict(cutoff=float(cut[c]), cutoff_max=float(cut_max[c]),
                                         f_half=f_half, f_full=f_full,
                                         f_half_over_cutoff=f_half / cut[c], f_full_over_cutoff=f_full / cut[c])
        extra_cut = f', c(lambda_min)={cut_max[c]:.3f}' if abs(cut_max[c] - cut[c]) > 1e-6 else ''
        log(f'{name}: FRC = {threshold:.3f} at {f_half:.3f} cycles/px ({f_half / cut[c]:.2f} c_eff{extra_cut}) '
            f'for the halves, {f_full:.3f} cycles/px ({f_full / cut[c]:.2f} c_eff) expected for all frames')

    with open(out_dir / 'frc.csv', 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['freq_cycles_per_px', 'n_pixels'] + [f'{nm}_{k}' for nm in names for k in ('frc_halves', 'frc_full')])
        for i in range(len(freq)):
            wr.writerow([f'{freq[i]:.5f}', int(n[i])] + [f'{curves[nm][k][i]:.5f}' for nm in names for k in (0, 1)])
    (out_dir / 'frc.json').write_text(json.dumps(summary, indent=1))
    if plot:
        _plot(out_dir / 'frc.png', freq, curves, cut, names, threshold, cut_max=cut_max, oversample=s)
    return summary


def _plot(path, freq, curves, cut, names, threshold, cut_max=None, oversample: int = 1):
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
    if oversample > 1:
        ax.axvline(0.5, color='0.55', lw=0.9, ls='--', label='native Nyquist (0.5 cyc/px)')
        c_hi = float(np.max(cut_max)) if cut_max is not None else float(np.max(cut))
        x_max = min(0.5 * oversample, max(0.55, 1.15 * c_hi))
    else:
        x_max = 0.5
    ax.axhline(threshold, color='0.5', lw=0.8)
    ax.text(0.005, threshold + 0.02, f'{threshold:.3f}', color='0.4', fontsize=8)
    ax.set_xlim(0, x_max)
    ax.set_ylim(-0.1, 1.02)
    cutoff_note = ('dotted: c_eff, dash-dot: c(λ_min)' if has_broadband
                   else 'dotted: diffraction cutoff D/λ per channel')
    ax.set_xlabel(f'spatial frequency [cycles/px]  ({cutoff_note})')
    ax.set_ylabel('Fourier ring correlation')
    ax.legend(fontsize=8, ncol=2 if len(names) > 1 else 1)
    fig.savefig(path, dpi=130)
    plt.close(fig)
