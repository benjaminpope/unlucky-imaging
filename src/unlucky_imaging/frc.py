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
import math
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


def frc_thresholds(n):
    """Hann-windowed 3-sigma white-noise envelope and van Heel & Schatz (2005) half-bit curve.

    A separable 2-D Hann window has noise-equivalent bandwidth `enbw_2d = 1.5**2 = 2.25`, reducing
    the number of independent real Fourier degrees of freedom in a full-plane `fft2` ring of `n`
    pixels (`n / 2` independent complex modes = `n` real components) to `n_eff = max(n / 2.25, 1)`.
    """
    enbw_2d = 2.25
    n_eff = np.maximum(np.asarray(n, dtype=np.float64) / enbw_2d, 1.0)
    noise_3sigma = np.minimum(1.0, 3.0 / np.sqrt(np.maximum(n_eff, 1.0)))
    half_bit = (0.2071 + 1.9102 / np.sqrt(n_eff)) / (1.2071 + 0.9102 / np.sqrt(n_eff))
    return noise_3sigma, half_bit


def crossing(freq, curve, threshold, smooth=3):
    """First frequency (linear interpolation, after a running mean over `smooth` rings and
    skipping the lowest ring) where the curve falls below threshold; NaN if it never does."""
    c = np.convolve(np.pad(curve, smooth // 2, mode='edge'), np.ones(smooth) / smooth, mode='valid')
    thr = np.broadcast_to(np.asarray(threshold, dtype=np.float64), c.shape)
    below = np.nonzero(c[1:] < thr[1:])[0]
    if below.size == 0:
        return float('nan')
    i = below[0] + 1
    d0, d1 = float(c[i - 1] - thr[i - 1]), float(c[i] - thr[i])
    if not (np.isfinite(d0) and np.isfinite(d1)) or abs(d0 - d1) < 1e-30:
        return float(freq[i])
    return float(freq[i - 1] + d0 / (d0 - d1) * (freq[i] - freq[i - 1]))


def planet_box(img, level=0.1, margin=8):
    """Square bounding box (y0, y1, x0, x1) of pixels brighter than level * max, plus a margin,
    clamped to image bounds so the 2-D Hann window is isotropic whenever possible."""
    h, w = img.shape
    yy, xx = np.nonzero(img > level * img.max())
    if yy.size == 0:
        y0, y1, x0, x1 = 0, h, 0, w
    else:
        y0 = max(int(yy.min()) - margin, 0)
        y1 = min(int(yy.max()) + margin + 1, h)
        x0 = max(int(xx.min()) - margin, 0)
        x1 = min(int(xx.max()) + margin + 1, w)
    side = max(y1 - y0, x1 - x0)
    side_y = min(side, h)
    side_x = min(side, w)
    if (y1 - y0) < side_y:
        cy = (y0 + y1) // 2
        y0 = max(0, min(cy - side_y // 2, h - side_y))
        y1 = y0 + side_y
    if (x1 - x0) < side_x:
        cx = (x0 + x1) // 2
        x0 = max(0, min(cx - side_x // 2, w - side_x))
        x1 = x0 + side_x
    return y0, y1, x0, x1


def _passband_n_eff(shape: tuple[int, int], cut_cyc_px: np.ndarray, oversample: int = 1) -> float:
    """Analytical passband spatial degrees of freedom N_{eff,0} = (sum_{q!=0} OTF_0^2)^2 / sum_{q!=0} OTF_0^4."""
    from .optics import ideal_otf

    h, w = int(shape[0]), int(shape[1])
    if h * w < 2:
        return 1.0
    fr_nat = float(oversample) * np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :])
    cuts = [max(float(c), 1e-6) for c in np.ravel(cut_cyc_px)]
    otf0 = np.mean([ideal_otf(fr_nat / c) for c in cuts], axis=0)
    otf0[0, 0] = 0.0
    w_q = otf0 ** 2
    s1 = float(np.sum(w_q))
    s2 = float(np.sum(w_q ** 2))
    if s1 <= 1e-30 or s2 <= 1e-30:
        return float(max(h * w - 1, 1))
    return min(float(h * w - 1), (s1 * s1) / s2)


def _xc_peak_zscore(mov_2d: np.ndarray, ref_2d: np.ndarray, max_shift: int,
                    n_eff: float | None = None) -> float:
    """Peak normalized FFT cross-correlation z-score within +/- max_shift pixels."""
    u = np.asarray(mov_2d, dtype=np.float64)
    v = np.asarray(ref_2d, dtype=np.float64)
    u0 = u - u.mean()
    v0 = v - v.mean()
    denom = float(np.linalg.norm(u0) * np.linalg.norm(v0))
    if not np.isfinite(denom) or denom <= 1e-30 or u.size < 2:
        return 0.0
    xc = np.fft.ifft2(np.fft.fft2(u0) * np.conj(np.fft.fft2(v0))).real / denom
    h, w = u.shape
    yy = np.fft.fftfreq(h) * h
    xx = np.fft.fftfreq(w) * w
    valid_lag = (np.abs(yy)[:, None] <= max_shift) & (np.abs(xx)[None, :] <= max_shift)
    peak = float(np.max(xc[valid_lag])) if np.any(valid_lag) else float(np.max(xc))
    dof = float(u.size - 1) if n_eff is None else max(float(n_eff), 1.0)
    return peak * math.sqrt(dof)


def compare_halves(even_npz, odd_npz, out_dir=None, key='object', threshold=1.0 / 7.0, plot=True, log=print):
    """FRC between the even- and odd-frame reconstructions written by `deconvolve`.

    key: 'object' (restored object) or 'target'. The ideal-telescope filter of the target is
    rotationally symmetric, so it nearly cancels in the FRC; 'object' is the default.
    Writes frc.csv, frc.json and (if plot) frc.png to out_dir; returns the summary dict.
    """
    even_npz, odd_npz = pathlib.Path(even_npz), pathlib.Path(odd_npz)
    out_dir = pathlib.Path(out_dir) if out_dir else even_npz.parent
    e, o = np.load(even_npz), np.load(odd_npz)
    for d_npz in (e, o):
        if 'object_mode' in d_npz:
            om = str(d_npz['object_mode'].item() if np.ndim(d_npz['object_mode']) == 0 else d_npz['object_mode'])
            if om == 'point':
                raise ValueError(
                    "compare_halves cannot be used on object_mode='point' outputs because a frozen "
                    "delta-impulse prior fixes the spatial spectrum a priori; deconvolve with "
                    "object_mode='positive' or 'unconstrained' for empirical FRC checks"
                )
    A = np.asarray(e[key], dtype=np.float64)
    B_raw = np.asarray(o[key], dtype=np.float64)
    s = int(e['oversample']) if 'oversample' in e else max(1, A.shape[-2] // e['mean'].shape[-2])
    cut = np.asarray(e['cutoff_cycles_per_px'], float)
    cut_max = np.asarray(e['cutoff_max_cycles_per_px'], float) if 'cutoff_max_cycles_per_px' in e else cut
    names = CHANNEL_NAMES.get(A.shape[0], tuple(str(i) for i in range(A.shape[0])))

    joint_mean = 0.5 * (np.asarray(e['mean'], np.float64) + np.asarray(o['mean'], np.float64)).mean(0)
    y0_n, y1_n, x0_n, x1_n = planet_box(joint_mean)
    y0, y1, x0, x1 = s * y0_n, s * y1_n, s * x0_n, s * x1_n
    if s > 1:
        hf, wf = A.shape[-2], A.shape[-1]
        side_min = max(32 * s, y1 - y0, x1 - x0)
        min_h, min_w = min(side_min, hf), min(side_min, wf)
        if (y1 - y0) < min_h:
            cy = (y0 + y1) // 2
            y0 = max(0, min(cy - min_h // 2, hf - min_h))
            y1 = y0 + min_h
        if (x1 - x0) < min_w:
            cx = (x0 + x1) // 2
            x0 = max(0, min(cx - min_w // 2, wf - min_w))
            x1 = x0 + min_w

    # Remove the arbitrary 2-DoF global translation gauge between independent blind halves
    # only when cross-correlation peak significance exceeds z >= 6.0 (avoiding white-noise overfitting)
    from scipy.ndimage import binary_dilation
    from .align import measure_shift, shift_image

    use_target = ('target' in e) and ('target' in o)
    ref_2d = np.asarray(e['target'], np.float64).mean(0)[y0:y1, x0:x1] if use_target else A.mean(0)[y0:y1, x0:x1]
    mov_2d = np.asarray(o['target'], np.float64).mean(0)[y0:y1, x0:x1] if use_target else B_raw.mean(0)[y0:y1, x0:x1]
    max_sh = max(8, 4 * s)
    n_eff_0 = _passband_n_eff(ref_2d.shape, cut, oversample=s) if use_target else float(max(ref_2d.size - 1, 1))
    xc_z = _xc_peak_zscore(mov_2d, ref_2d, max_shift=max_sh, n_eff=n_eff_0)
    dy_fine = dx_fine = 0.0
    if xc_z >= 6.0 and float(np.ptp(ref_2d)) > 1e-12 and float(np.ptp(mov_2d)) > 1e-12:
        reg_mask = ref_2d > (float(ref_2d.min()) + 0.05 * float(np.ptp(ref_2d)))
        reg_mask = binary_dilation(reg_mask, iterations=max(4, 2 * s))
        if int(reg_mask.sum()) < 16:
            reg_mask = np.ones_like(ref_2d, dtype=bool)
        try:
            dy_fine, dx_fine = measure_shift(mov_2d, ref_2d, reg_mask, max_shift=max_sh)
        except np.linalg.LinAlgError:
            dy_fine = dx_fine = 0.0
        if not (np.isfinite(dy_fine) and np.isfinite(dx_fine)) or max(abs(dy_fine), abs(dx_fine)) > max_sh:
            dy_fine = dx_fine = 0.0
    if abs(dy_fine) > 1e-6 or abs(dx_fine) > 1e-6:
        B = np.stack([shift_image(B_raw[c], -dy_fine, -dx_fine) for c in range(B_raw.shape[0])])
    else:
        B = B_raw

    curves = {}
    summary = {
        'key': key,
        'threshold': threshold,
        'oversample': s,
        'box_yx': [int(y0), int(y1), int(x0), int(x1)],
        'alignment_shift_yx_px': [round(float(dy_fine) / s, 5), round(float(dx_fine) / s, 5)],
        'channels': {},
    }
    for c, name in enumerate(names):
        freq, fr, n = frc_curve(A[c, y0:y1, x0:x1], B[c, y0:y1, x0:x1], oversample=s)
        noise_3sigma, half_bit = frc_thresholds(n)
        denom_full = 1.0 + fr
        full = np.where(denom_full > 1e-12, 2.0 * fr / np.where(denom_full > 1e-12, denom_full, 1.0), -1.0)
        curves[name] = (fr, full)
        f_half, f_full = crossing(freq, fr, threshold), crossing(freq, full, threshold)
        f_half_bit = crossing(freq, fr, half_bit)
        ch_entry = dict(cutoff=float(cut[c]), cutoff_max=float(cut_max[c]),
                        f_half=f_half, f_full=f_full, f_half_bit=f_half_bit,
                        f_half_over_cutoff=f_half / cut[c], f_full_over_cutoff=f_full / cut[c],
                        f_half_bit_over_cutoff=f_half_bit / cut[c])
        if s > 1 and float(cut_max[c]) > 1.05:
            c_sm = np.convolve(np.pad(fr, 1, mode='edge'), np.ones(3) / 3.0, mode='valid')
            c_lim = float(cut_max[c])
            sel_post = (freq >= 1.05) & (freq <= min(math.sqrt(2.0), c_lim))
            ch_entry['frc_post_null_max'] = float(np.max(c_sm[sel_post])) if np.any(sel_post) else float('nan')
            # First contiguous post-null passband lobe above half_bit (starting within the secondary lobe <= 1.25),
            # then take its FIRST downward crossing below half_bit after the lobe peak (immune to cut_max spikes)
            sel_lobe_start = np.nonzero((freq > 1.05) & (freq <= min(1.25, c_lim)) & (c_sm >= half_bit))[0]
            if sel_lobe_start.size == 0:
                ch_entry['f_diagonal_half_bit'] = float('nan')
            else:
                i0 = int(sel_lobe_start[0])
                i_end = i0
                while i_end + 1 < len(freq) and freq[i_end + 1] <= c_lim and c_sm[i_end + 1] >= half_bit[i_end + 1]:
                    i_end += 1
                i_pk = i0 + int(np.argmax(c_sm[i0:i_end + 1]))
                below_after = np.nonzero(c_sm[i_pk + 1:] < half_bit[i_pk + 1:])[0]
                if below_after.size == 0:
                    f_diag = min(float(freq[i_end]), c_lim)
                else:
                    j = i_pk + 1 + int(below_after[0])
                    d0 = float(c_sm[j - 1] - half_bit[j - 1])
                    d1 = float(c_sm[j] - half_bit[j])
                    if np.isfinite(d0) and np.isfinite(d1) and abs(d0 - d1) >= 1e-30:
                        f_diag = float(freq[j - 1] + d0 / (d0 - d1) * (freq[j] - freq[j - 1]))
                    else:
                        f_diag = float(freq[j - 1])
                    f_diag = min(f_diag, c_lim)
                ch_entry['f_diagonal_half_bit'] = f_diag
        summary['channels'][name] = ch_entry
        extra_cut = f', c(lambda_min)={cut_max[c]:.3f}' if abs(cut_max[c] - cut[c]) > 1e-6 else ''
        log(f'{name}: FRC = {threshold:.3f} at {f_half:.3f} cycles/px ({f_half / cut[c]:.2f} c_eff{extra_cut}) '
            f'for the halves, {f_full:.3f} cycles/px ({f_full / cut[c]:.2f} c_eff) expected for all frames')

    with open(out_dir / 'frc.csv', 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(
            ['freq_cycles_per_px', 'n_pixels', 'noise_3sigma', 'half_bit']
            + [f'{nm}_{k}' for nm in names for k in ('frc_halves', 'frc_full')]
        )
        for i in range(len(freq)):
            wr.writerow(
                [f'{freq[i]:.5f}', int(n[i]), f'{noise_3sigma[i]:.5f}', f'{half_bit[i]:.5f}']
                + [f'{curves[nm][k][i]:.5f}' for nm in names for k in (0, 1)]
            )
    (out_dir / 'frc.json').write_text(json.dumps(summary, indent=1))
    if plot:
        diag_crossings = {nm: summary['channels'][nm].get('f_diagonal_half_bit', float('nan')) for nm in names}
        _plot(out_dir / 'frc.png', freq, curves, cut, names, threshold,
              cut_max=cut_max, oversample=s, half_bit=half_bit, noise_3sigma=noise_3sigma,
              diag_crossings=diag_crossings)
    return summary


def _plot(path, freq, curves, cut, names, threshold, cut_max=None, oversample: int = 1,
          half_bit=None, noise_3sigma=None, diag_crossings=None):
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
        if c_hi > 1.0:
            ax.axvline(1.0, color='0.65', lw=0.8, ls=':', label='boxcar null (1.0 cyc/px)')
        if diag_crossings is not None:
            for nm in names:
                fd = float(diag_crossings.get(nm, float('nan')))
                if math.isfinite(fd):
                    ax.axvline(fd, color=colors.get(nm, 'tab:purple'), lw=0.9, ls=(0, (3, 1, 1, 1)),
                               alpha=0.85, label=f'{nm}: post-null 1/2-bit ({fd:.2f} cyc/px)')
        x_max = min(0.5 * oversample, max(0.55, 1.15 * c_hi))
    else:
        x_max = 0.5
    ax.axhline(threshold, color='0.5', lw=0.8)
    ax.text(0.005, threshold + 0.02, f'{threshold:.3f}', color='0.4', fontsize=8)
    if half_bit is not None:
        ax.plot(freq, half_bit, color='0.45', lw=0.9, ls=':', label='1/2-bit threshold')
    if noise_3sigma is not None:
        ax.plot(freq, noise_3sigma, color='0.65', lw=0.8, ls='-.', label='3σ noise')
    ax.set_xlim(0, x_max)
    ax.set_ylim(-0.1, 1.02)
    cutoff_note = ('dotted: c_eff, dash-dot: c(λ_min)' if has_broadband
                   else 'dotted: diffraction cutoff D/λ per channel')
    ax.set_xlabel(f'spatial frequency [cycles/px]  ({cutoff_note})')
    ax.set_ylabel('Fourier ring correlation')
    ax.legend(fontsize=8, ncol=2 if len(names) > 1 else 1)
    fig.savefig(path, dpi=130)
    plt.close(fig)
