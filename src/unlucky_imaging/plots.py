"""Diagnostic figures written next to the restored image (also: `unlucky-imaging plot WORKDIR`).

{stem}_comparison.png, 2 x 3 panels:
  top:    sharpest single frame | plain mean of the frames | MFBD target
  bottom: forward model of that frame | z-score residual (frame - model) / sigma | final chi^2/N per patch
  When `oversample > 1`, `target` has shape (C, s*H, s*W) and is displayed on the same native-pixel
  coordinate extent as `frame0`, `mean`, and `model0`. If diffraction sharpening boosts the restored
  peak by > 3x over the seeing-blurred mean (typical on point sources), `frame0`, `mean`, and
  `model0` use the native stack's own 99.9th percentile scale so speckles remain clearly visible.
{stem}_loss.png: raw chi^2/N after every object step against outer iteration, one line per patch
  and the median; and its fractional decrease per iteration (has the fit converged?).

Runs older than this module lack the history and the frame model; those panels are left out.
"""
import json
import pathlib

import numpy as np

from .align import align_channels
from .cfa import bilinear_demosaic, channel_masks
from .huntsman import _inv_mills_np


def _rgb_or_mono(mosaic, pattern):
    if pattern is None:
        return np.asarray(mosaic, np.float32)[None]
    return bilinear_demosaic(np.asarray(mosaic, np.float32), pattern).numpy()


def _show(ax, img, scale, title, extent=None):
    """Show a (C, H, W) image on the given linear scale (one value per channel): RGB for C = 3,
    grey for C = 1."""
    a = np.clip(np.asarray(img) / np.asarray(scale).reshape(-1, 1, 1), 0, 1)
    if a.shape[0] == 3:
        h = ax.imshow(np.moveaxis(a, 0, -1), interpolation='bicubic', extent=extent)
    else:
        h = ax.imshow(a[0], cmap='gray', vmin=0, vmax=1, interpolation='bicubic', extent=extent)
    ax.set_title(title, fontsize=10)
    return h


def diagnostic_plots(out_dir, stem='mfbd', log=print):
    """Write {stem}_comparison.png and {stem}_loss.png from the outputs in out_dir; returns paths."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors

    out_dir = pathlib.Path(out_dir)
    d = np.load(out_dir / f'{stem}.npz')
    meta = json.loads((out_dir / f'{stem}.json').read_text())
    pattern = meta.get('pattern') if meta['camera'] == 'bayer' else None
    shifts = d['channel_shifts'] if 'channel_shifts' in d else None
    target, mean = d['target'], d['mean']
    H, W = mean.shape[-2:]
    Hf, Wf = target.shape[-2:]
    s_ov = max(1, Hf // H)

    lum = mean.mean(0)
    planet_nat = lum > 0.1 * lum.max()
    planet_fine = np.repeat(np.repeat(planet_nat, s_ov, axis=0), s_ov, axis=1) if s_ov > 1 else planet_nat

    scale_target = np.array([
        float(np.percentile(t[planet_fine], 99.9)) if planet_fine.any() else float(t.max())
        for t in target
    ])
    scale_target = np.where(scale_target > 0, scale_target, 1.0)

    scale_mean = np.array([
        float(np.percentile(m[planet_nat], 99.9)) if planet_nat.any() else float(m.max())
        for m in mean
    ])
    scale_mean = np.where(scale_mean > 0, scale_mean, 1.0)
    scale_nat = scale_mean if (s_ov > 1 and np.any(scale_target > 3.0 * scale_mean)) else scale_target
    written = []

    has_model = 'model0' in d
    if has_model:
        frame0, model0, sigma0 = d['frame0'], d['model0'], d['sigma0']
        fidx = int(d['frame0_index'])
        vidx = int(d['frame0_video_index']) if 'frame0_video_index' in d and int(d['frame0_video_index']) >= 0 else None
    else:  # older output: read the sharpest frame from the prepared stack
        prep_dir = pathlib.Path(meta['prep_dir'])
        stack = np.load(prep_dir / 'aligned_stack.npy', mmap_mode='r')
        fidx = int(d['frames'][0])
        vidx = None
        sky = np.asarray(meta['sky'], np.float32)
        sky_map = (channel_masks(pattern, (H, W)) * sky[:, None, None]).sum(0) if pattern else sky[0]
        frame0 = np.asarray(stack[fidx], np.float32) - sky_map
    disp_frame = _rgb_or_mono(frame0, pattern)
    disp_mean = mean
    if shifts is not None and shifts.any():
        disp_frame, _ = align_channels(disp_frame, shifts=shifts)
        disp_mean, _ = align_channels(mean, shifts=shifts)

    # ---------------------------------------------------------------- comparison figure
    fig_w = 13.5
    fig_h = fig_w * (2 * H / (3 * W)) * 1.05 + 1.2
    fig, ax = plt.subplots(2, 3, figsize=(fig_w, fig_h), constrained_layout=True)
    n = meta['n_frames']
    target_ext = (-0.5, W - 0.5, H - 0.5, -0.5) if s_ov > 1 else None
    _show(ax[0, 0], disp_frame, scale_nat,
          'sharpest single frame' + (f' (video frame {vidx})' if vidx is not None else ''))
    _show(ax[0, 1], disp_mean, scale_nat, f'plain mean of {n} frames (no MFBD)')
    target_title = f'MFBD target ({n} frames' + (f', s={s_ov})' if s_ov > 1 else ')')
    _show(ax[0, 2], target, scale_target, target_title, extent=target_ext)
    if has_model:
        valid = np.isfinite(model0)
        if 'valid_mask0' in d:
            valid = valid & np.asarray(d['valid_mask0'], dtype=bool)
        disp_model = _rgb_or_mono(np.where(np.isfinite(model0), model0, 0.0), pattern)
        if shifts is not None and shifts.any():
            disp_model, _ = align_channels(disp_model, shifts=shifts)
        disp_model = np.where(np.isfinite(model0)[None], disp_model, np.nan)
        _show(ax[1, 0], np.nan_to_num(disp_model), scale_nat, 'MFBD forward model of that frame')
        fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap='gray'), ax=ax[1, 0], shrink=0.85,
                     label='linear intensity')
        raw_z = (frame0 - model0) / sigma0
        if 'floor0' in d:
            floor0 = float(d['floor0'])
            cens = valid & (frame0 <= (floor0 + 1e-5))
            z0 = np.where(valid, (floor0 - model0) / sigma0, 0.0)
            imr = _inv_mills_np(z0)
            z = np.where(~valid, np.nan, np.where(cens, -imr, raw_z))
            z2 = np.where(~valid, np.nan, np.where(cens, 1.0 - z0 * imr, raw_z ** 2))
            chi = float(np.nanmean(z2)) if valid.any() else float('nan')
        else:
            z = np.where(valid, raw_z, np.nan)
            chi = float(np.nanmean(z ** 2)) if valid.any() else float('nan')
        cmap = plt.get_cmap('RdBu_r').with_extremes(bad='0.75')
        hz = ax[1, 1].imshow(z, cmap=cmap, vmin=-5, vmax=5, interpolation='nearest')
        ax[1, 1].set_title(f'residual (frame - model)/sigma, chi2/N = {chi:.2f}', fontsize=10)
        fig.colorbar(hz, ax=ax[1, 1], shrink=0.85, label='z-score')
    else:
        for a in ax[1, :2]:
            a.text(0.5, 0.5, 'not saved by this run\n(re-run deconvolve)', ha='center', va='center',
                   transform=a.transAxes)
    sm = cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap='gray')
    fig.colorbar(sm, ax=[ax[0, 0], ax[0, 1], ax[0, 2]], shrink=0.85,
                 label='linear, per channel (1 = 99.9th pct)')

    # Final chi^2/N per patch, drawn as a stride-sized tile around each patch centre on native (H, W)
    tiles = np.full((H, W), np.nan)
    if 'patch_yx' in d and len(d['patch_yx']):
        chis = d['chi2_history'][:, -1]
        yx = d['patch_yx']
    else:  # older output: read the per-patch CSV
        import csv
        rows = list(csv.DictReader(open(out_dir / f'{stem}_patches.csv'))) if (out_dir / f'{stem}_patches.csv').exists() else []
        chis = np.array([float(r['chi2']) for r in rows])
        yx = np.array([(int(r['y']), int(r['x'])) for r in rows]).reshape(-1, 2)
    p, s = meta['patch'], meta['stride']
    for (y, x), c in zip(yx, chis):
        cy, cx = y + p // 2, x + p // 2
        tiles[max(cy - s // 2, 0):cy + s // 2, max(cx - s // 2, 0):cx + s // 2] = c
    cmap = plt.get_cmap('viridis').with_extremes(bad='0.75')
    ht = ax[1, 2].imshow(tiles, cmap=cmap, interpolation='nearest')
    lvl = 0.1 * float(np.percentile(lum, 99.9))
    if float(lum.min()) < lvl < float(lum.max()):
        ax[1, 2].contour(lum, levels=[lvl], colors='w', linewidths=0.8)
    ax[1, 2].set_title('final raw chi2/N per patch', fontsize=10)
    fig.colorbar(ht, ax=ax[1, 2], shrink=0.85, label='chi2/N')
    if shifts is not None and shifts.any():
        fig.suptitle('channels aligned to G; offsets removed (dy, dx) px: '
                     + ', '.join(f'{c} ({v[0]:+.2f}, {v[1]:+.2f})' for c, v in zip('RB', shifts[[0, 2]])), fontsize=10)
    for a in ax.flat:
        a.set_xlabel('x [px]')
        a.set_ylabel('y [px]')
    path = out_dir / f'{stem}_comparison.png'
    fig.savefig(path, dpi=200)
    plt.close(fig)
    written.append(path)

    # ---------------------------------------------------------------- loss history
    if 'chi2_history' not in d or d['chi2_history'].size == 0:
        log('no chi2 history in this output (older run): loss figure skipped')
        return written
    hist = d['chi2_history']
    it = np.arange(hist.shape[1])
    so = meta.get('shift_only_outer', 3)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    for a in ax:
        a.axvspan(0, so, color='0.9', zorder=0)
        a.set_xlabel('outer iteration (0 = first object solve)')
    ax[0].plot(it, hist.T, color='C0', lw=0.6, alpha=0.35)
    ax[0].plot(it, np.median(hist, 0), color='k', lw=2, label=f'median of {hist.shape[0]} patches')
    ax[0].set_ylabel('raw chi2/N')
    ax[0].set_title('fit statistic after every object step (grey band: shifts only)', fontsize=10)
    ax[0].legend()
    dec = (hist[:, :-1] - hist[:, 1:]) / np.maximum(hist[:, :-1], 1e-12)
    ax[1].plot(it[1:], np.where(dec > 0, dec, np.nan).T, color='C1', lw=0.6, alpha=0.35)
    med = np.median(dec, 0)
    ax[1].plot(it[1:], np.where(med > 0, med, np.nan), color='k', lw=2, label='median')
    ax[1].set_yscale('log')
    ax[1].set_ylabel('fractional decrease of chi2/N per iteration')
    ax[1].set_title('convergence (decreases only; log scale)', fontsize=10)
    ax[1].legend()
    path = out_dir / f'{stem}_loss.png'
    fig.savefig(path, dpi=130)
    plt.close(fig)
    written.append(path)
    return written
