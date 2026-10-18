"""Full-frame deconvolution: tile the aligned stack into patches, run MFBD on each, blend.

Input is the output directory of `prep.prepare`: `aligned_stack.npy` (K frames, sharpest first,
aligned by integer shifts only and never resampled) and `prep.json` (camera type, Bayer pattern,
sky level and noise calibration).

Tiling: square patches of `patch` px on a grid with step `stride` px (stride < patch, so patches
overlap). For a colour camera every patch origin is even, so all patches share the same Bayer
pattern. Patches whose mean signal is below `signal_threshold` (on a 0-1 scale between the
faintest and brightest patch) are sky and are not deconvolved.

Blending: each restored patch is weighted by a raised-cosine (sin^2) window over its interior and
zero on its `border`, where the periodic model is not constrained by data. Where active patches
meet inactive ones, the result fades into the plain mean of the frames with a coverage weight
alpha = (sum of active-patch weights) / (sum of all patch weights), which avoids steps at the edge
of the deconvolved region.

Channel alignment: for a colour camera the restored channels are moved onto green by a rigid
sub-pixel shift measured on the blended target (align.py). This removes atmospheric dispersion,
which the per-channel objects absorb during the fit.

Outputs (in out_dir, stem = 'mfbd' + tag + '_even'/'_odd' when a half is selected):
  {stem}_target.tif   the restored image through an ideal telescope (see solver.py), float32,
                      linear, channels aligned, scaled so the planet's 99.9th percentile is 1. RGB
                      for a colour camera, single plane for monochrome.
  {stem}.npz          unscaled target and object images (C, H, W, channels aligned), plain mean
                      (not aligned), coverage alpha, frame indices used, wavelengths and cutoffs,
                      channel shifts, chi^2/N history per patch, and the sharpest frame with its
                      blended forward model and noise sigma (raw mosaic) for the residual plot.
  {stem}_patches.csv  per-patch chi^2/N (raw, first and last iteration), wavefront rms, shift
                      rms and run time.
  {stem}.json         parameters and a summary of the run.
  {stem}_comparison.png, {stem}_loss.png   diagnostic figures (plots.py), written at the end.
Results are rewritten after every patch, so an interrupted run still leaves a usable image.
"""
import csv
import json
import pathlib
import time

import numpy as np
import tifffile
import torch

from . import __version__
from .align import align_channels
from .cfa import bilinear_demosaic, channel_masks
from .optics import Telescope
from .solver import PatchMFBD, estimate_shifts, select_device

DEFAULT_WAVELENGTHS = {'bayer': (650.0, 530.0, 460.0), 'mono': (550.0,)}


def blend_weight(n, border):
    """(n, n) raised-cosine weight over the patch interior, zero on the border."""
    w1 = np.zeros(n)
    m = n - 2 * border
    w1[border:n - border] = np.sin(np.pi * (np.arange(m) + 0.5) / m) ** 2
    return np.outer(w1, w1)


def patch_origins(size, patch, stride, even):
    """Patch start positions covering [0, size), the last one flush with the far edge."""
    if size < patch:
        raise ValueError(f'image dimension {size} px is smaller than the patch size {patch} px')
    o = list(range(0, size - patch + 1, stride))
    last = size - patch
    if even:
        last = last // 2 * 2
    if o[-1] != last:
        o.append(last)
    return o


def _per_channel(value, n, name):
    """One float per channel from a scalar or list; missing (null) entries take the mean of the others."""
    v = np.array([np.nan if x is None else x for x in np.ravel(np.asarray(value, dtype=object))], np.float64)
    v = np.broadcast_to(v, (n,)).astype(np.float32)
    if np.isnan(v).all():
        raise ValueError(f'prep.json has no valid {name} (noise calibration failed; prepare more frames)')
    return np.where(np.isnan(v), np.nanmean(v), v).astype(np.float32)


def deconvolve(prep_dir, telescope: Telescope, wavelengths_nm=None, n_frames=None, half='all',
               out_dir=None, tag='', patch=64, stride=32, border=8, j_max=15, n_outer=14,
               cg_iter=25, mu=1e-3, target_aperture_mm=None, signal_threshold=0.1, device=None,
               align=True, plots=True, log=print):
    """Deconvolve the aligned stack in `prep_dir` patch by patch; returns a summary dict.

    n_frames: use the n sharpest frames (default all). half: 'all', or 'even'/'odd' to use every
    other frame (two independent reconstructions for the Fourier ring correlation check).
    align: rigidly align the output colour channels to green (colour cameras).
    plots: write the diagnostic figures at the end.
    """
    prep_dir = pathlib.Path(prep_dir)
    out_dir = pathlib.Path(out_dir) if out_dir else prep_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((prep_dir / 'prep.json').read_text())
    stack = np.load(prep_dir / 'aligned_stack.npy', mmap_mode='r')
    bayer = meta['camera'] == 'bayer'
    pattern = meta.get('pattern') if bayer else None
    C = 3 if bayer else 1
    wl = np.asarray(wavelengths_nm if wavelengths_nm is not None else DEFAULT_WAVELENGTHS[meta['camera']], float)
    if wl.size != C:
        raise ValueError(f'{meta["camera"]} data need {C} wavelength(s), got {wl.size}')
    if bayer and (patch % 2 or stride % 2):
        raise ValueError('patch and stride must be even for a colour camera (keeps the Bayer pattern)')
    device = select_device(device)

    idx = np.arange(stack.shape[0] if n_frames is None else min(n_frames, stack.shape[0]))
    if half == 'even':
        idx = idx[0::2]
    elif half == 'odd':
        idx = idx[1::2]
    elif half != 'all':
        raise ValueError("half must be 'all', 'even' or 'odd'")
    K, H, W = len(idx), stack.shape[1], stack.shape[2]

    sky = _per_channel(meta.get('sky', 0.0), C, 'sky level')
    gain = _per_channel(meta['noise']['gain'], C, 'gain')
    rvar = _per_channel(meta['noise']['read_variance'], C, 'read variance')
    masks_full = channel_masks(pattern, (H, W)) if bayer else np.ones((1, H, W), np.float32)
    sky_map = (masks_full * sky[:, None, None]).sum(0).astype(np.float32)

    # Plain mean of the selected frames (chunked to bound memory), sky subtracted
    mean = np.zeros((H, W))
    for lo in range(0, K, 256):
        mean += np.asarray(stack[idx[lo:lo + 256]], np.float64).sum(0)
    mean = (mean / K).astype(np.float32) - sky_map
    fill = bilinear_demosaic(mean, pattern).numpy() if bayer else mean[None]

    cut = [telescope.cutoff(lam) for lam in wl]
    log(f'{K} frames ({half}), {H}x{W} px, {meta["camera"]}{" " + pattern if bayer else ""}, device {device}')
    log('wavelengths ' + ', '.join(f'{lam:.0f}' for lam in wl) + ' nm -> cutoff D/lambda '
        + ', '.join(f'{c:.3f}' for c in cut) + ' cycles/px'
        + (' (undersampled: cutoff > 0.5)' if max(cut) > 0.5 else ''))

    ys = patch_origins(H, patch, stride, bayer)
    xs = patch_origins(W, patch, stride, bayer)
    lum = fill.mean(0)
    sig = np.array([[lum[y:y + patch, x:x + patch].mean() for x in xs] for y in ys])
    sig = (sig - sig.min()) / (sig.max() - sig.min() + 1e-12)
    active = [(y, x) for i, y in enumerate(ys) for j, x in enumerate(xs) if sig[i, j] > signal_threshold]
    log(f'{len(ys) * len(xs)} patches of {patch} px (stride {stride}), {len(active)} contain the planet')

    wpatch = blend_weight(patch, border)
    w_all = np.zeros((H, W))
    for y in ys:
        for x in xs:
            w_all[y:y + patch, x:x + patch] += wpatch
    acc = dict(t=np.zeros((C, H, W)), o=np.zeros((C, H, W)), m=np.zeros((H, W)), w_act=np.zeros((H, W)),
               w_all=w_all)
    masks_patch = masks_full[:, :patch, :patch]  # identical for every (even) origin
    planet = lum > 0.1 * lum.max()
    # Sharpest frame used and its noise sigma (solver's model: variance from the temporal mean), for
    # the data-vs-model residual plot; acc['m'] accumulates its blended forward model
    frame0 = np.asarray(stack[idx[0]], np.float32) - sky_map
    var_map = (masks_full * (gain[:, None, None] * np.clip(mean, 0, None)[None] + rvar[:, None, None])).sum(0)
    video_idx = meta.get('frame_indices')
    diag = dict(frame0=frame0, sigma0=np.sqrt(var_map).astype(np.float32), frame0_index=int(idx[0]),
                frame0_video_index=int(video_idx[idx[0]]) if video_idx else -1, chi2_history=[], patch_yx=[])
    shift_only_outer = 3

    stem = f'mfbd{tag}' + ('' if half == 'all' else f'_{half}')
    params = dict(version=__version__, prep_dir=str(prep_dir.resolve()), camera=meta['camera'], pattern=pattern,
                  telescope=dict(aperture_mm=telescope.aperture_mm, obstruction_mm=telescope.obstruction_mm,
                                 pixel_scale_arcsec=telescope.pixel_scale_arcsec),
                  wavelengths_nm=wl.tolist(), cutoff_cycles_per_px=cut, n_frames=K, half=half, patch=patch,
                  stride=stride, border=border, j_max=j_max, n_outer=n_outer, cg_iter=cg_iter, mu=mu,
                  shift_only_outer=shift_only_outer, target_aperture_mm=target_aperture_mm or telescope.aperture_mm,
                  signal_threshold=signal_threshold, device=str(device), sky=sky.tolist(),
                  gain=gain.tolist(), read_variance=rvar.tolist(), align_channels=bool(align and bayer))
    rows = []
    t_start = time.time()
    for n, (y, x) in enumerate(active):
        t0 = time.time()
        frames = np.asarray(stack[idx, y:y + patch, x:x + patch], np.float32) - sky_map[y:y + patch, x:x + patch]
        frames_t = torch.as_tensor(frames)
        # Initial shifts from cross-correlating each frame with the mean (demosaiced luminance for colour)
        reg_img = bilinear_demosaic(frames_t, pattern).mean(-3) if bayer else frames_t
        init = estimate_shifts(reg_img, reg_img.mean(0))
        dec = PatchMFBD(frames_t, masks_patch, telescope, wl, gain=gain, read_variance=rvar, j_max=j_max,
                        border=border, target_aperture_mm=target_aperture_mm, device=device)
        dec.shifts = (init - init.mean(0)).to(dec.device)
        hist = dec.run(n_outer=n_outer, cg_iter=cg_iter, mu=mu, shift_only_outer=shift_only_outer)
        acc['t'][:, y:y + patch, x:x + patch] += dec.target_image().cpu().numpy() * wpatch
        acc['o'][:, y:y + patch, x:x + patch] += dec.obj.cpu().numpy() * wpatch
        acc['m'][y:y + patch, x:x + patch] += dec.model_frame(0).cpu().numpy() * wpatch
        acc['w_act'][y:y + patch, x:x + patch] += wpatch
        diag['chi2_history'].append(hist)
        diag['patch_yx'].append((y, x))
        rows.append(dict(y=y, x=x, chi2_first=round(hist[0], 4), chi2=round(hist[-1], 4),
                         wavefront_rms_rad=round(dec.wavefront_rms(), 4), shift_rms_px=round(dec.shift_rms(), 4),
                         seconds=round(time.time() - t0, 1)))
        elapsed = time.time() - t_start
        log(f'patch {n + 1}/{len(active)} at (y={y}, x={x}): chi2/N {hist[0]:.2f} -> {hist[-1]:.2f}, '
            f'{time.time() - t0:.0f} s (elapsed {elapsed / 60:.1f} min, '
            f'~{elapsed / (n + 1) * (len(active) - n - 1) / 60:.1f} min left)')
        _write(out_dir, stem, acc, diag, fill, planet, idx, rows, params, bayer, elapsed)
    if not active:
        _write(out_dir, stem, acc, diag, fill, planet, idx, rows, params, bayer, 0.0)
    summary = json.loads((out_dir / f'{stem}.json').read_text())
    if bayer and align:
        log('channel offsets from G (dy, dx) px, removed: '
            + ', '.join(f'{n} ({s[0]:+.2f}, {s[1]:+.2f})' for n, s in zip('RB', np.asarray(summary['channel_shifts_px'])[[0, 2]])))
    if plots:
        from .plots import diagnostic_plots
        for p in diagnostic_plots(out_dir, stem, log=log):
            log(f'wrote {p}')
    log(f'done in {(time.time() - t_start) / 60:.1f} min; median chi2/N {summary["median_chi2"]}; '
        f'wrote {out_dir / (stem + "_target.tif")}')
    return summary


def _write(out_dir, stem, acc, diag, fill, planet, idx, rows, params, bayer, elapsed):
    """Blend what has been restored so far, align the channels and write all outputs."""
    w_act, w_all = acc['w_act'], acc['w_all']
    alpha = np.where(w_all > 1e-6, w_act / np.maximum(w_all, 1e-12), 0.0)
    norm = np.maximum(w_act, 1e-12)
    target = alpha * acc['t'] / norm + (1 - alpha) * fill
    obj = alpha * acc['o'] / norm + (1 - alpha) * fill
    shifts = np.zeros((target.shape[0], 2))
    if params['align_channels']:
        target, shifts = align_channels(target, ref=1)
        obj, _ = align_channels(obj, shifts=shifts)
    model0 = np.where(w_act > 1e-6, acc['m'] / norm, np.nan)  # NaN where no patch was deconvolved
    hist = np.asarray(diag['chi2_history'], np.float32).reshape(len(diag['chi2_history']), -1)
    np.savez(out_dir / f'{stem}.npz', target=target.astype(np.float32), object=obj.astype(np.float32),
             mean=fill.astype(np.float32), alpha=alpha.astype(np.float32), frames=idx,
             wavelengths_nm=np.asarray(params['wavelengths_nm']),
             cutoff_cycles_per_px=np.asarray(params['cutoff_cycles_per_px']), channel_shifts=shifts,
             chi2_history=hist, patch_yx=np.asarray(diag['patch_yx'], int).reshape(-1, 2),
             frame0=diag['frame0'], model0=model0.astype(np.float32), sigma0=diag['sigma0'],
             frame0_index=diag['frame0_index'], frame0_video_index=diag['frame0_video_index'])
    if rows:
        with open(out_dir / f'{stem}_patches.csv', 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    scale = float(np.percentile(target[:, planet], 99.9)) if planet.any() else float(target.max())
    img = target / (scale if scale > 0 else 1.0)
    if bayer:
        tifffile.imwrite(out_dir / f'{stem}_target.tif', np.moveaxis(img, 0, -1).astype(np.float32), photometric='rgb')
    else:
        tifffile.imwrite(out_dir / f'{stem}_target.tif', img[0].astype(np.float32), photometric='minisblack')
    chi = [r['chi2'] for r in rows]
    summary = dict(params, patches_done=len(rows), median_chi2=round(float(np.median(chi)), 4) if chi else None,
                   max_chi2=round(float(np.max(chi)), 4) if chi else None, minutes=round(elapsed / 60, 2),
                   tiff_scale=scale, channel_shifts_px=np.round(shifts, 3).tolist())
    (out_dir / f'{stem}.json').write_text(json.dumps(summary, indent=1))
