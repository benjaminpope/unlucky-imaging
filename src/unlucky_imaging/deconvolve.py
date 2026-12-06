"""Full-frame deconvolution: tile the aligned stack into patches, run MFBD on each, blend.

Input is the output directory of `prep.prepare` or `huntsman.prepare_fits_run`: `aligned_stack.npy`
(K frames, aligned by integer shifts only and never resampled) and `prep.json` (camera type, Bayer
pattern, sky level and noise calibration), plus optional Huntsman per-frame `sky_k.npy`,
`sigma_cube.npy`, and `valid_mask.npy`.

Supports both native-sampling (`oversample=1`) planetary video and super-resolved (`oversample > 1`
or `'auto'`) Nyquist-undersampled captures, non-negative ADMM (`object_mode='positive'`), frozen
point-source wavefront/ADR calibration (`object_mode='point'`), Cholesky-whitened Noll (1976)
static + dynamic priors (`r0_mm`), and speckle-decorrelated block-interleaved FRC (`block_size > 1`).
"""
import csv
import json
import math
import pathlib
import time
import warnings

import numpy as np
import tifffile
import torch

from . import __version__
from .align import align_channels
from .bandpass import (
    ARCSEC,
    PRESET_NAMES,
    _PRESET_ALIASES,
    chromatic_beam_shear_mm,
    ciddor_refractivity,
    resolve_bandpass,
    validate_zenith_deg,
)
from .cfa import bilinear_demosaic, channel_masks
from .huntsman import block_interleaved_indices, resolve_block_size
from .optics import Telescope, fit_r0_from_modes
from .solver import PatchMFBD, estimate_initial_r0_500_mm, estimate_shifts, resolve_oversample, select_device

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


def estimate_bayer_adr_vector(fill, bands, pixel_scale_arcsec: float,
                              pressure_hpa: float = 1006.0, temp_c: float = 20.0,
                              min_shift_px: float = 0.5,
                              max_rel_residual: float = 0.15) -> tuple[float, float] | None:
    """Estimate the post-ADC atmospheric dispersion vector kappa = tan(z)*(cos psi, sin psi) from
    inter-channel (R - G, B - G) shifts of a 3-channel Bayer stack via 2-DoF Ciddor regression.

    Returns (kappa_y, kappa_x) when |dx_{B-R}| >= min_shift_px, the Ciddor collinearity relative
    residual is < max_rel_residual, and the saturated soft-silhouette shift agrees within 25% of
    |dx_{B-R}|, else None (rejecting intrinsic colour-temperature dipoles and albedo gradients).
    """
    fill_arr = np.asarray(fill, dtype=np.float64)
    if fill_arr.shape[0] != 3 or len(bands) != 3:
        raise ValueError('estimate_bayer_adr_vector requires 3 channels (R, G, B)')
    _, shifts = align_channels(fill_arr, ref=1)
    dx_rg = np.asarray(shifts[0], dtype=np.float64)
    dx_bg = np.asarray(shifts[2], dtype=np.float64)
    span_br = float(np.hypot(*(dx_bg - dx_rg)))
    if not np.isfinite(span_br) or span_br < min_shift_px:
        return None

    sil = np.stack([
        np.tanh(np.maximum(fill_arr[c], 0.0) / (0.15 * max(float(np.percentile(fill_arr[c], 99.9)), 1e-6)))
        for c in range(3)
    ])
    _, sh_sil = align_channels(sil, ref=1)
    sil_mismatch = float(np.hypot(*((sh_sil[2] - sh_sil[0]) - (dx_bg - dx_rg))))
    if not np.isfinite(sil_mismatch) or (sil_mismatch / span_br) >= 0.25:
        return None

    n_bars = [
        float(np.sum(np.asarray(b.weights, dtype=np.float64)
                     * ciddor_refractivity(b.wavelengths_nm, pressure_hpa=pressure_hpa, temp_c=temp_c)))
        for b in bands
    ]
    px_rad = float(pixel_scale_arcsec) * ARCSEC
    a_r = (n_bars[0] - n_bars[1]) / px_rad
    a_b = (n_bars[2] - n_bars[1]) / px_rad
    denom = a_r ** 2 + a_b ** 2
    if denom <= 1e-30:
        return None

    kappa = (a_r * dx_rg + a_b * dx_bg) / denom
    pred_rg = a_r * kappa
    pred_bg = a_b * kappa
    res_norm = math.sqrt(float(np.sum((dx_rg - pred_rg) ** 2 + (dx_bg - pred_bg) ** 2)))
    dat_norm = math.sqrt(float(np.sum(dx_rg ** 2 + dx_bg ** 2)))
    if dat_norm <= 1e-12 or (res_norm / dat_norm) >= max_rel_residual:
        return None
    return float(kappa[0]), float(kappa[1])


def _resolve_adr_vector(adr, bayer, fill, bands, pixel_scale_arcsec, zenith_deg, dispersion_deg,
                        pressure_hpa, temp_c):
    z_deg = validate_zenith_deg(zenith_deg)
    disp_deg = float(dispersion_deg)
    if not math.isfinite(disp_deg):
        raise ValueError(f'dispersion_deg must be finite, got {dispersion_deg!r}')
    if adr in ('off', None, False):
        return None
    if isinstance(adr, (tuple, list, np.ndarray)):
        v = np.asarray(adr, dtype=np.float64).ravel()
        if v.size != 2 or not np.all(np.isfinite(v)):
            raise ValueError('adr vector must be a finite 2-element sequence (kappa_y, kappa_x)')
        return float(v[0]), float(v[1])
    mode = str(adr).strip().lower()
    if mode == 'geometry':
        if z_deg > 0.0:
            tan_z = math.tan(math.radians(z_deg))
            psi = math.radians(disp_deg)
            return tan_z * math.cos(psi), tan_z * math.sin(psi)
        return None
    if mode == 'auto':
        if bayer:
            return estimate_bayer_adr_vector(fill, bands, pixel_scale_arcsec,
                                             pressure_hpa=pressure_hpa, temp_c=temp_c)
        if z_deg > 0.0:
            tan_z = math.tan(math.radians(z_deg))
            psi = math.radians(disp_deg)
            return tan_z * math.cos(psi), tan_z * math.sin(psi)
        return None
    raise ValueError(f"adr must be 'auto', 'geometry', or 'off', got {adr!r}")


def deconvolve(prep_dir, telescope: Telescope, wavelengths_nm=None, n_frames=None, half='all',
               out_dir=None, tag='', patch=64, stride=32, border=8, j_max=15, n_outer=14,
               cg_iter=25, mu=1e-3, target_aperture_mm=None, signal_threshold=0.1, device=None,
               align=True, plots=True, log=print, bandpass=None, n_wavelengths='auto',
               sed='solar', adr='auto', zenith_deg=0.0, dispersion_deg=0.0,
               pressure_hpa=1006.0, temp_c=20.0, oversample: int | str = 1,
               object_mode: str = 'unconstrained', r0_mm: float | str | None = None,
               r0_wavelength_nm: float = 500.0,
               lam_static: float = 0.4, lam_temporal: float = 0.0,
               fit_photometry: bool = False, floor_dn: float | None = None,
               target_cutoff_max_cyc_px: float | None = None, tv_weight: float = 0.0,
               fit_adr: bool = False, block_size: int | str = 1,
               pupil_mode: str = 'fft', n_pupil: int = 64, marginal: bool = False,
               pad_target_border: bool = False, chromatic_defocus: float = 0.0,
               fit_chromatic_defocus: bool = False, secondary_defocus: float = 0.0,
               fit_secondary_defocus: bool = False, diffusion_sigma_px=0.0,
               coregister_bayer: bool = False):
    """Deconvolve the aligned stack in `prep_dir` patch by patch; returns a summary dict.

    n_frames: use the n sharpest frames (default all). half: 'all', or 'even'/'odd' to use half
    the frames (`block_size=1` interleaves single frames; `block_size > 1` or `'auto'` interleaves
    contiguous temporal blocks via `block_interleaved_indices` for speckle-decorrelated high-fps FRC).
    """
    prep_dir = pathlib.Path(prep_dir)
    out_dir = pathlib.Path(out_dir) if out_dir else prep_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((prep_dir / 'prep.json').read_text())
    stack = np.load(prep_dir / 'aligned_stack.npy', mmap_mode='r')
    bayer = meta['camera'] == 'bayer'
    pattern = meta.get('pattern') if bayer else None
    C = 3 if bayer else 1
    z_deg = validate_zenith_deg(zenith_deg)
    ciddor_refractivity(550.0, pressure_hpa=pressure_hpa, temp_c=temp_c)
    r0_wl = float(r0_wavelength_nm)
    if not math.isfinite(r0_wl) or r0_wl <= 0.0:
        raise ValueError(f'r0_wavelength_nm must be finite and > 0, got {r0_wavelength_nm!r}')

    if isinstance(r0_mm, bool):
        raise ValueError(f'r0_mm must be a positive float, "auto", or None, got {r0_mm!r}')
    r0_auto = False
    r0_mm_num: float | None = None
    if isinstance(r0_mm, str):
        r0_key = r0_mm.strip().lower()
        if r0_key == 'auto':
            r0_auto = True
        else:
            try:
                r0_mm_num = float(r0_key)
            except ValueError as exc:
                raise ValueError(f'r0_mm must be a positive float, "auto", or None, got {r0_mm!r}') from exc
            if not math.isfinite(r0_mm_num) or r0_mm_num <= 0.0:
                raise ValueError(f'r0_mm must be finite and > 0, got {r0_mm!r}')
    elif r0_mm is not None:
        r0_mm_num = float(r0_mm)
        if not math.isfinite(r0_mm_num) or r0_mm_num <= 0.0:
            raise ValueError(f'r0_mm must be finite and > 0, got {r0_mm!r}')

    if not isinstance(pupil_mode, str) or pupil_mode.strip().lower() not in ('fft', 'mft', 'auto'):
        raise ValueError(f"pupil_mode must be 'fft', 'mft', or 'auto', got {pupil_mode!r}")
    pm_req = pupil_mode.strip().lower()
    if isinstance(n_pupil, bool) or not isinstance(n_pupil, (int, np.integer)) or int(n_pupil) < 16:
        raise ValueError(f'n_pupil must be an integer >= 16, got {n_pupil!r}')
    n_pup = int(n_pupil)

    if isinstance(chromatic_defocus, bool) or not math.isfinite(float(chromatic_defocus)):
        raise ValueError(f'chromatic_defocus must be a finite float, got {chromatic_defocus!r}')
    c_chr_in = float(chromatic_defocus)
    if fit_chromatic_defocus and object_mode != 'point':
        raise ValueError(
            "fit_chromatic_defocus=True requires object_mode='point'; in blind modes ('unconstrained' "
            "or 'positive'), chromatic object structure is degenerate with primary axial chromatic defocus"
        )
    if isinstance(secondary_defocus, bool) or not math.isfinite(float(secondary_defocus)):
        raise ValueError(f'secondary_defocus must be a finite float, got {secondary_defocus!r}')
    c_sec_in = float(secondary_defocus)
    if fit_secondary_defocus and object_mode != 'point':
        raise ValueError(
            "fit_secondary_defocus=True requires object_mode='point'; in blind modes ('unconstrained' "
            "or 'positive'), chromatic object structure is degenerate with folded quadratic secondary spectrum"
        )

    if isinstance(diffusion_sigma_px, bool):
        raise ValueError(f'diffusion_sigma_px must be finite and >= 0, got {diffusion_sigma_px!r}')
    diff_arr = np.asarray(diffusion_sigma_px, dtype=np.float64)
    if diff_arr.ndim == 0:
        diff_c = np.full((C,), float(diff_arr), dtype=np.float64)
    elif diff_arr.ndim == 1 and diff_arr.size in (1, C):
        diff_c = np.broadcast_to(diff_arr, (C,)).astype(np.float64, copy=True)
    else:
        raise ValueError(f'diffusion_sigma_px must be a scalar or sequence of length {C}, got {diff_arr.shape}')
    if not np.all(np.isfinite(diff_c)) or np.any(diff_c < 0.0):
        raise ValueError(f'diffusion_sigma_px must be finite and >= 0, got {diffusion_sigma_px!r}')

    # Auto-wire FILTER_MAP bandpass on Huntsman FITS runs when neither bandpass nor wavelengths_nm was given
    huntsman_meta = meta.get('huntsman') if isinstance(meta.get('huntsman'), dict) else None
    n_tot_sel = int(stack.shape[0] if n_frames is None else min(n_frames, stack.shape[0]))
    ts_sel = None
    if isinstance(block_size, str) and block_size.strip().lower() == 'auto':
        ts_path = prep_dir / 'timestamps_s.npy'
        if huntsman_meta is not None and huntsman_meta.get('timestamps_s') is not None:
            ts_sel = np.asarray(huntsman_meta['timestamps_s'], dtype=np.float64)[:n_tot_sel]
        elif ts_path.exists():
            ts_sel = np.asarray(np.load(ts_path), dtype=np.float64)[:n_tot_sel]
    bsize = resolve_block_size(
        block_size,
        n_tot_sel,
        timestamps_s=ts_sel,
        fps=huntsman_meta.get('fps') if huntsman_meta is not None else None,
    )
    if bandpass is None and wavelengths_nm is None and huntsman_meta is not None:
        h_filt = huntsman_meta.get('filter_name')
        if isinstance(h_filt, str) and (h_filt in PRESET_NAMES or h_filt in _PRESET_ALIASES):
            bandpass = h_filt

    H_stack, W_stack = int(stack.shape[1]), int(stack.shape[2])
    patch, stride, border = int(patch), int(stride), int(border)
    if huntsman_meta is not None and patch > min(H_stack, W_stack):
        orig_patch = patch
        patch = min(orig_patch, H_stack, W_stack)
        if bayer:
            patch = (patch // 2) * 2
        border = min(border, max(1 if patch >= 4 else 0, round(border * patch / max(orig_patch, 1))),
                     max(0, (patch - 1) // 2))
        max_interior = max(1, patch - 2 * border)
        raw_stride = max(1, min(round(stride * patch / max(orig_patch, 1)), max_interior))
        stride = max(2, (raw_stride // 2) * 2) if bayer else raw_stride

    if patch < 1 or stride < 1 or border < 0:
        raise ValueError(f'patch ({patch}) and stride ({stride}) must be >= 1 and border ({border}) >= 0')
    if 2 * border >= patch:
        raise ValueError(f'2 * border ({2 * border}) must be < patch ({patch}) so the patch interior is non-empty')
    if (H_stack > patch or W_stack > patch) and stride > patch - 2 * border:
        raise ValueError(
            f'stride ({stride}) must be <= patch - 2 * border ({patch - 2 * border}) on multi-patch '
            f'{H_stack}x{W_stack} stacks so raised-cosine blend weights overlap without zero-weight seams'
        )
    if bayer and (patch % 2 or stride % 2):
        raise ValueError('patch and stride must be even for a color camera (keeps the Bayer pattern)')

    pilot_bands = resolve_bandpass(bandpass=bandpass, wavelengths_nm=wavelengths_nm, camera=meta['camera'],
                                   n_wavelengths=n_wavelengths, sed=sed, aperture_mm=telescope.aperture_mm,
                                   zenith_deg=0.0, pressure_hpa=pressure_hpa, temp_c=temp_c)
    device = select_device(device)

    idx = np.arange(stack.shape[0] if n_frames is None else min(n_frames, stack.shape[0]))
    if half in ('even', 'odd'):
        if bsize == 1:
            idx = idx[0::2] if half == 'even' else idx[1::2]
        else:
            ev_i, od_i = block_interleaved_indices(len(idx), block_size=bsize)
            idx = idx[ev_i] if half == 'even' else idx[od_i]
    elif half != 'all':
        raise ValueError("half must be 'all', 'even' or 'odd'")
    if len(idx) == 0:
        raise ValueError(f'selected frame subset ({half}, block_size={bsize}) is empty')
    K, H, W = len(idx), H_stack, W_stack

    sky = _per_channel(meta.get('sky', 0.0), C, 'sky level')
    gain = _per_channel(meta['noise']['gain'], C, 'gain')
    rvar = _per_channel(meta['noise']['read_variance'], C, 'read variance')
    masks_full = channel_masks(pattern, (H, W)) if bayer else np.ones((1, H, W), np.float32)
    sky_map = (masks_full * sky[:, None, None]).sum(0).astype(np.float32)

    sky_k_path = prep_dir / 'sky_k.npy'
    sigma_path = prep_dir / 'sigma_cube.npy'
    valid_path = prep_dir / 'valid_mask.npy'
    sky_k_sel = np.load(sky_k_path)[idx].astype(np.float32) if sky_k_path.exists() else None
    sigma_mmap = np.load(sigma_path, mmap_mode='r') if sigma_path.exists() else None
    valid_mmap = np.load(valid_path, mmap_mode='r') if valid_path.exists() else None

    eff_floor: float | np.ndarray | None
    if floor_dn is None:
        fl_info = huntsman_meta.get('floor_clipping') if huntsman_meta is not None else None
        if isinstance(fl_info, dict) and fl_info.get('is_clipped'):
            f_val = float(fl_info.get('effective_threshold', fl_info['floor_value']))
            if sky_k_sel is not None:
                eff_floor = f_val - sky_k_sel.astype(np.float64)
            else:
                eff_floor = f_val - float(sky[0])
        else:
            eff_floor = None
    else:
        fl_arr = np.asarray(floor_dn, dtype=np.float64)
        if fl_arr.ndim == 0:
            eff_floor = float(fl_arr)
        elif fl_arr.ndim == 1 and fl_arr.shape == (K,):
            eff_floor = fl_arr
        elif fl_arr.ndim == 1 and fl_arr.shape == (stack.shape[0],):
            eff_floor = fl_arr[idx]
        else:
            raise ValueError(f'floor_dn must be a scalar or length {K} (or {stack.shape[0]}), got {fl_arr.shape}')

    # Plain mean of the selected frames (chunked to bound memory), sky subtracted
    mean = np.zeros((H, W))
    for lo in range(0, K, 256):
        chunk_raw = np.asarray(stack[idx[lo:lo + 256]], np.float64)
        if sky_k_sel is not None:
            mean += (chunk_raw - sky_k_sel[lo:lo + 256, None, None]).sum(0)
        else:
            mean += chunk_raw.sum(0)
    mean = (mean / K).astype(np.float32)
    if sky_k_sel is None:
        mean = mean - sky_map
    fill = bilinear_demosaic(mean, pattern).numpy() if bayer else mean[None]

    adr_vec = _resolve_adr_vector(adr, bayer, fill, pilot_bands, telescope.pixel_scale_arcsec,
                                  z_deg, dispersion_deg, pressure_hpa, temp_c)
    z_eff = min(math.degrees(math.atan(math.hypot(*adr_vec))), 88.99) if adr_vec is not None else 0.0
    if fit_adr and n_wavelengths == 'auto':
        z_eff = max(z_eff, z_deg, 60.0)
    r0_eff_500: float | None = None
    if r0_mm_num is not None:
        r0_eff_500 = r0_mm_num * ((500.0 / r0_wl) ** 1.2)
    elif r0_auto:
        lam_med_pilot = float(np.median([b.effective_wavelength_nm for b in pilot_bands]))
        r0_eff_500 = estimate_initial_r0_500_mm(
            fill, telescope, lam_med_pilot,
            border=min(border, max(0, (min(H, W) - 1) // 4)),
            object_mode=object_mode,
        )
    bands = (pilot_bands if (z_eff == 0.0 and r0_eff_500 is None) else
             resolve_bandpass(bandpass=bandpass, wavelengths_nm=wavelengths_nm, camera=meta['camera'],
                              n_wavelengths=n_wavelengths, sed=sed, aperture_mm=telescope.aperture_mm,
                              zenith_deg=z_eff, pressure_hpa=pressure_hpa, temp_c=temp_c,
                              r0_mm=r0_eff_500))
    m_max_bands = max(len(b.wavelengths_nm) for b in bands)
    if fit_adr and m_max_bands <= 1:
        raise ValueError('fit_adr=True requires polychromatic bands with M >= 2 sub-wavelengths')
    if fit_chromatic_defocus and m_max_bands <= 1:
        raise ValueError('fit_chromatic_defocus=True requires polychromatic bands with M >= 2 sub-wavelengths')
    n_distinct_wl = len({round(float(w), 6) for b in bands for w in b.wavelengths_nm})
    if fit_secondary_defocus and n_distinct_wl < 3:
        raise ValueError('fit_secondary_defocus=True requires at least M >= 3 distinct wavelengths')
    wl = np.array([b.effective_wavelength_nm for b in bands], dtype=float)
    cut_pairs = [telescope.band_cutoff(b) for b in bands]
    cut = [c_e for c_e, _ in cut_pairs]
    cut_max = [c_m for _, c_m in cut_pairs]

    s_eff = resolve_oversample(oversample, max(cut_max))
    if max(cut_max) / s_eff >= 1.0:
        raise ValueError(f'diffraction cutoff {max(cut_max):.2f} cycles/px >= {s_eff}.0: the pixel scale is too coarse '
                         'for this aperture and wavelength (pass oversample="auto" or check telescope parameters)')

    min_rc_patch = min(0.5 * telescope.cutoff(lam_q) * patch for b in bands for lam_q in b.wavelengths_nm)
    pm_eff = ('mft' if (s_eff > 1 or min_rc_patch < 24.0) else 'fft') if pm_req == 'auto' else pm_req
    eff_marginal = bool(marginal) and (object_mode != 'point')
    eff_target_cap = float(target_cutoff_max_cyc_px) if target_cutoff_max_cyc_px is not None else None

    log(f'{K} frames ({half}), {H}x{W} px (oversample s={s_eff}, pupil={pm_eff}), {meta["camera"]}'
        f'{" " + pattern if bayer else ""}, mode={object_mode}, device {device}')
    m_counts = ', '.join(f'{b.name} (M={len(b.wavelengths_nm)}, eff={b.effective_wavelength_nm:.0f} nm)' for b in bands)
    log('bands ' + m_counts + ' -> cutoff D/lambda '
        + ', '.join(f'{c:.3f}' for c in cut) + ' cycles/px'
        + (f' (fine cutoff <= {max(cut_max)/s_eff:.3f} cyc/fine-px)' if s_eff > 1
           else (' (undersampled: cutoff > 0.5)' if max(cut_max) > 0.5 else '')))
    if adr_vec is not None:
        log(f'intra-band ADR active: kappa = ({adr_vec[0]:+.3f}, {adr_vec[1]:+.3f})')
    if z_eff >= 45.0:
        max_shear_mm = max(
            chromatic_beam_shear_mm(b, zenith_deg=z_eff, pressure_hpa=pressure_hpa, temp_c=temp_c)
            for b in bands
        )
        lam_med_sh = float(np.median(wl))
        shear_limit_mm = (
            r0_eff_500 * ((lam_med_sh / 500.0) ** 1.2)
            if r0_eff_500 is not None else 50.0
        )
        if max_shear_mm > shear_limit_mm:
            log(
                f'warning: high-altitude chromatic beam shear ({max_shear_mm:.1f} mm at 10 km, '
                f'z_eff = {z_eff:.1f} deg) exceeds {shear_limit_mm:.1f} mm; upper-troposphere '
                'speckles may partially decorrelate across the passband'
            )
    if border > 0 and (r0_eff_500 is not None or adr_vec is not None):
        if r0_eff_500 is not None:
            lam_med_nm = float(np.median(wl))
            r0_ref_m = (r0_eff_500 * ((lam_med_nm / 500.0) ** 1.2)) * 1e-3
            fwhm_see_px = (0.98 * (lam_med_nm * 1e-9) / r0_ref_m / ARCSEC) / telescope.pixel_scale_arcsec
        else:
            fwhm_see_px = 0.0
        if adr_vec is not None:
            kappa_mag = math.hypot(adr_vec[0], adr_vec[1])
            px_rad = telescope.pixel_scale_arcsec * ARCSEC
            adr_span_px = max(
                (abs(ciddor_refractivity(b.min_wavelength_nm, pressure_hpa=pressure_hpa, temp_c=temp_c)
                     - ciddor_refractivity(b.max_wavelength_nm, pressure_hpa=pressure_hpa, temp_c=temp_c))
                 * kappa_mag / px_rad)
                for b in bands
            )
        else:
            adr_span_px = 0.0
        min_border_rec = int(math.ceil(0.5 * fwhm_see_px + 0.5 * adr_span_px + 1.5))
        if border < min_border_rec:
            log(
                f'warning: patch border ({border} px) is narrower than recommended guard band '
                f'({min_border_rec} px for seeing FWHM {fwhm_see_px:.1f} px + ADR span '
                f'{adr_span_px:.1f} px); bright features near patch edges may wrap'
            )
    if object_mode != 'point' and z_eff >= 30.0:
        wide_bands = [
            b.name for b in bands
            if (b.max_wavelength_nm - b.min_wavelength_nm) / b.effective_wavelength_nm > 0.30
        ]
        if wide_bands:
            log(
                f'warning: wide bandpass ({", ".join(wide_bands)}, fractional bandwidth > 0.30) at '
                f'z_eff = {z_eff:.1f} deg >= 30 deg assumes a spatially uniform SED; multi-colour '
                'targets may suffer differential colour refraction'
            )
    if huntsman_meta is not None and huntsman_meta.get('exptime_s') is not None:
        exp_s = float(huntsman_meta['exptime_s'])
        if math.isfinite(exp_s) and exp_s >= 0.005:
            log(
                f'warning: exposure time {1e3 * exp_s:.1f} ms >= 5 ms exceeds typical Greenwood '
                'coherence time (~1 ms); finite-exposure wind blur may inflate fitted Zernike RMS'
            )

    ys = patch_origins(H, patch, stride, bayer)
    xs = patch_origins(W, patch, stride, bayer)
    lum = fill.mean(0)
    sig = np.array([[lum[y:y + patch, x:x + patch].mean() for x in xs] for y in ys])
    sig_norm = (sig - sig.min()) / (sig.max() - sig.min() + 1e-12)
    if object_mode == 'point':
        best_flat = int(np.argmax(sig))
        bi, bj = divmod(best_flat, len(xs))
        active = [(ys[bi], xs[bj])]
    else:
        active = [(y, x) for i, y in enumerate(ys) for j, x in enumerate(xs) if sig_norm[i, j] > signal_threshold]
        if not active and len(ys) == 1 and len(xs) == 1:
            active = [(ys[0], xs[0])]
    log(f'{len(ys) * len(xs)} patches of {patch} px (stride {stride}), {len(active)} active')

    Hf, Wf = s_eff * H, s_eff * W
    patch_f, border_f = s_eff * patch, s_eff * border
    wpatch_nat = blend_weight(patch, border)
    wpatch_fine = wpatch_nat if s_eff == 1 else blend_weight(patch_f, border_f)
    w_all_fine = np.zeros((Hf, Wf))
    for y in ys:
        for x in xs:
            w_all_fine[s_eff * y:s_eff * y + patch_f, s_eff * x:s_eff * x + patch_f] += wpatch_fine

    acc = dict(
        t=np.zeros((C, Hf, Wf)),
        o=np.zeros((C, Hf, Wf)),
        m=np.zeros((H, W)),
        w_act=np.zeros((Hf, Wf)),
        w_all=w_all_fine,
        w_act_nat=np.zeros((H, W)),
    )
    masks_patch = masks_full[:, :patch, :patch]
    planet = lum > 0.1 * lum.max()

    if sky_k_sel is not None:
        frame0 = np.asarray(stack[idx[0]], np.float32) - sky_k_sel[0]
    else:
        frame0 = np.asarray(stack[idx[0]], np.float32) - sky_map

    if sigma_mmap is not None:
        sigma0 = np.asarray(sigma_mmap[idx[0]], np.float32)
    else:
        var_map = (masks_full * (gain[:, None, None] * np.clip(mean, 0, None)[None] + rvar[:, None, None])).sum(0)
        sigma0 = np.sqrt(var_map).astype(np.float32)
    valid_mask0 = np.asarray(valid_mmap[idx[0]], bool) if valid_mmap is not None else None

    floor0_val = (
        (float(eff_floor[0]) if np.ndim(eff_floor) == 1 else float(eff_floor))
        if eff_floor is not None else None
    )
    video_idx = meta.get('frame_indices')
    diag = dict(frame0=frame0, sigma0=sigma0, valid_mask0=valid_mask0, floor0=floor0_val,
                frame0_index=int(idx[0]),
                frame0_video_index=int(video_idx[idx[0]]) if video_idx else -1, chi2_history=[], patch_yx=[])
    if (object_mode == 'point' or r0_mm is not None) and n_outer > 0:
        shift_only_outer = min(3, max(1, n_outer // 3) if n_outer >= 3 else n_outer - 1)
    else:
        shift_only_outer = 3

    stem = f'mfbd{tag}' + ('' if half == 'all' else f'_{half}')
    bands_meta = [
        dict(name=b.name, wavelengths_nm=list(b.wavelengths_nm), weights=list(b.weights),
             effective_wavelength_nm=b.effective_wavelength_nm, min_wavelength_nm=b.min_wavelength_nm)
        for b in bands
    ]
    adr_mode = 'fit' if fit_adr else (adr if isinstance(adr, str) else ('off' if adr is None or adr is False else 'custom'))
    params = dict(version=__version__, prep_dir=str(prep_dir.resolve()), camera=meta['camera'], pattern=pattern,
                  telescope=dict(aperture_mm=telescope.aperture_mm, obstruction_mm=telescope.obstruction_mm,
                                 pixel_scale_arcsec=telescope.pixel_scale_arcsec),
                  wavelengths_nm=wl.tolist(), cutoff_cycles_per_px=cut, cutoff_max_cycles_per_px=cut_max,
                  bands=bands_meta, sed=str(sed), adr_mode=adr_mode,
                  adr_vec=list(adr_vec) if adr_vec is not None else None,
                  zenith_deg=float(zenith_deg), dispersion_deg=float(dispersion_deg),
                  pressure_hpa=float(pressure_hpa), temp_c=float(temp_c),
                  oversample=int(s_eff), object_mode=str(object_mode), block_size=int(bsize),
                  pupil_mode=pm_eff, n_pupil=int(n_pup), marginal=bool(eff_marginal),
                  pad_target_border=bool(pad_target_border),
                  chromatic_defocus=float(c_chr_in), fit_chromatic_defocus=bool(fit_chromatic_defocus),
                  secondary_defocus=float(c_sec_in), fit_secondary_defocus=bool(fit_secondary_defocus),
                  diffusion_sigma_px=[float(x) for x in diff_c] if C > 1 else float(diff_c[0]),
                  coregister_bayer=bool(coregister_bayer),
                  r0_mm=r0_mm_num,
                  r0_auto=bool(r0_auto),
                  r0_auto_updated=False if r0_auto else None,
                  r0_wavelength_nm=r0_wl,
                  lam_static=float(lam_static), lam_temporal=float(lam_temporal),
                  fit_photometry=bool(fit_photometry),
                  floor_dn=float(np.mean(eff_floor)) if eff_floor is not None else None,
                  target_cutoff_max_cyc_px=eff_target_cap, tv_weight=float(tv_weight),
                  n_frames=K, half=half, patch=patch, stride=stride, border=border, j_max=j_max,
                  n_outer=n_outer, cg_iter=cg_iter, mu=mu, shift_only_outer=shift_only_outer,
                  target_aperture_mm=target_aperture_mm or telescope.aperture_mm,
                  signal_threshold=signal_threshold, device=str(device), sky=sky.tolist(),
                  gain=gain.tolist(), read_variance=rvar.tolist(), align_channels=bool(align and bayer),
                  r0_estimate=None)

    prep_res_shifts = None
    if 'residual_shifts' in meta and meta['residual_shifts'] is not None:
        rs_all = np.asarray(meta['residual_shifts'], dtype=np.float32)
        if rs_all.ndim == 2 and rs_all.shape[0] >= int(idx.max()) + 1:
            prep_res_shifts = rs_all[idx]

    rows = []
    wf_records = []
    updated_r0_patches: list[float] = []
    fallback_r0_patches: list[float] = []
    best_r0_flux = -math.inf
    t_start = time.time()
    for n, (y, x) in enumerate(active):
        t0 = time.time()
        raw_patch = np.asarray(stack[idx, y:y + patch, x:x + patch], np.float32)
        if sky_k_sel is not None:
            frames = raw_patch - sky_k_sel[:, None, None]
        else:
            frames = raw_patch - sky_map[y:y + patch, x:x + patch]
        sig_patch = np.asarray(sigma_mmap[idx, y:y + patch, x:x + patch], np.float32) if sigma_mmap is not None else None
        val_patch = np.asarray(valid_mmap[idx, y:y + patch, x:x + patch], bool) if valid_mmap is not None else None

        frames_t = torch.as_tensor(frames)
        reg_img = bilinear_demosaic(frames_t, pattern).mean(-3) if bayer else frames_t
        sig_bg = (float(np.median(sig_patch)) if sig_patch is not None
                  else float(np.mean(np.sqrt(rvar))))
        if prep_res_shifts is not None and float(reg_img.mean(0).max()) < 5.0 * sig_bg / math.sqrt(max(K, 1)):
            init = torch.as_tensor(prep_res_shifts, dtype=torch.float32)
        else:
            init = estimate_shifts(reg_img, reg_img.mean(0))

        dec = PatchMFBD(
            frames_t, masks_patch, telescope, bands=bands, gain=gain, read_variance=rvar,
            j_max=j_max, border=border, target_aperture_mm=target_aperture_mm, device=device,
            adr_vec=adr_vec, pressure_hpa=pressure_hpa, temp_c=temp_c,
            oversample=s_eff, object_mode=object_mode, sigma_map=sig_patch, valid_mask=val_patch,
            fit_photometry=fit_photometry, floor_dn=eff_floor,
            r0_mm='auto' if r0_auto else r0_mm_num, r0_wavelength_nm=r0_wl,
            lam_static=lam_static, lam_temporal=lam_temporal,
            target_cutoff_max_cyc_px=eff_target_cap, fit_adr=fit_adr,
            pupil_mode=pm_eff, n_pupil=n_pup, marginal=eff_marginal,
            chromatic_defocus=c_chr_in, fit_chromatic_defocus=fit_chromatic_defocus,
            secondary_defocus=c_sec_in, fit_secondary_defocus=fit_secondary_defocus,
            diffusion_sigma_px=diff_c, coregister_bayer=coregister_bayer,
        )
        dec.shifts = (init - init.mean(0)).to(dec.device)

        hist = dec.run(n_outer=n_outer, cg_iter=cg_iter, mu=mu, shift_only_outer=shift_only_outer,
                       tv_weight=tv_weight)

        yf, xf = s_eff * y, s_eff * x
        acc['t'][:, yf:yf + patch_f, xf:xf + patch_f] += (
            dec.target_image(pad_border=pad_target_border).cpu().numpy() * wpatch_fine
        )
        acc['o'][:, yf:yf + patch_f, xf:xf + patch_f] += dec.obj.cpu().numpy() * wpatch_fine
        acc['w_act'][yf:yf + patch_f, xf:xf + patch_f] += wpatch_fine
        acc['m'][y:y + patch, x:x + patch] += dec.model_frame(0).cpu().numpy() * wpatch_nat
        acc['w_act_nat'][y:y + patch, x:x + patch] += wpatch_nat

        if fit_adr and dec.adr_vec is not None:
            params['adr_vec'] = [float(dec.adr_vec[0]), float(dec.adr_vec[1])]
        if fit_chromatic_defocus:
            params['chromatic_defocus'] = float(dec.chromatic_defocus)
        if fit_secondary_defocus:
            params['secondary_defocus'] = float(dec.secondary_defocus)
        if r0_auto and dec.r0_mm is not None:
            if dec.auto_r0_updated:
                updated_r0_patches.append(float(dec.r0_mm))
                params['r0_auto_updated'] = True
                params['r0_mm'] = round(float(np.median(updated_r0_patches)), 4)
            else:
                fallback_r0_patches.append(float(dec.r0_mm))
                if not updated_r0_patches:
                    params['r0_mm'] = round(float(np.median(fallback_r0_patches)), 4)

        if (dec.r0_mm is not None or object_mode == 'point') and K >= 2:
            wf_records.append(dict(
                yx=(int(y), int(x)),
                js=np.asarray(dec.js, dtype=np.int64),
                modes_static=dec.modes_static.detach().cpu().numpy(),
                modes_dynamic=dec.modes_dynamic.detach().cpu().numpy(),
                modes=dec.modes.detach().cpu().numpy(),
                shifts=dec.shifts.detach().cpu().numpy(),
                alpha=dec.alpha.detach().cpu().numpy(),
                b=dec.b.detach().cpu().numpy(),
            ))
            cal_cols = [i for i, j in enumerate(dec.js) if 5 <= j <= 10]
            if cal_cols:
                dyn_arr = (dec.modes_dynamic if dec.r0_mm is not None
                           else (dec.modes - dec.modes.mean(dim=0, keepdim=True))).detach().cpu().to(torch.float64).numpy()
                if not np.all(np.isfinite(dyn_arr)):
                    raise ValueError('fitted dynamic Zernike modes contain non-finite values')
                patch_flux = float(lum[y:y + patch, x:x + patch].mean())
                if float(np.sum(np.var(dyn_arr[:, cal_cols], axis=0, ddof=1))) > 0.0 and patch_flux > best_r0_flux:
                    best_r0_flux = patch_flux
                    try:
                        r0_dict = dec.estimate_r0()
                    except ValueError:
                        try:
                            r0_dict = fit_r0_from_modes(
                                dyn_arr,
                                dec.js,
                                aperture_mm=telescope.aperture_mm,
                                wavelength_nm=dec.reference_wavelength_nm,
                            )
                            r0_dict['noise_limited'] = True
                        except ValueError:
                            r0_dict = None
                    if r0_dict is not None:
                        params['r0_estimate'] = dict(r0_dict, patch_yx=[int(y), int(x)])

        diag['chi2_history'].append(hist)
        diag['patch_yx'].append((y, x))
        rows.append(dict(y=y, x=x, chi2_first=round(hist[0], 4), chi2=round(hist[-1], 4),
                         wavefront_rms_rad=round(dec.wavefront_rms(), 4), shift_rms_px=round(dec.shift_rms(), 4),
                         seconds=round(time.time() - t0, 1)))
        elapsed = time.time() - t_start
        log(f'patch {n + 1}/{len(active)} at (y={y}, x={x}): chi2/N {hist[0]:.2f} -> {hist[-1]:.2f}, '
            f'{time.time() - t0:.0f} s (elapsed {elapsed / 60:.1f} min, '
            f'~{elapsed / (n + 1) * (len(active) - n - 1) / 60:.1f} min left)')
        _write(out_dir, stem, acc, diag, fill, planet, idx, rows, params, bayer, elapsed, s_eff, wf_records)
    if active and r0_auto and not updated_r0_patches and n_outer > shift_only_outer:
        msg = (
            f"r0_mm='auto' could not fit empirical-Bayes r0 above noise on any patch; "
            f"retained initial fallback r0_mm={params['r0_mm']}"
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        log(f'warning: {msg}')
    if not active:
        _write(out_dir, stem, acc, diag, fill, planet, idx, rows, params, bayer, 0.0, s_eff, wf_records)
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


def _write(out_dir, stem, acc, diag, fill, planet, idx, rows, params, bayer, elapsed, s_eff=1, wf_records=None):
    """Blend what has been restored so far, align the channels and write all outputs."""
    w_act, w_all = acc['w_act'], acc['w_all']
    w_act_nat = acc['w_act_nat']
    fill_fine = fill if s_eff == 1 else np.repeat(np.repeat(fill, s_eff, axis=-2), s_eff, axis=-1)
    planet_fine = planet if s_eff == 1 else np.repeat(np.repeat(planet, s_eff, axis=0), s_eff, axis=1)

    norm_nat = np.maximum(w_act_nat, 1e-12)
    if params.get('object_mode') == 'point':
        is_act = w_act > 1e-11
        alpha = is_act.astype(np.float64)
        norm_fine = np.where(is_act, w_act, 1.0)
        target = np.where(is_act, acc['t'] / norm_fine, 0.0)
        obj = np.where(is_act, acc['o'] / norm_fine, 0.0)
    else:
        alpha = np.where(w_all > 1e-11, w_act / np.maximum(w_all, 1e-12), 0.0)
        norm_fine = np.maximum(w_act, 1e-12)
        target = alpha * acc['t'] / norm_fine + (1 - alpha) * fill_fine
        obj = alpha * acc['o'] / norm_fine + (1 - alpha) * fill_fine

    shifts = np.zeros((target.shape[0], 2))
    if params['align_channels']:
        target, shifts_fine = align_channels(target, ref=1)
        obj, _ = align_channels(obj, shifts=shifts_fine)
        shifts = shifts_fine / float(s_eff)
    model0 = np.where(w_act_nat > 1e-6, acc['m'] / norm_nat, np.nan)
    hist = np.asarray(diag['chi2_history'], np.float32).reshape(len(diag['chi2_history']), -1)
    m_max = max(len(b['wavelengths_nm']) for b in params['bands'])
    band_lams = np.zeros((len(params['bands']), m_max), dtype=np.float64)
    band_wts = np.zeros((len(params['bands']), m_max), dtype=np.float64)
    for c_i, b_meta in enumerate(params['bands']):
        k_m = len(b_meta['wavelengths_nm'])
        band_lams[c_i, :k_m] = b_meta['wavelengths_nm']
        band_wts[c_i, :k_m] = b_meta['weights']
    adr_arr = (np.asarray(params['adr_vec'], dtype=np.float64)
               if params['adr_vec'] is not None else np.zeros(2, dtype=np.float64))

    npz_payload = dict(
        target=target.astype(np.float32), object=obj.astype(np.float32),
        mean=fill.astype(np.float32), alpha=alpha.astype(np.float32), frames=idx,
        oversample=np.int64(s_eff),
        object_mode=np.asarray(params['object_mode']),
        wavelengths_nm=np.asarray(params['wavelengths_nm']),
        cutoff_cycles_per_px=np.asarray(params['cutoff_cycles_per_px']),
        cutoff_max_cycles_per_px=np.asarray(params['cutoff_max_cycles_per_px']),
        band_names=np.asarray([b['name'] for b in params['bands']]),
        band_wavelengths_nm=band_lams, band_weights=band_wts,
        band_effective_wavelengths_nm=np.asarray([b['effective_wavelength_nm'] for b in params['bands']]),
        band_min_wavelengths_nm=np.asarray([b['min_wavelength_nm'] for b in params['bands']]),
        adr_vec=adr_arr, adr_active=np.bool_(params['adr_vec'] is not None),
        channel_shifts=shifts,
        chi2_history=hist, patch_yx=np.asarray(diag['patch_yx'], int).reshape(-1, 2),
        frame0=diag['frame0'], model0=model0.astype(np.float32), sigma0=diag['sigma0'],
        frame0_index=diag['frame0_index'], frame0_video_index=diag['frame0_video_index'],
    )
    if diag.get('valid_mask0') is not None:
        npz_payload['valid_mask0'] = np.asarray(diag['valid_mask0'], bool)
    if diag.get('floor0') is not None:
        npz_payload['floor0'] = np.float64(diag['floor0'])
    np.savez(out_dir / f'{stem}.npz', **npz_payload)

    if wf_records:
        np.savez(
            out_dir / f'{stem}_wavefronts.npz',
            patch_yx=np.asarray([r['yx'] for r in wf_records], dtype=np.int64),
            js=wf_records[0]['js'],
            modes_static=np.stack([r['modes_static'] for r in wf_records], axis=0),
            modes_dynamic=np.stack([r['modes_dynamic'] for r in wf_records], axis=0),
            modes=np.stack([r['modes'] for r in wf_records], axis=0),
            shifts=np.stack([r['shifts'] for r in wf_records], axis=0),
            alpha=np.stack([r['alpha'] for r in wf_records], axis=0),
            b=np.stack([r['b'] for r in wf_records], axis=0),
        )

    if rows:
        with open(out_dir / f'{stem}_patches.csv', 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    scale = float(np.percentile(target[:, planet_fine], 99.9)) if planet_fine.any() else float(target.max())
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
