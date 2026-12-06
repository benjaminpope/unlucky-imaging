"""Huntsman Telescope presets, ZWO ASI183MM Pro noise calibration, FITS I/O and burst preparation.

Supports Macquarie University's Huntsman Pathfinder ("mini-Huntsman", Canon EF telephoto lenses
with a monochrome ZWO ASI183MM Pro CMOS camera) for daytime stellar PSF calibration and actively
tracked LEO satellite passes (ISS, CSS, Starlink).

Key design choices reflecting Huntsman detector and daytime turbulence physics:
  - Unobstructed circular Canon telephoto pupils (`obstruction_mm = 0.0`) at 400 mm, 200 mm and
    70 mm focal lengths with 2.4 um ASI183MM pixels.
  - First-principles RAW8/MONO16 noise variance including daytime sky shot noise, sensor read noise
    and uniform ADC quantization variance (`1 / 12` ADU^2), verified against paired-frame temporal
    sky differences (which cancel static flat-field and vignetting gradients).
  - Undilated saturation masking (`sat_dilate = 0` by default) because the Sony IMX183 anti-blooming
    CMOS keeps 1-pixel neighbours of saturated cores linear.
  - Censored sky-floor detection for floor-clipped video cubes, with a Tobit upper-tail estimator
    for the pre-clip sky standard deviation.
  - Whole-pixel target tracking and cropping (zero resampling or interpolation) for both point
    sources (`mode='star'`) and thin-featured extended satellites (`mode='extended'`).
  - Iso-aspect temporal window slicing for LEO passes and block-interleaved half splits for
    speckle-decorrelated Fourier ring correlation (FRC).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import datetime as dt
import io
import json
import math
from pathlib import Path
import re
from typing import Any
import zipfile

import numpy as np
from scipy import ndimage, special

from . import __version__
from .optics import Telescope

ASI183_PIXEL_SIZE_UM = 2.4

# ZWO ASI183MM Pro (Sony IMX183CLK-J) datasheet gain (12-bit e-/ADU) and read-noise curves.
_ASI183_GAIN_SETTINGS = np.array([0.0, 53.0, 111.0, 270.0], dtype=np.float64)
_ASI183_EGAIN12 = np.array([3.66, 2.00, 1.00, 0.25], dtype=np.float64)
_ASI183_READ_NOISE_E = np.array([3.0, 2.4, 2.0, 1.6], dtype=np.float64)

FILTER_MAP: dict[str, str] = {
    'green': 'zwo_g',
    'r': 'sloan_r',
    'r_2': 'sloan_r',
    '1': 'sloan_r',
    'g': 'sloan_g',
    'g_2': 'sloan_g',
    'i': 'sloan_i',
    'i_2': 'sloan_i',
    'ha': 'halpha',
    'halpha': 'halpha',
    'sii': 'sii',
    'l': 'luminance',
    'lum': 'luminance',
}

FILTER_WAVELENGTH_NM: dict[str, float] = {
    'zwo_g': 530.0,
    'sloan_g': 477.0,
    'sloan_r': 624.0,
    'sloan_i': 762.5,
    'halpha': 656.3,
    'sii': 672.4,
    'luminance': 550.0,
}

_FITS_SUFFIXES = ('.fits', '.fit', '.fts')
_NATURAL_SPLIT_RE = re.compile(r'(\d+)')
_ISO_TS_RE = re.compile(
    r'^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?(?:Z|([+-]\d{2}):?(\d{2}))?$'
)


# ------------------------------------------------------------------------------ telescope presets
def huntsman_400mm(f_number: float = 2.8) -> Telescope:
    """Canon EF 400mm f/2.8L IS II USM + ZWO ASI183MM Pro (2.4 um pixels, 1.2376 arcsec/px)."""
    return Telescope.huntsman_400mm(f_number=f_number)


def huntsman_200mm(f_number: float = 2.8) -> Telescope:
    """Canon EF 200mm telephoto lens + ZWO ASI183MM Pro (2.4 um pixels, 2.4752 arcsec/px)."""
    return Telescope.huntsman_200mm(f_number=f_number)


def huntsman_70mm(f_number: float = 2.8) -> Telescope:
    """70mm telephoto lens + ZWO ASI183MM Pro (2.4 um pixels, 7.0719 arcsec/px)."""
    return Telescope.huntsman_70mm(f_number=f_number)


HUNTSMAN_PRESETS: dict[str, Any] = {
    'huntsman-400mm': huntsman_400mm,
    '400mm': huntsman_400mm,
    'huntsman-200mm': huntsman_200mm,
    '200mm': huntsman_200mm,
    'huntsman-70mm': huntsman_70mm,
    '70mm': huntsman_70mm,
}


def resolve_huntsman_preset(preset: str, f_number: float = 2.8) -> Telescope:
    """Resolve a Huntsman lens preset name ('huntsman-400mm', 'huntsman-200mm', 'huntsman-70mm')."""
    key = str(preset).strip().lower().replace('_', '-')
    if key not in HUNTSMAN_PRESETS:
        valid = ('huntsman-400mm', 'huntsman-200mm', 'huntsman-70mm')
        raise ValueError(f'Unknown Huntsman telescope preset {preset!r}; choose from {valid}')
    return HUNTSMAN_PRESETS[key](f_number=f_number)


def is_fits_capture(source: str | Path) -> bool:
    """Return True if `source` is a FITS file, `.zip` FITS archive, or directory containing FITS files."""
    p = Path(source)
    suf = p.suffix.lower()
    if suf in (*_FITS_SUFFIXES, '.zip'):
        return True
    if p.is_dir():
        return any(child.is_file() and _is_valid_fits_member(child.name) for child in p.iterdir())
    return False


def normalize_filter_name(raw_filter: str | None) -> str | None:
    """Map a raw SharpCap/FITS FILTER string to a canonical Huntsman filter name via `FILTER_MAP`."""
    if raw_filter is None:
        return None
    cleaned = str(raw_filter).strip().lower().rstrip("'")
    if not cleaned:
        return None
    return FILTER_MAP.get(cleaned, cleaned)


# ------------------------------------------------------------------ ASI183MM noise & saturation
@dataclass(frozen=True)
class ASI183NoiseModel:
    """Calibrated detector noise and saturation parameters for the ZWO ASI183MM Pro.

    All variances are in ADU^2 at the recorded bit depth (`egain` in e-/ADU):
        var(ADU) = max(ADU - offset_adu, 0) / egain + read_variance_dn2
    where
        read_variance_dn2 = (read_noise_e / egain)^2 + quantization_step^2 / 12.
    """
    bit_depth: int
    gain_setting: float
    egain: float
    gain_dn_per_e: float
    read_noise_e: float
    offset_adu: float
    read_variance_dn2: float
    saturation_adu: float
    quantization_step: float = 1.0

    def pixel_variance_dn2(self, adu: np.ndarray | float) -> np.ndarray | float:
        """Expected per-pixel variance [ADU^2] at raw count level `adu`."""
        return np.maximum(np.asarray(adu, dtype=np.float64) - self.offset_adu, 0.0) * self.gain_dn_per_e + self.read_variance_dn2

    def sky_variance_dn2(self, sky_adu: np.ndarray | float) -> np.ndarray | float:
        """Expected background variance [ADU^2] at sky pedestal `sky_adu`."""
        return self.pixel_variance_dn2(sky_adu)

    def pixel_sigma(self, adu: np.ndarray | float) -> np.ndarray:
        """Expected per-pixel noise standard deviation [ADU] at raw count level `adu`."""
        return np.sqrt(self.pixel_variance_dn2(adu))


def _header_get_ci(header: Mapping[str, Any] | None, *keys: str) -> Any:
    """Case-insensitive lookup across one or more FITS header keys."""
    if not header:
        return None
    for key in keys:
        if key in header and header[key] is not None:
            return header[key]
    lower_map = {str(k).upper(): v for k, v in header.items()}
    for key in keys:
        val = lower_map.get(key.upper())
        if val is not None:
            return val
    return None


def _asi183_egain12(gain_setting: float) -> float:
    """Log-linear interpolation of ZWO ASI183MM Pro 12-bit gain [e-/ADU_12]."""
    g = float(np.clip(gain_setting, _ASI183_GAIN_SETTINGS[0], _ASI183_GAIN_SETTINGS[-1]))
    return float(np.exp(np.interp(g, _ASI183_GAIN_SETTINGS, np.log(_ASI183_EGAIN12))))


def _asi183_read_noise(gain_setting: float) -> float:
    """Linear interpolation of ZWO ASI183MM Pro read noise [e- RMS]."""
    g = float(np.clip(gain_setting, _ASI183_GAIN_SETTINGS[0], _ASI183_GAIN_SETTINGS[-1]))
    return float(np.interp(g, _ASI183_GAIN_SETTINGS, _ASI183_READ_NOISE_E))


def infer_quantization_step(cube: np.ndarray, n_sample: int = 16) -> float:
    """Infer the ADC quantization step from sample frames via GCD of positive integer values.

    8-bit `MONO8` and unshifted 12-bit-in-16-bit files yield `1.0`; standard SharpCap `MONO16`/`RAW16`
    files (12-bit ADC values left-shifted by 4 bits) yield `16.0`; floating-point cubes yield `0.0`.
    """
    arr = np.asarray(cube)
    if not np.issubdtype(arr.dtype, np.integer):
        return 0.0
    if arr.ndim >= 3 and arr.shape[0] > n_sample:
        idx = np.unique(np.linspace(0, arr.shape[0] - 1, n_sample).astype(int))
        sub = arr[idx]
    else:
        sub = arr
    vals = np.unique(sub.astype(np.int64))
    pos = vals[vals > 0]
    if len(pos) >= 4:
        return float(int(np.gcd.reduce(pos)))
    if arr.dtype.itemsize >= 2 and pos.size > 0 and int(pos.max()) > 4095 and bool(np.all((pos % 16) == 0)):
        return 16.0
    return 1.0


def _inv_mills_np(z: np.ndarray) -> np.ndarray:
    """Numerically stable inverse Mills ratio phi(z) / Phi(z) in float64."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr)
    hi = z_arr >= -10.0
    zh = z_arr[hi]
    out[hi] = np.exp(-0.5 * zh * zh - 0.5 * math.log(2.0 * math.pi) - special.log_ndtr(zh))
    zl = z_arr[~hi]
    inv = -1.0 / zl
    out[~hi] = -zl + inv * (1.0 - 2.0 * (inv ** 2) * (1.0 - 5.0 * (inv ** 2)))
    return out


def asi183_noise_model(
    header: Mapping[str, Any] | None = None,
    *,
    gain_setting: float | None = None,
    bit_depth: int | None = None,
    egain: float | None = None,
    offset_adu: float | None = None,
    read_noise_e: float | None = None,
    quantization_step: float | None = None,
    saturation_adu: float | None = None,
    mono16_shifted: bool | None = None,
    camera_settings: Mapping[str, Any] | None = None,
    cube_max: float | None = None,
) -> ASI183NoiseModel:
    """Build a first-principles ZWO ASI183MM Pro noise model from a FITS header or camera settings.

    When `header` contains `EGAIN` (electrons per ADU at the true recorded bit depth, as written
    by SharpCap v4+), that calibrated value is used directly. Otherwise `egain` is derived from the
    ASI183MM gain curve (`RAW8` right-shifts the 12-bit ADC by 4 bits, multiplying `egain` by 16;
    `RAW16` left-shifted 12-bit containers divide `egain` by 16 and have `quantization_step=16.0`).

    Returns an `ASI183NoiseModel` with:
      - `gain_dn_per_e = 1.0 / egain`
      - `read_variance_dn2 = (read_noise_e / egain)**2 + (quantization_step**2 / 12.0)`
    """
    hdr_bitpix = _header_get_ci(header, 'BITPIX')
    if bit_depth is None:
        bit_depth = abs(int(hdr_bitpix)) if hdr_bitpix is not None else 8
    bit_depth = int(bit_depth)
    if bit_depth <= 0:
        raise ValueError(f'bit_depth must be positive, got {bit_depth}')

    hdr_gain = _header_get_ci(header, 'GAIN')
    if gain_setting is None:
        if hdr_gain is not None:
            gain_setting = float(hdr_gain)
        elif camera_settings is not None and camera_settings.get('gain') is not None:
            gain_setting = float(camera_settings['gain'])
        else:
            gain_setting = 0.0
    else:
        gain_setting = float(gain_setting)

    if read_noise_e is None:
        hdr_rn = _header_get_ci(header, 'RDNOISE', 'READNOIS')
        read_noise_e = float(hdr_rn) if hdr_rn is not None else _asi183_read_noise(gain_setting)
    else:
        read_noise_e = float(read_noise_e)
    if read_noise_e < 0:
        raise ValueError(f'read_noise_e must be non-negative, got {read_noise_e}')

    hdr_egain = _header_get_ci(header, 'EGAIN')
    egain12 = _asi183_egain12(gain_setting)
    if mono16_shifted is not None:
        shifted16 = bool(mono16_shifted)
    elif bit_depth == 16:
        if quantization_step is not None and float(quantization_step) >= 16.0:
            shifted16 = True
        elif hdr_egain is not None and float(hdr_egain) > 0:
            shifted16 = float(hdr_egain) < 0.35 * egain12
        else:
            shifted16 = False
    else:
        shifted16 = False

    hdr_offset = _header_get_ci(header, 'OFFSET', 'BLKLEVEL')
    if offset_adu is None:
        if hdr_offset is not None:
            raw_off = float(hdr_offset)
        elif camera_settings is not None and camera_settings.get('offset') is not None:
            raw_off = float(camera_settings['offset'])
        else:
            raw_off = 0.0
        # SharpCap Brightness / OFFSET / BLKLEVEL are recorded in unshifted 12-bit camera units;
        # scale to 16-bit container ADU when values are left-shifted by 4 bits.
        offset_adu = (raw_off * 16.0) if (bit_depth == 16 and shifted16) else raw_off
    else:
        offset_adu = float(offset_adu)

    if quantization_step is None:
        qstep = 16.0 if (bit_depth == 16 and shifted16) else 1.0
    else:
        qstep = float(quantization_step)
    if qstep < 0:
        raise ValueError(f'quantization_step must be non-negative, got {qstep}')

    if egain is None:
        if hdr_egain is not None and float(hdr_egain) > 0:
            egain = float(hdr_egain)
        else:
            if bit_depth == 8:
                egain = egain12 * 16.0
            elif bit_depth == 12:
                egain = egain12
            elif bit_depth == 16:
                egain = egain12 / 16.0 if shifted16 else egain12
            else:
                raise ValueError(f'Cannot infer egain for bit_depth={bit_depth}; pass egain explicitly')
    else:
        egain = float(egain)
    if egain <= 0:
        raise ValueError(f'egain must be positive, got {egain}')

    if saturation_adu is None:
        if bit_depth == 8:
            saturation_adu = 254.0
        elif bit_depth == 12:
            saturation_adu = 4094.0
        elif bit_depth == 16:
            uses_full_u16 = shifted16 or (cube_max is not None and float(cube_max) > 4095.0)
            saturation_adu = 65504.0 if uses_full_u16 else 4094.0
        else:
            saturation_adu = float((1 << bit_depth) - 2)
    else:
        saturation_adu = float(saturation_adu)

    gain_dn_per_e = 1.0 / egain
    read_variance_dn2 = (read_noise_e / egain) ** 2 + (qstep ** 2) / 12.0

    return ASI183NoiseModel(
        bit_depth=bit_depth,
        gain_setting=gain_setting,
        egain=egain,
        gain_dn_per_e=gain_dn_per_e,
        read_noise_e=read_noise_e,
        offset_adu=offset_adu,
        read_variance_dn2=read_variance_dn2,
        saturation_adu=saturation_adu,
        quantization_step=qstep,
    )


def estimate_sky_annulus(
    cube: np.ndarray,
    center_yx: tuple[float, float] | None = None,
    *,
    r_inner: float | None = None,
    r_outer: float | None = None,
    border: int = 16,
    method: str = 'mean',
    floor_info: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the per-frame sky pedestal `sky_k` from an annulus far from the target.

    Using the sample mean (`method='mean'`, default) or sigma-clipped mean (`'clipped_mean'`)
    avoids the +/-0.5 ADU quantization bias of integer medians on 8-bit `MONO8` frames. When genuine
    left-censoring (floor clamping) is detected (`floor_info['is_clipped']`), `method='mean'`
    evaluates the exact 1-D Tobit EM latent sky estimator so clamped pixels never bias `sky_k` high.

    Returns `(sky_k, sky_mask)` where `sky_k` has shape `(K,)` (`float64`) and `sky_mask` is a
    `(H, W)` boolean mask.
    """
    arr = np.asarray(cube, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 1:
        raise ValueError(f'cube must have shape (K, H, W) with K >= 1, got {arr.shape}')
    K, H, W = arr.shape
    min_dim = min(H, W)

    if center_yx is None:
        mean_img = arr.mean(axis=0)
        b = max(1, min(border, min_dim // 4))
        bmask = np.ones((H, W), dtype=bool)
        bmask[b:H - b, b:W - b] = False
        bg0 = float(np.median(mean_img[bmask]))
        sm = ndimage.gaussian_filter(mean_img - bg0, sigma=min(2.0, max(min_dim / 16.0, 0.5)))
        cy, cx = np.unravel_index(int(np.argmax(sm)), (H, W))
        center_yx = (float(cy), float(cx))

    cy, cx = float(center_yx[0]), float(center_yx[1])
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.hypot(yy - cy, xx - cx)

    if r_inner is None:
        r_inner = min(max(0.25 * min_dim, 20.0), 0.35 * min_dim)
    if r_outer is None:
        r_outer = 0.46 * min_dim

    sky_mask = (rr >= r_inner) & (rr <= r_outer)
    if int(sky_mask.sum()) < 16:
        # Fall back to all pixels beyond r_inner, or frame border if the target is near an edge.
        sky_mask = rr >= r_inner
        if int(sky_mask.sum()) < 16:
            b = max(1, min(border, min_dim // 4))
            sky_mask = np.ones((H, W), dtype=bool)
            sky_mask[b:H - b, b:W - b] = False

    vals = arr[:, sky_mask]
    if method == 'mean':
        fl = detect_floor_clipping(cube, border=border) if floor_info is None else floor_info
        if fl.get('is_clipped') and float(fl.get('estimated_sigma_true', 0.0)) > 0.0:
            f_val = float(fl['floor_value'])
            c_thresh = float(fl.get('effective_threshold', f_val))
            sig_est = float(fl['estimated_sigma_true'])
            is_int = np.issubdtype(np.asarray(cube).dtype, np.integer)
            qstep = infer_quantization_step(cube) if is_int else 0.0
            cens_tol = 0.49 * qstep if is_int else 1e-5
            is_cens = vals <= (f_val + cens_tol)
            p_k = np.mean(is_cens, axis=1)
            p_clip = np.clip(p_k, 1e-4, 1.0 - 1e-4)
            raw_mean = vals.mean(axis=1, dtype=np.float64)
            mu = np.where(p_k > 0.02, c_thresh - special.ndtri(p_clip) * sig_est, raw_mean)
            uncens_sum = np.sum(np.where(is_cens, 0.0, vals), axis=1)
            n_pix = float(vals.shape[1])
            for _ in range(8):
                z0 = (c_thresh - mu) / max(sig_est, 1e-9)
                y_cens_mean = mu - sig_est * _inv_mills_np(z0)
                mu_em = p_k * y_cens_mean + uncens_sum / n_pix
                mu = np.where(p_k > 0.02, mu_em, raw_mean)
            sky_k = mu
        else:
            sky_k = vals.mean(axis=1, dtype=np.float64)
    elif method == 'median':
        sky_k = np.median(vals, axis=1).astype(np.float64)
    elif method == 'clipped_mean':
        med = np.median(vals, axis=1, keepdims=True)
        mad = 1.4826 * np.median(np.abs(vals - med), axis=1, keepdims=True)
        tol = np.where(mad > 0.0, 3.5 * mad, np.inf)
        keep = np.abs(vals - med) <= tol
        counts = keep.sum(axis=1)
        sky_k = np.where(counts > 0, (vals * keep).sum(axis=1) / np.maximum(counts, 1), med[:, 0])
    else:
        raise ValueError(f"method must be 'mean', 'clipped_mean' or 'median', got {method!r}")

    return sky_k.astype(np.float64), sky_mask


def empirical_sky_variance(cube: np.ndarray, sky_mask: np.ndarray) -> float:
    """Empirical per-pixel sky variance [ADU^2] from consecutive frame differences.

    For `d_k = cube[k+1, sky_mask] - cube[k, sky_mask]`, computing `0.5 * mean_k(var(d_k, ddof=1))`
    cancels both static spatial flat-field / vignetting structure and frame-to-frame sky drift,
    yielding an unbiased estimate of the instantaneous temporal per-pixel variance.
    """
    arr = np.asarray(cube, dtype=np.float64)
    mask = np.asarray(sky_mask, dtype=bool)
    if arr.ndim != 3 or arr.shape[0] < 2:
        raise ValueError(f'cube must have shape (K, H, W) with K >= 2, got {arr.shape}')
    if mask.shape != arr.shape[1:] or not np.any(mask):
        raise ValueError('sky_mask must match (H, W) and contain at least one True pixel')

    diffs = arr[1:, mask] - arr[:-1, mask]  # (K - 1, N_sky)
    if diffs.shape[1] >= 2:
        return 0.5 * float(np.mean(np.var(diffs, axis=1, ddof=1)))
    if diffs.shape[0] < 2:
        raise ValueError('Need at least 2 sky pixels or K >= 3 frames to estimate variance')
    return 0.5 * float(np.var(diffs[:, 0], ddof=1))


def sigma_cube(
    cube: np.ndarray,
    sky_k: np.ndarray | float,
    offset_adu: float,
    egain: float,
    read_noise_e: float = 3.0,
    *,
    quantization_step: float = 1.0,
    use_temporal_mean: bool = True,
) -> np.ndarray:
    """Compute the first-principles per-frame, per-pixel noise standard deviation cube [ADU].

    Variance model (in ADU^2):
        var[k, y, x] = (max(sky_k[k] - offset_adu, 0) + signal_pos[y, x]) / egain
                       + (read_noise_e / egain)^2 + quantization_step^2 / 12

    By default (`use_temporal_mean=True`), `signal_pos` uses the clipped temporal mean above sky
    to avoid Neyman chi-squared weighting bias from single-frame Poisson realizations.
    """
    arr = np.asarray(cube, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f'cube must have shape (K, H, W), got {arr.shape}')
    if egain <= 0:
        raise ValueError(f'egain must be positive, got {egain}')
    if read_noise_e < 0:
        raise ValueError(f'read_noise_e must be non-negative, got {read_noise_e}')
    if quantization_step < 0:
        raise ValueError(f'quantization_step must be non-negative, got {quantization_step}')

    sky_arr = np.asarray(sky_k, dtype=np.float64)
    if sky_arr.ndim == 0:
        sky_3d = np.broadcast_to(sky_arr, (arr.shape[0], 1, 1))
    elif sky_arr.ndim == 1 and sky_arr.shape[0] == arr.shape[0]:
        sky_3d = sky_arr[:, None, None]
    else:
        raise ValueError(f'sky_k must be scalar or shape ({arr.shape[0]},), got {sky_arr.shape}')

    sub = arr - sky_3d
    if use_temporal_mean:
        signal_pos = np.maximum(sub.mean(axis=0, keepdims=True), 0.0)
    else:
        signal_pos = np.maximum(sub, 0.0)

    expected_above_offset = np.maximum(sky_3d - float(offset_adu), 0.0) + signal_pos
    rn_quant_var = (float(read_noise_e) / float(egain)) ** 2 + (float(quantization_step) ** 2) / 12.0
    var_cube = expected_above_offset / float(egain) + rn_quant_var
    return np.sqrt(var_cube).astype(np.float32)


def saturation_mask(
    cube: np.ndarray,
    saturation_adu: float = 254.0,
    sat_dilate: int = 0,
) -> np.ndarray:
    """Boolean mask of valid (unsaturated) pixels: `raw < saturation_adu`.

    `sat_dilate` defaults to 0 (undilated, Carbon rule C5) because the Sony IMX183 anti-blooming
    CMOS preserves linear response on 1-pixel neighbours of saturated stellar cores. Passing
    `sat_dilate > 0` dilates the masked saturated region by `sat_dilate` pixels per frame.
    """
    arr = np.asarray(cube)
    if sat_dilate < 0:
        raise ValueError(f'sat_dilate must be non-negative, got {sat_dilate}')
    valid = arr < saturation_adu
    if sat_dilate == 0:
        return valid.astype(bool, copy=False)

    struct = np.ones((3, 3), dtype=bool)
    sat = ~valid
    if arr.ndim == 2:
        sat = ndimage.binary_dilation(sat, structure=struct, iterations=int(sat_dilate))
    elif arr.ndim == 3:
        sat = np.stack(
            [ndimage.binary_dilation(sat[k], structure=struct, iterations=int(sat_dilate)) for k in range(arr.shape[0])],
            axis=0,
        )
    else:
        raise ValueError(f'cube must be 2-D or 3-D, got shape {arr.shape}')
    return ~sat


def detect_floor_clipping(
    cube: np.ndarray,
    border: int = 16,
    *,
    tol: float = 0.5,
    frac_threshold: float = 0.20,
) -> dict[str, Any]:
    """Detect left-censored (floor-clipped) sky pixels in a border region (Carbon rule C5).

    Compressed or display-stretched video clips often hard-clamp negative sky fluctuations at a
    constant floor, crushing naive background variance by up to ~100x. When floor clipping is
    detected (`floor_fraction >= frac_threshold`), this also estimates the pre-clip sky standard
    deviation from the upper unclipped tail using the exact left-censored normal (Tobit) inverse
    Mills ratio identity:
        E[X - c | X > c] = sigma * (phi(z0) / (1 - p) - z0),   z0 = Phi^{-1}(p).
    """
    raw = np.asarray(cube)
    is_int = np.issubdtype(raw.dtype, np.integer)
    qstep = infer_quantization_step(raw) if is_int else 0.0
    arr = raw.astype(np.float64)
    if arr.ndim == 2:
        arr = arr[None]
    elif arr.ndim != 3:
        raise ValueError(f'cube must be 2-D or 3-D, got shape {arr.shape}')
    _, H, W = arr.shape
    b = max(1, min(int(border), min(H, W) // 4))

    bmask = np.ones((H, W), dtype=bool)
    bmask[b:H - b, b:W - b] = False
    border_2d = arr[:, bmask]
    border_vals = border_2d.ravel()

    floor_value = float(np.min(border_vals))
    cens_tol = 0.49 * qstep if is_int else float(tol)
    at_floor_2d = border_2d <= (floor_value + cens_tol)
    at_floor = at_floor_2d.ravel()
    floor_fraction = float(np.mean(at_floor))
    raw_std = float(np.std(border_vals))
    c_thresh = (floor_value + 0.5 * qstep) if is_int else floor_value
    above = border_vals[~at_floor]

    if is_int:
        # Distinguish genuine floor clamping from coarse ADC quantization around offset_adu:
        # unclipped low-noise MONO8 night/narrowband frames cluster within 1-2 quantization steps.
        q995 = float(np.percentile(border_vals, 99.5))
        tail_steps = (q995 - floor_value) / max(qstep, 1.0)
        distinct_above = int(np.unique(above).size) if above.size > 0 else 0
        has_tail_evidence = (tail_steps >= 3.0 and distinct_above >= 2) or (floor_value == 0.0 and tail_steps >= 2.0)
        is_clipped = bool(floor_fraction >= float(frac_threshold) and has_tail_evidence)
    else:
        is_clipped = bool(floor_fraction >= float(frac_threshold))

    est_sigma = raw_std
    if is_clipped and 0.0 < floor_fraction < 1.0 and above.size >= 10:
        frame_sigmas: list[float] = []
        for k in range(border_2d.shape[0]):
            ab_k = border_2d[k, ~at_floor_2d[k]]
            pk = float(np.mean(at_floor_2d[k]))
            if ab_k.size >= 8 and 1e-5 < pk < 1.0 - 1e-5:
                zk = float(special.ndtri(pk))
                phik = math.exp(-0.5 * zk * zk) / math.sqrt(2.0 * math.pi)
                mm_k = phik / (1.0 - pk) - zk
                ex_k = float(np.mean(ab_k - c_thresh))
                if mm_k > 1e-9 and ex_k > 0.0:
                    frame_sigmas.append(ex_k / mm_k)
        if frame_sigmas:
            est_sigma = float(np.median(frame_sigmas))
        else:
            p = float(np.clip(floor_fraction, 1e-6, 1.0 - 1e-6))
            z0 = float(special.ndtri(p))
            phi_z0 = math.exp(-0.5 * z0 * z0) / math.sqrt(2.0 * math.pi)
            mills_minus_z0 = phi_z0 / (1.0 - p) - z0
            if mills_minus_z0 > 1e-9:
                excess_mean = float(np.mean(above - c_thresh))
                if excess_mean > 0.0:
                    est_sigma = max(excess_mean / mills_minus_z0, raw_std)

    crush_ratio = float((est_sigma / max(raw_std, 1e-12)) ** 2) if (is_clipped and raw_std > 0) else 1.0
    return {
        'is_clipped': is_clipped,
        'floor_value': floor_value,
        'effective_threshold': float(c_thresh),
        'floor_fraction': floor_fraction,
        'raw_border_std': raw_std,
        'estimated_sigma_true': float(est_sigma),
        'variance_crush_ratio': crush_ratio,
    }


# --------------------------------------------------------------- SharpCap settings & FITS parsing
def parse_sharpcap_settings(path_or_text: str | Path) -> dict[str, Any]:
    """Parse a SharpCap `*.CameraSettings.txt` file or raw settings text into a structured dict."""
    if isinstance(path_or_text, Path):
        text = path_or_text.read_text(encoding='utf-8', errors='replace')
    else:
        s = str(path_or_text)
        if '\n' not in s and '=' not in s and Path(s).is_file():
            text = Path(s).read_text(encoding='utf-8', errors='replace')
        else:
            text = s

    camera = None
    raw: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith('[') and stripped.endswith(']') and '=' not in stripped:
            camera = stripped[1:-1].strip()
            continue
        if '=' in stripped:
            key, val = stripped.split('=', 1)
            raw[key.strip()] = val.strip()

    out: dict[str, Any] = {'camera': camera, 'raw': raw}

    if 'Capture Area' in raw:
        m = re.match(r'^(\d+)\s*[xX]\s*(\d+)$', raw['Capture Area'])
        if m:
            out['capture_area'] = (int(m.group(1)), int(m.group(2)))
    if 'Colour Space' in raw:
        out['colour_space'] = raw['Colour Space']
    elif 'Color Space' in raw:
        out['colour_space'] = raw['Color Space']
    if 'Gain' in raw:
        try:
            out['gain'] = float(raw['Gain'])
        except ValueError:
            pass
    if 'Brightness' in raw:
        try:
            out['brightness'] = float(raw['Brightness'])
            out['offset'] = float(raw['Brightness'])
        except ValueError:
            pass
    if 'Binning' in raw:
        try:
            out['binning'] = int(raw['Binning'])
        except ValueError:
            pass
    if 'High Speed Mode' in raw:
        out['high_speed_mode'] = raw['High Speed Mode'].lower() in ('on', 'true', '1', 'yes')
    if 'Temperature' in raw:
        try:
            out['temperature_c'] = float(raw['Temperature'])
        except ValueError:
            pass
    if 'Target Temperature' in raw:
        try:
            out['target_temperature_c'] = float(raw['Target Temperature'])
        except ValueError:
            pass
    if 'Exposure' in raw:
        exp_str = raw['Exposure']
        out['auto_exposure'] = '(auto)' in exp_str.lower()
        m = re.match(r'^([0-9.+-eE]+)\s*(us|ms|s)?', exp_str.strip())
        if m:
            val = float(m.group(1))
            unit = (m.group(2) or 'ms').lower()
            if unit == 'us':
                out['exposure_ms'] = val * 1e-3
            elif unit == 's':
                out['exposure_ms'] = val * 1e3
            else:
                out['exposure_ms'] = val
            out['exptime_s'] = out['exposure_ms'] * 1e-3

    filter_raw = None
    for key, val in raw.items():
        if key.lower().startswith('zwo filterwheel') or key.lower() == 'filter':
            filter_raw = val
            break
    if filter_raw is not None:
        out['filter_raw'] = filter_raw
        out['filter_name'] = normalize_filter_name(filter_raw)

    if 'TimeStamp' in raw:
        out['timestamp'] = raw['TimeStamp']
    if 'SharpCapVersion' in raw:
        out['sharpcap_version'] = raw['SharpCapVersion']
    return out


def _natural_key(name: str) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in _NATURAL_SPLIT_RE.split(name)]


def _parse_iso_timestamp_s(ts: str) -> float | None:
    """Parse an ISO-8601 UTC timestamp with arbitrary fractional digits to Unix seconds (float64)."""
    m = _ISO_TS_RE.match(str(ts).strip())
    if not m:
        return None
    year, month, day, hour, minute, second = (int(m.group(i)) for i in range(1, 7))
    frac_str = m.group(7)
    frac = float('0.' + frac_str) if frac_str else 0.0
    tz_h, tz_m = m.group(8), m.group(9)
    tz_offset_s = 0.0
    if tz_h is not None and tz_m is not None:
        sign = -1.0 if tz_h.startswith('-') else 1.0
        tz_offset_s = sign * (abs(int(tz_h)) * 3600.0 + int(tz_m) * 60.0)
    base = dt.datetime(year, month, day, hour, minute, second, tzinfo=dt.timezone.utc).timestamp()
    return base - tz_offset_s + frac


def _parse_fits_card_value(val_field: str) -> Any:
    """Parse the value portion (columns 10-80) of a single FITS header card."""
    s = val_field.lstrip()
    if not s:
        return ''
    if s[0] == "'":
        chars: list[str] = []
        i = 1
        n = len(s)
        while i < n:
            if s[i] == "'":
                if i + 1 < n and s[i + 1] == "'":
                    chars.append("'")
                    i += 2
                else:
                    break
            else:
                chars.append(s[i])
                i += 1
        return ''.join(chars).rstrip()

    token = s.split('/', 1)[0].strip()
    if token == 'T':
        return True
    if token == 'F':
        return False
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token.replace('D', 'E').replace('d', 'e'))
    except ValueError:
        return token


def _read_fits_bytes(raw_bytes: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a standard single-HDU 2-D or 3-D FITS image from bytes, with astropy fallback."""
    header: dict[str, Any] = {}
    offset = 0
    total = len(raw_bytes)
    found_end = False

    while offset + 2880 <= total:
        block = raw_bytes[offset:offset + 2880]
        offset += 2880
        for i in range(0, 2880, 80):
            card = block[i:i + 80].decode('ascii', errors='replace')
            key = card[:8].strip()
            if key == 'END':
                found_end = True
                break
            if card[8:10] == '= ':
                header[key] = _parse_fits_card_value(card[10:])
        if found_end:
            break

    if not found_end:
        raise ValueError('Invalid FITS data: missing END header card')

    naxis = int(header.get('NAXIS', 0))
    if naxis == 0:
        # Multi-extension or tile-compressed FITS (e.g. .fits.fz): fall back to astropy if installed.
        try:
            from astropy.io import fits as astropy_fits
        except ImportError as exc:
            raise ImportError(
                'Extension/compressed FITS (NAXIS=0 primary HDU) requires astropy to be installed'
            ) from exc
        with astropy_fits.open(io.BytesIO(raw_bytes), memmap=False) as hdul:
            for hdu in hdul:
                if hdu.data is not None:
                    return np.asarray(hdu.data), dict(hdu.header)
            raise ValueError('FITS file contains no image data')

    if naxis not in (2, 3):
        raise ValueError(f'Expected 2-D or 3-D FITS image, got NAXIS={naxis}')

    bitpix = int(header['BITPIX'])
    dtype_map = {
        8: np.dtype('u1'),
        16: np.dtype('>i2'),
        32: np.dtype('>i4'),
        -32: np.dtype('>f4'),
        -64: np.dtype('>f8'),
    }
    if bitpix not in dtype_map:
        raise ValueError(f'Unsupported FITS BITPIX={bitpix}')
    raw_dtype = dtype_map[bitpix]

    dims = [int(header[f'NAXIS{axis}']) for axis in range(naxis, 0, -1)]
    count = int(np.prod(dims))
    nbytes = count * raw_dtype.itemsize
    if offset + nbytes > total:
        raise ValueError(f'Truncated FITS payload: expected {nbytes} bytes after header, got {total - offset}')

    raw = np.frombuffer(raw_bytes, dtype=raw_dtype, count=count, offset=offset).reshape(tuple(dims))
    bscale = float(header.get('BSCALE', 1.0))
    bzero = float(header.get('BZERO', 0.0))

    if bscale == 1.0 and bzero == 0.0:
        data = np.asarray(raw, dtype=raw_dtype.newbyteorder('='), copy=True)
    elif bitpix == 16 and bscale == 1.0 and bzero == 32768.0:
        data = (raw.astype(np.int32) + 32768).astype(np.uint16)
    elif bitpix == 32 and bscale == 1.0 and bzero == 2147483648.0:
        data = (raw.astype(np.int64) + 2147483648).astype(np.uint32)
    else:
        data = raw.astype(np.float64) * bscale + bzero

    return data, header


def _extract_frame_time(header: Mapping[str, Any]) -> tuple[float | None, float | None]:
    """Return `(unix_time_s, jd_utc)` extracted from a FITS header."""
    jd = _header_get_ci(header, 'JD_UTC', 'JD')
    jd_val = float(jd) if jd is not None else None

    for key in ('DATE-AVG', 'DATE-OBS'):
        ts = _header_get_ci(header, key)
        if ts is not None:
            parsed = _parse_iso_timestamp_s(str(ts))
            if parsed is not None:
                return parsed, jd_val
    return None, jd_val


@dataclass
class FITSRun:
    """Loaded Huntsman FITS run (from a frame directory, 3-D FITS cube or zip stream)."""
    cube: np.ndarray
    header: dict[str, Any]
    timestamps_s: np.ndarray
    jd_utc: np.ndarray | None
    exptime_s: float | None
    fps: float | None
    frame_names: list[str]
    camera_settings: dict[str, Any] | None
    noise_model: ASI183NoiseModel
    filter_raw: str | None
    filter_name: str | None


def _finalize_timestamps(
    unix_times: list[float | None],
    jds: list[float | None],
    n_frames: int,
    header: Mapping[str, Any],
    exptime_s: float | None,
) -> tuple[np.ndarray, np.ndarray | None, float | None]:
    """Assemble relative `timestamps_s`, optional `jd_utc`, and median `fps`."""
    jd_arr = None
    if jds and all(v is not None for v in jds):
        jd_arr = np.asarray(jds, dtype=np.float64)

    if unix_times and all(v is not None for v in unix_times):
        t_abs = np.asarray(unix_times, dtype=np.float64)
        timestamps_s = t_abs - t_abs[0]
    elif jd_arr is not None:
        timestamps_s = (jd_arr - jd_arr[0]) * 86400.0
    else:
        fps_hdr = _header_get_ci(header, 'FPS', 'FRAMERAT', 'FRAMERATE')
        if fps_hdr is not None and float(fps_hdr) > 0:
            dt_s = 1.0 / float(fps_hdr)
        elif exptime_s is not None and exptime_s > 0:
            dt_s = float(exptime_s)
        else:
            dt_s = 1.0
        timestamps_s = np.arange(n_frames, dtype=np.float64) * dt_s

    fps = None
    if n_frames >= 2:
        dts = np.diff(timestamps_s)
        pos = dts[dts > 0]
        if pos.size > 0:
            fps = 1.0 / float(np.median(pos))
    return timestamps_s, jd_arr, fps


def _is_valid_fits_member(name: str) -> bool:
    base = name.rsplit('/', 1)[-1]
    if not base or base.startswith('._') or '__MACOSX/' in name:
        return False
    return base.lower().endswith(_FITS_SUFFIXES)


def load_fits_run(
    source: str | Path,
    *,
    run_prefix: str | None = None,
    max_frames: int | None = None,
    start_frame: int = 0,
) -> FITSRun:
    """Load raw Huntsman FITS frames from a directory, a 3-D FITS cube or a `.zip` archive.

    When `source` is a `.zip` archive, matching FITS frames (and any sibling SharpCap
    `*.CameraSettings.txt`) are streamed directly in memory without unpacking loose files.
    """
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f'FITS source not found: {path}')
    if start_frame < 0:
        raise ValueError(f'start_frame must be non-negative, got {start_frame}')
    if max_frames is not None and max_frames < 1:
        raise ValueError(f'max_frames must be positive, got {max_frames}')

    cam_settings: dict[str, Any] | None = None
    unix_times: list[float | None] = []
    jds: list[float | None] = []
    frame_names: list[str] = []

    if path.is_dir():
        fits_files = sorted(
            (p for p in path.iterdir() if p.is_file() and _is_valid_fits_member(p.name)),
            key=lambda p: _natural_key(p.name),
        )
        if run_prefix:
            fits_files = [p for p in fits_files if run_prefix in p.name]
        if not fits_files:
            raise FileNotFoundError(f'No FITS files found in directory {path}')

        end_idx = None if max_frames is None else start_frame + int(max_frames)
        settings_files = sorted(path.glob('*.CameraSettings.txt'))
        if settings_files:
            cam_settings = parse_sharpcap_settings(settings_files[0])

        if len(fits_files) == 1:
            first_img, header0 = _read_fits_bytes(fits_files[0].read_bytes())
            if first_img.ndim == 3:
                cube = np.ascontiguousarray(first_img[start_frame:end_idx])
                if cube.shape[0] == 0:
                    raise ValueError(f'Frame slice [{start_frame}:{end_idx}] is empty for {first_img.shape[0]} frames')
                frame_names = [f'{fits_files[0].name}[{k}]' for k in range(start_frame, start_frame + cube.shape[0])]
            elif first_img.ndim == 2:
                selected = fits_files[start_frame:end_idx]
                if not selected:
                    raise ValueError(f'Frame slice [{start_frame}:{end_idx}] is empty for 1 file')
                cube = first_img[None]
                t0, jd0 = _extract_frame_time(header0)
                unix_times.append(t0)
                jds.append(jd0)
                frame_names.append(fits_files[0].name)
            else:
                raise ValueError(f'Expected 2-D or 3-D FITS data, got shape {first_img.shape} in {fits_files[0].name}')
        else:
            selected = fits_files[start_frame:end_idx]
            if not selected:
                raise ValueError(f'Frame slice [{start_frame}:{end_idx}] is empty for {len(fits_files)} files')
            first_img, header0 = _read_fits_bytes(selected[0].read_bytes())
            if first_img.ndim != 2:
                raise ValueError(f'Expected 2-D frames in directory, got shape {first_img.shape} in {selected[0].name}')
            H, W = first_img.shape
            cube = np.empty((len(selected), H, W), dtype=first_img.dtype)
            cube[0] = first_img
            t0, jd0 = _extract_frame_time(header0)
            unix_times.append(t0)
            jds.append(jd0)
            frame_names.append(selected[0].name)
            for k, fp in enumerate(selected[1:], start=1):
                img, hdr = _read_fits_bytes(fp.read_bytes())
                if img.shape != (H, W):
                    raise ValueError(f'Frame shape mismatch: expected {(H, W)}, got {img.shape} in {fp.name}')
                cube[k] = img
                tk, jdk = _extract_frame_time(hdr)
                unix_times.append(tk)
                jds.append(jdk)
                frame_names.append(fp.name)

    elif path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path, 'r') as zf:
            all_names = zf.namelist()
            members = sorted(
                (n for n in all_names if _is_valid_fits_member(n) and (run_prefix is None or run_prefix in n)),
                key=_natural_key,
            )
            if not members:
                raise FileNotFoundError(f'No FITS files matching {run_prefix!r} in {path}')

            parent_dirs = sorted({m.rsplit('/', 1)[0] if '/' in m else '' for m in members})
            if run_prefix is None and len(parent_dirs) > 1:
                raise ValueError(
                    f'Archive {path.name} contains multiple run directories ({parent_dirs[:5]}); '
                    'pass run_prefix to select one'
                )

            end_idx = None if max_frames is None else start_frame + int(max_frames)
            run_dir_prefix = members[0].rsplit('/', 1)[0] if '/' in members[0] else ''
            settings_members = sorted(
                n for n in all_names
                if n.endswith('.CameraSettings.txt')
                and '__MACOSX/' not in n
                and not n.rsplit('/', 1)[-1].startswith('._')
                and (n.rsplit('/', 1)[0] if '/' in n else '') == run_dir_prefix
            )
            if settings_members:
                cam_settings = parse_sharpcap_settings(zf.read(settings_members[0]).decode('utf-8', errors='replace'))

            if len(members) == 1:
                first_img, header0 = _read_fits_bytes(zf.read(members[0]))
                if first_img.ndim == 3:
                    cube = np.ascontiguousarray(first_img[start_frame:end_idx])
                    if cube.shape[0] == 0:
                        raise ValueError(
                            f'Frame slice [{start_frame}:{end_idx}] is empty for {first_img.shape[0]} frames'
                        )
                    base = members[0].rsplit('/', 1)[-1]
                    frame_names = [f'{base}[{k}]' for k in range(start_frame, start_frame + cube.shape[0])]
                elif first_img.ndim == 2:
                    selected_members = members[start_frame:end_idx]
                    if not selected_members:
                        raise ValueError(f'Frame slice [{start_frame}:{end_idx}] is empty for 1 zip entry')
                    cube = first_img[None]
                    t0, jd0 = _extract_frame_time(header0)
                    unix_times.append(t0)
                    jds.append(jd0)
                    frame_names.append(members[0].rsplit('/', 1)[-1])
                else:
                    raise ValueError(f'Expected 2-D or 3-D FITS data in zip, got shape {first_img.shape}')
            else:
                selected_members = members[start_frame:end_idx]
                if not selected_members:
                    raise ValueError(f'Frame slice [{start_frame}:{end_idx}] is empty for {len(members)} zip entries')
                first_img, header0 = _read_fits_bytes(zf.read(selected_members[0]))
                if first_img.ndim != 2:
                    raise ValueError(f'Expected 2-D frames in zip, got shape {first_img.shape}')
                H, W = first_img.shape
                cube = np.empty((len(selected_members), H, W), dtype=first_img.dtype)
                cube[0] = first_img
                t0, jd0 = _extract_frame_time(header0)
                unix_times.append(t0)
                jds.append(jd0)
                frame_names.append(selected_members[0].rsplit('/', 1)[-1])
                for k, member in enumerate(selected_members[1:], start=1):
                    img, hdr = _read_fits_bytes(zf.read(member))
                    if img.shape != (H, W):
                        raise ValueError(f'Frame shape mismatch: expected {(H, W)}, got {img.shape} in {member}')
                    cube[k] = img
                    tk, jdk = _extract_frame_time(hdr)
                    unix_times.append(tk)
                    jds.append(jdk)
                    frame_names.append(member.rsplit('/', 1)[-1])

    else:
        data, header0 = _read_fits_bytes(path.read_bytes())
        if data.ndim == 2:
            data = data[None]
        elif data.ndim != 3:
            raise ValueError(f'Expected 2-D or 3-D FITS cube, got shape {data.shape}')

        end_idx = None if max_frames is None else start_frame + int(max_frames)
        cube = np.ascontiguousarray(data[start_frame:end_idx])
        if cube.shape[0] == 0:
            raise ValueError(f'Frame slice [{start_frame}:{end_idx}] is empty for {data.shape[0]} frames')
        frame_names = [f'{path.name}[{k}]' for k in range(start_frame, start_frame + cube.shape[0])]

        settings_files = sorted(path.parent.glob('*.CameraSettings.txt'))
        if len(settings_files) == 1:
            cam_settings = parse_sharpcap_settings(settings_files[0])

    exptime_hdr = _header_get_ci(header0, 'EXPTIME', 'EXPOSURE')
    exptime_s = float(exptime_hdr) if exptime_hdr is not None else (
        float(cam_settings['exptime_s']) if cam_settings and 'exptime_s' in cam_settings else None
    )

    timestamps_s, jd_arr, fps = _finalize_timestamps(unix_times, jds, cube.shape[0], header0, exptime_s)

    filter_raw = _header_get_ci(header0, 'FILTER')
    if filter_raw is not None:
        filter_raw = str(filter_raw).strip()
    elif cam_settings and cam_settings.get('filter_raw') is not None:
        filter_raw = str(cam_settings['filter_raw'])
    filter_name = normalize_filter_name(filter_raw)

    qstep_run = infer_quantization_step(cube) if np.issubdtype(cube.dtype, np.integer) else 1.0
    noise_model = asi183_noise_model(
        header0,
        quantization_step=qstep_run,
        camera_settings=cam_settings,
        cube_max=float(np.max(cube)),
    )

    return FITSRun(
        cube=cube,
        header=header0,
        timestamps_s=timestamps_s,
        jd_utc=jd_arr,
        exptime_s=exptime_s,
        fps=fps,
        frame_names=frame_names,
        camera_settings=cam_settings,
        noise_model=noise_model,
        filter_raw=filter_raw,
        filter_name=filter_name,
    )


# ----------------------------------------------------------- integer-pixel tracking & preparation
def _fft_subpixel_shift(template: np.ndarray, target: np.ndarray, max_shift: float = 4.0) -> tuple[float, float]:
    """Measure small `(dy, dx)` shift of `target` relative to `template` via cross-correlation."""
    H, W = template.shape
    t0 = template - float(template.mean())
    t1 = target - float(target.mean())
    if float(np.std(t0)) < 1e-9 or float(np.std(t1)) < 1e-9:
        return 0.0, 0.0
    cc = np.fft.ifft2(np.fft.fft2(t1) * np.conj(np.fft.fft2(t0))).real
    cc = np.fft.fftshift(cc)
    cy0, cx0 = H // 2, W // 2
    rad = max(1, min(int(math.ceil(max_shift)), cy0 - 1, cx0 - 1))
    sub = cc[cy0 - rad:cy0 + rad + 1, cx0 - rad:cx0 + rad + 1]
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    py, px = cy0 - rad + int(iy), cx0 - rad + int(ix)

    # 3-point parabolic refinement along each axis when strictly interior.
    dy_sub = 0.0
    if 0 < py < H - 1:
        denom = cc[py - 1, px] - 2.0 * cc[py, px] + cc[py + 1, px]
        if denom < -1e-12:
            dy_sub = float(np.clip(0.5 * (cc[py - 1, px] - cc[py + 1, px]) / denom, -0.5, 0.5))
    dx_sub = 0.0
    if 0 < px < W - 1:
        denom = cc[py, px - 1] - 2.0 * cc[py, px] + cc[py, px + 1]
        if denom < -1e-12:
            dx_sub = float(np.clip(0.5 * (cc[py, px - 1] - cc[py, px + 1]) / denom, -0.5, 0.5))

    return float((py - cy0) + dy_sub), float((px - cx0) + dx_sub)


def track_and_crop_cube(
    cube: np.ndarray,
    crop_size: int | tuple[int, int],
    mode: str = 'star',
    *,
    header: Mapping[str, Any] | None = None,
    camera_settings: Mapping[str, Any] | None = None,
    egain: float | None = None,
    offset_adu: float | None = None,
    read_noise_e: float | None = None,
    saturation_adu: float | None = None,
    sat_dilate: int = 0,
    border: int = 16,
    smooth_sigma: float = 2.0,
    search_radius: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Track a star or extended LEO target and extract integer-shifted crops (zero resampling).

    Shifts the `(crop_h, crop_w)` slice origin by whole integer pixels `(y0_k, x0_k)` per frame so
    the raw camera pixel values and noise statistics are preserved untouched without interpolation.

    Parameters
    ----------
    cube : ndarray, shape (K, H, W)
        Raw detector frames.
    crop_size : int or (crop_h, crop_w)
        Output crop dimensions in native pixels.
    mode : {'star', 'extended'}
        `'star'` uses Gaussian-smoothed peak detection + windowed positive photocenter;
        `'extended'` uses truss-safe 3x3 morphological support + FFT cross-correlation refinement
        (avoiding large morphological openings that erase thin ISS solar arrays).
    sat_dilate : int, default 0
        Pixels to dilate the saturation mask (`0` preserves linear 1-px neighbours on IMX183).

    Returns
    -------
    cropped_cube : ndarray, shape (K, crop_h, crop_w), same dtype as `cube`
    integer_offsets_yx : ndarray, shape (K, 2), int64
        Integer top-left `(y0_k, x0_k)` crop origins in the original `(H, W)` frame.
    sky_k : ndarray, shape (K,), float64
        Per-frame annular sky pedestal [ADU].
    sig_cube : ndarray, shape (K, crop_h, crop_w), float32
        First-principles per-pixel noise standard deviation [ADU].
    valid_mask : ndarray, shape (K, crop_h, crop_w), bool
        Unsaturated pixel mask (`raw < saturation_adu`, dilated by `sat_dilate`).
    metadata : dict
        Tracking diagnostics, residual sub-pixel shifts, empirical vs predicted sky variance,
        floor-clipping diagnostics and noise-model parameters.
    """
    raw = np.asarray(cube)
    if raw.ndim != 3 or raw.shape[0] < 1:
        raise ValueError(f'cube must have shape (K, H, W) with K >= 1, got {raw.shape}')
    if mode not in ('star', 'extended'):
        raise ValueError(f"mode must be 'star' or 'extended', got {mode!r}")

    K, H, W = raw.shape
    if isinstance(crop_size, (tuple, list)):
        if len(crop_size) != 2:
            raise ValueError(f'crop_size tuple must have length 2, got {crop_size}')
        crop_h, crop_w = int(crop_size[0]), int(crop_size[1])
    else:
        crop_h = crop_w = int(crop_size)
    if not (1 <= crop_h <= H and 1 <= crop_w <= W):
        raise ValueError(f'crop_size {(crop_h, crop_w)} must fit inside frame {(H, W)}')

    inferred_bits = 8 if raw.dtype == np.uint8 else 16
    qstep_inferred = infer_quantization_step(raw) if np.issubdtype(raw.dtype, np.integer) else 1.0
    nm = asi183_noise_model(
        header,
        bit_depth=None if (header and _header_get_ci(header, 'BITPIX') is not None) else inferred_bits,
        egain=egain,
        offset_adu=offset_adu,
        read_noise_e=read_noise_e,
        quantization_step=qstep_inferred,
        saturation_adu=saturation_adu,
        camera_settings=camera_settings,
        cube_max=float(np.max(raw)),
    )

    floor_info = detect_floor_clipping(raw, border=border)
    sky_k, sky_mask = estimate_sky_annulus(raw, border=border, method='mean', floor_info=floor_info)
    emp_sky_var = empirical_sky_variance(raw, sky_mask) if K >= 2 else None
    pred_sky_var = float(nm.sky_variance_dn2(float(np.mean(sky_k))))

    yy, xx = np.mgrid[0:H, 0:W]
    centroids = np.empty((K, 2), dtype=np.float64)
    r_win = max(6.0, min(crop_h, crop_w) / 3.0)
    struct3 = np.ones((3, 3), dtype=bool)
    prev_yx: tuple[float, float] | None = None

    for k in range(K):
        sub_k = raw[k].astype(np.float64) - sky_k[k]
        sm_k = ndimage.gaussian_filter(sub_k, sigma=float(smooth_sigma))
        if search_radius is not None and prev_yx is not None:
            s_mask = ((yy - prev_yx[0]) ** 2 + (xx - prev_yx[1]) ** 2) <= float(search_radius) ** 2
            sm_search = np.where(s_mask, sm_k, -np.inf)
            py, px = np.unravel_index(int(np.argmax(sm_search)), (H, W))
        else:
            py, px = np.unravel_index(int(np.argmax(sm_k)), (H, W))

        if mode == 'star':
            wmask = ((yy - py) ** 2 + (xx - px) ** 2) <= (r_win ** 2)
            w = np.maximum(sub_k, 0.0) * wmask
            ws = float(w.sum())
            if ws > 0:
                cy = float((w * yy).sum() / ws)
                cx = float((w * xx).sum() / ws)
            else:
                cy, cx = float(py), float(px)
        else:
            sky_sig = max(1.4826 * float(np.median(np.abs(sub_k[sky_mask]))), 1.0)
            peak_sm = float(sm_k[py, px])
            thr = max(3.0 * sky_sig, 0.20 * peak_sm)
            support = sm_k >= thr
            if search_radius is not None and prev_yx is not None:
                support &= ((yy - prev_yx[0]) ** 2 + (xx - prev_yx[1]) ** 2) <= float(search_radius) ** 2
            if np.any(support):
                # Truss-safe 3x3 closing preserves 1-2 px solar-array wings while joining fragments.
                support = ndimage.binary_closing(support, structure=struct3)
                labels, n_lbl = ndimage.label(support, structure=struct3)
                if n_lbl > 1:
                    peak_lbl = int(labels[py, px])
                    if peak_lbl > 0:
                        support = labels == peak_lbl
                w = np.maximum(sub_k, 0.0) * support
                ws = float(w.sum())
                if ws > 0:
                    cy = float((w * yy).sum() / ws)
                    cx = float((w * xx).sum() / ws)
                else:
                    cy, cx = float(py), float(px)
            else:
                cy, cx = float(py), float(px)

        centroids[k] = (cy, cx)
        prev_yx = (cy, cx)

    # For extended targets with K >= 2, refine coarse centroids via FFT cross-correlation against the
    # median coarse-cropped template so wings stay locked without sub-pixel resampling of the output.
    if mode == 'extended' and K >= 2:
        coarse_y0 = np.clip(np.rint(centroids[:, 0] - (crop_h - 1) / 2.0).astype(np.int64), 0, H - crop_h)
        coarse_x0 = np.clip(np.rint(centroids[:, 1] - (crop_w - 1) / 2.0).astype(np.int64), 0, W - crop_w)
        coarse_crops = np.empty((K, crop_h, crop_w), dtype=np.float64)
        for k in range(K):
            coarse_crops[k] = raw[k, coarse_y0[k]:coarse_y0[k] + crop_h, coarse_x0[k]:coarse_x0[k] + crop_w] - sky_k[k]
        template = np.median(coarse_crops, axis=0)
        max_ref_shift = min(4.0, max(1.0, min(crop_h, crop_w) / 4.0))
        for k in range(K):
            dy_ref, dx_ref = _fft_subpixel_shift(template, coarse_crops[k], max_shift=max_ref_shift)
            centroids[k, 0] = coarse_y0[k] + (crop_h - 1) / 2.0 + dy_ref
            centroids[k, 1] = coarse_x0[k] + (crop_w - 1) / 2.0 + dx_ref

    y0 = np.clip(np.rint(centroids[:, 0] - (crop_h - 1) / 2.0).astype(np.int64), 0, H - crop_h)
    x0 = np.clip(np.rint(centroids[:, 1] - (crop_w - 1) / 2.0).astype(np.int64), 0, W - crop_w)
    integer_offsets_yx = np.stack([y0, x0], axis=1)

    # Pure integer array slicing — zero resampling or interpolation.
    cropped_cube = np.empty((K, crop_h, crop_w), dtype=raw.dtype)
    for k in range(K):
        cropped_cube[k] = raw[k, y0[k]:y0[k] + crop_h, x0[k]:x0[k] + crop_w]

    residual_shifts_yx = np.stack(
        [
            centroids[:, 0] - (y0 + (crop_h - 1) / 2.0),
            centroids[:, 1] - (x0 + (crop_w - 1) / 2.0),
        ],
        axis=1,
    )

    sig_cube = sigma_cube(
        cropped_cube,
        sky_k,
        offset_adu=nm.offset_adu,
        egain=nm.egain,
        read_noise_e=nm.read_noise_e,
        quantization_step=nm.quantization_step,
    )
    if floor_info.get('is_clipped') and float(floor_info.get('estimated_sigma_true', 0.0)) > 0.0:
        sig_cube = np.maximum(sig_cube, np.float32(floor_info['estimated_sigma_true']))
    valid_mask = saturation_mask(cropped_cube, saturation_adu=nm.saturation_adu, sat_dilate=sat_dilate)

    base_origin = np.median(integer_offsets_yx, axis=0).astype(np.int64)
    shifts_rel = integer_offsets_yx - base_origin[None, :]

    metadata: dict[str, Any] = {
        'mode': mode,
        'frame_shape': [int(H), int(W)],
        'crop_size': [int(crop_h), int(crop_w)],
        'base_crop_origin_yx': [int(base_origin[0]), int(base_origin[1])],
        'shifts_relative_yx': shifts_rel.tolist(),
        'residual_shifts_yx': residual_shifts_yx.tolist(),
        'centroids_yx': centroids.tolist(),
        'sky_mean_adu': float(np.mean(sky_k)),
        'sky_median_adu': float(np.median(sky_k)),
        'empirical_sky_variance_dn2': emp_sky_var,
        'predicted_sky_variance_dn2': pred_sky_var,
        'saturated_fraction': float(np.mean(~valid_mask)),
        'sat_dilate': int(sat_dilate),
        'noise_model': asdict(nm),
        'floor_clipping': floor_info,
    }

    return cropped_cube, integer_offsets_yx, sky_k, sig_cube, valid_mask, metadata


def prepare_fits_run(
    source: str | Path,
    out_dir: str | Path | None = None,
    *,
    crop_size: int | tuple[int, int] = 64,
    mode: str = 'star',
    run_prefix: str | None = None,
    max_frames: int | None = None,
    start_frame: int = 0,
    sat_dilate: int = 0,
    saturation_adu: float | None = None,
    read_noise_e: float | None = None,
    border: int = 16,
    smooth_sigma: float = 2.0,
    search_radius: float | None = None,
    require_calibrated_gain: bool = False,
) -> dict[str, Any]:
    """Load, track, calibrate and optionally write an `unlucky-imaging`-compatible workdir.

    When `out_dir` is given, writes `aligned_stack.npy` and `prep.json` directly consumable by
    `unlucky_imaging.deconvolve`, along with `valid_mask.npy`, `sigma_cube.npy`, `sky_k.npy` and
    `timestamps_s.npy` for Huntsman-aware downstream solvers.
    """
    run = load_fits_run(source, run_prefix=run_prefix, max_frames=max_frames, start_frame=start_frame)
    bayer_hdr = _header_get_ci(run.header, 'BAYERPAT', 'COLORTYP')
    if bayer_hdr is not None and str(bayer_hdr).strip().upper() not in ('', 'MONO', 'MONOCHROME'):
        raise ValueError(
            f'Bayer colour FITS capture (BAYERPAT={bayer_hdr!r}) is not supported by monochrome '
            'FITS integer tracking; provide monochrome FITS or a raw Bayer SER video'
        )
    cs_space = (run.camera_settings or {}).get('colour_space', '')
    if isinstance(cs_space, str) and any(
        tag in cs_space.upper() for tag in ('RGB', 'BAYER', 'RGGB', 'GRBG', 'GBRG', 'BGGR')
    ):
        raise ValueError(
            f'Colour FITS capture (Colour Space={cs_space!r}) is not supported by monochrome '
            'FITS integer tracking; provide monochrome FITS or a raw Bayer SER video'
        )
    if require_calibrated_gain:
        has_egain = _header_get_ci(run.header, 'EGAIN') is not None
        inst_hdr = str(_header_get_ci(run.header, 'INSTRUME', 'CAMERA') or '')
        cs_cam = str((run.camera_settings or {}).get('camera') or '')
        is_asi183 = ('183' in inst_hdr) or ('183' in cs_cam)
        if not (has_egain or is_asi183):
            raise ValueError(
                'FITS capture lacks an EGAIN header card and is not identified as ZWO ASI183; '
                'add EGAIN [e-/ADU] to the FITS header or use --preset huntsman-{400,200,70}mm'
            )
    cropped, offsets_yx, sky_k, sig_cube, valid_mask, track_meta = track_and_crop_cube(
        run.cube,
        crop_size=crop_size,
        mode=mode,
        header=run.header,
        camera_settings=run.camera_settings,
        read_noise_e=read_noise_e,
        saturation_adu=saturation_adu,
        sat_dilate=sat_dilate,
        border=border,
        smooth_sigma=smooth_sigma,
        search_radius=search_radius,
    )

    K, crop_h, crop_w = cropped.shape
    qstep_prep = infer_quantization_step(run.cube) if np.issubdtype(run.cube.dtype, np.integer) else 1.0
    nm = asi183_noise_model(
        run.header,
        read_noise_e=read_noise_e,
        quantization_step=qstep_prep,
        saturation_adu=saturation_adu,
        camera_settings=run.camera_settings,
        cube_max=float(np.max(run.cube)),
    )
    sky_mean = float(np.mean(sky_k))
    # `deconvolve.py` uses `variance = gain * max(signal - sky, 0) + read_variance`, so passing
    # `sky_variance_dn2(sky_mean)` as `read_variance` makes the daytime sky shot noise exact.
    effective_bg_var = float(nm.sky_variance_dn2(sky_mean))

    prep_dict: dict[str, Any] = {
        'capture': str(Path(source)),
        'camera': 'mono',
        'pattern': None,
        'bit_depth': int(nm.bit_depth),
        'dtype': str(cropped.dtype),
        'quantization_step': float(nm.quantization_step),
        'frames_scored': int(K),
        'frame_indices': list(range(start_frame, start_frame + K)),
        'shifts': track_meta['shifts_relative_yx'],
        'residual_shifts': track_meta['residual_shifts_yx'],
        'crop_origin': track_meta['base_crop_origin_yx'],
        'crop_size': [int(crop_h), int(crop_w)],
        'sky': [sky_mean],
        'noise': {
            'gain': [float(nm.gain_dn_per_e)],
            'read_variance': [effective_bg_var],
            'model': 'variance = gain * (signal - sky) + read_variance',
        },
        'huntsman': {
            'mode': mode,
            'filter_raw': run.filter_raw,
            'filter_name': run.filter_name,
            'wavelength_nm': FILTER_WAVELENGTH_NM.get(run.filter_name) if run.filter_name else None,
            'exptime_s': run.exptime_s,
            'fps': run.fps,
            'egain': float(nm.egain),
            'offset_adu': float(nm.offset_adu),
            'read_noise_e': float(nm.read_noise_e),
            'detector_read_variance_dn2': float(nm.read_variance_dn2),
            'empirical_sky_variance_dn2': track_meta['empirical_sky_variance_dn2'],
            'predicted_sky_variance_dn2': track_meta['predicted_sky_variance_dn2'],
            'saturation_adu': float(nm.saturation_adu),
            'sat_dilate': int(sat_dilate),
            'saturated_fraction': track_meta['saturated_fraction'],
            'floor_clipping': track_meta['floor_clipping'],
            'integer_offsets_yx': offsets_yx.tolist(),
            'timestamps_s': [float(x) for x in np.asarray(run.timestamps_s, dtype=np.float64)],
        },
        'version': __version__,
    }

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / 'aligned_stack.npy', cropped)
        np.save(out / 'valid_mask.npy', valid_mask)
        np.save(out / 'sigma_cube.npy', sig_cube)
        np.save(out / 'sky_k.npy', sky_k)
        np.save(out / 'timestamps_s.npy', run.timestamps_s)
        (out / 'prep.json').write_text(json.dumps(prep_dict, indent=1))

    return {
        'cropped_cube': cropped,
        'integer_offsets_yx': offsets_yx,
        'sky_k': sky_k,
        'sigma_cube': sig_cube,
        'valid_mask': valid_mask,
        'timestamps_s': run.timestamps_s,
        'metadata': track_meta,
        'prep': prep_dict,
        'run': run,
    }


# --------------------------------------------------- LEO iso-aspect slicing & block-interleaved FRC
def split_aspect_windows(
    timestamps_s: np.ndarray | list[float],
    max_duration_s: float = 1.5,
    step_s: float = 0.75,
    min_frames: int = 5,
) -> list[np.ndarray]:
    """Slice an actively tracked LEO satellite pass into overlapping iso-aspect frame windows.

    Keeping each burst within `max_duration_s <= 1.5 s` near zenith bounds 3-D aspect rotation of
    the ISS to `< 0.5 deg` (`< 0.3 px` parallax shift on Huntsman 400 mm), preserving the static
    2-D object assumption of MFBD while retaining hundreds of high-fps turbulence realizations.

    Returns a list of 1-D `int64` frame index arrays, each spanning at most `max_duration_s` and
    containing at least `min_frames` frames.
    """
    t = np.asarray(timestamps_s, dtype=np.float64)
    if t.ndim != 1:
        raise ValueError(f'timestamps_s must be 1-D, got shape {t.shape}')
    if max_duration_s <= 0:
        raise ValueError(f'max_duration_s must be positive, got {max_duration_s}')
    if step_s <= 0:
        raise ValueError(f'step_s must be positive, got {step_s}')
    if min_frames < 1:
        raise ValueError(f'min_frames must be at least 1, got {min_frames}')

    n = int(t.size)
    if n < min_frames:
        return []
    if n >= 2 and np.any(np.diff(t) < 0):
        raise ValueError('timestamps_s must be non-decreasing')

    tol = 1e-9 * max(float(max_duration_s), 1.0)
    t_first = float(t[0])
    t_last = float(t[-1])

    if (t_last - t_first) <= float(max_duration_s) + tol:
        return [np.arange(n, dtype=np.int64)]

    windows: list[np.ndarray] = []
    seen_spans: set[tuple[int, int]] = set()

    k_step = 0
    while True:
        win_start = t_first + k_step * float(step_s)
        if win_start > t_last + tol:
            break
        lo = int(np.searchsorted(t, win_start - tol, side='left'))
        if lo >= n:
            break
        hi = int(np.searchsorted(t, win_start + float(max_duration_s) + tol, side='right'))
        if hi - lo >= min_frames and (lo, hi) not in seen_spans:
            seen_spans.add((lo, hi))
            windows.append(np.arange(lo, hi, dtype=np.int64))
        if hi >= n:
            break
        k_step += 1

    # Add a right-aligned tail window if trailing frames were not reached by the regular grid.
    if not windows or int(windows[-1][-1]) < n - 1:
        lo_tail = int(np.searchsorted(t, t_last - float(max_duration_s) - tol, side='left'))
        if n - lo_tail >= min_frames and (lo_tail, n) not in seen_spans:
            windows.append(np.arange(lo_tail, n, dtype=np.int64))

    return windows


def resolve_block_size(
    block_size: int | str,
    n_total: int,
    timestamps_s=None,
    fps: float | None = None,
) -> int:
    """Resolve `block_size` ('auto' or integer >= 1) for speckle-decorrelated block-FRC."""
    if isinstance(block_size, bool):
        raise ValueError(f'block_size must be an integer >= 1 or "auto", got {block_size!r}')
    if isinstance(block_size, str):
        key = block_size.strip().lower()
        if key == 'auto':
            b_sz = 25
            if timestamps_s is not None:
                t = np.asarray(timestamps_s, dtype=np.float64).ravel()
                t = t[np.isfinite(t)]
                if t.size >= 2:
                    diffs = np.diff(t)
                    if np.all(diffs >= 0.0):
                        dt_med = float(np.median(diffs))
                        b_sz = max(10, int(math.ceil(0.10 / dt_med - 1e-9))) if dt_med > 0.0 else 25
            elif fps is not None and math.isfinite(float(fps)) and float(fps) > 0.0:
                b_sz = max(10, int(math.ceil(0.10 * float(fps) - 1e-9)))
            return min(b_sz, max(1, int(n_total) // 2))
        try:
            val = int(key)
        except ValueError as exc:
            raise ValueError(f'block_size must be an integer >= 1 or "auto", got {block_size!r}') from exc
    elif isinstance(block_size, (int, np.integer)):
        val = int(block_size)
    else:
        raise ValueError(f'block_size must be an integer >= 1 or "auto", got {block_size!r}')
    if val < 1:
        raise ValueError(f'block_size must be >= 1, got {val}')
    return val


def block_interleaved_indices(n_frames: int, block_size: int = 25) -> tuple[np.ndarray, np.ndarray]:
    """Partition `0..n_frames-1` into two speckle-decorrelated block-interleaved halves (rule M1).

    At Huntsman frame rates (181-371 fps), adjacent frames (`0::2` vs `1::2`) share 0.72-0.91
    speckle correlation across the ~10 ms boiling time, biasing standard FRC high. Alternating
    blocks of `block_size=25` frames (67-81 ms >> 10 ms) decorrelates the two halves while still
    cancelling slow seeing drift over the burst.
    """
    n_frames = int(n_frames)
    block_size = int(block_size)
    if n_frames < 0:
        raise ValueError(f'n_frames must be non-negative, got {n_frames}')
    if block_size < 1:
        raise ValueError(f'block_size must be at least 1, got {block_size}')

    idx = np.arange(n_frames, dtype=np.int64)
    blocks = idx // block_size
    even_idx = idx[(blocks % 2) == 0]
    odd_idx = idx[(blocks % 2) == 1]
    return even_idx, odd_idx


def run_huntsman(
    source: str | Path,
    workdir: str | Path,
    telescope: Telescope | None = None,
    *,
    preset: str = 'huntsman-200mm',
    f_number: float = 2.8,
    run_prefix: str | None = None,
    max_frames: int | None = None,
    start_frame: int = 0,
    n_frames: int | None = None,
    crop_size: int | tuple[int, int] = 64,
    mode: str = 'star',
    sat_dilate: int = 0,
    saturation_adu: float | None = None,
    read_noise_e: float | None = None,
    bandpass: Any = None,
    wavelengths_nm: Any = None,
    n_wavelengths: int | str = 'auto',
    sed: str | float = 'solar',
    adr: str = 'auto',
    zenith_deg: float = 0.0,
    dispersion_deg: float = 0.0,
    pressure_hpa: float = 1006.0,
    temp_c: float = 20.0,
    oversample: int | str = 'auto',
    object_mode: str = 'positive',
    r0_mm: float | str | None = 'auto',
    r0_wavelength_nm: float = 500.0,
    lam_static: float = 0.4,
    lam_temporal: float = 0.0,
    fit_photometry: bool = False,
    floor_dn: float | None = None,
    target_cutoff_max_cyc_px: float | None = None,
    tv_weight: float = 0.0,
    fit_adr: bool = False,
    pupil_mode: str = 'mft',
    n_pupil: int = 64,
    marginal: bool = True,
    pad_target_border: bool = True,
    chromatic_defocus: float = 0.0,
    fit_chromatic_defocus: bool = False,
    secondary_defocus: float = 0.0,
    fit_secondary_defocus: bool = False,
    diffusion_sigma_px: Any = 0.0,
    coregister_bayer: bool = False,
    patch: int | None = None,
    stride: int | None = None,
    border: int | None = None,
    j_max: int = 21,
    n_outer: int = 10,
    cg_iter: int = 25,
    mu: float = 1e-3,
    target_aperture_mm: float | None = None,
    signal_threshold: float = 0.1,
    frc: bool = False,
    block_size: int | str = 'auto',
    device: str | None = None,
    plots: bool = True,
    tag: str = '',
    log=print,
) -> dict[str, Any]:
    """End-to-end Huntsman FITS / `.zip` preparation, super-resolved MFBD, and optional block-FRC."""
    from .deconvolve import deconvolve
    from .frc import compare_halves

    if frc and object_mode == 'point':
        raise ValueError(
            "frc=True cannot be used with object_mode='point' because a frozen delta-impulse prior "
            "fixes the spatial spectrum a priori; use object_mode='positive' or 'unconstrained' "
            "to measure empirical spatial-frequency recovery via FRC"
        )

    tel = telescope if telescope is not None else resolve_huntsman_preset(preset, f_number=f_number)
    wd = Path(workdir)
    prep_out = prepare_fits_run(
        source,
        wd,
        crop_size=crop_size,
        mode=mode,
        run_prefix=run_prefix,
        max_frames=max_frames,
        start_frame=start_frame,
        sat_dilate=sat_dilate,
        saturation_adu=saturation_adu,
        read_noise_e=read_noise_e,
    )
    crop_h, crop_w = prep_out['prep']['crop_size']
    min_dim = min(int(crop_h), int(crop_w))
    orig_patch = 64 if patch is None else int(patch)
    p_sz = min(orig_patch, min_dim)
    was_clamped = p_sz < orig_patch

    if border is None:
        b_sz = min(8, max(1 if p_sz < 16 else 2, p_sz // 8))
    elif was_clamped:
        b_sz = min(int(border), max(1, round(int(border) * p_sz / max(orig_patch, 1))))
    else:
        b_sz = int(border)
    b_sz = min(b_sz, max(0, (p_sz - 1) // 2))

    max_interior = max(1, p_sz - 2 * b_sz)
    if stride is None:
        s_sz = max(1, min(p_sz // 2, max_interior))
    elif was_clamped:
        s_sz = max(1, min(round(int(stride) * p_sz / max(orig_patch, 1)), max_interior))
    else:
        s_sz = int(stride)

    n_prep = int(prep_out['cropped_cube'].shape[0])
    n_tot = n_prep if n_frames is None else min(int(n_frames), n_prep)
    h_info = prep_out['prep'].get('huntsman', {})
    ts_raw = h_info.get('timestamps_s', prep_out.get('timestamps_s'))
    ts_sel = np.asarray(ts_raw, dtype=np.float64)[:n_tot] if ts_raw is not None else None
    resolved_bsize = resolve_block_size(block_size, n_tot, timestamps_s=ts_sel, fps=h_info.get('fps'))

    deconv_kw = dict(
        telescope=tel,
        wavelengths_nm=wavelengths_nm,
        bandpass=bandpass,
        n_wavelengths=n_wavelengths,
        sed=sed,
        adr=adr,
        zenith_deg=zenith_deg,
        dispersion_deg=dispersion_deg,
        pressure_hpa=pressure_hpa,
        temp_c=temp_c,
        n_frames=n_frames,
        tag=tag,
        patch=p_sz,
        stride=s_sz,
        border=b_sz,
        j_max=j_max,
        n_outer=n_outer,
        cg_iter=cg_iter,
        mu=mu,
        target_aperture_mm=target_aperture_mm,
        signal_threshold=signal_threshold,
        device=device,
        plots=plots,
        oversample=oversample,
        object_mode=object_mode,
        r0_mm=r0_mm,
        r0_wavelength_nm=r0_wavelength_nm,
        lam_static=lam_static,
        lam_temporal=lam_temporal,
        fit_photometry=fit_photometry,
        floor_dn=floor_dn,
        target_cutoff_max_cyc_px=target_cutoff_max_cyc_px,
        tv_weight=tv_weight,
        fit_adr=fit_adr,
        pupil_mode=pupil_mode,
        n_pupil=n_pupil,
        marginal=marginal,
        pad_target_border=pad_target_border,
        chromatic_defocus=chromatic_defocus,
        fit_chromatic_defocus=fit_chromatic_defocus,
        secondary_defocus=secondary_defocus,
        fit_secondary_defocus=fit_secondary_defocus,
        diffusion_sigma_px=diffusion_sigma_px,
        coregister_bayer=coregister_bayer,
        block_size=resolved_bsize,
        log=log,
    )
    summary = deconvolve(wd, half='all', **deconv_kw)
    if frc:
        for half_name in ('even', 'odd'):
            log(f'--- {half_name} frames (block_size={resolved_bsize}) ---')
            deconvolve(wd, half=half_name, **deconv_kw)
        frc_summary = compare_halves(
            wd / f'mfbd{tag}_even.npz',
            wd / f'mfbd{tag}_odd.npz',
            out_dir=wd,
            key='object',
            plot=plots,
            log=log,
        )
        summary['frc'] = frc_summary
    return summary


__all__ = [
    'ASI183_PIXEL_SIZE_UM',
    'ASI183NoiseModel',
    'FILTER_MAP',
    'FILTER_WAVELENGTH_NM',
    'FITSRun',
    'HUNTSMAN_PRESETS',
    'asi183_noise_model',
    'block_interleaved_indices',
    'detect_floor_clipping',
    'empirical_sky_variance',
    'estimate_sky_annulus',
    'huntsman_70mm',
    'huntsman_200mm',
    'huntsman_400mm',
    'infer_quantization_step',
    'is_fits_capture',
    'load_fits_run',
    'normalize_filter_name',
    'parse_sharpcap_settings',
    'prepare_fits_run',
    'resolve_block_size',
    'resolve_huntsman_preset',
    'run_huntsman',
    'saturation_mask',
    'sigma_cube',
    'split_aspect_windows',
    'track_and_crop_cube',
]
