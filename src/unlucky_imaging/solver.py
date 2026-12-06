"""Multi-frame blind deconvolution (MFBD) of one image patch.

Forward model
-------------
Each of the K frames of a small patch (typically 64x64 px, smaller than the isoplanatic patch, so
one point-spread function (PSF) per frame describes the whole patch) is modelled as

    frame_k(x) = sum_c  M_c(x) * [ alpha_k * B_s(o_c * psf_{k,c} * delta(x - d_k)) + b_{k,c} ](x) + noise

* o_c is the unknown object in colour channel c on an (s*N, s*N) sub-pixel grid (default s = 1):
  one channel for a monochrome camera, three (R, G, B) for a colour camera.
* B_s is the s x s detector pixel-boxcar average mapping the unaliased fine optical grid (s*N, s*N)
  to native (N, N) camera pixels when the optics are Nyquist-undersampled (cutoff D/lambda >= 0.5).
  Its exact Euclidean adjoint B_s^T carries a 1 / s^2 factor.
* M_c is the observation mask of channel c: all ones for a monochrome camera; for a colour camera
  the Bayer mask, 1 on the pixels that carry that colour filter and 0 elsewhere.
* psf_{k,c} is computed from a model of the telescope pupil: an annulus (aperture with central
  obstruction) carrying the wavefront phase of frame k, a sum of Zernike polynomials (Noll index
  j = 4 .. j_max: defocus, astigmatism, coma, ...). The wavefront is a physical optical path
  difference shared by all colours, so its phase in radians scales as lambda_ref / lambda_c.
* d_k is a per-frame sub-pixel image shift (dy, dx) in native pixels, fitted explicitly instead of
  the Zernike tip/tilt terms (j = 2, 3). When the object is free, the mean shift over frames is
  held at zero; in frozen `'point'` mode, mean shift is left free so off-centre stars never inject
  spurious coma.
* Optional per-frame throughput and sky offsets `(alpha_k, b_{k,c})` (`fit_photometry=True`, with
  `mean(alpha) == 1`), per-frame inverse-variance weights (`sigma_map`, `valid_mask`), left-censored
  Tobit sky-floor negative log-likelihood (`floor_dn`), Fourier-preconditioned positive ADMM
  (`object_mode='positive'`), and Cholesky-whitened Noll (1976) static + dynamic Kolmogorov
  wavefront priors (`r0_mm`) support undersampled daytime and satellite bursts.
"""
import math

import numpy as np
from scipy import ndimage
import torch

from .bandpass import normalize_bands
from .optics import (
    ARCSEC,
    Telescope,
    ciddor_refractivity,
    fit_r0_from_modes,
    noll_cholesky,
    noll_covariance,
    noll_to_nm,
    polychromatic_ideal_otf,
    zernike,
)


def select_device(device=None):
    """torch device: the one requested, else CUDA, then Apple-silicon MPS, then CPU."""
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def resolve_oversample(oversample: int | str, max_cutoff_cyc_px: float) -> int:
    """Resolve `oversample` ('auto' or integer >= 1) so fine-grid cutoff satisfies c / s < 0.48."""
    if isinstance(oversample, bool):
        raise ValueError(f'oversample must be an integer >= 1 or "auto", got {oversample!r}')
    if isinstance(oversample, str):
        key = oversample.strip().lower()
        if key == 'auto':
            c_max = float(max_cutoff_cyc_px)
            return 1 if c_max < 0.48 else int(math.floor(c_max / 0.48)) + 1
        try:
            s = int(key)
        except ValueError as exc:
            raise ValueError(f'oversample must be an integer >= 1 or "auto", got {oversample!r}') from exc
    elif isinstance(oversample, (int, np.integer)):
        s = int(oversample)
    else:
        raise ValueError(f'oversample must be an integer >= 1 or "auto", got {oversample!r}')
    if s < 1:
        raise ValueError(f'oversample must be >= 1, got {s}')
    return s


def _to_wls_f64(t: torch.Tensor) -> torch.Tensor:
    """Cast tensor to float64, moving MPS tensors to CPU first (MPS lacks Double)."""
    return t.cpu().to(torch.float64) if t.device.type == 'mps' else t.to(torch.float64)


def _to_dev_dtype(t: torch.Tensor, dtype: torch.dtype, dev: torch.device) -> torch.Tensor:
    """Convert tensor to `(dtype, dev)` safely across MPS (never casting Double/ComplexDouble on MPS)."""
    if dev.type == 'mps':
        if t.dtype != dtype:
            t = t.to(dtype=dtype)
        if t.device != dev:
            t = t.to(device=dev)
        return t
    if t.device != dev:
        t = t.to(device=dev)
    if t.dtype != dtype:
        t = t.to(dtype=dtype)
    return t


def _log_ndtr(z: torch.Tensor) -> torch.Tensor:
    """Differentiable log(Phi(z)) supporting CPU, CUDA (float32/float64), and Apple-silicon MPS."""
    if z.device.type != 'mps':
        return torch.special.log_ndtr(z)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    log_2pi_half = 0.5 * math.log(2.0 * math.pi)
    z_pos = torch.clamp(z, min=0.0)
    pos = torch.log1p(-0.5 * torch.erfc(z_pos * inv_sqrt2))
    z_mid = torch.clamp(z, min=-6.5, max=0.0)
    mid = torch.log(0.5 * torch.erfc(-z_mid * inv_sqrt2))
    z_lo = torch.clamp(z, max=-6.0)
    iz2 = 1.0 / (z_lo * z_lo)
    series = 1.0 - iz2 * (1.0 - iz2 * (3.0 - iz2 * (15.0 - 105.0 * iz2)))
    lo = -0.5 * z_lo * z_lo - log_2pi_half - torch.log(-z_lo) + torch.log1p(series - 1.0)
    return torch.where(z > 0.0, pos, torch.where(z > -6.5, mid, lo))


def _inv_mills_ratio(z: torch.Tensor) -> torch.Tensor:
    """Numerically stable inverse Mills ratio phi(z) / Phi(z) across all real z."""
    log_2pi_half = 0.5 * math.log(2.0 * math.pi)
    z_hi = torch.clamp(z, min=-10.0)
    exact = torch.exp(-0.5 * z_hi * z_hi - log_2pi_half - _log_ndtr(z_hi))
    inv_mz = -1.0 / torch.clamp(z, max=-1.0)
    asymp = -z + inv_mz * (1.0 - 2.0 * (inv_mz ** 2) * (1.0 - 5.0 * (inv_mz ** 2)))
    return torch.where(z >= -10.0, exact, asymp)


def _boxcar_mtf_sq_np(n_fine: int, s: int) -> np.ndarray:
    """Exact 2-D squared Dirichlet boxcar transfer function on the (Nf, Nf) fine FFT grid."""
    if s == 1:
        return np.ones((n_fine, n_fine), dtype=np.float64)
    f = np.fft.fftfreq(n_fine)
    d1 = np.ones_like(f, dtype=np.float64)
    nz = np.abs(f) > 1e-12
    d1[nz] = (np.sin(math.pi * s * f[nz]) / (s * np.sin(math.pi * f[nz]))) ** 2
    return d1[:, None] * d1[None, :]


def _grad_open_2d(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Open-boundary (Neumann) forward finite differences along (-2, -1), zero across outer edges."""
    dy = torch.zeros_like(v)
    dx = torch.zeros_like(v)
    dy[..., :-1, :] = v[..., 1:, :] - v[..., :-1, :]
    dx[..., :, :-1] = v[..., :, 1:] - v[..., :, :-1]
    return dy, dx


def _div_open_2d(vy: torch.Tensor, vx: torch.Tensor) -> torch.Tensor:
    """Exact positive-semidefinite Euclidean adjoint D_open^T(vy, vx) of `_grad_open_2d`."""
    adj = torch.zeros_like(vy)
    adj[..., :-1, :] -= vy[..., :-1, :]
    adj[..., 1:, :] += vy[..., :-1, :]
    adj[..., :, :-1] -= vx[..., :, :-1]
    adj[..., :, 1:] += vx[..., :, :-1]
    return adj


def _zero_mean_mode_seed(k: int, j: int, scale: float = 1e-3) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic non-vanishing `1e-3` rad RMS zero-mean dynamic seed `(k, j)` and unit static seed `(j,)`."""
    gen = torch.Generator(device='cpu')
    gen.manual_seed(20261206)
    signs = torch.where(torch.rand((k, j), generator=gen, dtype=torch.float32) >= 0.5, 1.0, -1.0)
    raw = signs * (0.75 + 0.5 * torch.rand((k, j), generator=gen, dtype=torch.float32))
    if k > 1:
        raw = raw - raw.mean(dim=0, keepdim=True)
        near_zero = raw.abs() < 0.25
        if bool(near_zero.any()):
            idx = torch.arange(k, dtype=torch.float32)[:, None] + torch.arange(j, dtype=torch.float32)[None, :]
            alt = torch.where((idx % 2) == 0, 1.0, -1.0)
            alt = alt - alt.mean(dim=0, keepdim=True)
            raw = torch.where(near_zero, alt, raw)
            raw = raw - raw.mean(dim=0, keepdim=True)
    rms = torch.sqrt(torch.clamp((raw ** 2).mean(dim=0, keepdim=True), min=1e-12))
    stat_signs = torch.where(torch.rand((j,), generator=gen, dtype=torch.float32) >= 0.5, 1.0, -1.0)
    return scale * (raw / rms), stat_signs


def _pack_alias_blocks(x_fine: torch.Tensor, s: int, n_nat: int, m_cfa: float) -> torch.Tensor:
    """Pack `(..., Nf, Nf)` Fourier array into Brillouin-zone alias blocks `(..., N_bz, B)`."""
    lead = x_fine.shape[:-2]
    L = len(lead)
    x_nat = x_fine.reshape(*lead, s, n_nat, s, n_nat)
    if m_cfa > 0.75 or (n_nat % 2 != 0):
        return x_nat.permute(*range(L), L + 1, L + 3, L, L + 2).reshape(*lead, n_nat * n_nat, s * s)
    half = n_nat // 2
    if m_cfa > 0.375:
        h0 = x_nat[..., :, :half, :, :]
        h1 = torch.roll(x_nat[..., :, half:, :, :], shifts=-half, dims=-1)
        stacked = torch.stack([h0, h1], dim=L)
        return stacked.permute(*range(L), L + 2, L + 4, L, L + 1, L + 3).reshape(
            *lead, half * n_nat, 2 * s * s
        )
    x_rb = x_fine.reshape(*lead, s, 2, half, s, 2, half)
    return x_rb.permute(*range(L), L + 2, L + 5, L, L + 1, L + 3, L + 4).reshape(
        *lead, half * half, 4 * s * s
    )


def estimate_initial_r0_500_mm(mean_img, telescope: Telescope, reference_wavelength_nm: float,
                               border: int = 0, object_mode: str = 'positive') -> float:
    """Initial 500 nm Fried parameter [mm] from interior stack seeing width (fallback 45.0 mm).

    In blind extended modes (`object_mode != 'point'`), uses the minimum of the half-maximum area
    width and the sharpest 10-90% limb-gradient width so resolved targets (satellites, moons, planets)
    never conflate target angular diameter with atmospheric seeing.
    """
    arr = mean_img.detach().cpu().numpy() if torch.is_tensor(mean_img) else np.asarray(mean_img)
    arr64 = np.asarray(arr, dtype=np.float64)
    if arr64.ndim == 3:
        arr64 = arr64.mean(axis=0)
    if arr64.ndim != 2 or arr64.size == 0:
        return 45.0
    b = int(border)
    if b > 0 and 2 * b < min(arr64.shape):
        mean_in = arr64[b:arr64.shape[0] - b, b:arr64.shape[1] - b]
    else:
        mean_in = arr64
    if mean_in.size == 0 or not np.all(np.isfinite(mean_in)):
        return 45.0
    bg = float(np.percentile(mean_in, 10.0))
    pos = np.maximum(mean_in - bg, 0.0)
    pk = float(pos.max())
    if not math.isfinite(pk) or pk <= 0.0:
        return 45.0
    n_half = int(np.sum(pos >= 0.5 * pk))
    fwhm_area_px = (
        2.0 * math.sqrt(n_half / math.pi)
        if (0 < n_half <= 0.25 * pos.size)
        else float('inf')
    )
    fwhm_limb_px = float('inf')
    if mean_in.shape[0] >= 3 and mean_in.shape[1] >= 3:
        gy = np.diff(pos, axis=0)
        gx = np.diff(pos, axis=1)
        gnorm = np.hypot(0.5 * (gy[:, :-1] + gy[:, 1:]), 0.5 * (gx[:-1, :] + gx[1:, :]))
        g_max = float(gnorm.max()) if gnorm.size > 0 else 0.0
        if math.isfinite(g_max) and g_max > 1e-12:
            above = pos[pos >= 0.5 * pk]
            p_hi = float(np.percentile(above, 90.0)) if above.size > 0 else pk
            coeff = 1.428 if object_mode == 'point' else 1.05
            fwhm_limb_px = coeff * p_hi / g_max
    if object_mode == 'point' and math.isfinite(fwhm_area_px):
        fwhm_px = fwhm_area_px
    else:
        fwhm_px = min(fwhm_area_px, fwhm_limb_px)
    if not math.isfinite(fwhm_px) or fwhm_px <= 0.0:
        return 45.0
    lam_ref_nm = float(reference_wavelength_nm)
    fwhm_meas_rad = fwhm_px * telescope.pixel_scale_arcsec * ARCSEC
    lam_ref_m = lam_ref_nm * 1e-9
    fwhm_airy_rad = 1.028 * lam_ref_m / (telescope.aperture_mm * 1e-3)
    fwhm_see_rad = math.sqrt(max(fwhm_meas_rad ** 2 - fwhm_airy_rad ** 2, (0.25 * ARCSEC) ** 2))
    r0_ref_mm = 1e3 * 0.98 * lam_ref_m / fwhm_see_rad
    r0_500_mm = r0_ref_mm * ((500.0 / lam_ref_nm) ** 1.2)
    if not math.isfinite(r0_500_mm) or r0_500_mm <= 0.0:
        return 45.0
    return float(np.clip(r0_500_mm, 20.0, 120.0))


def estimate_shifts(frames, ref):
    """Sub-pixel shifts of frames (K, H, W) relative to ref (H, W), torch tensors.

    FFT cross-correlation of Hann-windowed, mean-subtracted images, refined by a parabola through
    the correlation peak and its neighbours. Returns (K, 2) float32 shifts (dy, dx) such that each
    frame is approximately ref shifted by +(dy, dx).
    """
    h, w = ref.shape[-2:]
    win = (torch.hann_window(h, periodic=False, device=frames.device)[:, None]
           * torch.hann_window(w, periodic=False, device=frames.device)[None, :])
    F = torch.fft.fft2((frames - frames.mean(dim=(-2, -1), keepdim=True)) * win)
    R = torch.fft.fft2((ref - ref.mean()) * win)
    xc = torch.fft.ifft2(F * torch.conj(R)).real  # peaks at +d
    k = torch.arange(xc.shape[0], device=xc.device)
    flat = xc.reshape(xc.shape[0], -1).argmax(dim=1)
    py, px = flat // w, flat % w

    def at(dy, dx):
        return xc[k, (py + dy) % h, (px + dx) % w]

    c0 = at(0, 0)
    ym, yp, xm, xp = at(-1, 0), at(1, 0), at(0, -1), at(0, 1)
    sy = 0.5 * (ym - yp) / (ym - 2 * c0 + yp + 1e-12)
    sx = 0.5 * (xm - xp) / (xm - 2 * c0 + xp + 1e-12)
    yy = py.float() + sy
    xx = px.float() + sx
    yy = torch.where(yy > h / 2, yy - h, yy)  # wrap to (-h/2, h/2]
    xx = torch.where(xx > w / 2, xx - w, xx)
    return torch.stack([yy, xx], dim=1).float()


class PatchMFBD:
    """Joint MFBD of one square patch, for monochrome or raw colour (Bayer) frames.

    Supports native-grid (`oversample=1, object_mode='unconstrained'`) planetary MFBD with empirical
    signal-power Bayesian regularization, fine-grid sub-pixel super-resolution (`oversample > 1`
    or `'auto'`), Fourier-preconditioned non-negative ADMM (`object_mode='positive'`), frozen
    sub-pixel point-source wavefront/ADR calibration (`object_mode='point'`), per-frame photometry
    and saturation masking (`sigma_map`, `valid_mask`, `fit_photometry`), left-censored Tobit floor
    likelihoods (`floor_dn`), and Cholesky-whitened Noll (1976) static + dynamic priors (`r0_mm`).
    """

    def __init__(self, frames, masks, telescope: Telescope, wavelengths_nm=None, gain=1.0, read_variance=1.0,
                 j_max=15, border=8, target_aperture_mm=None, reference_wavelength_nm=None,
                 device=None, chunk=200, bands=None, adr_vec=None, pressure_hpa=1006.0, temp_c=20.0,
                 oversample: int | str = 1, object_mode: str = 'unconstrained',
                 sigma_map=None, valid_mask=None, sat_dilate: int = 0,
                 fit_photometry: bool = False, floor_dn: float | None = None, floor_tol: float = 1e-5,
                 r0_mm: float | str | None = None, r0_wavelength_nm: float = 500.0,
                 lam_static: float = 0.4, lam_temporal: float = 0.0,
                 target_cutoff_max_cyc_px: float | None = None, fit_adr: bool = False,
                 pupil_mode: str = 'fft', n_pupil: int = 64, marginal: bool = False,
                 chromatic_defocus: float = 0.0, fit_chromatic_defocus: bool = False,
                 secondary_defocus: float = 0.0, fit_secondary_defocus: bool = False,
                 diffusion_sigma_px=0.0, coregister_bayer: bool = False):
        self.device = select_device(device)
        dev = self.device
        self.data = torch.as_tensor(np.asarray(frames, np.float32) if not torch.is_tensor(frames) else frames,
                                    dtype=torch.float32).to(dev)
        self.K, self.N, n2 = self.data.shape
        N = self.N
        if n2 != N:
            raise ValueError('patches must be square')
        border = int(border)
        if border < 0 or 2 * border >= N:
            raise ValueError(f'border must satisfy 0 <= 2 * border < N ({N}), got {border}')
        self.border = border

        if object_mode not in ('unconstrained', 'positive', 'point'):
            raise ValueError(
                f"object_mode must be 'unconstrained', 'positive', or 'point', got {object_mode!r}"
            )
        self.object_mode = object_mode

        if not isinstance(pupil_mode, str) or pupil_mode.strip().lower() not in ('fft', 'mft', 'auto'):
            raise ValueError(f"pupil_mode must be 'fft', 'mft', or 'auto', got {pupil_mode!r}")
        pm_req = pupil_mode.strip().lower()
        if isinstance(n_pupil, bool) or not isinstance(n_pupil, (int, np.integer)) or int(n_pupil) < 16:
            raise ValueError(f'n_pupil must be an integer >= 16, got {n_pupil!r}')
        self.pupil_mode_requested = pm_req
        self.n_pupil = int(n_pupil)

        self.masks = torch.as_tensor(np.asarray(masks, np.float32), dtype=torch.float32).to(dev)
        self.C = self.masks.shape[0]
        self.bands = normalize_bands(wavelengths_nm=wavelengths_nm, bands=bands, n_channels=self.C)
        self.wavelengths = np.array([b.effective_wavelength_nm for b in self.bands], dtype=float)
        self.M = max(len(b.wavelengths_nm) for b in self.bands)
        self.chunk = int(chunk)
        self.telescope = telescope
        self.pressure_hpa = float(pressure_hpa)
        self.temp_c = float(temp_c)

        self.fit_adr = bool(fit_adr)
        if self.fit_adr and self.object_mode != 'point':
            raise ValueError(
                "fit_adr=True requires object_mode='point'; in blind modes ('unconstrained' or "
                "'positive'), chromatic object structure is degenerate with intra-band dispersion"
            )
        if self.fit_adr and self.M <= 1:
            raise ValueError('fit_adr=True requires polychromatic bands with M >= 2 sub-wavelengths')

        if isinstance(chromatic_defocus, bool):
            raise ValueError(f'chromatic_defocus must be a finite float, got {chromatic_defocus!r}')
        c_chr = float(chromatic_defocus)
        if not math.isfinite(c_chr):
            raise ValueError(f'chromatic_defocus must be finite, got {chromatic_defocus!r}')
        self.chromatic_defocus: float = c_chr
        self.fit_chromatic_defocus = bool(fit_chromatic_defocus)
        if self.fit_chromatic_defocus and self.object_mode != 'point':
            raise ValueError(
                "fit_chromatic_defocus=True requires object_mode='point'; in blind modes "
                "('unconstrained' or 'positive'), chromatic object structure is degenerate with "
                'primary axial chromatic defocus'
            )
        if self.fit_chromatic_defocus and self.M <= 1:
            raise ValueError('fit_chromatic_defocus=True requires polychromatic bands with M >= 2 sub-wavelengths')

        if isinstance(secondary_defocus, bool):
            raise ValueError(f'secondary_defocus must be a finite float, got {secondary_defocus!r}')
        c_sec = float(secondary_defocus)
        if not math.isfinite(c_sec):
            raise ValueError(f'secondary_defocus must be finite, got {secondary_defocus!r}')
        self.secondary_defocus: float = c_sec
        self.fit_secondary_defocus = bool(fit_secondary_defocus)
        if self.fit_secondary_defocus and self.object_mode != 'point':
            raise ValueError(
                "fit_secondary_defocus=True requires object_mode='point'; in blind modes "
                "('unconstrained' or 'positive'), chromatic object structure is degenerate with "
                'folded quadratic secondary spectrum'
            )
        n_distinct_wl = len({round(float(w), 6) for b in self.bands for w in b.wavelengths_nm})
        if self.fit_secondary_defocus and n_distinct_wl < 3:
            raise ValueError('fit_secondary_defocus=True requires at least M >= 3 distinct wavelengths')

        if isinstance(diffusion_sigma_px, bool):
            raise ValueError(
                f'diffusion_sigma_px must be a finite non-negative float or sequence, got {diffusion_sigma_px!r}'
            )
        diff_arr = np.asarray(diffusion_sigma_px, dtype=np.float64)
        if diff_arr.ndim == 0:
            diff_c = np.full((self.C,), float(diff_arr), dtype=np.float64)
        elif diff_arr.ndim == 1 and diff_arr.size in (1, self.C):
            diff_c = np.broadcast_to(diff_arr, (self.C,)).astype(np.float64, copy=True)
        else:
            raise ValueError(
                f'diffusion_sigma_px must be a scalar or sequence of length {self.C}, got shape {diff_arr.shape}'
            )
        if not np.all(np.isfinite(diff_c)) or np.any(diff_c < 0.0):
            raise ValueError(f'diffusion_sigma_px must be finite and >= 0, got {diffusion_sigma_px!r}')
        self.diffusion_sigma_px = tuple(float(x) for x in diff_c)
        self._diffusion_sigma_np = diff_c
        self._has_diffusion = bool(np.any(diff_c > 0.0))
        self.coregister_bayer = bool(coregister_bayer)
        self.marginal = bool(marginal) and (self.object_mode != 'point')
        self._last_mu = 1e-3
        self._last_p = 4.0
        self._last_tv_weight = 0.0

        if adr_vec is not None:
            av = np.asarray(adr_vec, dtype=np.float64).ravel()
            if av.size != 2 or not np.all(np.isfinite(av)):
                raise ValueError('adr_vec must be a finite 2-element sequence (kappa_y, kappa_x)')
            self.adr_vec = (float(av[0]), float(av[1]))
        elif self.fit_adr:
            self.adr_vec = (0.0, 0.0)
        else:
            self.adr_vec = None

        cut_pairs = [telescope.band_cutoff(b) for b in self.bands]
        cut = [c_e for c_e, _ in cut_pairs]
        cut_max = [c_m for _, c_m in cut_pairs]
        s = resolve_oversample(oversample, max(cut_max))
        if max(cut_max) / s >= 1.0:
            raise ValueError(
                f'diffraction cutoff {max(cut_max):.2f} cycles/px >= {s}.0 (fine-grid '
                f'{max(cut_max) / s:.2f} >= 1): the pixel scale is too coarse for this aperture, '
                'wavelength and oversample factor (pass oversample="auto" or increase oversample)'
            )
        self.oversample = s
        self.s = s
        self.Nf = s * N
        Nf = self.Nf
        self.cutoff = cut
        self.cutoff_max = cut_max
        min_rc = min(0.5 * telescope.cutoff(lam_q) * N for b in self.bands for lam_q in b.wavelengths_nm)
        self.pupil_mode = ('mft' if (s > 1 or min_rc < 24.0) else 'fft') if pm_req == 'auto' else pm_req

        sat_dilate = int(sat_dilate)
        if sat_dilate < 0:
            raise ValueError(f'sat_dilate must be non-negative, got {sat_dilate}')
        self.sat_dilate = sat_dilate

        if floor_dn is not None:
            f_tol = float(floor_tol)
            if not math.isfinite(f_tol) or f_tol < 0.0:
                raise ValueError('floor_tol must be finite and >= 0')
            f_raw = (floor_dn.detach().cpu().numpy()
                     if torch.is_tensor(floor_dn) else np.asarray(floor_dn, dtype=np.float64))
            if not np.all(np.isfinite(f_raw)):
                raise ValueError('floor_dn must contain finite values')
            if f_raw.ndim == 0:
                f_scalar = float(f_raw)
                self._floor_np: np.ndarray | None = np.full((self.K,), f_scalar, dtype=np.float64)
                self._floor_t: torch.Tensor | None = torch.full((self.K,), f_scalar, dtype=torch.float32, device=dev)
                self.floor_dn: float | torch.Tensor | None = f_scalar
            elif f_raw.ndim == 1 and f_raw.shape == (self.K,):
                self._floor_np = f_raw.astype(np.float64, copy=True)
                self._floor_t = torch.as_tensor(self._floor_np, dtype=torch.float32, device=dev)
                self.floor_dn = self._floor_t
            else:
                raise ValueError(f'floor_dn must be a scalar or shape ({self.K},), got {f_raw.shape}')
            self.floor_tol = f_tol
        else:
            self._floor_np = None
            self._floor_t = None
            self.floor_dn = None
            self.floor_tol = float(floor_tol)

        # Inverse-variance weights on observed interior pixels
        interior = torch.zeros(N, N, dtype=torch.float32, device=dev)
        interior[border:N - border, border:N - border] = 1.0
        if sigma_map is None and valid_mask is None and self.floor_dn is None:
            gain_t = torch.as_tensor(np.broadcast_to(np.asarray(gain, np.float32), (self.C,)).copy(), device=dev)
            rvar_t = torch.as_tensor(np.broadcast_to(np.asarray(read_variance, np.float32), (self.C,)).copy(), device=dev)
            mean = self.data.mean(0)
            var0 = gain_t[:, None, None] * torch.clamp(mean, min=0.0)[None] + rvar_t[:, None, None]
            self.W = self.masks * interior / var0  # (C, N, N)
            self.n_obs = float((self.masks * interior).sum()) * self.K
            self.obs_mask = None
            self.sigma = None
        else:
            if valid_mask is not None:
                vm_np = (valid_mask.detach().cpu().numpy().astype(bool)
                         if torch.is_tensor(valid_mask) else np.asarray(valid_mask, dtype=bool))
                if sat_dilate > 0:
                    inv = ~vm_np
                    st3 = np.ones((3, 3), dtype=bool)
                    if inv.ndim == 2:
                        inv = ndimage.binary_dilation(inv, structure=st3, iterations=sat_dilate)
                    elif inv.ndim == 3:
                        inv = np.stack([ndimage.binary_dilation(inv[i], structure=st3, iterations=sat_dilate)
                                        for i in range(inv.shape[0])])
                    elif inv.ndim == 4:
                        inv = np.stack([
                            np.stack([ndimage.binary_dilation(inv[i, c], structure=st3, iterations=sat_dilate)
                                      for c in range(inv.shape[1])])
                            for i in range(inv.shape[0])
                        ])
                    else:
                        raise ValueError(f'valid_mask must be 2-D, 3-D or 4-D, got {vm_np.shape}')
                    vm_np = ~inv
                vm_t = torch.as_tensor(vm_np, dtype=torch.float32, device=dev)
                if vm_t.shape == (N, N):
                    vm_t = vm_t[None, None]
                elif vm_t.shape == (self.K, N, N):
                    vm_t = vm_t[:, None]
                elif vm_t.shape == (self.C, N, N):
                    vm_t = vm_t[None]
                elif vm_t.shape != (self.K, self.C, N, N):
                    raise ValueError(f'valid_mask shape {tuple(vm_np.shape)} incompatible with {(self.K, self.C, N, N)}')
                obs_mask = (vm_t * self.masks[None] * interior[None, None]).expand(self.K, self.C, N, N).clone()
            else:
                obs_mask = (self.masks[None] * interior[None, None]).expand(self.K, self.C, N, N).clone()

            if sigma_map is not None:
                sig_in = (_to_dev_dtype(sigma_map.detach(), torch.float32, dev)
                          if torch.is_tensor(sigma_map)
                          else torch.as_tensor(np.asarray(sigma_map, np.float32), dtype=torch.float32, device=dev))
                if not torch.isfinite(sig_in).all() or float(sig_in.min()) <= 0.0:
                    raise ValueError('sigma_map must contain finite strictly positive values')
                if sig_in.shape == (N, N):
                    sig_t = sig_in[None, None].expand(self.K, self.C, N, N).clone()
                elif sig_in.shape == (self.C, N, N):
                    sig_t = sig_in[None].expand(self.K, self.C, N, N).clone()
                elif sig_in.shape == (self.K, N, N):
                    sig_t = sig_in[:, None].expand(self.K, self.C, N, N).clone()
                elif sig_in.shape == (self.K, self.C, N, N):
                    sig_t = sig_in.clone()
                else:
                    raise ValueError(f'sigma_map shape {tuple(sig_in.shape)} incompatible with {(self.K, self.C, N, N)}')
                var_full = sig_t ** 2
            else:
                gain_t = torch.as_tensor(np.broadcast_to(np.asarray(gain, np.float32), (self.C,)).copy(), device=dev)
                rvar_t = torch.as_tensor(np.broadcast_to(np.asarray(read_variance, np.float32), (self.C,)).copy(), device=dev)
                mean = self.data.mean(0)
                var0 = gain_t[:, None, None] * torch.clamp(mean, min=0.0)[None] + rvar_t[:, None, None]
                var_full = var0[None].expand(self.K, self.C, N, N).clone()
                sig_t = torch.sqrt(torch.clamp(var_full, min=1e-30))

            self.obs_mask = obs_mask
            self.sigma = sig_t
            self.W = obs_mask / torch.clamp(var_full, min=1e-30)
            self.n_obs = max(float(obs_mask.sum()), 1.0)

        # Frequency grids on (Nf, Nf): self.fy, self.fx in cycles per fine pixel; fr_nat in cycles per native pixel
        f_fine = torch.fft.fftfreq(Nf, dtype=torch.float32, device=dev)
        fy0, fx0 = f_fine[:, None].expand(Nf, Nf), f_fine[None, :].expand(Nf, Nf)
        fr_fine = torch.sqrt(fy0 ** 2 + fx0 ** 2)
        fr_nat = fr_fine if s == 1 else (fr_fine * s)
        self.rho = torch.stack([fr_nat / c for c in cut])

        t_scale = 1.0 if target_aperture_mm is None else float(target_aperture_mm) / telescope.aperture_mm
        if target_cutoff_max_cyc_px is not None:
            t_cap = float(target_cutoff_max_cyc_px)
            if not math.isfinite(t_cap) or t_cap <= 0.0:
                raise ValueError(f'target_cutoff_max_cyc_px must be finite and > 0, got {target_cutoff_max_cyc_px!r}')
            self.target_cutoff_max_cyc_px: float | None = t_cap
            self.target_otf = torch.stack([
                polychromatic_ideal_otf(fr_nat, telescope, b, scale=min(t_scale, t_cap / c_m))
                for b, c_m in zip(self.bands, cut_max)
            ])
        else:
            self.target_cutoff_max_cyc_px = None
            self.target_otf = torch.stack([polychromatic_ideal_otf(fr_nat, telescope, b, scale=t_scale) for b in self.bands])

        self.mbox_sq = torch.as_tensor(_boxcar_mtf_sq_np(Nf, s), dtype=torch.float32, device=dev)

        # Pupil, Zernike basis, quadrature weights, phase scaling and intra-band Ciddor ADR offsets
        self.js = list(range(4, int(j_max) + 1))
        self.radial_orders = np.array([noll_to_nm(j)[0] for j in self.js], dtype=int)
        if self.js:
            c_diag = np.diag(noll_covariance(self.js, d_over_r0=1.0))
            w_l2_np = c_diag[0] / c_diag
        else:
            w_l2_np = np.zeros(0, dtype=np.float64)
        self._mode_l2_weights = torch.as_tensor(w_l2_np, dtype=torch.float32, device=dev)
        self._last_lam_modes = 1e-2
        lam_ref = float(np.median(self.wavelengths)) if reference_wavelength_nm is None else float(reference_wavelength_nm)
        self.reference_wavelength_nm = lam_ref

        w_np = np.zeros((self.C, self.M), dtype=np.float64)
        ps_np = np.zeros((self.C, self.M), dtype=np.float64)
        dn_np = np.zeros((self.C, self.M), dtype=np.float64)
        px_rad = telescope.pixel_scale_arcsec * ARCSEC
        n_bar_green = None
        if self.coregister_bayer and self.C == 3:
            b_g = self.bands[1]
            n_vals_g = ciddor_refractivity(b_g.wavelengths_nm, pressure_hpa=self.pressure_hpa, temp_c=self.temp_c)
            n_bar_green = float(np.sum(np.asarray(b_g.weights, dtype=np.float64) * n_vals_g))
        for c, b in enumerate(self.bands):
            n_vals = ciddor_refractivity(b.wavelengths_nm, pressure_hpa=self.pressure_hpa, temp_c=self.temp_c)
            n_bar = n_bar_green if n_bar_green is not None else float(
                np.sum(np.asarray(b.weights, dtype=np.float64) * n_vals)
            )
            for q, (lam_q, w_q) in enumerate(zip(b.wavelengths_nm, b.weights)):
                w_np[c, q] = w_q
                ps_np[c, q] = lam_ref / lam_q
                dn_np[c, q] = (n_vals[q] - n_bar) / px_rad
        self._band_weights_np = w_np
        self._phase_scale_np = ps_np
        self._delta_n_rad_to_px_np = dn_np
        self._dtype_cache = {}

        if self.pupil_mode == 'mft':
            (self.uy, self.ux, self.fy, self.fx, self.pupil, self.basis, _, _, _,
             self.band_weights, self.phase_scale, self.delta_n_rad_to_px) = self._build_mft_tensors(torch.float32, dev)
        else:
            (self.uy, self.ux, self.fy, self.fx, self.pupil, self.basis,
             self.band_weights, self.phase_scale, self.delta_n_rad_to_px) = self._build_optics_tensors(torch.float32, dev)

        # Optional Cholesky-whitened Noll (1976) + static/dynamic wavefront model (M2) + Empirical-Bayes r0='auto'
        self.lam_static = float(lam_static)
        self.lam_temporal = float(lam_temporal)
        r0_wl = float(r0_wavelength_nm)
        if not math.isfinite(r0_wl) or r0_wl <= 0.0:
            raise ValueError(f'r0_wavelength_nm must be finite and > 0, got {r0_wavelength_nm!r}')
        self.r0_wavelength_nm = r0_wl
        self.auto_r0 = False
        self.auto_r0_updated = False
        if isinstance(r0_mm, bool):
            raise ValueError(f'r0_mm must be a positive float, "auto", or None, got {r0_mm!r}')
        if isinstance(r0_mm, str):
            r0_key = r0_mm.strip().lower()
            if r0_key == 'auto':
                self.auto_r0 = True
                r0_init_500 = self._estimate_initial_r0_500_mm()
                r0_init = r0_init_500 * ((self.r0_wavelength_nm / 500.0) ** 1.2)
            else:
                try:
                    r0_init = float(r0_key)
                except ValueError as exc:
                    raise ValueError(f'r0_mm must be a positive float, "auto", or None, got {r0_mm!r}') from exc
            self._set_r0_mm(r0_init)
            self.z_dynamic = torch.zeros(self.K, len(self.js), dtype=torch.float32, device=dev)
        elif r0_mm is not None:
            self._set_r0_mm(float(r0_mm))
            self.z_dynamic = torch.zeros(self.K, len(self.js), dtype=torch.float32, device=dev)
        else:
            self.r0_mm: float | None = None
            self.r0_ref_mm: float | None = None
            self.d_over_r0: float | None = None
            self._L_noll_np = None
            self.L_noll = None
            self.L_noll_inv = None
            self.z_dynamic = None

        self.modes_static = torch.zeros(len(self.js), dtype=torch.float32, device=dev)
        self.modes_dynamic = torch.zeros(self.K, len(self.js), dtype=torch.float32, device=dev)
        self.modes = torch.zeros(self.K, len(self.js), dtype=torch.float32, device=dev)  # radians rms at lam_ref
        self.shifts = torch.zeros(self.K, 2, dtype=torch.float32, device=dev)             # native px
        self._ever_fitted_modes = False
        self._active_mode_mask = np.ones(len(self.js), dtype=bool)

        # Per-frame throughput alpha_k and sky offset b_{k,c}
        self.fit_photometry = bool(fit_photometry)
        self.alpha = torch.ones(self.K, dtype=torch.float32, device=dev)
        self.b = (torch.zeros(self.K, dtype=torch.float32, device=dev)
                  if self.C == 1 else torch.zeros(self.K, self.C, dtype=torch.float32, device=dev))
        self._point_template: torch.Tensor | None = None
        self.point_yx: tuple[float, float] | None = None
        self.obj = self.initial_object()
        self._obj_power = self._estimate_object_power()

    def _set_r0_mm(self, r0_val: float):
        """Set `r0_mm` (at `r0_wavelength_nm`) and rebuild Cholesky Noll factors in-place."""
        val = float(r0_val)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f'r0_mm must be finite and > 0, got {r0_val!r}')
        r0_ref_mm = val * ((self.reference_wavelength_nm / self.r0_wavelength_nm) ** 1.2)
        self.r0_mm = val
        self.r0_ref_mm = r0_ref_mm
        self.d_over_r0 = self.telescope.aperture_mm / r0_ref_mm
        if self.js:
            self._L_noll_np = noll_cholesky(self.js, d_over_r0=self.d_over_r0, dtype=np.float64)
            L_inv_np = np.linalg.solve(self._L_noll_np, np.eye(len(self.js), dtype=np.float64))
            self.L_noll = torch.as_tensor(self._L_noll_np, dtype=torch.float32, device=self.device)
            self.L_noll_inv = torch.as_tensor(L_inv_np, dtype=torch.float32, device=self.device)
        else:
            self._L_noll_np = np.zeros((0, 0), dtype=np.float64)
            self.L_noll = torch.zeros((0, 0), dtype=torch.float32, device=self.device)
            self.L_noll_inv = torch.zeros((0, 0), dtype=torch.float32, device=self.device)

    def _estimate_initial_r0_500_mm(self) -> float:
        """Initial 500 nm Fried parameter [mm] estimated from interior seeing/limb width (fallback 45.0 mm)."""
        with torch.no_grad():
            mean_2d = self._native_gap_filled_mean().mean(0).detach().cpu().numpy()
        return estimate_initial_r0_500_mm(
            mean_2d, self.telescope, self.reference_wavelength_nm,
            border=self.border, object_mode=self.object_mode,
        )

    def _build_optics_tensors(self, rdtype: torch.dtype, dev: torch.device):
        key = (rdtype, dev)
        if key in self._dtype_cache:
            return self._dtype_cache[key]
        Nf = self.Nf
        N = self.N
        f = torch.fft.fftfreq(Nf, dtype=rdtype, device=dev)
        fy, fx = f[:, None].expand(Nf, Nf), f[None, :].expand(Nf, Nf)
        u = f * Nf
        uy, ux = u[:, None].expand(Nf, Nf), u[None, :].expand(Nf, Nf)
        eps = self.telescope.obstruction_mm / self.telescope.aperture_mm
        sub = (torch.arange(4, dtype=rdtype, device=dev) + 0.5) / 4 - 0.5
        pupils_c, bases_c = [], []
        for c, b in enumerate(self.bands):
            pupils_q, bases_q = [], []
            for q in range(self.M):
                if q < len(b.wavelengths_nm):
                    lam_q = b.wavelengths_nm[q]
                    # Physical pupil radius in FFT bins is 0.5 * (cutoff(lam_q) / s) * (s * N) = 0.5 * cutoff * N
                    rc = 0.5 * self.telescope.cutoff(lam_q) * N
                    cover = torch.zeros(Nf, Nf, dtype=rdtype, device=dev)
                    for sy in sub:  # 4x4 sub-pixel sampling gives an anti-aliased pupil edge
                        for sx in sub:
                            r = torch.sqrt((uy + sy) ** 2 + (ux + sx) ** 2) / rc
                            cover += ((r <= 1.0) & (r >= eps)).to(rdtype)
                    pupils_q.append(cover / 16.0)
                    r = torch.sqrt(uy ** 2 + ux ** 2) / rc
                    th = torch.atan2(uy, ux)
                    inside = (cover > 0).to(rdtype)
                    bases_q.append(
                        torch.stack([zernike(j, torch.clamp(r, max=1.0), th) * inside for j in self.js])
                        if self.js else torch.zeros(0, Nf, Nf, dtype=rdtype, device=dev)
                    )
                else:
                    pupils_q.append(torch.zeros(Nf, Nf, dtype=rdtype, device=dev))
                    bases_q.append(torch.zeros(len(self.js), Nf, Nf, dtype=rdtype, device=dev))
            pupils_c.append(torch.stack(pupils_q))
            bases_c.append(torch.stack(bases_q))
        pupil = torch.stack(pupils_c)  # (C, M, Nf, Nf)
        basis = torch.stack(bases_c)   # (C, M, J, Nf, Nf)
        w_mat = torch.as_tensor(self._band_weights_np, dtype=rdtype, device=dev)
        p_scale = torch.as_tensor(self._phase_scale_np, dtype=rdtype, device=dev)
        dn_mat = torch.as_tensor(self._delta_n_rad_to_px_np, dtype=rdtype, device=dev)
        res = (uy, ux, fy, fx, pupil, basis, w_mat, p_scale, dn_mat)
        self._dtype_cache[key] = res
        return res

    def _get_fft_z4(self, rdtype: torch.dtype, dev: torch.device) -> torch.Tensor:
        """Fallback `(C, M, Nf, Nf)` Zernike Z4 basis on FFT grid when `j_max < 4`."""
        key = ('fft_z4', rdtype, dev)
        if key in self._dtype_cache:
            return self._dtype_cache[key]
        uy, ux, _, _, pupil, *_ = self._build_optics_tensors(rdtype, dev)
        z4_c = []
        for c, b in enumerate(self.bands):
            z4_q = []
            for q in range(self.M):
                if q < len(b.wavelengths_nm):
                    rc = 0.5 * self.telescope.cutoff(b.wavelengths_nm[q]) * self.N
                    r = torch.sqrt(uy ** 2 + ux ** 2) / rc
                    th = torch.atan2(uy, ux)
                    inside = (pupil[c, q] > 0).to(rdtype)
                    z4_q.append(zernike(4, torch.clamp(r, max=1.0), th) * inside)
                else:
                    z4_q.append(torch.zeros(self.Nf, self.Nf, dtype=rdtype, device=dev))
            z4_c.append(torch.stack(z4_q))
        res = torch.stack(z4_c)
        self._dtype_cache[key] = res
        return res

    def _build_mft_tensors(self, rdtype: torch.dtype, dev: torch.device):
        """Soummer et al. (2007) separable Matrix Fourier Transform tensors on a fixed unit-disk pupil."""
        key = ('mft', rdtype, dev)
        if key in self._dtype_cache:
            return self._dtype_cache[key]
        Nf = self.Nf
        N = self.N
        N_pup = self.n_pupil
        cdtype = torch.complex64 if rdtype == torch.float32 else torch.complex128
        f = torch.fft.fftfreq(Nf, dtype=rdtype, device=dev)
        fy, fx = f[:, None].expand(Nf, Nf), f[None, :].expand(Nf, Nf)
        m_bins = f * Nf
        xi = (torch.arange(N_pup, dtype=rdtype, device=dev) + 0.5) / (0.5 * N_pup) - 1.0
        uy_p, ux_p = xi[:, None].expand(N_pup, N_pup), xi[None, :].expand(N_pup, N_pup)
        eps = self.telescope.obstruction_mm / self.telescope.aperture_mm
        sub = ((torch.arange(4, dtype=rdtype, device=dev) + 0.5) / 4.0 - 0.5) * (2.0 / N_pup)
        cover = torch.zeros(N_pup, N_pup, dtype=rdtype, device=dev)
        for sy in sub:
            for sx in sub:
                rr = torch.sqrt((uy_p + sy) ** 2 + (ux_p + sx) ** 2)
                cover += ((rr <= 1.0) & (rr >= eps)).to(rdtype)
        pupil_0 = cover / 16.0
        r_p = torch.sqrt(uy_p ** 2 + ux_p ** 2)
        th_p = torch.atan2(uy_p, ux_p)
        inside_p = (cover > 0).to(rdtype)
        if self.js:
            basis_0 = torch.stack([zernike(j, torch.clamp(r_p, max=1.0), th_p) * inside_p for j in self.js])
        else:
            basis_0 = torch.zeros((0, N_pup, N_pup), dtype=rdtype, device=dev)
        z4_0 = zernike(4, torch.clamp(r_p, max=1.0), th_p) * inside_p

        F_1d = torch.zeros((self.C, self.M, N_pup, Nf), dtype=cdtype, device=dev)
        rc_mat = torch.zeros((self.C, self.M), dtype=rdtype, device=dev)
        for c, b in enumerate(self.bands):
            for q, lam_q in enumerate(b.wavelengths_nm):
                rc = 0.5 * self.telescope.cutoff(lam_q) * N
                rc_mat[c, q] = rc
                F_1d[c, q] = torch.exp(2j * math.pi * (rc / Nf) * xi[:, None] * m_bins[None, :])

        w_mat = torch.as_tensor(self._band_weights_np, dtype=rdtype, device=dev)
        p_scale = torch.as_tensor(self._phase_scale_np, dtype=rdtype, device=dev)
        dn_mat = torch.as_tensor(self._delta_n_rad_to_px_np, dtype=rdtype, device=dev)
        res = (uy_p, ux_p, fy, fx, pupil_0, basis_0, z4_0, F_1d, rc_mat, w_mat, p_scale, dn_mat)
        self._dtype_cache[key] = res
        return res

    def _diffusion_mtf(self, fy: torch.Tensor, fx: torch.Tensor, rdtype: torch.dtype,
                       dev: torch.device) -> torch.Tensor:
        """Detector charge-diffusion / finite-exposure Gaussian MTF `(1, C, Nf, Nf)`."""
        key = ('diff_mtf', rdtype, dev)
        if key in self._dtype_cache:
            return self._dtype_cache[key]
        sig_c = torch.as_tensor(self._diffusion_sigma_np, dtype=rdtype, device=dev)[:, None, None]
        s_fl = float(self.oversample)
        f2 = fy * fy + fx * fx
        m_diff = torch.exp((-2.0 * (math.pi ** 2) * (s_fl ** 2)) * (sig_c ** 2) * f2[None])[None]
        self._dtype_cache[key] = m_diff
        return m_diff

    # ------------------------------------------------- sub-pixel binning & adjoint operators
    def _bin_to_native(self, u: torch.Tensor) -> torch.Tensor:
        """Boxcar s x s mean operator B_s mapping fine (..., Nf, Nf) -> native (..., N, N)."""
        if self.oversample == 1:
            return u
        s = self.oversample
        lead = u.shape[:-2]
        return u.reshape(*lead, self.N, s, self.N, s).mean(dim=(-3, -1))

    def _upsample_adjoint(self, v: torch.Tensor) -> torch.Tensor:
        """Exact Euclidean adjoint B_s^T mapping native (..., N, N) -> fine (..., Nf, Nf) with 1 / s^2."""
        if self.oversample == 1:
            return v
        s = self.oversample
        lead = v.shape[:-2]
        return (
            v[..., :, None, :, None]
            .expand(*lead, self.N, s, self.N, s)
            .reshape(*lead, self.Nf, self.Nf)
            * (1.0 / (s * s))
        )

    def _native_gap_filled_mean(self) -> torch.Tensor:
        """Native (C, N, N) gap-filled temporal mean of the frames."""
        dt = self.data.dtype
        k = torch.tensor([1.0, 2.0, 1.0], dtype=dt, device=self.device)
        k = (k[:, None] * k[None, :])[None, None]

        def smooth(img):  # 1-px reflect padding preserves 2x2 Bayer parity without wrapping opposite edges
            x_in = img.to(dt)
            return torch.nn.functional.conv2d(
                torch.nn.functional.pad(x_in[:, None], (1, 1, 1, 1), mode='reflect'), k
            )[:, 0]

        if self.obs_mask is not None:
            obs_m = self.obs_mask.to(dt)
            masks_dt = self.masks.to(dt)
            num = (self.data[:, None] * obs_m).sum(0)
            den = obs_m.sum(0)
            fallback = self.data.mean(0)[None].expand(self.C, self.N, self.N)
            mean_obs = torch.where(den > 0.0, num / torch.clamp(den, min=1.0), fallback * masks_dt)
            valid_pix = (den > 0.0).to(dt)
            filled = smooth(mean_obs * valid_pix) / torch.clamp(smooth(valid_pix), min=1e-6)
            return valid_pix * mean_obs + (1.0 - valid_pix) * filled

        mean = self.data.mean(0)
        masks_dt = self.masks.to(dt)
        filled = smooth(masks_dt * mean[None]) / torch.clamp(smooth(masks_dt), min=1e-6)
        return masks_dt * mean[None] + (1 - masks_dt) * filled

    def place_point_object(self, cy_nat: float | None = None, cx_nat: float | None = None,
                           flux_per_channel=None) -> torch.Tensor:
        """Construct a sub-pixel bilinear impulse on (C, Nf, Nf) summing to s^2 * F_init (rule C3)."""
        mean_nat = self._native_gap_filled_mean()
        mean_pos = torch.clamp(mean_nat, min=0.0)
        sl_in = slice(self.border, self.N - self.border) if self.border > 0 else slice(None)

        if cy_nat is None or cx_nat is None:
            lum = mean_pos.mean(0).detach().cpu().numpy().astype(np.float64)
            lum_in = lum[sl_in, sl_in]
            if float(lum_in.max()) > 0.0:
                iy_pk, ix_pk = np.unravel_index(int(np.argmax(lum_in)), lum_in.shape)
                py = iy_pk + self.border
                px = ix_pk + self.border
                yy, xx = np.mgrid[0:self.N, 0:self.N]
                r_win = max(4.0, 0.35 * (self.N - 2 * self.border))
                w = lum * (((yy - py) ** 2 + (xx - px) ** 2) <= (r_win ** 2))
                w_sum = float(w.sum())
                cy = float((w * yy).sum() / w_sum) if w_sum > 0.0 else float(py)
                cx = float((w * xx).sum() / w_sum) if w_sum > 0.0 else float(px)
            else:
                cy = cx = (self.N - 1) / 2.0
            if cy_nat is None:
                cy_nat = cy
            if cx_nat is None:
                cx_nat = cx

        if flux_per_channel is None:
            flux_list = []
            for c in range(self.C):
                f_c = float(mean_pos[c, sl_in, sl_in].sum())
                if f_c <= 0.0:
                    f_c = max(float(mean_pos[c].sum()), 1.0)
                flux_list.append(f_c)
        else:
            arr_f = np.broadcast_to(np.asarray(flux_per_channel, dtype=np.float64), (self.C,))
            flux_list = [float(x) for x in arr_f]

        s = self.oversample
        Nf = self.Nf
        self.point_yx = (float(cy_nat), float(cx_nat))
        yf = s * (float(cy_nat) + 0.5) - 0.5
        xf = s * (float(cx_nat) + 0.5) - 0.5
        iy = int(math.floor(yf))
        ix = int(math.floor(xf))
        dy = yf - iy
        dx = xf - ix

        unit_imp = torch.zeros(Nf, Nf, dtype=torch.float32, device=self.device)
        unit_imp[iy % Nf, ix % Nf] += (1.0 - dy) * (1.0 - dx)
        unit_imp[(iy + 1) % Nf, ix % Nf] += dy * (1.0 - dx)
        unit_imp[iy % Nf, (ix + 1) % Nf] += (1.0 - dy) * dx
        unit_imp[(iy + 1) % Nf, (ix + 1) % Nf] += dy * dx
        self._point_template = unit_imp * float(s * s)  # sums to s^2 for unit native flux

        scales = torch.tensor(flux_list, dtype=torch.float32, device=self.device)[:, None, None]
        return scales * self._point_template[None]

    def initial_object(self):
        """Starting objects (C, Nf, Nf): native gap-filled frame mean (upsampled cell-centred for s > 1),
        clamped non-negative in `'positive'` mode, or an s^2 * F_init bilinear impulse in `'point'` mode.
        """
        if self.object_mode == 'point':
            return self.place_point_object()
        init_nat = self._native_gap_filled_mean()
        if self.object_mode == 'positive':
            init_nat = torch.clamp(init_nat, min=0.0)
        if self.oversample == 1:
            return init_nat
        s = self.oversample
        return (
            init_nat[:, :, None, :, None]
            .expand(self.C, self.N, s, self.N, s)
            .reshape(self.C, self.Nf, self.Nf)
            .clone()
        )

    # ------------------------------------------------------------------ forward model
    def _is_vanilla_s1(self) -> bool:
        """True when all super-resolution, per-frame photometry, masking, and Tobit features are inactive."""
        if self.oversample != 1 or self.W.ndim != 3 or self.floor_dn is not None or self.fit_photometry:
            return False
        if not torch.all(self.alpha == 1.0) or not torch.all(self.b == 0.0):
            return False
        return True

    def _slice_alpha(self, sl, alpha, rdtype: torch.dtype) -> torch.Tensor:
        al = self.alpha[sl] if alpha is None else alpha[sl]
        al = al.to(rdtype)
        if al.ndim == 1:
            return al[:, None, None, None]
        if al.ndim == 2:
            return al[:, :, None, None]
        return al

    def _slice_b(self, sl, b, rdtype: torch.dtype) -> torch.Tensor:
        bk = self.b[sl] if b is None else b[sl]
        bk = bk.to(rdtype)
        if bk.ndim == 1:
            return bk[:, None, None, None]
        if bk.ndim == 2:
            return bk[:, :, None, None]
        return bk

    def _weights_slice(self, sl, rdtype: torch.dtype | None = None) -> torch.Tensor:
        w = self.W[None] if self.W.ndim == 3 else self.W[sl]
        return w if rdtype is None else w.to(rdtype)

    def _slice_floor(self, sl, rdtype: torch.dtype, target_device: torch.device | None = None) -> torch.Tensor:
        """Per-frame floor threshold `(k, 1, 1, 1)` preserving full float64 precision when requested."""
        dev_out = self.device if target_device is None else target_device
        if rdtype == torch.float64:
            return torch.as_tensor(self._floor_np[sl], dtype=torch.float64, device=dev_out)[:, None, None, None]
        return _to_dev_dtype(self._floor_t[sl], rdtype, dev_out)[:, None, None, None]

    def otf(self, modes, shifts, adr_vec=None, chromatic_defocus=None, secondary_defocus=None):
        """Polychromatic + intra-band ADR OTFs including shift ramp & diffusion MTF, (k, C, Nf, Nf) complex."""
        rdtype = torch.promote_types(modes.dtype, shifts.dtype)
        if torch.is_tensor(adr_vec):
            rdtype = torch.promote_types(rdtype, adr_vec.dtype)
        if torch.is_tensor(chromatic_defocus):
            rdtype = torch.promote_types(rdtype, chromatic_defocus.dtype)
        if torch.is_tensor(secondary_defocus):
            rdtype = torch.promote_types(rdtype, secondary_defocus.dtype)
        dev = modes.device
        av = self.adr_vec if adr_vec is None else adr_vec
        c_chr = self.chromatic_defocus if chromatic_defocus is None else chromatic_defocus
        c_sec = self.secondary_defocus if secondary_defocus is None else secondary_defocus
        has_chr = torch.is_tensor(c_chr) or (float(c_chr) != 0.0)
        has_sec = torch.is_tensor(c_sec) or (float(c_sec) != 0.0)
        adr_pref = (2.0 * math.pi / self.N) if self.oversample == 1 else (2.0 * math.pi * self.oversample / self.Nf)

        psf_poly = None
        if self.pupil_mode == 'mft':
            uy_p, ux_p, fy, fx, pupil_0, basis_0, z4_0, F_1d, rc_mat, w_mat, p_scale, dn_mat = (
                self._build_mft_tensors(rdtype, dev)
            )
            opd = torch.einsum('kj,jpq->kpq', modes, basis_0)
            for q in range(self.M):
                w_np_q = self._band_weights_np[:, q]
                if w_np_q.max() <= 0.0:
                    continue
                w_q = w_mat[:, q]
                ps_q = p_scale[:, q][None, :, None, None]
                phase = opd[:, None] * ps_q
                if has_chr:
                    phase = phase + c_chr * (1.0 - ps_q) * z4_0[None, None]
                if has_sec:
                    phase = phase + c_sec * ((1.0 - ps_q) ** 2) * z4_0[None, None]
                if av is not None:
                    dn_rc_q = (dn_mat[:, q] * rc_mat[:, q])[None, :, None, None]
                    phase = phase - adr_pref * dn_rc_q * (av[0] * uy_p + av[1] * ux_p)
                field = pupil_0[None, None] * torch.exp(1j * phase)
                Fq = F_1d[:, q]
                E_q = torch.matmul(torch.matmul(Fq.transpose(-2, -1)[None], field), Fq[None])
                psf_q = E_q.abs() ** 2
                denom = psf_q.sum(dim=(-2, -1), keepdim=True)
                if w_np_q.min() <= 0.0:
                    denom = denom.clamp_min(1e-12)
                psf_q = psf_q / denom
                term = psf_q if self.M == 1 else w_q[None, :, None, None] * psf_q
                psf_poly = term if psf_poly is None else psf_poly + term
        else:
            uy, ux, fy, fx, pupil, basis, w_mat, p_scale, dn_mat = self._build_optics_tensors(rdtype, dev)
            z4_fft = (self._get_fft_z4(rdtype, dev)
                      if ((has_chr or has_sec) and not (self.js and self.js[0] == 4)) else None)
            for q in range(self.M):
                w_np_q = self._band_weights_np[:, q]
                if w_np_q.max() <= 0.0:
                    continue
                w_q = w_mat[:, q]
                ps_q = p_scale[:, q][None, :, None, None]
                phase = torch.einsum('kj,cjxy->kcxy', modes, basis[:, q]) * ps_q
                if has_chr or has_sec:
                    z4_q = basis[:, q, 0] if z4_fft is None else z4_fft[:, q]
                    if has_chr:
                        phase = phase + c_chr * (1.0 - ps_q) * z4_q[None]
                    if has_sec:
                        phase = phase + c_sec * ((1.0 - ps_q) ** 2) * z4_q[None]
                if av is not None:
                    dn_q = dn_mat[:, q][None, :, None, None]
                    phase = phase - adr_pref * dn_q * (av[0] * uy + av[1] * ux)
                field = pupil[:, q][None] * torch.exp(1j * phase)
                psf_q = torch.fft.ifft2(field).abs() ** 2
                denom = psf_q.sum(dim=(-2, -1), keepdim=True)
                if w_np_q.min() <= 0.0:
                    denom = denom.clamp_min(1e-12)
                psf_q = psf_q / denom
                term = psf_q if self.M == 1 else w_q[None, :, None, None] * psf_q
                psf_poly = term if psf_poly is None else psf_poly + term

        if self.oversample == 1:
            ramp = torch.exp(-2j * math.pi * (fy[None] * shifts[:, 0, None, None]
                                              + fx[None] * shifts[:, 1, None, None]))
        else:
            s_fl = float(self.oversample)
            ramp = torch.exp(-2j * math.pi * s_fl * (fy[None] * shifts[:, 0, None, None]
                                                     + fx[None] * shifts[:, 1, None, None]))
        h_out = torch.fft.fft2(psf_poly) * ramp[:, None]
        if self._has_diffusion:
            h_out = h_out * self._diffusion_mtf(fy, fx, rdtype, dev)
        return h_out

    def _chunks(self):
        step = max(1, self.chunk // self.M)
        for lo in range(0, self.K, step):
            yield slice(lo, min(lo + step, self.K))

    def _residual_loss(self, s, modes, shifts, O, alpha=None, b=None, adr_vec=None,
                       chromatic_defocus=None, secondary_defocus=None, h_precomp=None):
        """Weighted negative log-likelihood (Gaussian L2 + optional Tobit floor NLL) for slice `s`."""
        if (alpha is None and b is None and adr_vec is None and chromatic_defocus is None
                and secondary_defocus is None and h_precomp is None and self._is_vanilla_s1()):
            model = torch.fft.ifft2(self.otf(modes, shifts) * O[None]).real  # (k, C, N, N)
            return 0.5 * (self.W[None] * (model - self.data[s, None]) ** 2).sum()

        h = (self.otf(modes, shifts, adr_vec=adr_vec, chromatic_defocus=chromatic_defocus,
                      secondary_defocus=secondary_defocus)
             if h_precomp is None else h_precomp)
        rdtype = h.real.dtype
        conv = torch.fft.ifft2(h * O.to(h.dtype)[None]).real  # (k, C, Nf, Nf)
        m_nat = self._bin_to_native(conv)                     # (k, C, N, N)
        al_s = self._slice_alpha(s, alpha, rdtype)
        b_s = self._slice_b(s, b, rdtype)
        pred = al_s * m_nat + b_s
        y_s = self.data[s, None].to(rdtype)
        w_s = self._weights_slice(s, rdtype)
        if self.floor_dn is None:
            return 0.5 * (w_s * (pred - y_s) ** 2).sum()

        obs_s = (self.obs_mask[s].to(rdtype) if self.obs_mask is not None else (w_s > 0).to(rdtype))
        sig_s = (self.sigma[s].to(rdtype) if self.sigma is not None
                 else torch.rsqrt(torch.clamp(w_s, min=1e-30)))
        fl_s = self._slice_floor(s, rdtype, target_device=pred.device)
        is_cens = y_s <= (fl_s + float(self.floor_tol))
        gauss_term = 0.5 * w_s * (pred - y_s) ** 2
        z_tobit = (fl_s - pred) / sig_s
        tobit_term = -obs_s * _log_ndtr(z_tobit)
        return torch.where(is_cens, tobit_term, gauss_term).sum()

    def _imputed_data_slice(self, sl, h_sl: torch.Tensor, O_curr: torch.Tensor) -> torch.Tensor:
        """Exact Tobit EM/MM pseudo-data on censored floor pixels (or raw `self.data[sl, None]` if unclipped)."""
        y_sl = self.data[sl, None]
        if self.floor_dn is None:
            return y_sl
        conv = torch.fft.ifft2(h_sl * O_curr[None]).real
        m_nat = self._bin_to_native(conv)
        al_s = self._slice_alpha(sl, None, m_nat.dtype)
        b_s = self._slice_b(sl, None, m_nat.dtype)
        pred = al_s * m_nat + b_s
        sig_s = (self.sigma[sl] if self.sigma is not None
                 else torch.rsqrt(torch.clamp(self._weights_slice(sl), min=1e-30)))
        fl_s = self._slice_floor(sl, pred.dtype, target_device=pred.device)
        z0 = (fl_s - pred) / sig_s
        y_cens = pred - sig_s * _inv_mills_ratio(z0)
        is_cens = y_sl <= (fl_s + float(self.floor_tol))
        return torch.where(is_cens, y_cens, y_sl.expand_as(pred))

    # ------------------------------------------------- per-frame photometry (C5)
    def update_photometry(self, fit_flux: bool = True, fit_sky: bool = True):
        """Centred float64 WLS (or 5-step Tobit EM-WLS when `floor_dn` is set) for `(alpha_k, b_k)`."""
        with torch.no_grad():
            O_c = torch.fft.fft2(self.obj)
            new_alpha = _to_wls_f64(self.alpha).clone()
            new_b = (_to_wls_f64(self.b[:, None]).expand(self.K, self.C).clone()
                     if self.b.ndim == 1 else _to_wls_f64(self.b).clone())
            n_em = 5 if self.floor_dn is not None else 1

            for sl in self._chunks():
                h = self.otf(self.modes[sl], self.shifts[sl])
                m_sl = _to_wls_f64(self._bin_to_native(torch.fft.ifft2(h * O_c[None]).real))
                w_sl = _to_wls_f64(self._weights_slice(sl)).expand_as(m_sl)
                y_raw = _to_wls_f64(self.data[sl, None]).expand_as(m_sl)
                sig_sl = (_to_wls_f64(self.sigma[sl]) if self.sigma is not None
                          else torch.rsqrt(torch.clamp(w_sl, min=1e-30)))
                fl_sl = (self._slice_floor(sl, torch.float64, target_device=m_sl.device)
                         if self.floor_dn is not None else None)
                ak = new_alpha[sl]      # (k,)
                bk = new_b[sl]          # (k, C)

                for _ in range(n_em):
                    if fl_sl is not None:
                        pred_k = ak[:, None, None, None] * m_sl + bk[:, :, None, None]
                        z0 = (fl_sl - pred_k) / sig_sl
                        y_eff = torch.where(
                            y_raw <= (fl_sl + float(self.floor_tol)),
                            pred_k - sig_sl * _inv_mills_ratio(z0),
                            y_raw,
                        )
                    else:
                        y_eff = y_raw

                    w_sum = w_sl.sum(dim=(-2, -1)) + 1e-15  # (k, C)
                    if fit_sky:
                        m_bar = (w_sl * m_sl).sum(dim=(-2, -1)) / w_sum
                        y_bar = (w_sl * y_eff).sum(dim=(-2, -1)) / w_sum
                        dm = m_sl - m_bar[:, :, None, None]
                        dy = y_eff - y_bar[:, :, None, None]
                    else:
                        m_bar = torch.zeros_like(w_sum)
                        y_bar = torch.zeros_like(w_sum)
                        dm = m_sl
                        dy = y_eff - bk[:, :, None, None]

                    if fit_flux:
                        num = (w_sl * dm * dy).sum(dim=(-3, -2, -1))
                        den = (w_sl * dm * dm).sum(dim=(-3, -2, -1))
                        ak = torch.where(den > 1e-12, torch.clamp(num / torch.clamp(den, min=1e-12), 0.1, 10.0), ak)
                    if fit_sky:
                        bk = y_bar - ak[:, None] * m_bar

                new_alpha[sl] = ak
                new_b[sl] = bk

            if fit_flux:
                gamma = float(new_alpha.mean())
                if gamma > 0.0:
                    new_alpha = new_alpha / gamma
                    self.obj = self.obj * gamma

            if fit_sky and self.floor_dn is None and self.object_mode != 'point':
                b_mean = new_b.mean(dim=0, keepdim=True)
                if self.object_mode == 'positive':
                    sl_f = (
                        slice(self.s * self.border, self.s * (self.N - self.border))
                        if self.border > 0 else slice(None)
                    )
                    obj_min = _to_wls_f64(self.obj[:, sl_f, sl_f].amin(dim=(-2, -1)))
                    delta_b = torch.maximum(b_mean, -obj_min[None, :])
                else:
                    delta_b = b_mean
                new_b = new_b - delta_b
                b_transfer = _to_dev_dtype(delta_b[0, :, None, None], self.obj.dtype, self.device)
                self.obj = self.obj + b_transfer
                if self.object_mode == 'positive':
                    self.obj = torch.clamp(self.obj, min=0.0)

            self.alpha = new_alpha.to(torch.float32).to(self.device)
            self.b = (new_b[:, 0].to(torch.float32).to(self.device)
                      if self.C == 1 else new_b.to(torch.float32).to(self.device))

    # ------------------------------------------------------------------ object steps
    def _update_point_flux(self):
        """Transfer mean shift onto `point_yx` and update scalar channel flux in `'point'` mode (C3)."""
        with torch.no_grad():
            w64_dev = torch.device('cpu') if self.device.type == 'mps' else self.device
            if self._point_template is None or self.point_yx is None:
                self.place_point_object()
            cur_scales = _to_wls_f64(self.obj.sum(dim=(-2, -1))) / float(self.oversample ** 2)
            msh = self.shifts.mean(dim=0)
            if float(msh.abs().max()) > 1e-7 and self.point_yx is not None:
                new_cy = self.point_yx[0] + float(msh[0].cpu())
                new_cx = self.point_yx[1] + float(msh[1].cpu())
                self.shifts = self.shifts - msh[None, :]
                self.obj = self.place_point_object(
                    cy_nat=new_cy,
                    cx_nat=new_cx,
                    flux_per_channel=cur_scales.cpu().numpy(),
                )

            T_ft = torch.fft.fft2(self._point_template)
            O_curr = torch.fft.fft2(self.obj)
            num = torch.zeros(self.C, dtype=torch.float64, device=w64_dev)
            den = torch.zeros(self.C, dtype=torch.float64, device=w64_dev)
            for sl in self._chunks():
                h = self.otf(self.modes[sl], self.shifts[sl])
                unit_nat = _to_wls_f64(self._bin_to_native(torch.fft.ifft2(h * T_ft[None, None]).real))
                al_s = _to_wls_f64(self._slice_alpha(sl, None, torch.float32))
                b_s = _to_wls_f64(self._slice_b(sl, None, torch.float32))
                basis_pred = al_s * unit_nat
                y_eff = _to_wls_f64(self._imputed_data_slice(sl, h, O_curr)) - b_s
                w_sl = _to_wls_f64(self._weights_slice(sl))
                num += (w_sl * basis_pred * y_eff).sum(dim=(0, -2, -1))
                den += (w_sl * basis_pred * basis_pred).sum(dim=(0, -2, -1))
            scales = torch.where(den > 1e-12, torch.clamp(num / torch.clamp(den, min=1e-12), min=1e-6), cur_scales)
            self.obj = scales.to(torch.float32).to(self.device)[:, None, None] * self._point_template[None]

    def _mean_weight_per_channel(self) -> torch.Tensor:
        """Mean weight wbar per channel (shape `(C,)`), obeying Carbon rule C1."""
        if self.W.ndim == 3:
            return self.W.sum(dim=(-2, -1)) / (self.N ** 2)
        return self.W.mean(dim=(0, -2, -1))

    def _estimate_object_power(self) -> torch.Tensor:
        """Empirical per-channel mean-square surface brightness over illuminated interior support [DN^2]."""
        if self.object_mode == 'point':
            return torch.ones(self.C, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            wbar = self._mean_weight_per_channel()
            sl = slice(self.border, self.N - self.border) if self.border > 0 else slice(None)
            init_in = self._native_gap_filled_mean()[:, sl, sl]
            f_int = ((self.N - 2 * self.border) / self.N) ** 2 if self.border > 0 else 1.0
            m_cfa = self.masks[:, sl, sl].mean(dim=(-2, -1))
            w_pix = wbar / torch.clamp(f_int * m_cfa, min=1e-6)
            noise_var_stack = 1.0 / torch.clamp(self.K * w_pix, min=1e-12)
            sq_all = init_in ** 2
            powers = []
            for c in range(self.C):
                sq_c = sq_all[c]
                nv_c = noise_var_stack[c]
                full_p = sq_c.mean() - nv_c
                illum = (sq_c > 16.0 * nv_c) & (sq_c >= 0.01 * sq_c.max())
                if int(illum.sum()) >= 4:
                    p_est = torch.maximum(full_p, 0.20 * (sq_c[illum].mean() - nv_c))
                else:
                    p_est = full_p
                powers.append(torch.clamp(p_est, min=1e-2 * nv_c))
            return torch.stack(powers)

    def solve_object(self, n_iter=25, mu=1e-3, p=4.0, tol=1e-6):
        """Update `self.obj` for the current wavefronts and shifts according to `self.object_mode`."""
        self._last_mu = float(mu)
        self._last_p = float(p)
        if self.object_mode == 'positive':
            return self.solve_object_admm(mu=mu, p=p, tol=tol)
        if self.object_mode == 'point':
            return self._update_point_flux()
        self._last_tv_weight = 0.0

        with torch.no_grad():
            if self._is_vanilla_s1():
                # Fast path for oversample=1 unconstrained solves with Bayesian object prior
                H = [self.otf(self.modes[s], self.shifts[s]) for s in self._chunks()]
                S = sum((h.abs() ** 2).sum(0) for h in H)
                wbar = self.W.sum(dim=(-2, -1)) / self.N ** 2
                diag = wbar[:, None, None] * S
                reg = (mu * 1500.0 / self._obj_power)[:, None, None] * (self.rho ** p)
                pinv = 1.0 / (diag + reg + 1e-12 * max(float(diag.max()), 1e-30))

                def normal(o):
                    O = torch.fft.fft2(o)
                    acc = torch.zeros_like(o)
                    for h in H:
                        m = torch.fft.ifft2(h * O[None]).real * self.W[None]
                        acc += torch.fft.ifft2(torch.conj(h) * torch.fft.fft2(m)).real.sum(0)
                    return acc + torch.fft.ifft2(reg * O).real

                rhs = torch.zeros_like(self.obj)
                for s, h in zip(self._chunks(), H):
                    rhs += torch.fft.ifft2(torch.conj(h) * torch.fft.fft2(self.data[s, None] * self.W[None])).real.sum(0)
            else:
                slices = list(self._chunks())
                H = [self.otf(self.modes[sl], self.shifts[sl]) for sl in slices]
                S = sum(
                    (self._slice_alpha(sl, None, h.real.dtype) ** 2 * (h.abs() ** 2)).sum(0)
                    for sl, h in zip(slices, H)
                )
                wbar = self._mean_weight_per_channel()
                inv_s2 = 1.0 / (self.oversample * self.oversample)
                diag = (wbar * inv_s2)[:, None, None] * S * self.mbox_sq[None]
                reg = (mu * 1500.0 * inv_s2 / self._obj_power)[:, None, None] * (self.rho ** p)
                pinv = 1.0 / (diag + reg + 1e-12 * max(float(diag.max()), 1e-30))

                def normal(o):
                    O = torch.fft.fft2(o)
                    acc = torch.zeros_like(o)
                    for sl, h in zip(slices, H):
                        al_s = self._slice_alpha(sl, None, o.dtype)
                        w_s = self._weights_slice(sl, o.dtype)
                        m_nat = al_s * self._bin_to_native(torch.fft.ifft2(h * O[None]).real)
                        up = self._upsample_adjoint(w_s * m_nat * al_s)
                        acc += torch.fft.ifft2((torch.conj(h) * torch.fft.fft2(up)).sum(0)).real
                    return acc + torch.fft.ifft2(reg * O).real

                O_curr = torch.fft.fft2(self.obj)
                rhs = torch.zeros_like(self.obj)
                for sl, h in zip(slices, H):
                    al_s = self._slice_alpha(sl, None, self.obj.dtype)
                    b_s = self._slice_b(sl, None, self.obj.dtype)
                    w_s = self._weights_slice(sl, self.obj.dtype)
                    y_sub = self._imputed_data_slice(sl, h, O_curr) - b_s
                    up = self._upsample_adjoint(w_s * y_sub * al_s)
                    rhs += torch.fft.ifft2((torch.conj(h) * torch.fft.fft2(up)).sum(0)).real

            def prec(r):
                return torch.fft.ifft2(torch.fft.fft2(r) * pinv).real

            x = self.obj.clone()
            r = rhs - normal(x)
            z = prec(r)
            d = z.clone()
            rz = (r * z).sum(dim=(-2, -1))
            r0 = float((rhs ** 2).sum()) + 1e-30
            for _ in range(n_iter):
                Ad = normal(d)
                alpha_cg = rz / ((d * Ad).sum(dim=(-2, -1)) + 1e-30)
                x = x + alpha_cg[:, None, None] * d
                r = r - alpha_cg[:, None, None] * Ad
                if float((r ** 2).sum()) / r0 < tol:
                    break
                z = prec(r)
                rz_new = (r * z).sum(dim=(-2, -1))
                d = z + (rz_new / (rz + 1e-30))[:, None, None] * d
                rz = rz_new
            self.obj = x

    def solve_object_admm(self, n_outer_admm: int = 15, cg_iter: int = 12, mu: float = 1e-3,
                          p: float = 4.0, tv_weight: float = 0.0, tol: float = 1e-9):
        """Fourier-preconditioned over-relaxed non-negative ADMM (`z >= 0`, rules C1 & C2)."""
        self._last_mu = float(mu)
        self._last_p = float(p)
        self._last_tv_weight = float(tv_weight)
        with torch.no_grad():
            slices = list(self._chunks())
            H = [self.otf(self.modes[sl], self.shifts[sl]) for sl in slices]
            S = sum(
                (self._slice_alpha(sl, None, h.real.dtype) ** 2 * (h.abs() ** 2)).sum(0)
                for sl, h in zip(slices, H)
            )
            wbar = self._mean_weight_per_channel()
            inv_s2 = 1.0 / (self.oversample * self.oversample)
            diag = (wbar * inv_s2)[:, None, None] * S * self.mbox_sq[None]
            reg = (mu * 1500.0 * inv_s2 / self._obj_power)[:, None, None] * (self.rho ** p)

            # Per-channel ADMM penalty rho_admm matched to passband data curvature
            rho_vals = []
            for c in range(self.C):
                passband = diag[c][self.rho[c] < 0.8]
                med = float(torch.median(passband)) if passband.numel() > 0 else float(diag[c].max())
                floor_rho = max(1e-4 * float(diag[c].max()), 1e-30)
                rho_vals.append(max(1.0 * med, floor_rho))
            rho_admm = torch.tensor(rho_vals, dtype=self.obj.dtype, device=self.device)[:, None, None]

            sig_o = torch.sqrt(self._obj_power)[:, None, None]
            tv_eff = (30.0 * float(tv_weight) / self.oversample) / sig_o
            use_tv = float(tv_weight) > 0.0
            if use_tv:
                f_fine = torch.fft.fftfreq(self.Nf, device=self.device, dtype=self.obj.dtype)
                lap_eig = 4.0 * (torch.sin(math.pi * f_fine)[:, None] ** 2 + torch.sin(math.pi * f_fine)[None, :] ** 2)
                delta_fine = (0.05 / self.oversample) * sig_o
                eps_tv = (1e-12 * sig_o) ** 2
            else:
                lap_eig = None
                delta_fine = None
                eps_tv = 1e-24

            O_curr = torch.fft.fft2(torch.clamp(self.obj, min=0.0))
            rhs_data = torch.zeros_like(self.obj)
            for sl, h in zip(slices, H):
                al_s = self._slice_alpha(sl, None, self.obj.dtype)
                b_s = self._slice_b(sl, None, self.obj.dtype)
                w_s = self._weights_slice(sl, self.obj.dtype)
                y_sub = self._imputed_data_slice(sl, h, O_curr) - b_s
                up = self._upsample_adjoint(w_s * y_sub * al_s)
                rhs_data += torch.fft.ifft2((torch.conj(h) * torch.fft.fft2(up)).sum(0)).real

            def data_reg_op(v, w_tv_cur=None):
                V = torch.fft.fft2(v)
                acc = torch.zeros_like(v)
                for sl, h in zip(slices, H):
                    al_s = self._slice_alpha(sl, None, v.dtype)
                    w_s = self._weights_slice(sl, v.dtype)
                    m_nat = al_s * self._bin_to_native(torch.fft.ifft2(h * V[None]).real)
                    up = self._upsample_adjoint(w_s * m_nat * al_s)
                    acc += torch.fft.ifft2((torch.conj(h) * torch.fft.fft2(up)).sum(0)).real
                out = acc + torch.fft.ifft2(reg * V).real
                if w_tv_cur is not None:
                    dy, dx = _grad_open_2d(v)
                    div_pos = _div_open_2d(w_tv_cur * dy, w_tv_cur * dx)
                    out = out + div_pos
                return out

            z = torch.clamp(self.obj.clone(), min=0.0)
            x = z.clone()
            if use_tv:
                gy0, gx0 = _grad_open_2d(z)
                gnorm0 = torch.sqrt(gy0 * gy0 + gx0 * gx0 + eps_tv)
                w_tv0 = tv_eff / torch.maximum(gnorm0, delta_fine)
            else:
                w_tv0 = None
            # Exact stateless KKT dual initialization on the active zero-flux set {z == 0}
            neg_grad0 = rhs_data - data_reg_op(z, w_tv0)
            u_dual = torch.where(z == 0.0, torch.clamp(neg_grad0 / rho_admm, max=0.0), torch.zeros_like(z))
            alpha_or = 1.6

            for _ in range(int(n_outer_admm)):
                if use_tv:
                    gy, gx = _grad_open_2d(z)
                    gnorm = torch.sqrt(gy * gy + gx * gx + eps_tv)
                    w_tv = tv_eff / torch.maximum(gnorm, delta_fine)
                    tv_diag = w_tv.mean(dim=(-2, -1), keepdim=True) * lap_eig[None]
                else:
                    w_tv = None
                    tv_diag = 0.0

                pinv = 1.0 / (diag + reg + rho_admm + tv_diag + 1e-12 * max(float(diag.max()), 1e-30))

                def normal(v):
                    return data_reg_op(v, w_tv) + rho_admm * v

                rhs = rhs_data + rho_admm * (z - u_dual)
                r = rhs - normal(x)
                z_cg = torch.fft.ifft2(torch.fft.fft2(r) * pinv).real
                d = z_cg.clone()
                rz = (r * z_cg).sum(dim=(-2, -1))
                r0_norm = float((rhs_data ** 2).sum()) + 1e-30
                for _ in range(int(cg_iter)):
                    Ad = normal(d)
                    acg = rz / ((d * Ad).sum(dim=(-2, -1)) + 1e-30)
                    x = x + acg[:, None, None] * d
                    r = r - acg[:, None, None] * Ad
                    if float((r ** 2).sum()) / r0_norm < tol:
                        break
                    z_cg = torch.fft.ifft2(torch.fft.fft2(r) * pinv).real
                    rz_new = (r * z_cg).sum(dim=(-2, -1))
                    d = z_cg + (rz_new / (rz + 1e-30))[:, None, None] * d
                    rz = rz_new

                x_hat = alpha_or * x + (1.0 - alpha_or) * z
                z = torch.clamp(x_hat + u_dual, min=0.0)
                u_dual = u_dual + x_hat - z

            self.obj = z

    # ------------------------------------------------------------------ wavefront step
    def _twin_basin_check(self, active_mask: torch.Tensor | None = None):
        """Exact total-phase twin check a_dyn_even -> -a_dyn_even - 2*a_stat_even on centrosymmetric pupils."""
        if self.r0_mm is None or len(self.js) == 0:
            return
        even_np = (self.radial_orders % 2) == 0
        if not np.any(even_np) or np.all(even_np):
            return
        with torch.no_grad():
            even_t = torch.as_tensor(even_np, dtype=self.z_dynamic.dtype, device=self.device)
            if active_mask is not None:
                even_t = even_t * active_mask
            if float(even_t.max()) <= 0.0:
                return
            a_dyn_curr = self.z_dynamic @ self.L_noll.T
            a_dyn_twin = a_dyn_curr - 2.0 * even_t[None, :] * (a_dyn_curr + self.modes_static[None, :])
            # Exact whitened twin coordinates via precomputed float64 inverse L_noll^{-1} (MPS-safe)
            z_twin = a_dyn_twin @ self.L_noll_inv.T
            if active_mask is not None:
                z_twin = z_twin * active_mask[None, :]

            O_c = torch.fft.fft2(self.obj)
            for sl in self._chunks():
                m_orig = a_dyn_curr[sl] + self.modes_static[None, :]
                m_twin = z_twin[sl] @ self.L_noll.T + self.modes_static[None, :]
                l_orig = self._per_frame_nll(sl, m_orig, self.shifts[sl], O_c) + 0.5 * self.z_dynamic[sl].pow(2).sum(dim=1)
                l_twin = self._per_frame_nll(sl, m_twin, self.shifts[sl], O_c) + 0.5 * z_twin[sl].pow(2).sum(dim=1)
                take = (l_twin < l_orig)[:, None]
                self.z_dynamic[sl] = torch.where(take, z_twin[sl], self.z_dynamic[sl])

            if self.K > 1:
                zm = self.z_dynamic.mean(dim=0)
                if active_mask is not None:
                    zm = zm * active_mask
                self.z_dynamic -= zm[None, :]
                dm_stat = zm @ self.L_noll.T
                if active_mask is not None:
                    dm_stat = dm_stat * active_mask
                self.modes_static += dm_stat
            self.modes_dynamic = self.z_dynamic @ self.L_noll.T
            self.modes = self.modes_dynamic + self.modes_static[None, :]

    def _marginal_g_mult(self, rdtype: torch.dtype, dev: torch.device) -> tuple[float, torch.Tensor]:
        """Interior area fraction `f_int` and Fourier prior-normalized multiplier `g_mult` `(C, Nf, Nf)`."""
        N = self.N
        s = self.oversample
        Nf = self.Nf
        f_int = ((N - 2 * self.border) / N) ** 2 if self.border > 0 else 1.0
        wbar = _to_dev_dtype(self._mean_weight_per_channel(), rdtype, dev)
        w_int = wbar / max(f_int, 1e-12)
        f_eff = f_int
        if self.object_mode == 'positive':
            # Laplace marginalization on the KKT active cone {o_int > 0}: zero-clamped sky pixels are fixed
            bf = self.border * s
            o_in = self.obj.detach()[:, bf:Nf - bf, bf:Nf - bf] if bf > 0 else self.obj.detach()
            supp = max(float((o_in > 0.0).to(torch.float32).mean()), 1.0 / max(o_in.numel(), 1))
            f_eff = f_int * supp
        inv_s2 = 1.0 / float(s * s)
        obj_pow = _to_dev_dtype(self._obj_power, rdtype, dev)
        rho = _to_dev_dtype(self.rho, rdtype, dev)
        reg_c = (float(self._last_mu) * 1500.0 * inv_s2 / obj_pow)[:, None, None] * (rho ** float(self._last_p))
        if self.object_mode == 'positive' and float(self._last_tv_weight) > 0.0:
            sig_o = torch.sqrt(obj_pow)[:, None, None]
            tv_eff = (30.0 * float(self._last_tv_weight) / s) / sig_o
            delta_fine = (0.05 / s) * sig_o
            eps_tv = (1e-12 * sig_o) ** 2
            z_pos = torch.clamp(_to_dev_dtype(self.obj.detach(), rdtype, dev), min=0.0)
            gy, gx = _grad_open_2d(z_pos)
            gnorm = torch.sqrt(gy * gy + gx * gx + eps_tv)
            w_tv = tv_eff / torch.maximum(gnorm, delta_fine)
            f_fine = torch.fft.fftfreq(Nf, dtype=rdtype, device=dev)
            lap_eig = 4.0 * (torch.sin(math.pi * f_fine)[:, None] ** 2 + torch.sin(math.pi * f_fine)[None, :] ** 2)
            reg_c = reg_c + w_tv.mean(dim=(-2, -1), keepdim=True) * lap_eig[None]

        reg_safe = reg_c.clone()
        reg_safe[:, 0, 0] = 1.0
        mbox_sq = _to_dev_dtype(self.mbox_sq, rdtype, dev)
        g_mult = (w_int[:, None, None] * inv_s2) * mbox_sq[None] / reg_safe
        g_mult[:, 0, 0] = 0.0
        return f_eff, g_mult

    def _init_alias_gram(self, cdtype: torch.dtype, dev: torch.device) -> list[torch.Tensor]:
        """Allocate per-channel `(N_bz, B, B)` Hermitian Brillouin-zone alias Gram accumulators."""
        N = self.N
        s = self.oversample
        out = []
        for c in range(self.C):
            m_cfa = float(self.masks[c].mean())
            if m_cfa > 0.75 or (N % 2 != 0):
                n_bz, b_sz = N * N, s * s
            elif m_cfa > 0.375:
                n_bz, b_sz = (N // 2) * N, 2 * s * s
            else:
                n_bz, b_sz = (N // 2) * (N // 2), 4 * s * s
            out.append(torch.zeros((n_bz, b_sz, b_sz), dtype=cdtype, device=dev))
        return out

    def _accum_alias_gram_(self, gram_list: list[torch.Tensor], h_sl: torch.Tensor, al_sl: torch.Tensor):
        """In-place Pass-1 chunk accumulation `Sigma_c += sum_k alpha_k^2 h_k^* h_k^T` across `B` aliases."""
        N = self.N
        s = self.oversample
        rdtype = h_sl.real.dtype
        for c in range(self.C):
            m_cfa = float(self.masks[c].mean())
            h_blk = _pack_alias_blocks(h_sl[:, c], s, N, m_cfa)
            al_c = al_sl[:, 0 if al_sl.shape[1] == 1 else c, 0, 0].to(rdtype)
            w_h = al_c[:, None, None] * h_blk
            gram_list[c] = gram_list[c] + torch.einsum('knp,knq->npq', w_h.conj(), w_h)

    def _marginal_gram_logdet_and_psi(self, gram_list: list[torch.Tensor],
                                      rdtype: torch.dtype) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Exact `B x B` Brillouin-zone Szego log-determinant and Pass-2 Hermitian adjoint `Psi_c`."""
        dev = gram_list[0].device
        cdtype = gram_list[0].dtype
        gram_dev = torch.device('cpu') if dev.type == 'mps' else dev
        N = self.N
        s = self.oversample
        f_int, g_mult = self._marginal_g_mult(torch.float64, gram_dev)

        ld_total = torch.zeros((), dtype=torch.float64, device=gram_dev)
        psi_list: list[torch.Tensor] = []
        for c in range(self.C):
            m_cfa = float(self.masks[c].mean())
            sig64 = _to_dev_dtype(gram_list[c], torch.complex128, gram_dev)
            g_blk = torch.clamp(_pack_alias_blocks(g_mult[c], s, N, m_cfa), min=0.0)
            b_sz = sig64.shape[-1]
            if b_sz == 1:
                tau = g_blk[:, 0] * sig64[:, 0, 0].real
                ld_total = ld_total + 0.5 * f_int * torch.log1p(tau).sum()
                psi_1 = _to_dev_dtype((0.5 * f_int * g_blk[:, 0]) / (1.0 + tau), cdtype, dev)[:, None, None]
                psi_list.append(psi_1)
                continue
            sqrt_g = torch.sqrt(g_blk).to(torch.complex128)
            eye_b = torch.eye(b_sz, dtype=torch.complex128, device=gram_dev)[None]
            m_blk = eye_b + sqrt_g[:, :, None] * sig64 * sqrt_g[:, None, :]
            m_blk = 0.5 * (m_blk + m_blk.conj().transpose(-2, -1))
            L_chol, info = torch.linalg.cholesky_ex(m_blk)
            if int(info.max()) == 0:
                ld_blk = 2.0 * torch.log(torch.diagonal(L_chol, dim1=-2, dim2=-1).real).sum(dim=-1)
                m_inv = torch.cholesky_inverse(L_chol)
            else:
                _, ld_blk = torch.linalg.slogdet(m_blk)
                m_inv = torch.linalg.inv(m_blk)
            ld_total = ld_total + 0.5 * f_int * ld_blk.sum()
            psi64 = (0.5 * f_int) * (sqrt_g[:, :, None] * m_inv.transpose(-2, -1) * sqrt_g[:, None, :])
            psi_list.append(_to_dev_dtype(psi64, cdtype, dev))
        return _to_dev_dtype(ld_total, rdtype, dev), psi_list

    def _alias_gram_surrogate(self, psi_list: list[torch.Tensor], h_sl: torch.Tensor,
                              al_sl: torch.Tensor) -> torch.Tensor:
        """Pass-2 quadratic surrogate `sum_{c,k,n} alpha_k^2 h_{k,n}^H Psi_{c,n} h_{k,n}`."""
        N = self.N
        s = self.oversample
        rdtype = h_sl.real.dtype
        surr = torch.zeros((), dtype=rdtype, device=h_sl.device)
        for c in range(self.C):
            m_cfa = float(self.masks[c].mean())
            h_blk = _pack_alias_blocks(h_sl[:, c], s, N, m_cfa)
            al2 = (al_sl[:, 0 if al_sl.shape[1] == 1 else c, 0, 0].to(rdtype) ** 2)[:, None]
            quad = torch.einsum('knp,npq,knq->kn', h_blk.conj(), psi_list[c], h_blk).real
            surr = surr + (al2 * quad).sum()
        return surr

    def _marginal_logdet_and_grad(self, S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Diagonal (zero-shift / single-frame) Brillouin-folded Szego log-det and `d(ld)/dS`."""
        rdtype = S.dtype
        dev = S.device
        N = self.N
        s = self.oversample
        Nf = self.Nf
        f_int, g_mult = self._marginal_g_mult(rdtype, dev)

        ld_total = torch.zeros((), dtype=rdtype, device=dev)
        G_S = torch.empty_like(S)
        for c in range(self.C):
            m_cfa = float(self.masks[c].mean())
            tau = g_mult[c] * S[c]
            folded_nat = tau.reshape(s, N, s, N).sum(dim=(0, 2))
            if m_cfa > 0.75 or (N % 2 != 0):
                ld_c = 0.5 * f_int * torch.log1p(folded_nat).sum()
                d_nat = (0.5 * f_int) / (1.0 + folded_nat)
            elif m_cfa > 0.375:
                paired = folded_nat + torch.roll(folded_nat, shifts=(N // 2, N // 2), dims=(0, 1))
                ld_c = 0.25 * f_int * torch.log1p(paired).sum()
                d_nat = (0.5 * f_int) / (1.0 + paired)
            else:
                folded_rb = folded_nat.reshape(2, N // 2, 2, N // 2).sum(dim=(0, 2))
                ld_c = 0.5 * f_int * torch.log1p(folded_rb).sum()
                d_rb = (0.5 * f_int) / (1.0 + folded_rb)
                d_nat = d_rb[None, :, None, :].expand(2, N // 2, 2, N // 2).reshape(N, N)
            ld_total = ld_total + ld_c
            G_S[c] = d_nat[None, :, None, :].expand(s, N, s, N).reshape(Nf, Nf) * g_mult[c]
        return ld_total, G_S

    def _total_objective(self, lam_modes: float = 1e-2, active_mask: torch.Tensor | None = None) -> float:
        """Full data + prior negative log-likelihood (including Tobit censored NLL, Noll/L2 prior, and marginal log-det)."""
        with torch.no_grad():
            O_c = torch.fft.fft2(self.obj)
            data_nll = sum(
                float(self._per_frame_nll(sl, self.modes[sl], self.shifts[sl], O_c).sum())
                for sl in self._chunks()
            )
            if self.r0_mm is not None and self.z_dynamic is not None:
                z_eff = self.z_dynamic * active_mask[None, :] if active_mask is not None else self.z_dynamic
                a_eff = self.modes_static * active_mask if active_mask is not None else self.modes_static
                prior_nll = 0.5 * float(z_eff.pow(2).sum()) + 0.5 * self.lam_static * float(a_eff.pow(2).sum())
                if self.lam_temporal > 0.0 and self.K > 1:
                    dz = z_eff[1:] - z_eff[:-1]
                    prior_nll += 0.5 * self.lam_temporal * float(dz.pow(2).sum())
            else:
                m_eff = self.modes * active_mask[None, :] if active_mask is not None else self.modes
                w_modes = self._mode_l2_weights[None, :]
                mask_cov = float(self.masks.sum(dim=0).mean())
                prior_nll = (
                    0.5 * float(lam_modes) * 2304.0 * mask_cov
                    * float((w_modes * m_eff.pow(2)).sum())
                )
            marg_nll = 0.0
            if self.marginal:
                cdtype = torch.complex64 if self.modes.dtype == torch.float32 else torch.complex128
                gram_list = self._init_alias_gram(cdtype, self.device)
                for sl in self._chunks():
                    m_sl = (self.modes[sl] * active_mask[None, :]) if active_mask is not None else self.modes[sl]
                    h_sl = self.otf(m_sl, self.shifts[sl])
                    al_sl = self._slice_alpha(sl, None, h_sl.real.dtype)
                    self._accum_alias_gram_(gram_list, h_sl, al_sl)
                ld_val, _ = self._marginal_gram_logdet_and_psi(gram_list, self.modes.dtype)
                marg_nll = float(ld_val)
            return data_nll + prior_nll + marg_nll

    def _adr_basin_check(self, adam_steps: int = 35, lr_modes: float = 0.05, lr_shift: float = 0.05,
                         lam_modes: float = 1e-2, max_radial_order: int | None = None):
        """Test the 180-deg reversed dispersion basin `-adr_vec` from clean zero aberrations."""
        if not self.fit_adr or self.adr_vec is None:
            return
        if max_radial_order is not None and len(self.js) > 0:
            act_np = (self.radial_orders <= int(max_radial_order)).astype(np.float32)
            act_mask: torch.Tensor | None = torch.as_tensor(act_np, dtype=self.modes.dtype, device=self.device)
        else:
            act_mask = None
        obj_orig = self._total_objective(lam_modes=lam_modes, active_mask=act_mask)
        saved_adr = self.adr_vec
        saved_chr = self.chromatic_defocus
        saved_sec = self.secondary_defocus
        saved_ever = self._ever_fitted_modes
        saved_act_mask = self._active_mode_mask.copy()
        saved_obj = self.obj.clone()
        saved_pyx = self.point_yx
        saved_pt = self._point_template.clone() if self._point_template is not None else None
        saved_modes = self.modes.clone()
        saved_shifts = self.shifts.clone()
        saved_stat = self.modes_static.clone()
        saved_dyn = self.modes_dynamic.clone()
        saved_z = self.z_dynamic.clone() if self.z_dynamic is not None else None

        # Reset compensating wavefronts to zero on the flipped -adr_vec candidate and run 3 polish stages
        self.adr_vec = (-saved_adr[0], -saved_adr[1])
        if self.fit_chromatic_defocus:
            self.chromatic_defocus = 0.0
        if self.fit_secondary_defocus:
            self.secondary_defocus = 0.0
        self._ever_fitted_modes = False
        with torch.no_grad():
            self.modes.zero_()
            self.modes_static.zero_()
            self.modes_dynamic.zero_()
            if self.z_dynamic is not None:
                self.z_dynamic.zero_()

        for _ in range(3):
            self.fit_wavefronts(n_steps=adam_steps, lr_modes=lr_modes, lr_shift=lr_shift,
                                lam_modes=lam_modes, fit_modes=True, max_radial_order=max_radial_order)
            if self.r0_mm is not None:
                self._twin_basin_check(active_mask=act_mask)
            self._update_point_flux()

        if self._total_objective(lam_modes=lam_modes, active_mask=act_mask) >= obj_orig:
            self.adr_vec = saved_adr
            self.chromatic_defocus = saved_chr
            self.secondary_defocus = saved_sec
            self._ever_fitted_modes = saved_ever
            self._active_mode_mask = saved_act_mask
            self.obj = saved_obj
            self.point_yx = saved_pyx
            self._point_template = saved_pt
            self.modes = saved_modes
            self.shifts = saved_shifts
            self.modes_static = saved_stat
            self.modes_dynamic = saved_dyn
            self.z_dynamic = saved_z

    def _chromatic_basin_check(self, adam_steps: int = 35, lr_modes: float = 0.05, lr_shift: float = 0.05,
                               lam_modes: float = 1e-2, max_radial_order: int | None = None):
        """Test opposite-sign primary axial colour / secondary-spectrum basins on centrosymmetric pupils."""
        if not (self.fit_chromatic_defocus or self.fit_secondary_defocus):
            return
        if max_radial_order is not None and len(self.js) > 0:
            act_np = (self.radial_orders <= int(max_radial_order)).astype(np.float32)
            act_mask: torch.Tensor | None = torch.as_tensor(act_np, dtype=self.modes.dtype, device=self.device)
        else:
            act_mask = None
        best_obj = self._total_objective(lam_modes=lam_modes, active_mask=act_mask)
        best_state = (
            self.chromatic_defocus,
            self.secondary_defocus,
            self.adr_vec,
            self._ever_fitted_modes,
            self._active_mode_mask.copy(),
            self.obj.clone(),
            self.point_yx,
            self._point_template.clone() if self._point_template is not None else None,
            self.modes.clone(),
            self.shifts.clone(),
            self.modes_static.clone(),
            self.modes_dynamic.clone(),
            self.z_dynamic.clone() if self.z_dynamic is not None else None,
        )
        c0 = self.chromatic_defocus
        s0 = self.secondary_defocus
        even_np = (self.radial_orders % 2) == 0
        flip_modes_opts = [False, True] if np.any(even_np) else [False]
        if self.fit_chromatic_defocus and self.fit_secondary_defocus:
            pair_vals = [(-c0 if abs(c0) >= 0.15 else 0.6, -s0 if abs(s0) >= 0.15 else 1.5)]
            if abs(c0) < 0.15 or abs(s0) < 0.15:
                pair_vals.append((-0.6 if abs(c0) < 0.15 else -c0, -1.5 if abs(s0) < 0.15 else -s0))
        elif self.fit_chromatic_defocus:
            pair_vals = [(-c0, s0)] if abs(c0) >= 0.15 else [(0.6, s0), (-0.6, s0)]
        else:
            pair_vals = [(c0, -s0)] if abs(s0) >= 0.15 else [(c0, 1.5), (c0, -1.5)]

        orig_modes = best_state[8]
        orig_shifts = best_state[9]
        orig_stat = best_state[10]
        orig_dyn = best_state[11]
        orig_z = best_state[12]
        orig_obj = best_state[5]
        orig_pyx = best_state[6]
        orig_pt = best_state[7]

        for c_cand, s_cand in pair_vals:
            for flip_ev in flip_modes_opts:
                self.chromatic_defocus = float(c_cand)
                self.secondary_defocus = float(s_cand)
                self.obj = orig_obj.clone()
                self.point_yx = orig_pyx
                self._point_template = orig_pt.clone() if orig_pt is not None else None
                self.shifts = orig_shifts.clone()
                if flip_ev:
                    ev_t = torch.as_tensor(even_np, dtype=orig_modes.dtype, device=self.device)
                    if act_mask is not None:
                        ev_t = ev_t * act_mask
                    sign_v = 1.0 - 2.0 * ev_t
                    self.modes_static = orig_stat * sign_v
                    self.modes_dynamic = orig_dyn * sign_v[None, :]
                    if orig_z is not None:
                        self.z_dynamic = self.modes_dynamic @ self.L_noll_inv.T
                        self.modes_dynamic = self.z_dynamic @ self.L_noll.T
                    self.modes = self.modes_dynamic + self.modes_static[None, :]
                else:
                    self.modes = orig_modes.clone()
                    self.modes_static = orig_stat.clone()
                    self.modes_dynamic = orig_dyn.clone()
                    if orig_z is not None:
                        self.z_dynamic = orig_z.clone()
                for _ in range(2):
                    self.fit_wavefronts(n_steps=adam_steps, lr_modes=lr_modes, lr_shift=lr_shift,
                                        lam_modes=lam_modes, fit_modes=True, max_radial_order=max_radial_order,
                                        lr_adr=0.10)
                    if self.r0_mm is not None:
                        self._twin_basin_check(active_mask=act_mask)
                    self._update_point_flux()
                cand_obj = self._total_objective(lam_modes=lam_modes, active_mask=act_mask)
                if cand_obj < best_obj:
                    best_obj = cand_obj
                    best_state = (
                        self.chromatic_defocus,
                        self.secondary_defocus,
                        self.adr_vec,
                        self._ever_fitted_modes,
                        self._active_mode_mask.copy(),
                        self.obj.clone(),
                        self.point_yx,
                        self._point_template.clone() if self._point_template is not None else None,
                        self.modes.clone(),
                        self.shifts.clone(),
                        self.modes_static.clone(),
                        self.modes_dynamic.clone(),
                        self.z_dynamic.clone() if self.z_dynamic is not None else None,
                    )

        (self.chromatic_defocus, self.secondary_defocus, self.adr_vec, self._ever_fitted_modes, self._active_mode_mask,
         self.obj, self.point_yx, self._point_template, self.modes, self.shifts,
         self.modes_static, self.modes_dynamic, self.z_dynamic) = best_state

    def _per_frame_nll(self, sl, modes_sl, shifts_sl, O_c) -> torch.Tensor:
        """Per-frame data negative log-likelihood vector `(k,)` for twin-basin comparison."""
        h = self.otf(modes_sl, shifts_sl)
        rdtype = h.real.dtype
        conv = torch.fft.ifft2(h * O_c[None]).real
        m_nat = self._bin_to_native(conv)
        al_s = self._slice_alpha(sl, None, rdtype)
        b_s = self._slice_b(sl, None, rdtype)
        pred = al_s * m_nat + b_s
        y_s = self.data[sl, None].to(rdtype)
        w_s = self._weights_slice(sl, rdtype)
        if self.floor_dn is None:
            return 0.5 * (w_s * (pred - y_s) ** 2).sum(dim=(-3, -2, -1))
        obs_s = (self.obs_mask[sl].to(rdtype) if self.obs_mask is not None else (w_s > 0).to(rdtype))
        sig_s = (self.sigma[sl].to(rdtype) if self.sigma is not None
                 else torch.rsqrt(torch.clamp(w_s, min=1e-30)))
        fl_s = self._slice_floor(sl, rdtype, target_device=pred.device)
        is_cens = y_s <= (fl_s + float(self.floor_tol))
        gauss_term = 0.5 * w_s * (pred - y_s) ** 2
        tobit_term = -obs_s * _log_ndtr((fl_s - pred) / sig_s)
        return torch.where(is_cens, tobit_term, gauss_term).sum(dim=(-3, -2, -1))

    def fit_wavefronts(self, n_steps=40, lr_modes=0.05, lr_shift=0.05, lam_modes=1e-2,
                       fit_modes=True, max_radial_order: int | None = None,
                       pin_mean_shift: bool | None = None, lam_static: float | None = None,
                       lam_temporal: float | None = None, lr_adr: float = 0.05):
        """Adam updates of per-frame wavefronts, sub-pixel shifts, and optional point-mode ADR / secondary spectrum."""
        if pin_mean_shift is None:
            pin_mean_shift = (self.object_mode != 'point')

        # Patch-invariant Noll-weighted L2 wavefront prior when r0_mm is None
        if self.r0_mm is None:
            self._last_lam_modes = float(lam_modes)
            if max_radial_order is not None and len(self.js) > 0:
                act_np = (self.radial_orders <= int(max_radial_order)).astype(np.float32)
                active_mask = torch.as_tensor(act_np, dtype=self.modes.dtype, device=self.device)
                has_active = bool(np.any(act_np > 0))
            else:
                active_mask = None
                has_active = len(self.js) > 0

            do_modes = bool(fit_modes and has_active)
            act_orders = self.radial_orders if max_radial_order is None else self.radial_orders[self.radial_orders <= int(max_radial_order)]
            all_active_even = bool(act_orders.size > 0 and np.all((act_orders % 2) == 0))
            modes_init = self.modes.clone()
            seeded_origin = False
            if (do_modes and not self._ever_fitted_modes and float(self.modes.abs().max()) == 0.0
                    and (all_active_even or self.object_mode == 'point')):
                dyn_seed, _ = _zero_mean_mode_seed(self.K, len(self.js), scale=1e-3)
                m_seed = _to_dev_dtype(dyn_seed, modes_init.dtype, self.device)
                if active_mask is not None:
                    m_seed = m_seed * active_mask[None, :]
                modes_init = modes_init + m_seed
                seeded_origin = True
            modes = modes_init.requires_grad_(do_modes)
            shifts = self.shifts.clone().requires_grad_(True)
            groups = [{'params': [shifts], 'lr': lr_shift}]
            if do_modes:
                groups.append({'params': [modes], 'lr': lr_modes})
            adr_param = None
            if self.fit_adr and fit_modes:
                av0 = self.adr_vec if self.adr_vec is not None else (0.0, 0.0)
                adr_param = torch.tensor([av0[0], av0[1]], dtype=self.modes.dtype,
                                         device=self.device, requires_grad=True)
                groups.append({'params': [adr_param], 'lr': lr_adr})
            has_odd_gauge = max_radial_order is None or int(max_radial_order) >= 3 or not np.any((self.radial_orders % 2) == 0)
            do_chr = self.fit_chromatic_defocus and do_modes and has_odd_gauge
            chr_param = None
            if do_chr:
                chr_param = torch.tensor(self.chromatic_defocus, dtype=self.modes.dtype,
                                         device=self.device, requires_grad=True)
                groups.append({'params': [chr_param], 'lr': 2.5 * lr_adr})
            do_sec = self.fit_secondary_defocus and do_modes and has_odd_gauge
            sec_param = None
            if do_sec:
                sec_param = torch.tensor(self.secondary_defocus, dtype=self.modes.dtype,
                                         device=self.device, requires_grad=True)
                groups.append({'params': [sec_param], 'lr': 6.0 * lr_adr})

            opt = torch.optim.Adam(groups)
            O = torch.fft.fft2(self.obj)
            w_modes = self._mode_l2_weights[None, :]
            mask_scale = 2304.0 * float(self.masks.sum(dim=0).mean())
            use_marg = bool(self.marginal and do_modes)
            cdtype_m = torch.complex64 if modes.dtype == torch.float32 else torch.complex128
            total = 0.0
            for step_i in range(n_steps):
                opt.zero_grad()
                total = 0.0
                if use_marg:
                    with torch.no_grad():
                        gram_list = self._init_alias_gram(cdtype_m, self.device)
                        av_det = adr_param.detach() if adr_param is not None else None
                        chr_det = chr_param.detach() if chr_param is not None else None
                        sec_det = sec_param.detach() if sec_param is not None else None
                        for sl in self._chunks():
                            m_det = (
                                (modes.detach()[sl] * active_mask[None, :])
                                if active_mask is not None else modes.detach()[sl]
                            )
                            h_det = self.otf(m_det, shifts.detach()[sl], adr_vec=av_det,
                                             chromatic_defocus=chr_det, secondary_defocus=sec_det)
                            al_det = self._slice_alpha(sl, None, h_det.real.dtype)
                            self._accum_alias_gram_(gram_list, h_det, al_det)
                        ld_val, psi_list = self._marginal_gram_logdet_and_psi(gram_list, modes.dtype)

                for s in self._chunks():
                    m_s = (modes[s] * active_mask[None, :]) if (active_mask is not None and do_modes) else modes[s]
                    prior_s = 0.5 * lam_modes * mask_scale * (w_modes * (m_s ** 2)).sum()
                    if use_marg:
                        h_s = self.otf(m_s, shifts[s], adr_vec=adr_param,
                                       chromatic_defocus=chr_param, secondary_defocus=sec_param)
                        res_s = self._residual_loss(s, m_s, shifts[s], O, adr_vec=adr_param,
                                                    chromatic_defocus=chr_param, secondary_defocus=sec_param,
                                                    h_precomp=h_s)
                        al_s = self._slice_alpha(s, None, h_s.real.dtype)
                        surr_s = self._alias_gram_surrogate(psi_list, h_s, al_s)
                        loss = (res_s + surr_s + prior_s) / self.n_obs
                        loss.backward()
                        total += float((res_s.detach() + prior_s.detach()) / self.n_obs)
                    else:
                        loss = (self._residual_loss(s, m_s, shifts[s], O, adr_vec=adr_param,
                                                    chromatic_defocus=chr_param, secondary_defocus=sec_param)
                                + prior_s) / self.n_obs
                        loss.backward()
                        total += float(loss.detach())
                if use_marg:
                    total += float(ld_val) / self.n_obs
                if (step_i == 0 and do_modes and not seeded_origin and not self._ever_fitted_modes
                        and modes.grad is not None and float(modes.grad.abs().max()) < 1e-9):
                    with torch.no_grad():
                        dyn_seed, _ = _zero_mean_mode_seed(self.K, len(self.js), scale=1e-3)
                        m_seed = _to_dev_dtype(dyn_seed, modes.dtype, self.device)
                        if active_mask is not None:
                            m_seed = m_seed * active_mask[None, :]
                        modes.add_(m_seed)
                    seeded_origin = True
                    continue
                opt.step()
                if pin_mean_shift:
                    with torch.no_grad():
                        shifts -= shifts.mean(dim=0, keepdim=True)

            if do_modes:
                act_bool = np.ones(len(self.js), dtype=bool) if max_radial_order is None else (self.radial_orders <= int(max_radial_order))
                if not self._ever_fitted_modes:
                    self._active_mode_mask = act_bool.copy()
                    self._ever_fitted_modes = True
                else:
                    self._active_mode_mask |= act_bool
            if active_mask is not None and do_modes:
                self.modes = (modes.detach() * active_mask[None, :])
            else:
                self.modes = modes.detach()
            if self.K > 1:
                self.modes_static = self.modes.mean(dim=0)
                self.modes_dynamic = self.modes - self.modes_static[None, :]
            else:
                self.modes_dynamic = self.modes.clone()
            self.shifts = shifts.detach()
            if adr_param is not None:
                av_out = adr_param.detach().cpu().numpy()
                self.adr_vec = (float(av_out[0]), float(av_out[1]))
            if chr_param is not None:
                self.chromatic_defocus = float(chr_param.detach().cpu().item())
            if sec_param is not None:
                self.secondary_defocus = float(sec_param.detach().cpu().item())
            return total

        # Cholesky-whitened Noll (1976) + static/dynamic + temporal prior outside _chunks() (rule M2)
        lam_st = self.lam_static if lam_static is None else float(lam_static)
        lam_tm = self.lam_temporal if lam_temporal is None else float(lam_temporal)
        if not fit_modes or len(self.js) == 0:
            active_np = np.zeros(len(self.js), dtype=np.float32)
        elif max_radial_order is None:
            active_np = np.ones(len(self.js), dtype=np.float32)
        else:
            active_np = (self.radial_orders <= int(max_radial_order)).astype(np.float32)
        do_modes = bool(fit_modes and np.any(active_np > 0))
        active_mask = torch.as_tensor(active_np, dtype=self.z_dynamic.dtype, device=self.device)

        z_init = self.z_dynamic.clone()
        a_stat_init = self.modes_static.clone()
        if do_modes and not self._ever_fitted_modes and float(self.modes.abs().max()) == 0.0:
            dyn_seed, stat_signs = _zero_mean_mode_seed(self.K, len(self.js), scale=1e-3)
            m_seed = _to_dev_dtype(dyn_seed, z_init.dtype, self.device) * active_mask[None, :]
            z_init = z_init + (m_seed @ self.L_noll_inv.T) * active_mask[None, :]
            if self.K > 1 and float(a_stat_init.abs().max()) == 0.0:
                a_stat_init = a_stat_init + _to_dev_dtype(1e-3 * stat_signs, a_stat_init.dtype, self.device) * active_mask

        z_dyn = z_init.requires_grad_(do_modes)
        a_stat = a_stat_init.requires_grad_(do_modes)
        shifts = self.shifts.clone().requires_grad_(True)

        groups = [{'params': [shifts], 'lr': lr_shift}]
        if do_modes:
            groups.append({'params': [z_dyn], 'lr': lr_modes})
            groups.append({'params': [a_stat], 'lr': 0.5 * lr_modes})
        adr_param = None
        if self.fit_adr and fit_modes:
            av0 = self.adr_vec if self.adr_vec is not None else (0.0, 0.0)
            adr_param = torch.tensor([av0[0], av0[1]], dtype=self.z_dynamic.dtype,
                                     device=self.device, requires_grad=True)
            groups.append({'params': [adr_param], 'lr': lr_adr})
        has_odd_gauge = max_radial_order is None or int(max_radial_order) >= 3 or not np.any((self.radial_orders % 2) == 0)
        do_chr = self.fit_chromatic_defocus and do_modes and has_odd_gauge
        chr_param = None
        if do_chr:
            chr_param = torch.tensor(self.chromatic_defocus, dtype=self.z_dynamic.dtype,
                                     device=self.device, requires_grad=True)
            groups.append({'params': [chr_param], 'lr': 2.5 * lr_adr})
        do_sec = self.fit_secondary_defocus and do_modes and has_odd_gauge
        sec_param = None
        if do_sec:
            sec_param = torch.tensor(self.secondary_defocus, dtype=self.z_dynamic.dtype,
                                     device=self.device, requires_grad=True)
            groups.append({'params': [sec_param], 'lr': 6.0 * lr_adr})

        opt = torch.optim.Adam(groups)
        O = torch.fft.fft2(self.obj)
        L_noll = self.L_noll
        use_marg = bool(self.marginal and do_modes)
        cdtype_z = torch.complex64 if z_dyn.dtype == torch.float32 else torch.complex128
        total = 0.0
        for _ in range(n_steps):
            opt.zero_grad()
            total = 0.0
            if use_marg:
                with torch.no_grad():
                    gram_list = self._init_alias_gram(cdtype_z, self.device)
                    av_det = adr_param.detach() if adr_param is not None else None
                    chr_det = chr_param.detach() if chr_param is not None else None
                    sec_det = sec_param.detach() if sec_param is not None else None
                    a_eff_det = a_stat.detach() * active_mask
                    for sl in self._chunks():
                        z_det = z_dyn.detach()[sl] * active_mask[None, :]
                        m_det = z_det @ L_noll.T + a_eff_det[None, :]
                        h_det = self.otf(m_det, shifts.detach()[sl], adr_vec=av_det,
                                         chromatic_defocus=chr_det, secondary_defocus=sec_det)
                        al_det = self._slice_alpha(sl, None, h_det.real.dtype)
                        self._accum_alias_gram_(gram_list, h_det, al_det)
                    ld_val, psi_list = self._marginal_gram_logdet_and_psi(gram_list, z_dyn.dtype)

            for s in self._chunks():
                if do_modes:
                    z_s = z_dyn[s] * active_mask[None, :]
                    a_eff = a_stat * active_mask
                    m_s = z_s @ L_noll.T + a_eff[None, :]
                else:
                    m_s = self.modes[s]
                if use_marg:
                    h_s = self.otf(m_s, shifts[s], adr_vec=adr_param,
                                   chromatic_defocus=chr_param, secondary_defocus=sec_param)
                    res_s = self._residual_loss(s, m_s, shifts[s], O, adr_vec=adr_param,
                                                chromatic_defocus=chr_param, secondary_defocus=sec_param,
                                                h_precomp=h_s)
                    al_s = self._slice_alpha(s, None, h_s.real.dtype)
                    surr_s = self._alias_gram_surrogate(psi_list, h_s, al_s)
                    chunk_loss = (res_s + surr_s) / self.n_obs
                    chunk_loss.backward()
                    total += float(res_s.detach()) / self.n_obs
                else:
                    chunk_loss = self._residual_loss(
                        s, m_s, shifts[s], O, adr_vec=adr_param,
                        chromatic_defocus=chr_param, secondary_defocus=sec_param,
                    ) / self.n_obs
                    chunk_loss.backward()
                    total += float(chunk_loss.detach())
            if use_marg:
                total += float(ld_val) / self.n_obs

            if do_modes:
                z_eff_all = z_dyn * active_mask[None, :]
                a_eff_all = a_stat * active_mask
                prior = 0.5 * z_eff_all.pow(2).sum() + 0.5 * lam_st * a_eff_all.pow(2).sum()
                if lam_tm > 0.0 and self.K > 1:
                    dz = z_eff_all[1:] - z_eff_all[:-1]
                    prior = prior + 0.5 * lam_tm * dz.pow(2).sum()
                prior_norm = prior / self.n_obs
                prior_norm.backward()
                total += float(prior_norm.detach())

            opt.step()
            with torch.no_grad():
                if do_modes and self.K > 1:
                    zm = z_dyn.mean(dim=0) * active_mask
                    z_dyn -= zm[None, :]
                    a_stat += (zm @ L_noll.T) * active_mask
                if pin_mean_shift:
                    shifts -= shifts.mean(dim=0, keepdim=True)

        with torch.no_grad():
            if do_modes:
                act_bool = active_np > 0.0
                if not self._ever_fitted_modes:
                    self._active_mode_mask = act_bool.copy()
                    self._ever_fitted_modes = True
                else:
                    self._active_mode_mask |= act_bool
                self.z_dynamic = (z_dyn.detach() * active_mask[None, :])
                self.modes_static = (a_stat.detach() * active_mask)
                self.modes_dynamic = self.z_dynamic @ L_noll.T
                self.modes = self.modes_dynamic + self.modes_static[None, :]
            self.shifts = shifts.detach()
            if adr_param is not None:
                av_out = adr_param.detach().cpu().numpy()
                self.adr_vec = (float(av_out[0]), float(av_out[1]))
            if chr_param is not None:
                self.chromatic_defocus = float(chr_param.detach().cpu().item())
            if sec_param is not None:
                self.secondary_defocus = float(sec_param.detach().cpu().item())
        return total

    def chi2(self):
        """Complete-data reduced chi^2 / N over all observed interior pixels (unbiased under Tobit floor censoring)."""
        with torch.no_grad():
            O = torch.fft.fft2(self.obj)
            if self.floor_dn is None:
                c = sum(2.0 * float(self._residual_loss(s, self.modes[s], self.shifts[s], O)) for s in self._chunks())
                return c / self.n_obs

            c_sum = 0.0
            for s in self._chunks():
                h = self.otf(self.modes[s], self.shifts[s])
                m_nat = self._bin_to_native(torch.fft.ifft2(h * O[None]).real)
                al_s = self._slice_alpha(s, None, m_nat.dtype)
                b_s = self._slice_b(s, None, m_nat.dtype)
                pred = al_s * m_nat + b_s
                y_s = self.data[s, None].to(m_nat.dtype)
                w_s = self._weights_slice(s, m_nat.dtype)
                obs_s = (self.obs_mask[s].to(m_nat.dtype) if self.obs_mask is not None else (w_s > 0).to(m_nat.dtype))
                sig_s = (self.sigma[s].to(m_nat.dtype) if self.sigma is not None
                         else torch.rsqrt(torch.clamp(w_s, min=1e-30)))
                fl_s = self._slice_floor(s, m_nat.dtype, target_device=pred.device)
                is_cens = y_s <= (fl_s + float(self.floor_tol))
                z0 = (fl_s - pred) / sig_s
                q_cens = 1.0 - z0 * _inv_mills_ratio(z0)
                q_uncens = w_s * (pred - y_s) ** 2
                c_sum += float((obs_s * torch.where(is_cens, q_cens, q_uncens)).sum())
            return c_sum / self.n_obs

    def estimate_r0(self, j_fit_max: int = 10) -> dict[str, object]:
        """Estimate Fried parameter r_0 from fitted dynamic Zernike modes via `fit_r0_from_modes` (M3).

        Computes the per-frame float64 Gauss-Newton Fisher matrix over `(dy, dx, a_4..a_J)`,
        Schur-complements out the 2x2 shift block `(dy, dx)`, and passes the mean propagated noise
        diagonal `n_bar = mean_k[(W_k Sigma_post,k)_jj]` and attenuated Kolmogorov response
        `a_bar = mean_k[(W_k C_Noll(1) W_k^T)_jj]` (`W_k = Sigma_post,k F_schur,k`) so that `estimate_r0`
        is unbiased across misspecified priors, weak priors, and `r0_mm=None` point calibrations.
        """
        dyn = self.modes_dynamic if self.r0_mm is not None else (self.modes - self.modes.mean(dim=0, keepdim=True))
        n_var = None
        a_resp = None
        act_idx = np.flatnonzero(self._active_mode_mask)
        if len(act_idx) > 0 and self.K >= 2:
            with torch.no_grad():
                w64_dev = torch.device('cpu') if self.device.type == 'mps' else self.device
                n_j = len(self.js)
                n_act = len(act_idx)
                act_t = torch.as_tensor(act_idx, dtype=torch.long, device=w64_dev)
                use_mft = self.pupil_mode == 'mft'
                if use_mft:
                    uy_p, ux_p, fy, fx, pupil_0, basis_0, z4_0, F_1d, rc_mat, w_mat, p_scale, dn_mat = (
                        self._build_mft_tensors(torch.float64, w64_dev)
                    )
                else:
                    uy, ux, fy, fx, pupil, basis, w_mat, p_scale, dn_mat = self._build_optics_tensors(
                        torch.float64, w64_dev
                    )
                c_chr64 = float(self.chromatic_defocus)
                c_sec64 = float(self.secondary_defocus)
                has_chr64 = c_chr64 != 0.0
                has_sec64 = c_sec64 != 0.0
                z4_fft64 = (
                    self._get_fft_z4(torch.float64, w64_dev)
                    if (not use_mft and (has_chr64 or has_sec64) and not (self.js and self.js[0] == 4))
                    else None
                )
                diff_mtf64 = self._diffusion_mtf(fy, fx, torch.float64, w64_dev) if self._has_diffusion else None
                O_c = torch.fft.fft2(_to_wls_f64(self.obj))
                modes64 = _to_wls_f64(self.modes)
                shifts64 = _to_wls_f64(self.shifts)
                av = self.adr_vec
                adr_pref = (2.0 * math.pi / self.N) if self.oversample == 1 else (2.0 * math.pi * self.oversample / self.Nf)
                s_fl = float(self.oversample)

                if self.r0_mm is not None:
                    L_sub = self._L_noll_np[np.ix_(act_idx, act_idx)]
                    L_inv64 = torch.as_tensor(
                        np.linalg.solve(L_sub, np.eye(n_act, dtype=np.float64)),
                        dtype=torch.float64,
                        device=w64_dev,
                    )
                    P_0 = L_inv64.T @ L_inv64
                else:
                    mask_scale = 2304.0 * float(self.masks.sum(dim=0).mean())
                    P_0 = torch.diag(
                        float(self._last_lam_modes) * mask_scale * _to_wls_f64(self._mode_l2_weights)[act_t]
                    )
                act_js = [self.js[int(i)] for i in act_idx]
                C_1 = torch.as_tensor(
                    noll_covariance(act_js, d_over_r0=1.0), dtype=torch.float64, device=w64_dev
                )
                eye2 = torch.eye(2, dtype=torch.float64, device=w64_dev)[None]
                eyeJ = torch.eye(n_act, dtype=torch.float64, device=w64_dev)[None]
                n_diag_sum = torch.zeros(n_act, dtype=torch.float64, device=w64_dev)
                a_diag_sum = torch.zeros(n_act, dtype=torch.float64, device=w64_dev)

                step = max(1, min(16, self.chunk // max(self.M, 1)))
                for lo in range(0, self.K, step):
                    sl = slice(lo, min(lo + step, self.K))
                    kc = sl.stop - sl.start
                    psf_poly = torch.zeros((kc, self.C, self.Nf, self.Nf), dtype=torch.float64, device=w64_dev)
                    dpsf_da = torch.zeros((kc, self.C, n_act, self.Nf, self.Nf), dtype=torch.float64, device=w64_dev)
                    if use_mft:
                        opd_sl = torch.einsum('kj,jpq->kpq', modes64[sl], basis_0)
                        for q in range(self.M):
                            w_np_q = self._band_weights_np[:, q]
                            if w_np_q.max() <= 0.0:
                                continue
                            w_q = w_mat[:, q]
                            ps_q = p_scale[:, q][None, :, None, None]
                            phase = opd_sl[:, None] * ps_q
                            if has_chr64:
                                phase = phase + c_chr64 * (1.0 - ps_q) * z4_0[None, None]
                            if has_sec64:
                                phase = phase + c_sec64 * ((1.0 - ps_q) ** 2) * z4_0[None, None]
                            if av is not None:
                                dn_rc_q = (dn_mat[:, q] * rc_mat[:, q])[None, :, None, None]
                                phase = phase - adr_pref * dn_rc_q * (av[0] * uy_p + av[1] * ux_p)
                            field = pupil_0[None, None] * torch.exp(1j * phase)
                            Fq = F_1d[:, q]
                            Fq_T = Fq.transpose(-2, -1)[None]
                            Fq_b = Fq[None]
                            E_q = torch.matmul(torch.matmul(Fq_T, field), Fq_b)
                            psf_q = E_q.abs() ** 2
                            denom = psf_q.sum(dim=(-2, -1), keepdim=True)
                            if w_np_q.min() <= 0.0:
                                denom = denom.clamp_min(1e-12)
                            psf_norm = psf_q / denom
                            wt_q = 1.0 if self.M == 1 else w_q[None, :, None, None]
                            psf_poly = psf_poly + wt_q * psf_norm
                            for k_act, j_idx in enumerate(act_idx):
                                U_j = torch.matmul(
                                    torch.matmul(Fq_T, field * basis_0[int(j_idx)][None, None]), Fq_b
                                )
                                d_raw = -2.0 * ps_q * (torch.conj(E_q) * U_j).imag
                                d_norm = (d_raw - psf_norm * d_raw.sum(dim=(-2, -1), keepdim=True)) / denom
                                dpsf_da[:, :, k_act] += wt_q * d_norm
                    else:
                        for q in range(self.M):
                            w_np_q = self._band_weights_np[:, q]
                            if w_np_q.max() <= 0.0:
                                continue
                            w_q = w_mat[:, q]
                            ps_q = p_scale[:, q][None, :, None, None]
                            phase = torch.einsum('kj,cjxy->kcxy', modes64[sl], basis[:, q]) * ps_q
                            if has_chr64 or has_sec64:
                                z4_q = basis[:, q, 0] if z4_fft64 is None else z4_fft64[:, q]
                                if has_chr64:
                                    phase = phase + c_chr64 * (1.0 - ps_q) * z4_q[None]
                                if has_sec64:
                                    phase = phase + c_sec64 * ((1.0 - ps_q) ** 2) * z4_q[None]
                            if av is not None:
                                dn_q = dn_mat[:, q][None, :, None, None]
                                phase = phase - adr_pref * dn_q * (av[0] * uy + av[1] * ux)
                            field = pupil[:, q][None] * torch.exp(1j * phase)
                            E_q = torch.fft.ifft2(field)
                            psf_q = E_q.abs() ** 2
                            denom = psf_q.sum(dim=(-2, -1), keepdim=True)
                            if w_np_q.min() <= 0.0:
                                denom = denom.clamp_min(1e-12)
                            wt_norm = (1.0 / denom) if self.M == 1 else (w_q[None, :, None, None] / denom)
                            psf_poly = psf_poly + wt_norm * psf_q
                            for k_act, j_idx in enumerate(act_idx):
                                U_j = torch.fft.ifft2(field * basis[:, q, int(j_idx)][None])
                                d_raw = -2.0 * ps_q * (torch.conj(E_q) * U_j).imag
                                dpsf_da[:, :, k_act] += wt_norm * d_raw

                    ramp = torch.exp(-2j * math.pi * s_fl * (fy[None] * shifts64[sl, 0, None, None]
                                                             + fx[None] * shifts64[sl, 1, None, None]))
                    ramp_eff = ramp[:, None] if diff_mtf64 is None else (ramp[:, None] * diff_mtf64)
                    H_poly = torch.fft.fft2(psf_poly) * ramp_eff
                    conv_ft = H_poly * O_c[None]
                    al_s = _to_wls_f64(self._slice_alpha(sl, None, torch.float32))
                    dpred_dy = al_s * self._bin_to_native(
                        torch.fft.ifft2((-2j * math.pi * s_fl * fy[None, None]) * conv_ft).real
                    )
                    dpred_dx = al_s * self._bin_to_native(
                        torch.fft.ifft2((-2j * math.pi * s_fl * fx[None, None]) * conv_ft).real
                    )
                    jac_cols = [dpred_dy, dpred_dx]
                    ramp_O = ramp_eff * O_c[None]
                    for k_act in range(n_act):
                        dH_j = torch.fft.fft2(dpsf_da[:, :, k_act]) * ramp_O
                        jac_cols.append(al_s * self._bin_to_native(torch.fft.ifft2(dH_j).real))

                    J_mat = torch.stack(jac_cols, dim=-1).reshape(kc, -1, 2 + n_act)
                    w_s = _to_wls_f64(self._weights_slice(sl, torch.float32)).expand(kc, self.C, self.N, self.N)
                    if self.floor_dn is not None:
                        b_s = _to_wls_f64(self._slice_b(sl, None, torch.float32))
                        pred_s = al_s * self._bin_to_native(torch.fft.ifft2(conv_ft).real) + b_s
                        y_s = _to_wls_f64(self.data[sl, None])
                        sig_s = (_to_wls_f64(self.sigma[sl]) if self.sigma is not None
                                 else torch.rsqrt(torch.clamp(w_s, min=1e-30)))
                        fl_s = self._slice_floor(sl, torch.float64, target_device=w64_dev)
                        is_cens = y_s <= (fl_s + float(self.floor_tol))
                        z0 = (fl_s - pred_s) / sig_s
                        imr = _inv_mills_ratio(z0)
                        tobit_curv = torch.clamp(imr * (imr + z0), min=0.0, max=1.0)
                        w_s = torch.where(is_cens, w_s * tobit_curv, w_s)

                    w_flat = w_s.reshape(kc, -1, 1)
                    F_mat = torch.matmul(J_mat.transpose(-1, -2), w_flat * J_mat)
                    F_ss = F_mat[:, :2, :2] + 1e-9 * eye2
                    F_sa = F_mat[:, :2, 2:]
                    F_aa = F_mat[:, 2:, 2:]
                    F_schur = F_aa - torch.matmul(F_sa.transpose(-1, -2), torch.linalg.solve(F_ss, F_sa))
                    F_schur = 0.5 * (F_schur + F_schur.transpose(-1, -2))
                    cov_post = torch.linalg.solve(F_schur + P_0[None], eyeJ.expand(kc, n_act, n_act))
                    W_k = torch.matmul(cov_post, F_schur)
                    n_diag_sum += torch.diagonal(torch.matmul(W_k, cov_post), dim1=-2, dim2=-1).sum(dim=0)
                    wcw = torch.matmul(torch.matmul(W_k, C_1[None]), W_k.transpose(-1, -2))
                    a_diag_sum += torch.diagonal(wcw, dim1=-2, dim2=-1).sum(dim=0)

                n_var = np.zeros(n_j, dtype=np.float64)
                a_resp = np.zeros(n_j, dtype=np.float64)
                n_var[act_idx] = np.maximum((n_diag_sum / float(self.K)).cpu().numpy(), 0.0)
                a_resp[act_idx] = np.maximum((a_diag_sum / float(self.K)).cpu().numpy(), 0.0)

        return fit_r0_from_modes(
            dyn,
            self.js,
            aperture_mm=self.telescope.aperture_mm,
            wavelength_nm=self.reference_wavelength_nm,
            j_fit_max=j_fit_max,
            noise_variance=n_var,
            response_diag=a_resp,
        )

    def run(self, n_outer=14, cg_iter=25, adam_steps=40, mu=1e-3, p=4.0, lam_modes=1e-2,
            lr_modes=0.05, lr_shift=0.05, shift_only_outer=3, log=None,
            n_outer_admm: int = 15, tv_weight: float = 0.0, coarse_to_fine: bool | None = None):
        """Alternate object and wavefront steps; returns the chi^2/N after every object step."""
        self._last_mu = float(mu)
        self._last_p = float(p)
        self._last_tv_weight = float(tv_weight) if self.object_mode == 'positive' else 0.0
        history = []
        if self.object_mode == 'positive':
            self.solve_object_admm(n_outer_admm=n_outer_admm, cg_iter=min(int(cg_iter), 12),
                                   mu=mu, p=p, tv_weight=tv_weight)
        elif self.object_mode == 'point':
            self._update_point_flux()
        else:
            self.solve_object(n_iter=cg_iter, mu=mu, p=p)
        if self.fit_photometry:
            self.update_photometry()
        history.append(self.chi2())

        use_ctf = (self.r0_mm is not None) if coarse_to_fine is None else bool(coarse_to_fine)
        max_n = int(self.radial_orders.max()) if len(self.js) > 0 else 0
        ctf_orders = [o for o in (2, 3, 4) if o < max_n] + ([max_n] if max_n > 0 else [])

        did_adr_flip_check = False
        did_chr_flip_check = False
        did_early_r0_update = False
        did_late_r0_update = False
        adr_check_it = shift_only_outer + 1
        chr_check_it = min(n_outer - 1, shift_only_outer + 2)
        auto_r0_it = min(n_outer - 1, shift_only_outer + 2)
        late_r0_it = max(auto_r0_it + 2, n_outer - 2)
        taper_lr = (self.r0_mm is not None) or (self.object_mode in ('positive', 'point'))
        for it in range(n_outer):
            fit_m = it >= shift_only_outer
            m_ord = None
            if fit_m and use_ctf and len(ctf_orders) > 1:
                m_idx = it - shift_only_outer
                m_ord = ctf_orders[min(m_idx, len(ctf_orders) - 1)]

            if taper_lr and n_outer > 1:
                prog = it / float(max(n_outer - 1, 1))
                lr_scale = 1.0 if prog <= 0.5 else (1.0 - 0.65 * ((prog - 0.5) / 0.5))
            else:
                lr_scale = 1.0

            self.fit_wavefronts(n_steps=adam_steps, lr_modes=lr_modes * lr_scale,
                                lr_shift=lr_shift * lr_scale, lam_modes=lam_modes,
                                fit_modes=fit_m, max_radial_order=m_ord,
                                lr_adr=0.10 * lr_scale)

            eff_ord = max_n if m_ord is None else m_ord
            if fit_m and self.r0_mm is not None and eff_ord >= 3:
                act_t = (torch.as_tensor((self.radial_orders <= m_ord).astype(np.float32),
                                         dtype=self.z_dynamic.dtype, device=self.device)
                         if m_ord is not None else None)
                self._twin_basin_check(active_mask=act_t)

            if fit_m and self.fit_adr and not did_adr_flip_check and it >= adr_check_it and self.adr_vec is not None:
                if math.hypot(*self.adr_vec) > 1e-3:
                    self._adr_basin_check(adam_steps=adam_steps,
                                          lr_modes=lr_modes, lr_shift=lr_shift,
                                          lam_modes=lam_modes, max_radial_order=m_ord)
                    did_adr_flip_check = True

            if (fit_m and (self.fit_chromatic_defocus or self.fit_secondary_defocus)
                    and not did_chr_flip_check and it >= chr_check_it):
                self._chromatic_basin_check(adam_steps=adam_steps,
                                            lr_modes=lr_modes, lr_shift=lr_shift,
                                            lam_modes=lam_modes, max_radial_order=m_ord)
                did_chr_flip_check = True

            if self.fit_photometry:
                self.update_photometry()

            if self.object_mode == 'positive':
                self.solve_object_admm(n_outer_admm=n_outer_admm, cg_iter=min(int(cg_iter), 12),
                                       mu=mu, p=p, tv_weight=tv_weight)
            elif self.object_mode == 'point':
                self._update_point_flux()
            else:
                self.solve_object(n_iter=cg_iter, mu=mu, p=p)

            need_early_r0 = not did_early_r0_update and it >= auto_r0_it
            need_late_r0 = did_early_r0_update and not did_late_r0_update and it >= late_r0_it
            if (self.auto_r0 and (need_early_r0 or need_late_r0) and fit_m and self._ever_fitted_modes
                    and self.K >= 4 and any(5 <= j <= 10 for j in self.js)):
                try:
                    est = self.estimate_r0()
                    r0_est_500 = float(np.clip(float(est['r0_500_mm']), 10.0, 250.0))
                    if math.isfinite(r0_est_500) and r0_est_500 > 0.0:
                        r0_at_wl = r0_est_500 * ((self.r0_wavelength_nm / 500.0) ** 1.2)
                        with torch.no_grad():
                            self._set_r0_mm(r0_at_wl)
                            if self.z_dynamic is not None:
                                self.z_dynamic = self.modes_dynamic @ self.L_noll_inv.T
                                self.modes = self.modes_dynamic + self.modes_static[None, :]
                        self.auto_r0_updated = True
                        if need_early_r0:
                            did_early_r0_update = True
                        if it >= late_r0_it:
                            did_late_r0_update = True
                except ValueError:
                    pass

            history.append(self.chi2())
            if log:
                log(f'  outer {it + 1}/{n_outer}: chi2/N = {history[-1]:.3f}, '
                    f'wavefront rms = {self.wavefront_rms():.2f} rad, shift rms = {self.shift_rms():.2f} px')
        return history

    # ------------------------------------------------------------------ results
    def wavefront_rms(self):
        """Mean over frames of the rms wavefront phase (radians at the reference wavelength)."""
        return float(self.modes.pow(2).sum(1).sqrt().mean())

    def shift_rms(self):
        """Mean over frames of the fitted image shift magnitude (native px)."""
        return float(self.shifts.pow(2).sum(1).sqrt().mean())

    def target_image(self, pad_border: bool = False):
        """Objects as imaged by an ideal unobstructed telescope, (C, Nf, Nf)."""
        with torch.no_grad():
            obj_in = self.obj
            if pad_border and self.border > 0 and self.object_mode != 'point':
                b_f = self.oversample * self.border
                h_in = self.Nf - 2 * b_f
                crop = obj_in[:, b_f:self.Nf - b_f, b_f:self.Nf - b_f]
                pad_mode = 'replicate' if b_f >= h_in else 'reflect'
                obj_in = torch.nn.functional.pad(crop[None], (b_f, b_f, b_f, b_f), mode=pad_mode)[0]
            return torch.fft.ifft2(torch.fft.fft2(obj_in) * self.target_otf).real

    def model_frame(self, k=0):
        """Forward model of frame k as the camera records it, (N, N) in native pixels."""
        with torch.no_grad():
            if self._is_vanilla_s1():
                h = self.otf(self.modes[k:k + 1], self.shifts[k:k + 1])[0]
                return (self.masks * torch.fft.ifft2(h * torch.fft.fft2(self.obj)).real).sum(0)
            h = self.otf(self.modes[k:k + 1], self.shifts[k:k + 1])[0]
            m_nat = self._bin_to_native(torch.fft.ifft2(h * torch.fft.fft2(self.obj)).real)
            al_k = self._slice_alpha(slice(k, k + 1), None, m_nat.dtype)[0]
            b_k = self._slice_b(slice(k, k + 1), None, m_nat.dtype)[0]
            pred_c = al_k * m_nat + b_k
            return (self.masks * pred_c).sum(0)
