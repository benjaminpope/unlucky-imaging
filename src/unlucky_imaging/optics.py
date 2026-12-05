"""Telescope geometry, Zernike polynomials and the ideal optical transfer function.

Units: aperture and obstruction in mm, wavelengths in nm, image scale in arcsec per pixel,
spatial frequency in cycles per pixel. The diffraction cutoff of a telescope of aperture D at
wavelength lambda is D/lambda cycles per radian; multiplied by the pixel scale in radians it is
the highest spatial frequency, in cycles per pixel, that the optics can transmit at all.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy import special
import torch

from .bandpass import ARCSEC, SpectralBand, ciddor_refractivity, preset_bands


@dataclass
class Telescope:
    """aperture_mm: clear aperture D. obstruction_mm: diameter of the central obstruction (secondary
    mirror), 0 for a refractor. pixel_scale_arcsec: sky angle per camera pixel."""
    aperture_mm: float
    obstruction_mm: float
    pixel_scale_arcsec: float

    @classmethod
    def from_focal_length(cls, aperture_mm, obstruction_mm, focal_length_mm, pixel_size_um):
        """Pixel scale = 206265 * pixel size / effective focal length (include any Barlow)."""
        return cls(aperture_mm, obstruction_mm, 206.264806 * pixel_size_um / focal_length_mm)

    @classmethod
    def huntsman_400mm(cls, f_number: float = 2.8) -> 'Telescope':
        """Canon EF 400mm f/2.8L IS II USM + ZWO ASI183MM Pro (2.4 um pixels, 1.2376 arcsec/px)."""
        f_num = float(f_number)
        if not math.isfinite(f_num) or f_num <= 0.0:
            raise ValueError(f'f_number must be finite and positive, got {f_number}')
        aperture_mm = 142.857 if math.isclose(f_num, 2.8, rel_tol=1e-9) else 400.0 / f_num
        return cls(aperture_mm, 0.0, 1.2376)

    @classmethod
    def huntsman_200mm(cls, f_number: float = 2.8) -> 'Telescope':
        """Canon EF 200mm telephoto lens + ZWO ASI183MM Pro (2.4 um pixels, 2.4752 arcsec/px)."""
        f_num = float(f_number)
        if not math.isfinite(f_num) or f_num <= 0.0:
            raise ValueError(f'f_number must be finite and positive, got {f_number}')
        return cls(200.0 / f_num, 0.0, 2.4752)

    @classmethod
    def huntsman_70mm(cls, f_number: float = 2.8) -> 'Telescope':
        """Canon EF 70mm telephoto lens + ZWO ASI183MM Pro (2.4 um pixels, 7.0719 arcsec/px)."""
        f_num = float(f_number)
        if not math.isfinite(f_num) or f_num <= 0.0:
            raise ValueError(f'f_number must be finite and positive, got {f_number}')
        return cls(70.0 / f_num, 0.0, 7.0719)

    def cutoff(self, wavelength_nm):
        """Diffraction cutoff D/lambda in cycles per pixel."""
        return (self.aperture_mm * 1e-3) / (wavelength_nm * 1e-9) * self.pixel_scale_arcsec * ARCSEC

    def sampling(self, wavelength_nm):
        """Nyquist sampling factor: 1.0 = critically sampled (cutoff at 0.5 cycles/px), > 1 oversampled."""
        return 0.5 / self.cutoff(wavelength_nm)

    def band_cutoff(self, band: SpectralBand) -> tuple[float, float]:
        """Return (effective_cutoff, max_blue_edge_cutoff) in cycles/px for a SpectralBand."""
        c_max = float(self.cutoff(band.min_wavelength_nm))
        if len(band.wavelengths_nm) == 1:
            return c_max, c_max
        c_eff = float(sum(w * self.cutoff(lam) for w, lam in zip(band.weights, band.wavelengths_nm)))
        return c_eff, c_max


def noll_to_nm(j):
    """Noll index j (1 = piston, 2-3 = tip/tilt, 4 = defocus, ...) -> radial order n and azimuthal
    order m; m > 0 is a cosine term, m < 0 a sine term."""
    n = int((-1.0 + math.sqrt(8 * (j - 1) + 1)) / 2.0)
    p = j - n * (n + 1) / 2.0
    k = n % 2
    m = int((p + k) / 2.0) * 2 - k
    if m != 0:
        m *= 1 if j % 2 == 0 else -1
    return n, m


def zernike(j, rho, theta):
    """Zernike polynomial with Noll's normalisation (unit rms over the unit disk).

    rho, theta: torch tensors of polar pupil coordinates (rho = 1 at the aperture edge).
    """
    n, m = noll_to_nm(j)
    am = abs(m)
    radial = torch.zeros_like(rho)
    for s in range((n - am) // 2 + 1):
        c = (-1) ** s * math.factorial(n - s) / (
            math.factorial(s) * math.factorial((n + am) // 2 - s) * math.factorial((n - am) // 2 - s))
        radial = radial + c * rho ** (n - 2 * s)
    if m == 0:
        return math.sqrt(n + 1) * radial
    ang = torch.cos(am * theta) if m > 0 else torch.sin(am * theta)
    return math.sqrt(2 * (n + 1)) * radial * ang


def ideal_otf(rho):
    """Optical transfer function of a perfect, unobstructed circular aperture.

    rho = spatial frequency / cutoff (D/lambda). Equals 1 at rho = 0, falls smoothly and reaches 0
    at rho = 1 with no ringing-prone edge. Accepts numpy arrays or torch tensors.
    """
    if torch.is_tensor(rho):
        r = torch.clamp(rho, max=1.0)
        return 2.0 / math.pi * (torch.arccos(r) - r * torch.sqrt(1.0 - r ** 2))
    r = np.minimum(np.asarray(rho, dtype=float), 1.0)
    return 2.0 / np.pi * (np.arccos(r) - r * np.sqrt(1.0 - r ** 2))


def polychromatic_ideal_otf(fr, telescope: Telescope, band: SpectralBand, scale: float = 1.0):
    """Flux-weighted broadband OTF of an ideal unobstructed circular aperture.

    fr: spatial frequency radius in cycles/px (numpy array or torch tensor).
    scale: ratio target_aperture_mm / telescope.aperture_mm (default 1.0).
    """
    if len(band.wavelengths_nm) == 1:
        return ideal_otf(fr / (telescope.cutoff(band.wavelengths_nm[0]) * scale))
    out = None
    for w, lam in zip(band.weights, band.wavelengths_nm):
        term = w * ideal_otf(fr / (telescope.cutoff(lam) * scale))
        out = term if out is None else out + term
    return out


def noll_covariance(js, d_over_r0: float = 1.0) -> np.ndarray:
    """Exact Kolmogorov Zernike covariance matrix <a_j a_{j'}> in float64 [rad^2].

    Evaluates Noll (1976, J. Opt. Soc. Am. 66, 207, Eq. 25) via the closed-form
    Weber-Schafheitlin discontinuous Bessel integral (NIST DLMF 10.22.57).

    js: sequence of Noll indices j >= 2 (piston j = 1 has infinite Kolmogorov variance).
    d_over_r0: ratio D / r_0 of clear aperture diameter D to Fried parameter r_0 (> 0).
    """
    dr0 = float(d_over_r0)
    if not math.isfinite(dr0) or dr0 <= 0.0:
        raise ValueError(f'd_over_r0 must be finite and > 0, got {d_over_r0!r}')
    js_list = [int(j) for j in js]
    if not js_list:
        raise ValueError('js must be non-empty')
    if any(j < 2 for j in js_list):
        raise ValueError(f'Noll Kolmogorov covariance requires j >= 2 (piston j=1 diverges), got {js_list}')

    c_d = 2.0 * ((24.0 / 5.0) * special.gamma(6.0 / 5.0)) ** (5.0 / 6.0)
    p = 8.0 / 3.0
    i_p = -(2.0 ** (-p)) * special.gamma((1.0 - p) / 2.0) / special.gamma((1.0 + p) / 2.0)
    c_phi = c_d / (4.0 * math.pi * ((2.0 * math.pi) ** (5.0 / 3.0)) * i_p)
    pref = c_phi * (0.5 ** (5.0 / 3.0)) * (2.0 / math.pi) * ((2.0 * math.pi) ** (11.0 / 3.0))
    lam = 14.0 / 3.0

    n_modes = len(js_list)
    cov = np.zeros((n_modes, n_modes), dtype=np.float64)
    scale = dr0 ** (5.0 / 3.0)
    nm_table = [noll_to_nm(j) for j in js_list]
    for a, (n, m) in enumerate(nm_table):
        for b in range(a, n_modes):
            np_, mp = nm_table[b]
            if m != mp or ((n + np_) % 2 != 0):
                continue
            mu, nu = n + 1.0, np_ + 1.0
            ws = (
                special.gamma(lam)
                * special.gamma((mu + nu - lam + 1.0) / 2.0)
                / (
                    (2.0 ** lam)
                    * special.gamma((-mu + nu + lam + 1.0) / 2.0)
                    * special.gamma((mu + nu + lam + 1.0) / 2.0)
                    * special.gamma((mu - nu + lam + 1.0) / 2.0)
                )
            )
            sign = (-1) ** ((n + np_ - 2 * abs(m)) // 2)
            val = scale * pref * sign * math.sqrt((n + 1) * (np_ + 1)) * ws
            cov[a, b] = val
            cov[b, a] = val
    return cov


def noll_cholesky(js, d_over_r0: float = 1.0, dtype=np.float64) -> np.ndarray:
    """Lower-triangular Cholesky factor L_Noll such that L_Noll @ L_Noll.T == noll_covariance(js, d_over_r0).

    Factorized in float64 and cast to `dtype` (default `np.float64`; pass `np.float32` for GPU/MPS).
    """
    js_list = [int(j) for j in js]
    if len(set(js_list)) != len(js_list):
        raise ValueError(f'js must contain distinct Noll indices for Cholesky factorization, got {js_list}')
    cov = noll_covariance(js_list, d_over_r0=d_over_r0)
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        jitter = 1e-12 * float(np.max(np.diag(cov))) * np.eye(cov.shape[0], dtype=np.float64)
        chol = np.linalg.cholesky(cov + jitter)
    return chol.astype(dtype, copy=False)


def fit_r0_from_modes(modes_dynamic, js, aperture_mm: float, wavelength_nm: float,
                      j_fit_max: int = 10, posterior_variance=None,
                      noise_variance=None, response_diag=None) -> dict[str, object]:
    """Estimate Fried's coherence length r_0 from fitted dynamic Zernike modes via unweighted OLS.

    Restricts the regression strictly to well-resolved low radial orders `5 <= j <= min(j_max, j_fit_max)`
    (default astigmatism, coma, and trefoil, excluding j = 4 defocus if static focus is unseparated and
    excluding higher radial orders attenuated by MAP Wiener shrinkage).

    When `noise_variance` (`n_bar_j = mean_k[(W_k Sigma_post,k)_jj]`) and `response_diag`
    (`a_bar_j = mean_k[(W_k C_Noll(1) W_k^T)_jj]`) are supplied by `PatchMFBD.estimate_r0`, solves the
    prior-unbiased attenuated-moment regression `emp_var[sel] - n_bar[sel] ~ s * a_bar[sel]` so that
    misspecified input `r0_mm` priors are never echoed and measurement-noise variance is subtracted
    rather than added in the weak-prior limit.

    Returns a JSON-serializable dict containing `r0_mm` (at `wavelength_nm`), `wavelength_nm`,
    `r0_500_mm`, `d_over_r0`, `fwhm_kolm_arcsec`, `fwhm_kolm_500_arcsec`, `empirical_variance`,
    `debiased_variance`, `theoretical_variance`, and `fit_js`.
    """
    ap_mm = float(aperture_mm)
    wl_nm = float(wavelength_nm)
    j_cap = int(j_fit_max)
    if not math.isfinite(ap_mm) or ap_mm <= 0.0:
        raise ValueError(f'aperture_mm must be finite and > 0, got {aperture_mm!r}')
    if not math.isfinite(wl_nm) or wl_nm <= 0.0:
        raise ValueError(f'wavelength_nm must be finite and > 0, got {wavelength_nm!r}')
    if j_cap < 5:
        raise ValueError(f'j_fit_max must be >= 5, got {j_fit_max!r}')

    if torch.is_tensor(modes_dynamic):
        arr = modes_dynamic.detach().cpu().to(torch.float64).numpy()
    else:
        arr = np.asarray(modes_dynamic, dtype=np.float64)
    js_list = [int(j) for j in js]
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] != len(js_list):
        raise ValueError(
            f'modes_dynamic must have shape (K, {len(js_list)}) with K >= 2 frames, got {arr.shape}'
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError('modes_dynamic must contain finite values')

    j_max = max(js_list)
    upper = min(j_max, j_cap)
    sel = np.array([(5 <= j <= upper) for j in js_list], dtype=bool)
    if not np.any(sel):
        raise ValueError(
            f'js={js_list} contains no modes in the calibration window 5 <= j <= {upper}'
        )

    c_noll = np.diag(noll_covariance(js_list, d_over_r0=1.0))
    emp_var = np.var(arr, axis=0, ddof=1)
    if (noise_variance is None) != (response_diag is None):
        raise ValueError('provide both noise_variance and response_diag together, or neither')

    if noise_variance is not None and response_diag is not None:
        n_bar = (noise_variance.detach().cpu().to(torch.float64).numpy().ravel()
                 if torch.is_tensor(noise_variance) else np.asarray(noise_variance, dtype=np.float64).ravel())
        a_bar = (response_diag.detach().cpu().to(torch.float64).numpy().ravel()
                 if torch.is_tensor(response_diag) else np.asarray(response_diag, dtype=np.float64).ravel())
        if n_bar.shape != (len(js_list),) or not np.all(np.isfinite(n_bar)) or np.any(n_bar < 0.0):
            raise ValueError(
                f'noise_variance must be a finite non-negative 1-D sequence of length {len(js_list)}, '
                f'got shape {n_bar.shape}'
            )
        if a_bar.shape != (len(js_list),) or not np.all(np.isfinite(a_bar)) or np.any(a_bar < 0.0):
            raise ValueError(
                f'response_diag must be a finite non-negative 1-D sequence of length {len(js_list)}, '
                f'got shape {a_bar.shape}'
            )
        denom_a = float(np.sum(a_bar[sel] ** 2))
        if denom_a <= 1e-30:
            raise ValueError('wavefront Fisher response on 5 <= j <= j_fit_max is uninformative (zero flux)')
        sig_var = emp_var - n_bar
        slope = float(np.sum(sig_var[sel] * a_bar[sel]) / denom_a)
        total_var = np.where(a_bar > 1e-30, sig_var * (c_noll / np.maximum(a_bar, 1e-30)), 0.0)
    elif posterior_variance is not None:
        if torch.is_tensor(posterior_variance):
            post_var = posterior_variance.detach().cpu().to(torch.float64).numpy().ravel()
        else:
            post_var = np.asarray(posterior_variance, dtype=np.float64).ravel()
        if post_var.shape != (len(js_list),) or not np.all(np.isfinite(post_var)) or np.any(post_var < 0.0):
            raise ValueError(
                f'posterior_variance must be a finite non-negative 1-D sequence of length {len(js_list)}, '
                f'got shape {post_var.shape}'
            )
        total_var = emp_var + post_var
        slope = float(np.sum(total_var[sel] * c_noll[sel]) / np.sum(c_noll[sel] ** 2))
    else:
        total_var = emp_var.copy()
        slope = float(np.sum(total_var[sel] * c_noll[sel]) / np.sum(c_noll[sel] ** 2))

    if slope <= 0.0:
        raise ValueError('debiased dynamic mode variance on 5 <= j <= j_fit_max must be strictly positive')

    d_over_r0 = float(slope ** (3.0 / 5.0))
    r0_mm = ap_mm / d_over_r0
    fwhm_kolm_arcsec = float(0.98 * (wl_nm * 1e-9) / (r0_mm * 1e-3) / ARCSEC)
    r0_500_mm = float(r0_mm * ((500.0 / wl_nm) ** 1.2))
    fwhm_kolm_500_arcsec = float(0.98 * 500e-9 / (r0_500_mm * 1e-3) / ARCSEC)

    return {
        'r0_mm': r0_mm,
        'wavelength_nm': wl_nm,
        'r0_500_mm': r0_500_mm,
        'd_over_r0': d_over_r0,
        'fwhm_kolm_arcsec': fwhm_kolm_arcsec,
        'fwhm_kolm_500_arcsec': fwhm_kolm_500_arcsec,
        'empirical_variance': emp_var.tolist(),
        'debiased_variance': total_var.tolist(),
        'theoretical_variance': (c_noll * (d_over_r0 ** (5.0 / 3.0))).tolist(),
        'fit_js': [j for j, m in zip(js_list, sel) if m],
    }


__all__ = [
    'ARCSEC',
    'SpectralBand',
    'Telescope',
    'ciddor_refractivity',
    'fit_r0_from_modes',
    'ideal_otf',
    'noll_cholesky',
    'noll_covariance',
    'noll_to_nm',
    'polychromatic_ideal_otf',
    'preset_bands',
    'zernike',
]
