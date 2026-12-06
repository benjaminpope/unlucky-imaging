"""Broadband optical passbands, Stieltjes wavenumber quadrature, and Ciddor (1996) dispersion.

Optical propagation in `PatchMFBD.otf()` depends on inverse wavelength (wavenumber sigma = 1/lambda):
the pupil radius on the FFT grid scales as D / lambda, wavefront phase scales as 2*pi * OPD / lambda,
and dry-air refractivity (n - 1) is rational in sigma^2. Given a continuous spectral throughput curve
W(lambda) = T_filter(lambda) * T_optics(lambda) * QE(lambda) * S_photon(lambda) >= 0, this module
constructs an M-node Gaussian quadrature rule {(lambda_q, w_q)} in wavenumber sigma = 1 / lambda via
the discrete Stieltjes recurrence and Golub-Welsch (1969) tridiagonal eigendecomposition in float64,
reproducing all wavenumber moments <lambda^-m> for m = 0 .. 2M - 1 to machine precision.
"""
from dataclasses import dataclass
import math
import pathlib
from typing import Sequence
import warnings

import numpy as np

ARCSEC = math.pi / 180.0 / 3600.0  # radians per arcsecond

_H_PLANCK = 6.62607015e-34
_C_LIGHT = 2.99792458e8
_K_BOLTZ = 1.380649e-23
_HC_OVER_K_NM_K = (_H_PLANCK * _C_LIGHT / _K_BOLTZ) * 1e9  # ~1.43877688e7 nm * K

NAMED_SEDS = {
    'solar': (5778.0, False),
    'sun': (5778.0, False),
    'antares': (3660.0, True),
    'achernar': (15000.0, False),
    'vega': (9600.0, False),
}


def ciddor_refractivity(lam_nm, pressure_hpa: float = 1006.0, temp_c: float = 20.0):
    """Dry-air refractivity (n - 1) from Ciddor (1996, Appl. Opt. 35, 1566), scaled to (P, T).

    lam_nm: wavelength(s) in nanometres (scalar or array-like).
    pressure_hpa: ambient dry-air pressure in hPa (mbar), strictly positive.
    temp_c: ambient temperature in degrees Celsius (> -273.15 C).
    """
    p_val = float(pressure_hpa)
    t_val = float(temp_c)
    if not math.isfinite(p_val) or p_val <= 0.0:
        raise ValueError(f'pressure_hpa must be finite and > 0, got {pressure_hpa!r}')
    if not math.isfinite(t_val) or t_val <= -273.15:
        raise ValueError(f'temp_c must be finite and > -273.15 C, got {temp_c!r}')
    scalar = np.ndim(lam_nm) == 0
    lam = np.asarray(lam_nm, dtype=np.float64)
    if np.any(~np.isfinite(lam)) or np.any(lam <= 0):
        raise ValueError('wavelengths must be finite and strictly positive')
    sig_um2 = (1e3 / lam) ** 2  # wavenumber squared in um^-2
    # Standard dry air at 15 C (288.15 K), 1013.25 hPa, 450 ppm CO2 (Ciddor 1996, Eq. 1)
    n_std_1e8 = 5792105.0 / (238.0185 - sig_um2) + 167917.0 / (57.362 - sig_um2)
    scale = (p_val / 1013.25) * (288.15 / (t_val + 273.15))
    out = 1e-8 * n_std_1e8 * scale
    return float(out) if scalar else out


def _trapezoid_weights(lam: np.ndarray) -> np.ndarray:
    """Composite trapezoidal integration weights d_lambda on a strictly increasing 1-D grid."""
    if lam.size == 1:
        return np.ones(1, dtype=np.float64)
    dl = np.empty_like(lam, dtype=np.float64)
    dl[0] = 0.5 * (lam[1] - lam[0])
    dl[-1] = 0.5 * (lam[-1] - lam[-2])
    if lam.size > 2:
        dl[1:-1] = 0.5 * (lam[2:] - lam[:-2])
    return dl


def stieltjes_wavenumber_quadrature(lam_nm, throughput, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Compress a non-negative spectral throughput W(lambda) into n_nodes optimal quadrature points.

    Uses a centred/scaled float64 Stieltjes orthogonal polynomial recurrence in wavenumber
    sigma = 1 / lambda followed by symmetric tridiagonal Golub-Welsch eigendecomposition.
    Returns (wavelengths_nm, weights) in ascending wavelength order, with weights summing to 1.
    """
    m_req = int(n_nodes)
    if m_req < 1:
        raise ValueError(f'n_nodes must be >= 1, got {n_nodes}')
    lam = np.asarray(lam_nm, dtype=np.float64).ravel()
    w_raw = np.asarray(throughput, dtype=np.float64).ravel()
    if lam.size != w_raw.size or lam.size == 0:
        raise ValueError('lam_nm and throughput must be non-empty 1-D arrays of equal length')
    if np.any(~np.isfinite(lam)) or np.any(lam <= 0):
        raise ValueError('lam_nm must contain finite strictly positive wavelengths')
    if np.any(~np.isfinite(w_raw)):
        raise ValueError('throughput must be finite')

    if lam.size > 1 and np.any(np.diff(lam) <= 0):
        order_in = np.argsort(lam)
        lam = lam[order_in]
        w_raw = w_raw[order_in]
        if np.any(np.diff(lam) <= 0):
            raise ValueError('lam_nm must contain distinct wavelengths')

    w_pos = np.maximum(w_raw, 0.0)
    pmf = w_pos * _trapezoid_weights(lam)
    tot = float(np.sum(pmf))
    if tot <= 0.0:
        raise ValueError('throughput integral must be strictly positive')
    pmf /= tot

    keep = pmf > 1e-15 * float(np.max(pmf))
    sigma = 1.0 / lam[keep]
    w = pmf[keep]
    w /= float(np.sum(w))

    if m_req == 1 or sigma.size == 1:
        sig_mean = float(np.sum(w * sigma))
        return np.array([1.0 / sig_mean], dtype=np.float64), np.array([1.0], dtype=np.float64)
    if m_req >= sigma.size:
        lam_out = 1.0 / sigma
        order = np.argsort(lam_out)
        return lam_out[order], w[order]

    s_mean = float(np.sum(w * sigma))
    s_std = math.sqrt(max(float(np.sum(w * (sigma - s_mean) ** 2)), 1e-30))
    x = (sigma - s_mean) / s_std

    alpha = np.zeros(m_req, dtype=np.float64)
    beta = np.zeros(m_req - 1, dtype=np.float64)
    p_prev = np.zeros_like(x)
    p_curr = np.ones_like(x)
    norm2_prev = 1.0
    m_act = m_req

    for k in range(m_req):
        w_p2 = w * (p_curr ** 2)
        norm2_curr = float(np.sum(w_p2))
        if norm2_curr <= 1e-28:
            m_act = k
            break
        alpha[k] = float(np.sum(x * w_p2)) / norm2_curr
        if k > 0:
            beta[k - 1] = math.sqrt(norm2_curr / norm2_prev)
        if k < m_req - 1:
            b2 = (norm2_curr / norm2_prev) if k > 0 else 0.0
            p_next = (x - alpha[k]) * p_curr - b2 * p_prev
            p_prev, p_curr = p_curr, p_next
            norm2_prev = norm2_curr

    alpha = alpha[:m_act]
    beta = beta[:max(m_act - 1, 0)]
    jacobi = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
    eigvals, eigvecs = np.linalg.eigh(jacobi)
    sig_nodes = s_mean + s_std * eigvals
    lam_nodes = 1.0 / sig_nodes
    weights = eigvecs[0, :] ** 2
    weights /= float(np.sum(weights))
    order = np.argsort(lam_nodes)
    return lam_nodes[order], weights[order]


def validate_zenith_deg(zenith_deg: float) -> float:
    """Validate that zenith distance z is finite and satisfies 0 <= z < 89 degrees."""
    z = float(zenith_deg)
    if not math.isfinite(z) or not (0.0 <= z < 89.0):
        raise ValueError(f'zenith_deg must satisfy 0 <= zenith_deg < 89 degrees, got {zenith_deg!r}')
    return z


def auto_n_wavelengths(lam_nm, throughput, aperture_mm: float | None = None, zenith_deg: float = 0.0,
                       pressure_hpa: float = 1006.0, temp_c: float = 20.0,
                       d_over_r0: float | None = None, r0_mm: float | None = None) -> int:
    """Automatic odd quadrature node count M_auto in [1, 31] preventing Airy ringing and ADR beading.

    Node count is set by the stricter of two Nyquist-like overlap criteria:
      1. Radial diffraction-ring / speckle-halo filling: across the inner N_rings = max(7.25, 0.55 * D/r0)
         rings (7.25 Airy rings at mild seeing, scaling linearly with D/r0 when D/r0 > 13), chromatic
         radial stretch spans N_rings * (Delta_lambda / lambda_mean) * (lambda / D). Keeping inter-node
         spacing <= 0.5 * (lambda / D) requires M >= ceil(2 * N_rings * frac_bw) + 1,
         with effective bandwidth max(FWHM, 3.0 * sigma_lambda) (since a top-hat has width sqrt(12)*sigma
         ~ 3.46*sigma while skewed silicon-tail passbands under-report peak-relative FWHM). Narrowband
         emission filters (frac_bw < 0.03, where chromatic smearing starts beyond the >30th Airy ring)
         use M = 1.
      2. Intra-band ADR overlap ("string-of-pearls" guard): over the central 96% photon-flux span
         [q_0.02, q_0.98] (avoiding zero-weight wing extrapolation), differential refraction smears
         the PSF by Delta_theta_ADR. Whenever Delta_theta_ADR exceeds 1/8 of the blue-edge Airy scale
         lambda_min / D (`ratio = 2 * Delta_theta_ADR / (lambda_min / D) > 0.25`, using a 200 mm
         default amateur planetary aperture if `aperture_mm` is unspecified), `ceil(ratio) + 1` keeps
         adjacent spectral PSFs within <= 0.5 * (lambda_min / D). Clamped at M_max = 31 with a warning.
    """
    z_deg = validate_zenith_deg(zenith_deg)
    dr0_val = None
    if d_over_r0 is not None:
        dr0_val = float(d_over_r0)
        if not math.isfinite(dr0_val) or dr0_val <= 0.0:
            raise ValueError(f'd_over_r0 must be finite and > 0, got {d_over_r0!r}')
    r0_500_val = None
    if r0_mm is not None:
        r0_500_val = float(r0_mm)
        if not math.isfinite(r0_500_val) or r0_500_val <= 0.0:
            raise ValueError(f'r0_mm must be finite and > 0, got {r0_mm!r}')
    lam = np.asarray(lam_nm, dtype=np.float64).ravel()
    w_raw = np.maximum(np.asarray(throughput, dtype=np.float64).ravel(), 0.0)
    if lam.size <= 1:
        return 1
    if np.any(np.diff(lam) <= 0):
        order = np.argsort(lam)
        lam, w_raw = lam[order], w_raw[order]
    pmf = w_raw * _trapezoid_weights(lam)
    tot = float(np.sum(pmf))
    if tot <= 0.0:
        raise ValueError('throughput integral must be strictly positive')
    pmf /= tot

    lam_mean = float(np.sum(pmf * lam))
    std_lam = math.sqrt(max(float(np.sum(pmf * (lam - lam_mean) ** 2)), 0.0))
    above_half = lam[w_raw >= 0.5 * float(np.max(w_raw))]
    fwhm_hm = float(above_half[-1] - above_half[0]) if above_half.size >= 2 else 0.0
    bw_eff = max(fwhm_hm, 3.0 * std_lam)
    frac_bw = bw_eff / lam_mean

    cdf = np.cumsum(pmf)
    lam_lo = float(lam[np.searchsorted(cdf, 0.02)])
    if dr0_val is None and r0_500_val is not None:
        d_mm = float(aperture_mm) if aperture_mm is not None else 200.0
        r0_blue_mm = r0_500_val * ((lam_lo / 500.0) ** 1.2)
        dr0_val = d_mm / r0_blue_mm

    n_rings = max(7.25, 0.55 * dr0_val) if (dr0_val is not None and dr0_val > 13.0) else 7.25
    m_bw = 1 if frac_bw < 0.03 else int(math.ceil(2.0 * n_rings * frac_bw)) + 1

    m_adr = 1
    if z_deg > 0.0:
        lam_hi = float(lam[min(np.searchsorted(cdf, 0.98), lam.size - 1)])
        dn = abs(ciddor_refractivity(lam_lo, pressure_hpa, temp_c)
                 - ciddor_refractivity(lam_hi, pressure_hpa, temp_c))
        dtheta_adr_rad = dn * math.tan(math.radians(z_deg))
        d_m = (float(aperture_mm) if aperture_mm is not None else 200.0) * 1e-3
        airy_rad = (lam_lo * 1e-9) / d_m
        ratio = 2.0 * dtheta_adr_rad / airy_rad
        if ratio > 0.25:
            m_adr = int(math.ceil(ratio)) + 1

    m = max(m_bw, m_adr)
    if m > 1 and m % 2 == 0:
        m += 1
    if m > 31:
        warnings.warn(
            f'auto_n_wavelengths clamped from {m} to 31; extreme atmospheric dispersion suggests '
            'using an atmospheric dispersion corrector (ADC) or an explicit --n-wavelengths override',
            RuntimeWarning,
            stacklevel=2,
        )
        return 31
    return int(max(m, 1))


@dataclass(frozen=True)
class SpectralBand:
    """Discretized polychromatic spectral response for one camera channel."""
    name: str
    wavelengths_nm: tuple[float, ...]
    weights: tuple[float, ...]

    def __post_init__(self):
        lams = np.asarray(self.wavelengths_nm, dtype=np.float64).ravel()
        wts = np.asarray(self.weights, dtype=np.float64).ravel()
        if lams.size == 0 or lams.size != wts.size:
            raise ValueError('wavelengths_nm and weights must be non-empty sequences of equal length')
        if np.any(~np.isfinite(lams)) or np.any(lams <= 0):
            raise ValueError('wavelengths_nm must be finite and strictly positive')
        if np.any(~np.isfinite(wts)) or np.any(wts <= 0):
            raise ValueError('weights must be finite and strictly positive')
        if lams.size > 1 and np.any(np.diff(lams) < 0):
            order = np.argsort(lams)
            lams = lams[order]
            wts = wts[order]
        if lams.size > 1 and np.any(np.diff(lams) <= 0):
            raise ValueError('wavelengths_nm must contain strictly distinct wavelengths')
        wts = wts / float(np.sum(wts))
        object.__setattr__(self, 'wavelengths_nm', tuple(float(x) for x in lams))
        object.__setattr__(self, 'weights', tuple(float(x) for x in wts))

    @classmethod
    def monochromatic(cls, wavelength_nm: float, name: str = 'mono') -> 'SpectralBand':
        """Single-wavelength (M = 1) spectral band."""
        return cls(name=name, wavelengths_nm=(float(wavelength_nm),), weights=(1.0,))

    @classmethod
    def from_throughput(cls, lam_nm, throughput, n_wavelengths: int | str = 'auto',
                        aperture_mm: float | None = None, zenith_deg: float = 0.0,
                        pressure_hpa: float = 1006.0, temp_c: float = 20.0,
                        name: str = 'custom', d_over_r0: float | None = None,
                        r0_mm: float | None = None) -> 'SpectralBand':
        """Compress a continuous spectral response curve into M Stieltjes wavenumber nodes."""
        if d_over_r0 is not None:
            dr0 = float(d_over_r0)
            if not math.isfinite(dr0) or dr0 <= 0.0:
                raise ValueError(f'd_over_r0 must be finite and > 0, got {d_over_r0!r}')
        if r0_mm is not None:
            r0_v = float(r0_mm)
            if not math.isfinite(r0_v) or r0_v <= 0.0:
                raise ValueError(f'r0_mm must be finite and > 0, got {r0_mm!r}')
        if isinstance(n_wavelengths, str):
            if n_wavelengths.strip().lower() != 'auto':
                n_nodes = int(n_wavelengths)
            else:
                n_nodes = auto_n_wavelengths(lam_nm, throughput, aperture_mm=aperture_mm,
                                             zenith_deg=zenith_deg, pressure_hpa=pressure_hpa,
                                             temp_c=temp_c, d_over_r0=d_over_r0, r0_mm=r0_mm)
        else:
            n_nodes = int(n_wavelengths)
        lams, wts = stieltjes_wavenumber_quadrature(lam_nm, throughput, n_nodes)
        return cls(name=name, wavelengths_nm=tuple(float(x) for x in lams),
                   weights=tuple(float(x) for x in wts))

    @classmethod
    def from_file(cls, path, n_wavelengths: int | str = 'auto', sed: str | float | None = None,
                  aperture_mm: float | None = None, zenith_deg: float = 0.0,
                  pressure_hpa: float = 1006.0, temp_c: float = 20.0,
                  name: str | None = None, d_over_r0: float | None = None,
                  r0_mm: float | None = None) -> 'SpectralBand':
        """Load a two-column (wavelength_nm, throughput) ASCII or CSV curve."""
        p = pathlib.Path(path)
        rows = []
        for raw_line in p.read_text().splitlines():
            line = raw_line.split('#', 1)[0].strip()
            if not line:
                continue
            parts = [tok for tok in line.replace(',', ' ').replace('\t', ' ').split() if tok]
            if len(parts) < 2:
                continue
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                if not rows:
                    continue  # skip header line
                raise
        if len(rows) < 2:
            raise ValueError(f'{p} must contain at least two (wavelength_nm, throughput) rows')
        arr = np.asarray(rows, dtype=np.float64)
        lam, thr = arr[:, 0], np.maximum(arr[:, 1], 0.0)
        if sed is not None:
            thr = thr * blackbody_photon_sed(lam, sed)
        return cls.from_throughput(lam, thr, n_wavelengths=n_wavelengths, aperture_mm=aperture_mm,
                                   zenith_deg=zenith_deg, pressure_hpa=pressure_hpa, temp_c=temp_c,
                                   name=name or p.stem, d_over_r0=d_over_r0, r0_mm=r0_mm)

    @property
    def effective_wavelength_nm(self) -> float:
        """Harmonic (diffraction-weighted) centroid 1 / sum(w_q / lambda_q)."""
        if len(self.wavelengths_nm) == 1:
            return self.wavelengths_nm[0]
        return 1.0 / sum(w / lam for w, lam in zip(self.weights, self.wavelengths_nm))

    @property
    def min_wavelength_nm(self) -> float:
        """Blue-edge quadrature node wavelength in nm."""
        return self.wavelengths_nm[0]

    @property
    def max_wavelength_nm(self) -> float:
        """Red-edge quadrature node wavelength in nm."""
        return self.wavelengths_nm[-1]


def adr_shifts_arcsec(band: SpectralBand, zenith_deg: float, pressure_hpa: float = 1006.0,
                      temp_c: float = 20.0) -> np.ndarray:
    """Intra-band atmospheric dispersion shifts (arcsec toward zenith) relative to band centroid."""
    z_deg = validate_zenith_deg(zenith_deg)
    n_q = ciddor_refractivity(band.wavelengths_nm, pressure_hpa=pressure_hpa, temp_c=temp_c)
    n_bar = float(np.sum(np.asarray(band.weights, dtype=np.float64) * n_q))
    return (n_q - n_bar) * math.tan(math.radians(z_deg)) / ARCSEC


def chromatic_beam_shear_mm(band: SpectralBand, zenith_deg: float, layer_height_km: float = 10.0,
                            scale_height_km: float = 8.4, pressure_hpa: float = 1006.0,
                            temp_c: float = 20.0) -> float:
    """Transverse chromatic beam shear (mm) at altitude `layer_height_km` across a SpectralBand.

    Evaluates Wallner (1977, J. Opt. Soc. Am. 67, 407) / Devaney et al. (2008, Appl. Opt. 47, 1072)
    exponential-atmosphere refractive path separation:
        Delta_x_shear = Delta_n_{0.02-0.98} * H_mm * (1 - exp(-h / H)) * tan(z) * sec(z).
    """
    z_deg = validate_zenith_deg(zenith_deg)
    h_km = float(layer_height_km)
    H_km = float(scale_height_km)
    if not math.isfinite(h_km) or h_km < 0.0:
        raise ValueError(f'layer_height_km must be finite and >= 0, got {layer_height_km!r}')
    if not math.isfinite(H_km) or H_km <= 0.0:
        raise ValueError(f'scale_height_km must be finite and > 0, got {scale_height_km!r}')
    n_q = np.atleast_1d(ciddor_refractivity(band.wavelengths_nm, pressure_hpa=pressure_hpa, temp_c=temp_c))
    if n_q.size <= 1 or z_deg == 0.0 or h_km == 0.0:
        return 0.0
    cdf = np.cumsum(np.asarray(band.weights, dtype=np.float64))
    i_lo = int(np.searchsorted(cdf, 0.02))
    i_hi = min(int(np.searchsorted(cdf, 0.98)), n_q.size - 1)
    dn = abs(float(n_q[i_lo]) - float(n_q[i_hi]))
    z_rad = math.radians(z_deg)
    return float(dn * (H_km * 1e6) * (-math.expm1(-h_km / H_km)) * math.tan(z_rad) / math.cos(z_rad))


def imx183_mono_qe(lam_nm, include_ar_window: bool = True) -> np.ndarray:
    """Back-illuminated Sony IMX183CLK-J monochrome CMOS quantum efficiency (digitized from Sony / ZWO
    ASI183MM Pro published QE curve, peak 0.84 at 530 nm; optionally x ZWO D32-2-AR protective window)."""
    lam = np.asarray(lam_nm, dtype=np.float64)
    lam_pts = np.array([350, 380, 400, 425, 450, 480, 500, 530, 560, 600, 650, 700, 750, 800, 850, 900, 950, 1000, 1050],
                       dtype=np.float64)
    qe_pts = np.array([0.22, 0.42, 0.56, 0.68, 0.76, 0.81, 0.83, 0.84, 0.81, 0.73, 0.62, 0.49, 0.36, 0.24, 0.15, 0.08,
                       0.04, 0.015, 0.005], dtype=np.float64)
    qe = np.interp(lam, lam_pts, qe_pts, left=0.0, right=0.0)
    if include_ar_window:
        ar_lam = np.array([350, 380, 410, 450, 700, 850, 950, 1050], dtype=np.float64)
        ar_tr = np.array([0.70, 0.88, 0.96, 0.98, 0.98, 0.95, 0.90, 0.85], dtype=np.float64)
        qe = qe * np.interp(lam, ar_lam, ar_tr, left=0.5, right=0.8)
    return qe


def canon_l_transmission(lam_nm) -> np.ndarray:
    """Representative multi-element fluorite/UD telephoto lens glass + sub-wavelength anti-reflection
    coating transmission (flint-glass UV roll-off below 390 nm, ~88-90% plateau across 480-800 nm)."""
    lam = np.asarray(lam_nm, dtype=np.float64)
    pts_l = np.array([350, 375, 400, 430, 480, 650, 800, 950, 1050], dtype=np.float64)
    pts_t = np.array([0.02, 0.30, 0.68, 0.82, 0.88, 0.90, 0.88, 0.82, 0.75], dtype=np.float64)
    return np.interp(lam, pts_l, pts_t, left=0.0, right=0.7)


def _top_hat(lam: np.ndarray, lam_on: float, lam_off: float, peak: float = 0.97, edge: float = 3.5) -> np.ndarray:
    """Hard-coated interference filter profile with OD4 out-of-band blocking."""
    tr = peak * 0.25 * (1.0 + np.tanh((lam - lam_on) / edge)) * (1.0 - np.tanh((lam - lam_off) / edge))
    return np.where(tr < 1e-4 * peak, 0.0, tr)


def starvis_bayer_rgb(lam_nm, uvir_cut: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sony Starvis / Starvis-2 colour CMOS (IMX224/462/585/678 datasheet family) on-chip organic pigment
    CFA R, G, B responses (peaks ~460 nm B, ~532 nm G, ~582 nm R cut-on), multiplied when `uvir_cut=True`
    by a standard 402-695 nm UV/IR-cut window blocking the >770 nm silicon dye transparency leak."""
    lam = np.asarray(lam_nm, dtype=np.float64)
    si_qe = np.clip(0.85 - 0.05 * (lam - 530.0) / 150.0 - 0.18 * ((lam - 550.0) / 180.0) ** 2, 0.05, 0.95)
    r_dye = 0.5 * (1.0 + np.tanh((lam - 582.0) / 14.0))
    g_dye = np.exp(-0.5 * ((lam - 532.0) / 38.0) ** 2) + 0.14 * np.exp(-0.5 * ((lam - 610.0) / 40.0) ** 2)
    b_dye = np.exp(-0.5 * ((lam - 460.0) / 34.0) ** 2) + 0.06 * np.exp(-0.5 * ((lam - 535.0) / 38.0) ** 2)
    if not uvir_cut:
        nir_leak = 0.5 * (1.0 + np.tanh((lam - 770.0) / 25.0))
        g_dye = np.maximum(g_dye, 0.75 * nir_leak)
        b_dye = np.maximum(b_dye, 0.70 * nir_leak)
    win = _top_hat(lam, 402.0, 695.0, peak=0.96, edge=4.0) if uvir_cut else np.ones_like(lam)
    return win * si_qe * r_dye, win * si_qe * g_dye, win * si_qe * b_dye


def blackbody_photon_sed(lam_nm, temp_k: float | str = 5778.0, m_giant_tio: bool = False) -> np.ndarray:
    """Relative photon spectral energy distribution S_photon(lambda) per unit wavelength.

    Planck photon radiance proportional to lambda^-4 / (exp(hc / (lambda k_B T)) - 1). When
    `m_giant_tio=True` (or `temp_k='antares'`), applies an approximate M-supergiant TiO alpha/gamma
    molecular absorption blanket across the 516, 555, 595, 622, and 712 nm bandheads (cf. Valenti,
    Piskunov & Johns-Krull 1998, ApJ 498, 851).

    temp_k: finite blackbody temperature > 0 K, or one of 'solar' (5778 K), 'antares' (3660 K + TiO),
            'achernar' (15000 K), 'vega' (9600 K), or 'flat' (constant photon rate per nm).
    """
    lam = np.asarray(lam_nm, dtype=np.float64)
    if isinstance(temp_k, str):
        key = temp_k.strip().lower()
        if key == 'flat':
            return np.ones_like(lam, dtype=np.float64)
        if key in NAMED_SEDS:
            t_val, tio_default = NAMED_SEDS[key]
            m_giant_tio = m_giant_tio or tio_default
        else:
            try:
                t_val = float(key)
            except ValueError as exc:
                raise ValueError(f'unknown SED {temp_k!r}; choose from {sorted((*NAMED_SEDS, "flat"))} '
                                 'or give a Kelvin temperature') from exc
    else:
        t_val = float(temp_k)
    if not math.isfinite(t_val) or t_val <= 0.0:
        raise ValueError(f'blackbody temperature must be finite and > 0 K, got {temp_k!r}')

    exponent = np.clip(_HC_OVER_K_NM_K / (lam * t_val), 1e-12, 500.0)
    ph = (lam / 550.0) ** -4.0 / np.expm1(exponent)
    if m_giant_tio:
        tio = (1.0
               - 0.42 * np.exp(-0.5 * ((lam - 516.0) / 18.0) ** 2)
               - 0.48 * np.exp(-0.5 * ((lam - 555.0) / 22.0) ** 2)
               - 0.45 * np.exp(-0.5 * ((lam - 595.0) / 18.0) ** 2)
               - 0.35 * np.exp(-0.5 * ((lam - 622.0) / 12.0) ** 2)
               - 0.25 * np.exp(-0.5 * ((lam - 712.0) / 14.0) ** 2))
        ph = ph * np.clip(tio, 0.2, 1.0)
    peak = float(np.max(ph))
    return ph / peak if peak > 0 else ph


MONO_FILTER_SPECS = {
    'sloan_g': (401.0, 550.0, 0.97, 3.0),
    'sloan_r': (562.0, 695.0, 0.97, 3.0),
    'sloan_i': (695.0, 844.0, 0.97, 3.5),
    'zwo_g': (490.0, 575.0, 0.95, 3.5),
    'zwo_r': (585.0, 685.0, 0.95, 3.5),
    'zwo_b': (400.0, 500.0, 0.95, 3.5),
    'luminance': (400.0, 690.0, 0.96, 4.5),
    'halpha': (654.3, 658.3, 0.93, 0.6),
    'sii': (670.4, 674.4, 0.93, 0.6),
}

_PRESET_ALIASES = {
    'bayer': 'bayer_starvis',
    'green': 'zwo_g',
    'red': 'zwo_r',
    'blue': 'zwo_b',
    'lum': 'luminance',
    'uvir': 'luminance',
    'ha': 'halpha',
    'sdss_g': 'sloan_g',
    'sdss_r': 'sloan_r',
    'sdss_i': 'sloan_i',
    "g'": 'sloan_g',
    "r'": 'sloan_r',
    "i'": 'sloan_i',
}

PRESET_NAMES = ('bayer_starvis', *MONO_FILTER_SPECS.keys(), 'ir685')


def preset_bands(name: str, n_wavelengths: int | str = 'auto', sed: str | float = 'solar',
                 aperture_mm: float | None = None, zenith_deg: float = 0.0,
                 pressure_hpa: float = 1006.0, temp_c: float = 20.0,
                 include_lens: bool = False,
                 d_over_r0: float | None = None,
                 r0_mm: float | None = None) -> SpectralBand | tuple[SpectralBand, SpectralBand, SpectralBand]:
    """Return built-in broadband/narrowband SpectralBand(s).

    'bayer_starvis' returns a 3-tuple (band_R, band_G, band_B) for colour Bayer cameras.
    Monochrome filter names ('sloan_r', 'sloan_g', 'sloan_i', 'zwo_g'/'green', 'zwo_r', 'zwo_b',
    'luminance', 'halpha', 'sii', 'ir685') return a single SpectralBand.
    """
    key = name.strip().lower()
    canonical = _PRESET_ALIASES.get(key, key)
    lam = np.linspace(350.0, 1050.0, 1401)
    src = blackbody_photon_sed(lam, sed)
    lens = canon_l_transmission(lam) if include_lens else 1.0

    if canonical == 'bayer_starvis':
        r_c, g_c, b_c = starvis_bayer_rgb(lam, uvir_cut=True)
        return tuple(
            SpectralBand.from_throughput(lam, ch * lens * src, n_wavelengths=n_wavelengths,
                                         aperture_mm=aperture_mm, zenith_deg=zenith_deg,
                                         pressure_hpa=pressure_hpa, temp_c=temp_c,
                                         name=f'bayer_starvis_{lbl}', d_over_r0=d_over_r0, r0_mm=r0_mm)
            for lbl, ch in (('R', r_c), ('G', g_c), ('B', b_c))
        )

    qe = imx183_mono_qe(lam, include_ar_window=True) * lens * src
    if canonical in MONO_FILTER_SPECS:
        l_on, l_off, peak, edge = MONO_FILTER_SPECS[canonical]
        filt = _top_hat(lam, l_on, l_off, peak=peak, edge=edge)
        return SpectralBand.from_throughput(lam, filt * qe, n_wavelengths=n_wavelengths,
                                            aperture_mm=aperture_mm, zenith_deg=zenith_deg,
                                            pressure_hpa=pressure_hpa, temp_c=temp_c,
                                            name=canonical, d_over_r0=d_over_r0, r0_mm=r0_mm)
    if canonical == 'ir685':
        filt = 0.96 * 0.5 * (1.0 + np.tanh((lam - 685.0) / 4.0))
        filt = np.where(filt < 1e-4 * 0.96, 0.0, filt)
        return SpectralBand.from_throughput(lam, filt * qe, n_wavelengths=n_wavelengths,
                                            aperture_mm=aperture_mm, zenith_deg=zenith_deg,
                                            pressure_hpa=pressure_hpa, temp_c=temp_c,
                                            name='ir685', d_over_r0=d_over_r0, r0_mm=r0_mm)

    raise ValueError(f'unknown bandpass preset {name!r}; valid presets are { list(PRESET_NAMES) }')


def normalize_bands(wavelengths_nm=None, bands=None, n_channels: int | None = None) -> tuple[SpectralBand, ...]:
    """Convert wavelengths_nm or SpectralBand(s) into a validated tuple of SpectralBand objects."""
    if bands is not None:
        if isinstance(bands, SpectralBand):
            out = (bands,)
        elif isinstance(bands, Sequence) and all(isinstance(b, SpectralBand) for b in bands):
            out = tuple(bands)
        else:
            raise TypeError('bands must be a SpectralBand or a sequence of SpectralBand objects')
    elif wavelengths_nm is not None:
        wl = np.asarray(wavelengths_nm, dtype=float).ravel()
        out = tuple(SpectralBand.monochromatic(float(w)) for w in wl)
    else:
        raise ValueError('provide either wavelengths_nm or bands')

    if n_channels is not None and len(out) != n_channels:
        raise ValueError(f'{n_channels} channel masks but {len(out)} wavelengths/bands')
    return out


def resolve_bandpass(bandpass=None, wavelengths_nm=None, camera: str = 'bayer',
                     n_wavelengths: int | str = 'auto', sed: str | float = 'solar',
                     aperture_mm: float | None = None, zenith_deg: float = 0.0,
                     pressure_hpa: float = 1006.0, temp_c: float = 20.0,
                     d_over_r0: float | None = None,
                     r0_mm: float | None = None) -> tuple[SpectralBand, ...]:
    """Resolve user-supplied bandpass / wavelengths_nm options into a tuple of C SpectralBand(s)."""
    z_deg = validate_zenith_deg(zenith_deg)
    if d_over_r0 is not None:
        dr0 = float(d_over_r0)
        if not math.isfinite(dr0) or dr0 <= 0.0:
            raise ValueError(f'd_over_r0 must be finite and > 0, got {d_over_r0!r}')
    if r0_mm is not None:
        r0_v = float(r0_mm)
        if not math.isfinite(r0_v) or r0_v <= 0.0:
            raise ValueError(f'r0_mm must be finite and > 0, got {r0_mm!r}')
    n_ch = 3 if camera == 'bayer' else 1
    if bandpass is not None and wavelengths_nm is not None:
        raise ValueError('give either wavelengths_nm or bandpass, not both')

    if wavelengths_nm is not None:
        wl = np.asarray(wavelengths_nm, dtype=float).ravel()
        if wl.size != n_ch:
            raise ValueError(f'{camera} data need {n_ch} wavelength(s), got {wl.size}')
        names = ('R', 'G', 'B') if n_ch == 3 else ('mono',)
        return tuple(SpectralBand.monochromatic(float(w), name=nm) for w, nm in zip(wl, names))

    if bandpass is None:
        if camera == 'bayer':
            bandpass = 'bayer_starvis'
        else:
            return (SpectralBand.monochromatic(550.0, name='mono'),)

    def _resolve_one(spec):
        if isinstance(spec, SpectralBand):
            return (spec,)
        if isinstance(spec, (str, pathlib.Path)):
            bp_str = str(spec)
            key = bp_str.strip().lower()
            if key in PRESET_NAMES or key in _PRESET_ALIASES:
                res = preset_bands(key, n_wavelengths=n_wavelengths, sed=sed, aperture_mm=aperture_mm,
                                   zenith_deg=z_deg, pressure_hpa=pressure_hpa, temp_c=temp_c,
                                   d_over_r0=d_over_r0, r0_mm=r0_mm)
                return res if isinstance(res, tuple) else (res,)
            p = pathlib.Path(bp_str)
            if p.is_file():
                return (SpectralBand.from_file(p, n_wavelengths=n_wavelengths, sed=sed,
                                               aperture_mm=aperture_mm, zenith_deg=z_deg,
                                               pressure_hpa=pressure_hpa, temp_c=temp_c,
                                               d_over_r0=d_over_r0, r0_mm=r0_mm),)
            raise ValueError(f'unknown bandpass preset or missing file: {spec!r}')
        raise TypeError(f'bandpass must be a SpectralBand, preset/file path, or sequence thereof, '
                        f'got {type(spec).__name__}')

    if isinstance(bandpass, Sequence) and not isinstance(bandpass, (str, bytes, pathlib.Path)):
        resolved = []
        for elem in bandpass:
            sub = _resolve_one(elem)
            if len(sub) != 1:
                raise ValueError(f'sequence bandpass element {elem!r} expanded to {len(sub)} bands; '
                                 'expected 1 band per channel')
            resolved.extend(sub)
        out = tuple(resolved)
    else:
        out = _resolve_one(bandpass)

    if len(out) != n_ch:
        raise ValueError(f'{camera} data need {n_ch} wavelength/band(s), got {len(out)}')
    return out
