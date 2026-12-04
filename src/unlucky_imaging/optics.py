"""Telescope geometry, Zernike polynomials and the ideal optical transfer function.

Units: aperture and obstruction in mm, wavelengths in nm, image scale in arcsec per pixel,
spatial frequency in cycles per pixel. The diffraction cutoff of a telescope of aperture D at
wavelength lambda is D/lambda cycles per radian; multiplied by the pixel scale in radians it is
the highest spatial frequency, in cycles per pixel, that the optics can transmit at all.
"""
import math
from dataclasses import dataclass

import numpy as np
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


__all__ = [
    'ARCSEC',
    'SpectralBand',
    'Telescope',
    'ciddor_refractivity',
    'ideal_otf',
    'noll_to_nm',
    'polychromatic_ideal_otf',
    'preset_bands',
    'zernike',
]
