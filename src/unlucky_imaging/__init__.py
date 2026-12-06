"""unlucky-imaging: multi-frame blind deconvolution of planetary videos from amateur cameras.

Pipeline: `prepare` (select, align and crop frames of a raw SER video; calibrate the noise), then
`deconvolve` (patch-wise MFBD with `solver.PatchMFBD`), optionally `frc.compare_halves` (resolution
check). `export_centered` writes a planet-centred SER for other software; `synthetic.make_video`
makes test videos with known truth.
"""
__version__ = '0.1.0'

from .bandpass import SpectralBand, chromatic_beam_shear_mm, preset_bands
from .optics import Telescope, fit_r0_from_modes, noll_cholesky, noll_covariance
from .prep import prepare
from .deconvolve import deconvolve
from .frc import compare_halves
from .export import export_centered
from .huntsman import prepare_fits_run, run_huntsman
from .solver import PatchMFBD

__all__ = [
    'SpectralBand',
    'Telescope',
    'chromatic_beam_shear_mm',
    'compare_halves',
    'deconvolve',
    'export_centered',
    'fit_r0_from_modes',
    'noll_cholesky',
    'noll_covariance',
    'PatchMFBD',
    'prepare',
    'prepare_fits_run',
    'preset_bands',
    'run_huntsman',
    '__version__',
]
