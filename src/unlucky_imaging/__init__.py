"""unlucky-imaging: multi-frame blind deconvolution of planetary videos from amateur cameras.

Pipeline: `prepare` (select, align and crop frames of a raw SER video; calibrate the noise), then
`deconvolve` (patch-wise MFBD with `solver.PatchMFBD`), optionally `frc.compare_halves` (resolution
check). `export_centered` writes a planet-centred SER for other software; `synthetic.make_video`
makes test videos with known truth.
"""
__version__ = '0.1.0'

from .bandpass import SpectralBand, preset_bands
from .optics import Telescope
from .prep import prepare
from .deconvolve import deconvolve
from .frc import compare_halves
from .export import export_centered
from .solver import PatchMFBD

__all__ = [
    'SpectralBand',
    'Telescope',
    'compare_halves',
    'deconvolve',
    'export_centered',
    'PatchMFBD',
    'prepare',
    'preset_bands',
    '__version__',
]
