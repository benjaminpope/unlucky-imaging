import math

import numpy as np
import pytest
import torch

from unlucky_imaging import optics
from unlucky_imaging.optics import Telescope

# Noll's table: j -> (n, m); m > 0 is a cosine term (even j), m < 0 a sine term (odd j).
NOLL = {1: (0, 0), 2: (1, 1), 3: (1, -1), 4: (2, 0), 5: (2, -2), 6: (2, 2), 7: (3, -1), 8: (3, 1),
        9: (3, -3), 10: (3, 3), 11: (4, 0)}


@pytest.mark.parametrize('j', sorted(NOLL))
def test_noll_to_nm_matches_noll_table(j):
    assert optics.noll_to_nm(j) == NOLL[j]


def test_noll_radial_orders_are_complete_rows():
    # radial order n holds n + 1 modes, so j = 1..36 completes orders 0..7
    orders = [optics.noll_to_nm(j)[0] for j in range(1, 37)]
    for n in range(8):
        assert orders.count(n) == n + 1


def _disk(npix):
    ax = np.linspace(-1, 1, npix)
    y, x = np.meshgrid(ax, ax, indexing='ij')
    rho, theta = np.hypot(x, y), np.arctan2(y, x)
    return torch.tensor(rho), torch.tensor(theta), torch.tensor(rho <= 1.0)


def test_zernike_orthonormal_on_unit_disk():
    rho, theta, inside = _disk(801)
    modes = [optics.zernike(j, rho, theta)[inside] for j in range(1, 22)]      # radial orders 0..5
    z = torch.stack(modes)
    gram = (z @ z.T / z.shape[1]).numpy()           # mean over the disk = inner product / disk area
    np.testing.assert_allclose(gram, np.eye(21), atol=2e-3)


def test_zernike_low_orders_closed_form():
    rho, theta, _ = _disk(65)
    np.testing.assert_allclose(optics.zernike(1, rho, theta).numpy(), 1.0, atol=1e-12)
    np.testing.assert_allclose(optics.zernike(2, rho, theta).numpy(), (2 * rho * torch.cos(theta)).numpy(), atol=1e-12)
    np.testing.assert_allclose(optics.zernike(3, rho, theta).numpy(), (2 * rho * torch.sin(theta)).numpy(), atol=1e-12)
    np.testing.assert_allclose(optics.zernike(4, rho, theta).numpy(),
                               (math.sqrt(3) * (2 * rho ** 2 - 1)).numpy(), atol=1e-12)
    np.testing.assert_allclose(optics.zernike(6, rho, theta).numpy(),
                               (math.sqrt(6) * rho ** 2 * torch.cos(2 * theta)).numpy(), atol=1e-12)


def test_ideal_otf_values():
    assert optics.ideal_otf(0.0) == pytest.approx(1.0)
    assert optics.ideal_otf(1.0) == pytest.approx(0.0, abs=1e-12)
    assert optics.ideal_otf(0.5) == pytest.approx(0.391, abs=5e-4)
    assert optics.ideal_otf(1.7) == pytest.approx(0.0, abs=1e-12)        # beyond the cutoff nothing passes


def test_ideal_otf_is_monotonic_and_bounded():
    r = np.linspace(0, 1, 501)
    otf = optics.ideal_otf(r)
    assert (np.diff(otf) < 0).all()
    assert otf.min() >= 0 and otf.max() <= 1


def test_ideal_otf_torch_matches_numpy():
    r = np.linspace(0, 1.5, 61)
    np.testing.assert_allclose(optics.ideal_otf(torch.tensor(r)).numpy(), optics.ideal_otf(r), atol=1e-12)


def test_telescope_cutoff():
    t = Telescope(235.0, 85.0, 0.1665)
    assert t.cutoff(530.0) == pytest.approx(0.358, abs=5e-4)
    assert t.cutoff(650.0) == pytest.approx(t.cutoff(530.0) * 530 / 650)
    assert Telescope(470.0, 0.0, 0.1665).cutoff(530.0) == pytest.approx(2 * t.cutoff(530.0))   # obstruction does not matter
    assert Telescope(235.0, 85.0, 0.333).cutoff(530.0) == pytest.approx(2 * t.cutoff(530.0))


def test_telescope_sampling_is_nyquist_over_cutoff():
    t = Telescope(235.0, 85.0, 0.1665)
    assert t.sampling(530.0) == pytest.approx(0.5 / 0.358, rel=2e-3)
    assert t.sampling(530.0) > 1.0                      # oversampled: cutoff below 0.5 cycles/px


def test_from_focal_length_matches_geometry():
    # 2.9 um pixels behind an effective focal length of 4000 mm
    t = Telescope.from_focal_length(235.0, 85.0, 4000.0, 2.9)
    exact = math.degrees(math.atan(2.9e-3 / 4000.0)) * 3600.0              # pixel angle in arcsec
    assert t.pixel_scale_arcsec == pytest.approx(exact, rel=1e-6)
    assert (t.aperture_mm, t.obstruction_mm) == (235.0, 85.0)
    # a Barlow that doubles the focal length halves the scale
    assert Telescope.from_focal_length(235.0, 85.0, 8000.0, 2.9).pixel_scale_arcsec == pytest.approx(t.pixel_scale_arcsec / 2)
    # consistency with cutoff: lambda/D in pixels is 1 / cutoff
    lam_over_d_arcsec = 530e-9 / 0.235 / optics.ARCSEC
    assert 1.0 / t.cutoff(530.0) == pytest.approx(lam_over_d_arcsec / t.pixel_scale_arcsec, rel=1e-5)
