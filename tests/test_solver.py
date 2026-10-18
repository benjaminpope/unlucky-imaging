"""Tests of the patch solver: shift estimation, input checks, and recovery of a simulated object.

The recovery test simulates frames with the solver's own forward model (known object, random
Zernike wavefronts and shifts, photon and read noise) and checks that the blind fit explains the
data to the noise level and restores the object far better than the plain frame average.
"""
import numpy as np
import pytest
import torch

from unlucky_imaging.cfa import channel_masks
from unlucky_imaging.optics import Telescope
from unlucky_imaging.solver import PatchMFBD, estimate_shifts

TEL = Telescope(235.0, 85.0, 0.1665)


def fourier_shift(img, dy, dx):
    f = np.fft.fftfreq(img.shape[0])
    ramp = np.exp(-2j * np.pi * (f[:, None] * dy + f[None, :] * dx))
    return np.fft.ifft2(np.fft.fft2(img) * ramp).real


def test_estimate_shifts_subpixel():
    rng = np.random.default_rng(0)
    from scipy.ndimage import gaussian_filter
    ref = gaussian_filter(rng.normal(size=(64, 64)), 2.0)
    true = np.array([[0.0, 0.0], [1.3, -0.4], [-2.6, 3.2]])
    frames = np.stack([fourier_shift(ref, dy, dx) for dy, dx in true])
    est = estimate_shifts(torch.tensor(frames, dtype=torch.float32), torch.tensor(ref, dtype=torch.float32))
    assert np.allclose(est.numpy(), true, atol=0.15)


def test_cutoff_too_high_raises():
    coarse = Telescope(235.0, 85.0, 1.0)  # 1"/px: cutoff > 1 cycle/px at visible wavelengths
    with pytest.raises(ValueError, match='cutoff'):
        PatchMFBD(np.zeros((2, 32, 32)), np.ones((1, 32, 32)), coarse, (550.0,), device='cpu')


def test_wavelength_count_must_match_masks():
    with pytest.raises(ValueError, match='wavelengths'):
        PatchMFBD(np.zeros((2, 32, 32)), np.ones((1, 32, 32)), TEL, (650.0, 530.0, 460.0), device='cpu')


def test_pupil_passband_matches_cutoff():
    dec = PatchMFBD(np.zeros((1, 64, 64)), np.ones((1, 64, 64)), TEL, (550.0,), device='cpu')
    otf = dec.otf(dec.modes, dec.shifts)[0, 0].abs()
    f = torch.sqrt(dec.fy ** 2 + dec.fx ** 2)
    assert float(otf[f > dec.cutoff[0] * 1.05].max()) < 1e-3
    assert float(otf[f < dec.cutoff[0] * 0.5].min()) > 0.05


def simulate(camera, K=40, N=48, amp=0.2, seed=1):
    rng = np.random.default_rng(seed)
    C, wl = (1, (550.0,)) if camera == 'mono' else (3, (650.0, 530.0, 460.0))
    masks = np.ones((1, N, N), np.float32) if C == 1 else channel_masks('RGGB', (N, N))
    yy, xx = np.mgrid[:N, :N] - N / 2
    disc = np.clip(1 - (np.hypot(yy, xx) / 30) ** 2, 0, None) ** 0.5
    bands = 1 + 0.3 * np.sin(2 * np.pi * yy / 9) + 0.15 * np.sin(2 * np.pi * (yy + xx) / 6)
    obj = np.stack([150 * (0.8 + 0.2 * c) * disc * bands for c in range(C)]).astype(np.float32)
    sim = PatchMFBD(np.zeros((K, N, N)), masks, TEL, wl, device='cpu')
    modes = torch.tensor(rng.normal(0, amp, (K, len(sim.js))), dtype=torch.float32)
    shifts = torch.tensor(rng.normal(0, 1.0, (K, 2)), dtype=torch.float32)
    shifts -= shifts.mean(0)
    with torch.no_grad():
        model = torch.fft.ifft2(sim.otf(modes, shifts) * torch.fft.fft2(torch.tensor(obj))[None]).real
        clean = (model * torch.tensor(masks)[None]).sum(1).numpy()
    gain, rvar = 0.655, 1.0
    data = rng.poisson(np.clip(clean, 0, None) / gain) * gain + rng.normal(0, 1.0, clean.shape)
    return data.astype(np.float32), masks, wl, obj, gain, rvar


@pytest.mark.parametrize('camera', ['mono', 'bayer'])
def test_blind_recovery(camera):
    data, masks, wl, obj, gain, rvar = simulate(camera)
    dec = PatchMFBD(data, masks, TEL, wl, gain=gain, read_variance=rvar, device='cpu')
    d = torch.tensor(data)
    init = estimate_shifts(d, d.mean(0))
    dec.shifts = init - init.mean(0)
    hist = dec.run(n_outer=8)
    assert hist[-1] < hist[0]
    assert hist[-1] < 1.1  # raw chi^2/N close to 1: fitted to the noise level

    truth = torch.fft.ifft2(torch.fft.fft2(torch.tensor(obj)) * dec.target_otf).real.numpy()
    sl = slice(12, -12)
    rel = lambda img: np.sqrt(((img - truth)[:, sl, sl] ** 2).mean()) / truth[:, sl, sl].std()
    assert rel(dec.target_image().numpy()) < 0.5 * rel(np.broadcast_to(data.mean(0), truth.shape))


def test_initial_object_is_gap_filled_mean():
    """The object starts from the frame mean (each channel's missing pixels filled), not zero."""
    data, masks, wl, obj, gain, rvar = simulate('bayer')
    dec = PatchMFBD(data, masks, TEL, wl, gain=gain, read_variance=rvar, device='cpu')
    mean = data.mean(0)
    o = dec.obj.numpy()
    assert np.allclose(o * masks, mean[None] * masks, atol=1e-4)   # observed pixels kept
    assert np.all(o.reshape(3, -1).std(1) > 0.5 * mean.std())       # gaps filled, not zero
    mono = PatchMFBD(data, np.ones((1,) + data.shape[1:]), TEL, wl[1:2], device='cpu')
    assert np.allclose(mono.obj.numpy()[0], mean, atol=1e-4)


def test_model_frame_matches_forward_model():
    data, masks, wl, obj, gain, rvar = simulate('bayer')
    dec = PatchMFBD(data, masks, TEL, wl, gain=gain, read_variance=rvar, device='cpu')
    dec.obj = torch.tensor(obj)
    dec.modes[:] = 0.1
    m = torch.fft.ifft2(dec.otf(dec.modes[2:3], dec.shifts[2:3])[0] * torch.fft.fft2(dec.obj)).real
    assert torch.allclose(dec.model_frame(2), (dec.masks * m).sum(0), atol=1e-4)
