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


def test_initial_object_reflect_padding_preserves_bayer_parity_without_limb_wrap():
    N = 32
    masks = channel_masks('RGGB', (N, N))
    # 1) Uniform per-channel mosaic [100, 200, 300] must be recovered identically at all 4 borders
    mosaic = (100.0 * masks[0] + 200.0 * masks[1] + 300.0 * masks[2])[None].astype(np.float32)
    dec_unif = PatchMFBD(mosaic, masks, TEL, (650.0, 530.0, 460.0), device='cpu')
    expected = np.broadcast_to(np.array([100.0, 200.0, 300.0], np.float32)[:, None, None], (3, N, N))
    np.testing.assert_allclose(dec_unif.obj.numpy(), expected, rtol=1e-5, atol=1e-4)

    # 2) Bright limb on left edge (x < 4) must NOT wrap onto opposite right edge (x = N - 1)
    limb = np.zeros((2, N, N), dtype=np.float32)
    limb[:, :, :4] = 1000.0
    dec_limb = PatchMFBD(limb, masks, TEL, (650.0, 530.0, 460.0), device='cpu')
    assert float(dec_limb.obj[:, :, -1].abs().max()) == 0.0


def test_bayesian_object_prior_unit_invariance_low_snr_and_k_scaling():
    rng = np.random.default_rng(17)
    N = 48
    yy, xx = np.mgrid[:N, :N] - N // 2
    disc = np.clip(1.0 - (np.hypot(yy, xx) / 14.0) ** 2, 0.0, None) ** 0.5
    obj_true = (120.0 * disc * (1.0 + 0.25 * np.sin(2.0 * np.pi * yy / 8.0))).astype(np.float32)
    masks_m = np.ones((1, N, N), np.float32)
    frames = np.stack([obj_true + rng.normal(0.0, 3.0, (N, N)) for _ in range(12)]).astype(np.float32)

    # (a) Unit rescaling invariance: frames -> 10*frames, gain -> 10*gain, rvar -> 100*rvar
    dec_1 = PatchMFBD(frames, masks_m, TEL, (550.0,), gain=0.65, read_variance=9.0, device='cpu')
    dec_10 = PatchMFBD(10.0 * frames, masks_m, TEL, (550.0,), gain=6.5, read_variance=900.0, device='cpu')
    modes = torch.tensor(rng.normal(0.0, 0.25, (12, len(dec_1.js))), dtype=torch.float32)
    shifts = torch.tensor(rng.normal(0.0, 0.4, (12, 2)), dtype=torch.float32)
    shifts -= shifts.mean(0)
    dec_1.modes, dec_1.shifts = modes.clone(), shifts.clone()
    dec_10.modes, dec_10.shifts = modes.clone(), shifts.clone()
    np.testing.assert_allclose((dec_10._obj_power / 100.0).numpy(), dec_1._obj_power.numpy(), rtol=1e-6)
    dec_1.solve_object(n_iter=35, tol=1e-10)
    dec_10.solve_object(n_iter=35, tol=1e-10)
    rel_err = float(torch.linalg.norm(dec_10.obj / 10.0 - dec_1.obj) / torch.linalg.norm(dec_1.obj))
    assert rel_err < 1e-4

    # (b) Uninterpolated _obj_power on low-SNR Bayer patches avoids 3x3 smoothing bias onto 1e-2 floor
    masks_b = channel_masks('RGGB', (N, N))
    bayer_faint = np.stack([
        (8.0 * disc * masks_b[0] + 7.0 * disc * masks_b[1] + 6.0 * disc * masks_b[2])
        + rng.normal(0.0, 5.0, (N, N))
        for _ in range(16)
    ]).astype(np.float32)
    dec_bf = PatchMFBD(bayer_faint, masks_b, TEL, (650.0, 530.0, 460.0), gain=0.0, read_variance=25.0, device='cpu')
    # True interior signal power is ~(8^2, 7^2, 6^2) * <disc^2> ~ (8.5, 6.5, 4.8) >> 1e-2 * (25/16) = 0.0156
    assert torch.all(dec_bf._obj_power > 2.0)

    # (c) 2x Barlow / pixel-oversampling invariance via pi * cutoff_c^2 passband-area Jacobian:
    # Same 2" planet observed at 0.20"/px (N=32, border=4) vs 0.10"/px (N=64, border=8) under photon noise
    tel_1x = Telescope(200.0, 0.0, 0.20)
    tel_2x = Telescope(200.0, 0.0, 0.10)
    y1, x1 = (np.indices((32, 32), dtype=np.float32) - 16.0) * 0.20
    y2, x2 = (np.indices((64, 64), dtype=np.float32) - 32.0) * 0.10
    lam1 = np.where(np.hypot(y1, x1) <= 2.0, 2500.0 * (0.20 ** 2), 50.0 * (0.20 ** 2))
    lam2 = np.where(np.hypot(y2, x2) <= 2.0, 2500.0 * (0.10 ** 2), 50.0 * (0.10 ** 2))
    o1 = rng.poisson(lam1[None], size=(40, 32, 32)).astype(np.float32)
    o2 = rng.poisson(lam2[None], size=(40, 64, 64)).astype(np.float32)
    d1x = PatchMFBD(o1, np.ones((1, 32, 32), np.float32), tel_1x, (550.0,), gain=1.0, read_variance=0.0, border=4, device='cpu')
    d2x = PatchMFBD(o2, np.ones((1, 64, 64), np.float32), tel_2x, (550.0,), gain=1.0, read_variance=0.0, border=8, device='cpu')
    ratio_1x = float((4.0 * d1x._cutoff_area[0] / d1x._obj_power[0]) / (d1x.W.sum() / (32 ** 2)))
    ratio_2x = float((4.0 * d2x._cutoff_area[0] / d2x._obj_power[0]) / (d2x.W.sum() / (64 ** 2)))
    assert ratio_2x == pytest.approx(ratio_1x, rel=0.05)

    # (d) Low-SNR burst (K = 5, sigma = 10) damps high-frequency gain instead of blowing up noise
    low_clean = (15.0 * disc).astype(np.float32)
    low_frames = (low_clean[None] + rng.normal(0.0, 10.0, (5, N, N))).astype(np.float32)
    dec_low = PatchMFBD(low_frames, masks_m, TEL, (550.0,), gain=0.0, read_variance=100.0, device='cpu')
    H_low = dec_low.otf(dec_low.modes, dec_low.shifts)
    S_low = (H_low.abs() ** 2).sum(0)
    wbar_low = dec_low.W.sum(dim=(-2, -1)) / (N ** 2)
    diag_low = wbar_low[:, None, None] * S_low
    reg_low = (4.0 * dec_low._cutoff_area / dec_low._obj_power)[:, None, None] * (dec_low.rho ** 4.0)
    hf_ring = (dec_low.rho[0] > 0.70) & (dec_low.rho[0] < 0.80)
    wiener_gain = float((diag_low[0][hf_ring] / (diag_low[0][hf_ring] + reg_low[0][hf_ring])).mean())
    assert wiener_gain < 0.20  # old wbar*K formula gave > 0.98 (22x noise amplification)

    # (e) Asymptotic consistency: K -> inf drives reg / diag -> 0
    ratios = []
    for k_cnt in (5, 50, 500):
        fk = (obj_true[None] + rng.normal(0.0, 3.0, (k_cnt, N, N))).astype(np.float32)
        dk = PatchMFBD(fk, masks_m, TEL, (550.0,), gain=0.0, read_variance=9.0, device='cpu')
        hk = dk.otf(dk.modes[:1], dk.shifts[:1])
        diag_k = (dk.W.sum(dim=(-2, -1)) / (N ** 2))[:, None, None] * (k_cnt * (hk.abs() ** 2)[0])
        reg_k = (4.0 * dk._cutoff_area / dk._obj_power)[:, None, None] * (dk.rho ** 4.0)
        mid = (dk.rho[0] > 0.45) & (dk.rho[0] < 0.55)
        ratios.append(float((reg_k[0][mid] / diag_k[0][mid]).mean()))
    assert ratios[0] > 5.0 * ratios[1] > 25.0 * ratios[2]


def test_wavefront_mode_prior_exact_noll_inverse_variance_and_mask_invariance():
    # Analytical Noll (1976, Eq. 25) rational inverse-variance ratios sigma_4^2 / sigma_j^2:
    # n=2 (j=4..6): 1, n=3 (j=7..10): 15/4, n=4 (j=11..15): 123/13, n=5 (j=16..21): 9635/494
    exact_by_order = {2: 1.0, 3: 15.0 / 4.0, 4: 123.0 / 13.0, 5: 9635.0 / 494.0}
    from unlucky_imaging.optics import noll_to_nm

    for N in (32, 48, 64):
        partial_mask = np.ones((1, N, N), np.float32)
        partial_mask[:, :, :N // 2] = 0.0  # half the detector masked out
        dec_m = PatchMFBD(np.ones((4, N, N), np.float32), partial_mask,
                          TEL, (550.0,), j_max=21, device='cpu')
        dec_b = PatchMFBD(np.ones((4, N, N), np.float32), channel_masks('RGGB', (N, N)),
                          TEL, (650.0, 530.0, 460.0), j_max=21, device='cpu')
        assert dec_m._mode_prior_scale == 2304.0
        assert dec_b._mode_prior_scale == 2304.0
        expected = [exact_by_order[noll_to_nm(j)[0]] for j in dec_m.js]
        np.testing.assert_allclose(dec_m._mode_l2_weights.numpy(), expected, rtol=1e-6)
