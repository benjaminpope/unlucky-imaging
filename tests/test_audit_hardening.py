"""Regression tests for Section 2 optical, statistical, calibration, and FRC audit fixes."""
from __future__ import annotations

import csv
import json
import math

import numpy as np
import pytest
from scipy import integrate, stats
import torch

from unlucky_imaging.align import align_channels, measure_shift, shift_image
from unlucky_imaging.bandpass import (
    ARCSEC,
    blackbody_photon_sed,
    ciddor_refractivity,
    preset_bands,
    starvis_bayer_rgb,
)
from unlucky_imaging.cfa import channel_masks
from unlucky_imaging.cli import build_parser
from unlucky_imaging.deconvolve import deconvolve, estimate_bayer_adr_vector
from unlucky_imaging.frc import compare_halves, frc_curve, frc_thresholds, planet_box
from unlucky_imaging.optics import (
    Telescope,
    fit_r0_from_modes,
    ideal_otf,
    noll_cholesky,
    noll_covariance,
    zernike,
)
from unlucky_imaging.plots import diagnostic_plots
from unlucky_imaging.solver import PatchMFBD, _inv_mills_ratio, estimate_shifts


def _soummer_mft_psf(telescope: Telescope, wavelength_nm: float, n_nat: int, s: int,
                     js: list[int], modes_1d: np.ndarray, n_pup: int = 256) -> np.ndarray:
    """256x256 Soummer et al. (2007) Matrix Fourier Transform PSF on the (s*N, s*N) fine grid."""
    n_fine = s * n_nat
    rc = 0.5 * telescope.cutoff(wavelength_nm) * n_nat
    eps = telescope.obstruction_mm / telescope.aperture_mm

    pad = 1.0 + 4.0 / n_pup
    d_xi = 2.0 * pad / n_pup
    xi = (np.arange(n_pup, dtype=np.float64) + 0.5) * d_xi - pad
    eta_y, xi_x = np.meshgrid(xi, xi, indexing='ij')

    sub = (np.arange(4, dtype=np.float64) + 0.5) / 4.0 - 0.5
    cover = np.zeros((n_pup, n_pup), dtype=np.float64)
    for sy in sub:
        for sx in sub:
            rr = np.hypot(eta_y + sy * d_xi, xi_x + sx * d_xi)
            cover += ((rr <= 1.0) & (rr >= eps)).astype(np.float64)
    pup = cover / 16.0
    inside = (cover > 0).astype(np.float64)

    r_t = torch.as_tensor(np.minimum(np.hypot(eta_y, xi_x), 1.0), dtype=torch.float64)
    th_t = torch.as_tensor(np.arctan2(eta_y, xi_x), dtype=torch.float64)
    phase = np.zeros((n_pup, n_pup), dtype=np.float64)
    for coeff, j in zip(modes_1d, js):
        phase += float(coeff) * zernike(j, r_t, th_t).numpy() * inside

    pupil_field = pup * np.exp(1j * phase)
    yx_f = np.fft.fftfreq(n_fine) * n_fine
    ky = np.exp(2j * np.pi * (rc / n_fine) * np.outer(yx_f, xi))
    kx = np.exp(2j * np.pi * (rc / n_fine) * np.outer(xi, yx_f))
    psf = np.abs(ky @ pupil_field @ kx) ** 2
    return psf / psf.sum()


# ---------------------------------------------------------------------------
# 1. P0 Pupil Rim Anti-Aliasing vs MFT & Non-Circular Gap-Fill
# ---------------------------------------------------------------------------
def test_pupil_rim_phase_matches_soummer_256_mft_at_d_over_r0_5():
    rng = np.random.default_rng(42)
    configs = [
        (Telescope(235.0, 0.0, 0.19), 550.0, 32, 1, 15, 0.03, 0.09),
        (Telescope.huntsman_400mm(), 624.0, 32, 4, 21, 0.01, 0.04),
    ]
    for tel, lam_nm, n_nat, s, j_max, max_fixed_err, min_buggy_err in configs:
        dec = PatchMFBD(
            np.zeros((1, n_nat, n_nat), np.float32),
            np.ones((1, n_nat, n_nat), np.float32),
            tel,
            (lam_nm,),
            j_max=j_max,
            border=4,
            oversample=s,
            device='cpu',
        )
        L_d5 = noll_cholesky(dec.js, d_over_r0=5.0)
        draws = list(rng.standard_normal((25, len(dec.js))) @ L_d5.T)

        uy, ux, _, _, pupil, basis_fixed, *_ = dec._build_optics_tensors(torch.float64, torch.device('cpu'))
        rc = 0.5 * tel.cutoff(lam_nm) * n_nat
        r = torch.sqrt(uy ** 2 + ux ** 2) / rc
        th = torch.atan2(uy, ux)
        inside_buggy = (r <= 1.0).to(torch.float64)
        basis_buggy = torch.stack([zernike(j, torch.clamp(r, max=1.0), th) * inside_buggy for j in dec.js])

        shifts0 = torch.zeros((1, 2), dtype=torch.float64)
        fixed_errs = []
        buggy_errs = []
        for m_vec in draws:
            psf_ref = _soummer_mft_psf(tel, lam_nm, n_nat, s, dec.js, m_vec, n_pup=256)
            m_t = torch.as_tensor(m_vec[None, :], dtype=torch.float64)
            psf_fix = torch.fft.ifft2(dec.otf(m_t, shifts0)[0, 0]).real.numpy()
            ph_bug = torch.einsum('j,jxy->xy', m_t[0], basis_buggy)
            psf_bug = (torch.fft.ifft2(pupil[0, 0] * torch.exp(1j * ph_bug)).abs() ** 2).numpy()
            psf_bug /= psf_bug.sum()

            fixed_errs.append(float(np.linalg.norm(psf_fix - psf_ref) / np.linalg.norm(psf_ref)))
            buggy_errs.append(float(np.linalg.norm(psf_bug - psf_ref) / np.linalg.norm(psf_ref)))

        assert float(np.mean(fixed_errs)) < max_fixed_err
        # Counterfactual: binary (r <= 1.0) rim phase mask inflates PSF L2 error past threshold!
        assert float(np.max(buggy_errs)) > min_buggy_err


def test_native_gap_filled_mean_reflect_avoids_opposite_edge_wrap():
    n_nat = 32
    masks = channel_masks('RGGB', (n_nat, n_nat))
    frames = np.zeros((4, n_nat, n_nat), dtype=np.float32)
    frames[:, :, :3] = 500.0  # bright planet limb along left edge x = 0..2; right edge x = 31 is dark sky

    # Test both default branch and obs_mask branch (border=0 so x=0 is inside obs_mask)
    for valid_mask in (None, np.ones((4, n_nat, n_nat), dtype=bool)):
        dec = PatchMFBD(frames, masks, Telescope(235.0, 85.0, 0.1665), (650.0, 530.0, 460.0),
                        border=0, valid_mask=valid_mask, device='cpu')
        gap = dec._native_gap_filled_mean().numpy()
        assert float(np.max(np.abs(gap[:, :, -1]))) == 0.0  # zero circular wrap to x = 31!
        assert float(np.min(gap[:, :, 0])) > 499.0          # preserves Bayer parity at x = 0!

    # Counterfactual: circular 1-px padding leaks bright x = 0 limb onto x = 31
    k = torch.tensor([[1.0, 2.0, 1.0]])
    k2 = (k.T @ k)[None, None]
    m0 = torch.as_tensor(frames.mean(0))
    ms = torch.as_tensor(masks)
    sm_circ = lambda x: torch.nn.functional.conv2d(
        torch.nn.functional.pad(x[:, None], (1, 1, 1, 1), mode='circular'), k2
    )[:, 0]
    gap_circ = (ms * m0[None] + (1.0 - ms) * (sm_circ(ms * m0[None]) / sm_circ(ms).clamp_min(1e-6))).numpy()
    assert float(np.max(gap_circ[:, :, -1])) > 50.0


# ---------------------------------------------------------------------------
# 2. P0 Multi-Patch object_mode='point' Blending Dilution Fix
# ---------------------------------------------------------------------------
def test_multipatch_point_mode_unit_alpha_and_zero_seeing_halo(tmp_path):
    rng = np.random.default_rng(17)
    tel = Telescope.huntsman_200mm()
    k_frames, h, w = 12, 96, 96
    yy, xx = np.mgrid[0:h, 0:w]
    frames = np.zeros((k_frames, h, w), dtype=np.float32)
    for k in range(k_frames):
        dy, dx = rng.normal(0.0, 0.45, size=2)
        frames[k] = (
            600.0 * np.exp(-0.5 * (((yy - 48.0 - dy) ** 2 + (xx - 48.0 - dx) ** 2) / (1.8 ** 2)))
            + rng.normal(10.0, 0.8, size=(h, w))
        )
    np.save(tmp_path / 'aligned_stack.npy', frames)
    (tmp_path / 'prep.json').write_text(json.dumps({
        'capture': 'synth_point_96',
        'camera': 'mono',
        'pattern': None,
        'crop_size': [h, w],
        'sky': [10.0],
        'noise': {'gain': [0.25], 'read_variance': [0.64]},
        'frame_indices': list(range(k_frames)),
    }))

    deconvolve(
        tmp_path, tel, wavelengths_nm=(624.0,), patch=64, stride=32, border=8,
        n_outer=2, oversample=2, object_mode='point', plots=False, device='cpu', log=lambda *_: None,
    )
    d = np.load(tmp_path / 'mfbd.npz')
    assert float(d['alpha'][2 * 48, 2 * 48]) == 1.0
    # Outside the single active patch, target and object are strictly zero (zero leaked fill_fine)
    outside = d['alpha'] == 0.0
    assert int(outside.sum()) > 0
    assert float(np.max(np.abs(d['target'][:, outside]))) == 0.0
    assert float(np.max(np.abs(d['object'][:, outside]))) == 0.0

    # Inside the active patch, object is a pure 2x2 sub-pixel impulse with zero seeing halo at r >= 3 px
    yf, xf = np.mgrid[0:2 * h, 0:2 * w]
    r_fine = np.hypot(yf - 2 * 48.0, xf - 2 * 48.0)
    assert float(np.max(np.abs(d['object'][0, r_fine >= 6.0]))) == 0.0


# ---------------------------------------------------------------------------
# 3. P0 Bayesian Object & Huber-TV Scaling + Patch-Invariant Wavefront Prior
# ---------------------------------------------------------------------------
def test_bayesian_object_and_huber_tv_scale_invariance_and_snr_behavior():
    rng = np.random.default_rng(33)
    tel = Telescope(71.43, 0.0, 1.40)  # cutoff ~ 0.78 cyc/px -> unaliased at s >= 2
    tel_s1 = Telescope(235.0, 85.0, 0.1665)

    # (a) Unit-rescaling invariance (frames * 10, gain * 10, read_variance * 100, sigma * 10)
    k_frames, n_nat = 8, 24
    yy, xx = np.mgrid[0:n_nat, 0:n_nat] - n_nat / 2.0
    base_s1 = (40.0 * np.exp(-0.5 * (np.hypot(yy, xx) / 3.0) ** 2)
               + rng.normal(0.0, 1.5, size=(k_frames, n_nat, n_nat))).astype(np.float32)
    masks1 = np.ones((1, n_nat, n_nat), dtype=np.float32)
    modes = torch.tensor(rng.normal(0.0, 0.2, size=(k_frames, 8)), dtype=torch.float32)
    shifts = torch.tensor(rng.normal(0.0, 0.25, size=(k_frames, 2)), dtype=torch.float32)

    # Path 1: vanilla s = 1
    d1 = PatchMFBD(base_s1, masks1, tel_s1, (550.0,), gain=0.5, read_variance=2.25,
                   j_max=11, border=3, device='cpu')
    d10 = PatchMFBD(base_s1 * 10.0, masks1, tel_s1, (550.0,), gain=5.0, read_variance=225.0,
                    j_max=11, border=3, device='cpu')
    assert d1._is_vanilla_s1() and d10._is_vanilla_s1()
    d1.modes, d1.shifts = modes.clone(), shifts.clone()
    d10.modes, d10.shifts = modes.clone(), shifts.clone()
    d1.solve_object(n_iter=20, mu=2e-3)
    d10.solve_object(n_iter=20, mu=2e-3)
    np.testing.assert_allclose(d10.obj.numpy() / 10.0, d1.obj.numpy(), rtol=2e-4, atol=3e-4)

    # Path 2 & 3: general s = 2 unconstrained AND positive ADMM with Huber-TV > 0
    sig1 = np.full((k_frames, n_nat, n_nat), 1.5, dtype=np.float32)
    for mode, tv_w in (('unconstrained', 0.0), ('positive', 0.05)):
        g1 = PatchMFBD(base_s1, masks1, tel, (630.0,), j_max=11, border=3, oversample=2,
                       object_mode=mode, sigma_map=sig1, device='cpu')
        g10 = PatchMFBD(base_s1 * 10.0, masks1, tel, (630.0,), j_max=11, border=3, oversample=2,
                        object_mode=mode, sigma_map=sig1 * 10.0, device='cpu')
        g1.modes, g1.shifts = modes.clone(), shifts.clone()
        g10.modes, g10.shifts = modes.clone(), shifts.clone()
        if mode == 'positive':
            g1.solve_object_admm(n_outer_admm=20, cg_iter=12, mu=2e-3, tv_weight=tv_w)
            g10.solve_object_admm(n_outer_admm=20, cg_iter=12, mu=2e-3, tv_weight=tv_w)
        else:
            g1.solve_object(n_iter=20, mu=2e-3)
            g10.solve_object(n_iter=20, mu=2e-3)
        rel_l2 = float(np.linalg.norm(g10.obj.numpy() / 10.0 - g1.obj.numpy()) / np.linalg.norm(g1.obj.numpy()))
        assert rel_l2 < 2e-4
        np.testing.assert_allclose(g10.obj.numpy() / 10.0, g1.obj.numpy(), rtol=1e-3, atol=5e-3)

    # (b) Low-SNR high-frequency damping vs K -> inf consistency
    sig_noisy = 10.0
    obj_weak = (12.0 * np.exp(-0.5 * (np.hypot(yy, xx) / 2.5) ** 2)).astype(np.float32)
    frames_k5 = obj_weak[None] + rng.normal(0.0, sig_noisy, size=(5, n_nat, n_nat)).astype(np.float32)
    frames_k500 = obj_weak[None] + rng.normal(0.0, sig_noisy, size=(500, n_nat, n_nat)).astype(np.float32)
    dec_k5 = PatchMFBD(frames_k5, masks1, tel_s1, (550.0,),
                       sigma_map=np.full_like(frames_k5, sig_noisy), border=3, device='cpu')
    dec_k500 = PatchMFBD(frames_k500, masks1, tel_s1, (550.0,),
                         sigma_map=np.full_like(frames_k500, sig_noisy), border=3, device='cpu')

    def mean_ratio_at_rho75(d_inst):
        h = d_inst.otf(d_inst.modes, d_inst.shifts)
        S = (h.abs() ** 2).sum(0)
        wbar = d_inst._mean_weight_per_channel()
        diag = wbar[:, None, None] * S
        reg = (1e-3 * 1500.0 / d_inst._obj_power)[:, None, None] * (d_inst.rho ** 4.0)
        reg_old = (1e-3 * wbar * d_inst.K)[:, None, None] * (d_inst.rho ** 4.0)
        ring = (d_inst.rho[0] > 0.70) & (d_inst.rho[0] < 0.80)
        return (
            float((reg[0, ring] / diag[0, ring]).mean()),
            float((diag[0, ring] / (diag[0, ring] + reg[0, ring])).mean()),
            float((diag[0, ring] / (diag[0, ring] + reg_old[0, ring])).mean()),
        )

    ratio_k5, gain_k5, gain_old_k5 = mean_ratio_at_rho75(dec_k5)
    ratio_k500, gain_k500, _ = mean_ratio_at_rho75(dec_k500)
    assert gain_k5 < 0.25          # strongly damps high-frequency noise at K=5, sigma=10!
    assert gain_old_k5 > 0.98      # counterfactual mu*wbar*K left high-frequency noise unregularized
    assert gain_k500 > 0.65        # recovers high-frequency passband as K -> 500 (> 30x gain_k5!)
    assert ratio_k500 < 0.02 * ratio_k5  # reg / diag vanishes as 1 / K!

    # (c) Compact-source _obj_power crop-size invariance (32x32 vs 64x64 zero-padded star patch)
    powers_crop = []
    for n_pad, b_pad in ((32, 4), (64, 8)):
        yy_p, xx_p = np.mgrid[0:n_pad, 0:n_pad] - n_pad / 2.0
        star_p = 150.0 * np.exp(-0.5 * (np.hypot(yy_p, xx_p) / 1.6) ** 2)
        fr_p = (star_p[None] + rng.normal(0.0, 1.2, size=(16, n_pad, n_pad))).astype(np.float32)
        dp = PatchMFBD(fr_p, np.ones((1, n_pad, n_pad), np.float32), tel, (630.0,),
                       border=b_pad, oversample=2, object_mode='positive',
                       sigma_map=np.full_like(fr_p, 1.2), device='cpu')
        powers_crop.append(float(dp._obj_power[0]))
    # Doubling crop size around the identical star keeps _obj_power within 10% (vs 4x full-area dilution!)
    assert abs(powers_crop[1] - powers_crop[0]) / powers_crop[0] < 0.10


def test_fallback_wavefront_prior_kolmogorov_weights_and_patch_invariance():
    tel = Telescope(235.0, 85.0, 0.1665)
    dec32 = PatchMFBD(np.zeros((4, 32, 32), np.float32), np.ones((1, 32, 32), np.float32),
                      tel, (550.0,), j_max=15, border=4, device='cpu')
    dec64 = PatchMFBD(np.zeros((4, 64, 64), np.float32), np.ones((1, 64, 64), np.float32),
                      tel, (550.0,), j_max=15, border=8, device='cpu')
    dec64_bayer = PatchMFBD(np.zeros((4, 64, 64), np.float32), channel_masks('RGGB', (64, 64)),
                            tel, (650.0, 530.0, 460.0), j_max=15, border=8, device='cpu')

    c_diag = np.diag(noll_covariance(dec32.js, d_over_r0=1.0))
    expected_w = c_diag[0] / c_diag
    np.testing.assert_allclose(dec32._mode_l2_weights.numpy(), expected_w, rtol=1e-6)
    assert dec32._mode_l2_weights[0].item() == pytest.approx(1.0)
    # Exact Noll inverse-variance ratio is ~3.75 on radial order n=3 (j=7) and ~9.46 on n=4 (j=15)
    assert dec32._mode_l2_weights[dec32.js.index(7)].item() == pytest.approx(3.75, rel=0.02)
    assert dec32._mode_l2_weights[-1].item() > 9.0

    rng = np.random.default_rng(14)
    m_shared = torch.tensor(rng.normal(0.0, 0.4, size=(4, len(dec32.js))), dtype=torch.float32)
    dec32.modes = m_shared.clone()
    dec64.modes = m_shared.clone()
    dec64_bayer.modes = m_shared.clone()
    # On zero data/object, _total_objective() isolates the unnormalized prior NLL:
    # strictly invariant to patch size (32 vs 64) AND camera CFA layout (mono vs 3-channel Bayer)!
    obj_32 = dec32._total_objective(lam_modes=1e-2)
    obj_64 = dec64._total_objective(lam_modes=1e-2)
    obj_bayer = dec64_bayer._total_objective(lam_modes=1e-2)
    assert obj_32 == pytest.approx(obj_64, rel=1e-6)
    assert obj_32 == pytest.approx(obj_bayer, rel=1e-6)


# ---------------------------------------------------------------------------
# 4. P1 500 nm Wavelength Scaling on r0_mm & Attenuated-Moment Debiased estimate_r0()
# ---------------------------------------------------------------------------
def test_r0_500nm_wavelength_scaling_and_low_snr_schur_laplace_debiasing():
    parser = build_parser()
    help_text = parser.format_help()
    for sub in parser._actions:
        if hasattr(sub, 'choices') and sub.choices and 'deconvolve' in sub.choices:
            help_text = sub.choices['deconvolve'].format_help()
    assert 'Fried parameter r0 at 500 nm in mm' in help_text

    tel = Telescope.huntsman_200mm()
    for bad_wl in (0.0, -500.0, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='r0_wavelength_nm'):
            PatchMFBD(np.zeros((2, 16, 16), np.float32), np.ones((1, 16, 16), np.float32),
                      tel, (762.5,), oversample='auto', border=2, r0_mm=30.0,
                      r0_wavelength_nm=bad_wl, device='cpu')

    dec_i = PatchMFBD(np.zeros((2, 16, 16), np.float32), np.ones((1, 16, 16), np.float32),
                      tel, (762.5,), oversample='auto', border=2, r0_mm=30.0, device='cpu')
    expected_r0_ref = 30.0 * ((762.5 / 500.0) ** 1.2)
    assert dec_i.r0_mm == pytest.approx(30.0)
    assert dec_i.r0_ref_mm == pytest.approx(expected_r0_ref, rel=1e-12)
    assert dec_i.d_over_r0 == pytest.approx(tel.aperture_mm / expected_r0_ref, rel=1e-12)

    # 1. Zero-flux uninformative star must raise ValueError instead of echoing the input r0_mm prior!
    dec_zero = PatchMFBD(
        np.ones((6, 20, 20), np.float32), np.ones((1, 20, 20), np.float32),
        tel, (624.0,), j_max=10, border=3, oversample=4, object_mode='point',
        sigma_map=np.ones((6, 20, 20), np.float32), r0_mm=33.0, device='cpu',
    )
    dec_zero.obj.zero_()
    dec_zero.modes_dynamic = torch.tensor(np.random.default_rng(3).normal(0.0, 0.05, (6, len(dec_zero.js))), dtype=torch.float32)
    with pytest.raises(ValueError, match='uninformative'):
        dec_zero.estimate_r0()

    # 2. Analytical weak-prior check: when P_0 << F, measurement noise inflates emp_var by +F^{-1};
    #    attenuated-moment OLS subtracts n_bar = +F^{-1} rather than adding +F^{-1}!
    js_w = list(range(4, 11))
    c1_diag = np.diag(noll_covariance(js_w, d_over_r0=1.0))
    s_true_w = (tel.aperture_mm / 28.0) ** (5.0 / 3.0)
    f_inv_noise = np.full(len(js_w), 0.015)
    rng_w = np.random.default_rng(11)
    modes_noisy = rng_w.normal(0.0, np.sqrt(s_true_w * c1_diag + f_inv_noise), size=(2000, len(js_w)))
    est_sub = fit_r0_from_modes(modes_noisy, js_w, tel.aperture_mm, 500.0,
                                noise_variance=f_inv_noise, response_diag=c1_diag)
    est_raw_w = fit_r0_from_modes(modes_noisy, js_w, tel.aperture_mm, 500.0)
    est_double_w = fit_r0_from_modes(modes_noisy, js_w, tel.aperture_mm, 500.0,
                                     posterior_variance=f_inv_noise)
    assert abs(est_sub['r0_mm'] - 28.0) < 0.7
    assert (28.0 - est_raw_w['r0_mm']) > 2.0     # raw variance inflated by +F^{-1} biases r0 low
    assert (28.0 - est_double_w['r0_mm']) > 4.0  # naive +post_var doubles +F^{-1} bias!

    # 3. End-to-end star calibration at 624 nm (true r0_500 = 25.0 mm) across misspecified priors:
    #    r0_mm = None (low SNR sigma = 4.0) AND misspecified r0_mm in (15.0, 50.0)!
    rng = np.random.default_rng(2026)
    k_frames, n_nat, border, s = 64, 28, 4, 4
    wl_nm = 624.0
    r0_500_true = 25.0
    sim = PatchMFBD(
        np.zeros((k_frames, n_nat, n_nat), np.float32),
        np.ones((1, n_nat, n_nat), np.float32),
        tel, (wl_nm,), j_max=12, border=border, oversample=s,
        object_mode='point', r0_mm=r0_500_true, device='cpu',
    )
    star = sim.place_point_object(cy_nat=14.1, cx_nat=13.9, flux_per_channel=[400.0])
    L_true = noll_cholesky(sim.js, d_over_r0=sim.d_over_r0)
    z_dyn = rng.standard_normal((k_frames, len(sim.js)))
    z_dyn -= z_dyn.mean(axis=0, keepdims=True)
    modes_true = torch.tensor(z_dyn @ L_true.T, dtype=torch.float32)
    shifts_true = torch.tensor(rng.normal(0.0, 0.35, size=(k_frames, 2)), dtype=torch.float32)
    shifts_true -= shifts_true.mean(0)

    with torch.no_grad():
        clean = sim._bin_to_native(
            torch.fft.ifft2(sim.otf(modes_true, shifts_true) * torch.fft.fft2(star)[None]).real
        )[:, 0].numpy()

    # (a) Low-SNR (sigma = 4.0) with r0_mm = None: cuts ~+20% L2-shrinkage bias down to < 12%
    data_lo = (clean + rng.normal(0.0, 4.0, size=clean.shape)).astype(np.float32)
    dec_none = PatchMFBD(
        data_lo, np.ones((1, n_nat, n_nat), np.float32), tel, (wl_nm,), j_max=12,
        border=border, oversample=s, object_mode='point',
        sigma_map=np.full((k_frames, n_nat, n_nat), 4.0, np.float32), r0_mm=None, device='cpu',
    )
    dec_none.obj = dec_none.place_point_object(cy_nat=14.1, cx_nat=13.9, flux_per_channel=[400.0])
    dec_none.shifts = estimate_shifts(torch.tensor(data_lo), torch.tensor(data_lo.mean(0)))
    dec_none.run(n_outer=10, adam_steps=45, lr_modes=0.06, lr_shift=0.035, shift_only_outer=2)
    raw_none = fit_r0_from_modes(dec_none.modes - dec_none.modes.mean(0, keepdim=True),
                                 dec_none.js, tel.aperture_mm, wl_nm, j_fit_max=10)
    deb_none = dec_none.estimate_r0(j_fit_max=10)
    assert (raw_none['r0_500_mm'] - r0_500_true) / r0_500_true > 0.18
    assert abs(deb_none['r0_500_mm'] - r0_500_true) / r0_500_true < 0.12

    # (b) Misspecified priors r0_mm in (15.0, 50.0) on in-focus star (lam_static=1e4): unbiased (< 15%)!
    data_mid = (clean + rng.normal(0.0, 1.5, size=clean.shape)).astype(np.float32)
    for r0_prior in (15.0, 50.0):
        dec_m = PatchMFBD(
            data_mid, np.ones((1, n_nat, n_nat), np.float32), tel, (wl_nm,), j_max=12,
            border=border, oversample=s, object_mode='point',
            sigma_map=np.full((k_frames, n_nat, n_nat), 1.5, np.float32),
            r0_mm=r0_prior, lam_static=1e4, device='cpu',
        )
        dec_m.obj = dec_m.place_point_object(cy_nat=14.1, cx_nat=13.9, flux_per_channel=[400.0])
        dec_m.shifts = estimate_shifts(torch.tensor(data_mid), torch.tensor(data_mid.mean(0)))
        dec_m.run(n_outer=10, adam_steps=45, lr_modes=0.06, lr_shift=0.035, shift_only_outer=2)
        deb_m = dec_m.estimate_r0(j_fit_max=10)
        assert deb_m['wavelength_nm'] == pytest.approx(wl_nm)
        assert deb_m['r0_500_mm'] == pytest.approx(deb_m['r0_mm'] * ((500.0 / wl_nm) ** 1.2), rel=1e-12)
        assert 'fwhm_kolm_500_arcsec' in deb_m and 'debiased_variance' in deb_m
        assert abs(deb_m['r0_500_mm'] - r0_500_true) / r0_500_true < 0.15


# ---------------------------------------------------------------------------
# 5. P1 Unbiased Tobit chi2(), Censored Plots, Photometry DC Gauge, ADR & FRC
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('z0', [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
def test_unbiased_complete_data_tobit_chi2_across_censoring_fractions(z0):
    # Analytical check via scipy.integrate.quad
    uncens_int, _ = integrate.quad(lambda z: (z ** 2) * stats.norm.pdf(z), z0, np.inf)
    q_c = float((1.0 - z0 * _inv_mills_ratio(torch.tensor([z0], dtype=torch.float64)))[0])
    assert uncens_int + stats.norm.cdf(z0) * q_c == pytest.approx(1.0, abs=1e-13)

    rng = np.random.default_rng(200 + int(10 * (z0 + 2.0)))
    k_frames, n_nat = 32, 32
    tel = Telescope(235.0, 85.0, 0.1665)
    sigma_val = 2.35
    yy, xx = np.mgrid[0:n_nat, 0:n_nat] - n_nat / 2.0
    obj_true = (18.0 + 0.4 * np.cos(2.0 * math.pi * xx / 16.0)).astype(np.float32)[None]
    sim = PatchMFBD(np.zeros((k_frames, n_nat, n_nat), np.float32), np.ones((1, n_nat, n_nat), np.float32),
                    tel, (550.0,), border=4, device='cpu')
    with torch.no_grad():
        pred = torch.fft.ifft2(sim.otf(sim.modes, sim.shifts) * torch.fft.fft2(torch.tensor(obj_true))[None]).real[:, 0].numpy()

    # Set per-frame floor so standardized threshold (fl - pred_mean) / sigma ~ z0
    pred_med = float(np.median(pred[:, 4:-4, 4:-4]))
    fl_val = pred_med + z0 * sigma_val
    latent = pred + rng.normal(0.0, sigma_val, size=pred.shape)
    clipped = np.maximum(latent, fl_val).astype(np.float32)

    dec = PatchMFBD(
        clipped, np.ones((1, n_nat, n_nat), np.float32), tel, (550.0,), border=4,
        sigma_map=np.full((k_frames, n_nat, n_nat), sigma_val, np.float32),
        floor_dn=fl_val, device='cpu',
    )
    dec.obj = torch.tensor(obj_true)
    assert abs(dec.chi2() - 1.0) < 0.05

    # Counterfactual: truncated uncensored-only chi2 is severely biased at z0 = -1.0 and z0 >= +1.0
    if abs(z0) >= 1.0:
        in_sl = slice(4, n_nat - 4)
        y_in = clipped[:, in_sl, in_sl]
        p_in = pred[:, in_sl, in_sl]
        unc = y_in > fl_val + 1e-5
        trunc_chi2 = float(np.mean(((y_in[unc] - p_in[unc]) / sigma_val) ** 2))
        assert abs(trunc_chi2 - 1.0) > 0.22


def test_deconvolve_and_plots_censored_floor0_residual_consistency(tmp_path):
    rng = np.random.default_rng(61)
    k_frames, h, w = 10, 32, 32
    sigma_px = 2.0
    floor_dn = 1.5  # > 75% of background pixels censored!
    yy, xx = np.mgrid[0:h, 0:w]
    star = 60.0 * np.exp(-0.5 * (((yy - 16.0) ** 2 + (xx - 16.0) ** 2) / (1.8 ** 2)))
    latent = star[None] + rng.normal(0.0, sigma_px, size=(k_frames, h, w))
    clipped = np.maximum(latent, floor_dn).astype(np.float32)

    np.save(tmp_path / 'aligned_stack.npy', clipped)
    np.save(tmp_path / 'sigma_cube.npy', np.full((k_frames, h, w), sigma_px, np.float32))
    (tmp_path / 'prep.json').write_text(json.dumps({
        'capture': 'tobit_plot',
        'camera': 'mono',
        'pattern': None,
        'crop_size': [h, w],
        'sky': [0.0],
        'noise': {'gain': [0.2], 'read_variance': [sigma_px ** 2]},
        'frame_indices': list(range(k_frames)),
    }))
    deconvolve(
        tmp_path, Telescope(235.0, 85.0, 0.1665), wavelengths_nm=(550.0,),
        patch=32, stride=16, border=4, n_outer=2, floor_dn=floor_dn,
        plots=True, device='cpu', log=lambda *_: None,
    )
    d = np.load(tmp_path / 'mfbd.npz')
    assert 'floor0' in d and float(d['floor0']) == pytest.approx(floor_dn)
    written = diagnostic_plots(tmp_path, 'mfbd', log=lambda *_: None)
    assert len(written) == 2 and all(p.exists() for p in written)


@pytest.mark.parametrize('mode', ['unconstrained', 'positive'])
def test_photometry_dc_gauge_pins_zero_mean_sky_and_preserves_object_pedestal(mode):
    rng = np.random.default_rng(19)
    tel = Telescope.huntsman_200mm()
    k_frames, n_nat = 16, 32
    yy, xx = np.mgrid[0:n_nat, 0:n_nat]
    true_nat = (25.0 + 120.0 * np.exp(-0.5 * (((yy - 16.0) ** 2 + (xx - 16.0) ** 2) / (2.2 ** 2)))).astype(np.float32)
    alpha_true = np.linspace(0.7, 1.3, k_frames).astype(np.float32)
    b_true = np.linspace(-3.0, 3.0, k_frames).astype(np.float32)  # exact zero temporal mean

    sim = PatchMFBD(np.zeros((k_frames, n_nat, n_nat), np.float32), np.ones((1, n_nat, n_nat), np.float32),
                    tel, (624.0,), border=4, oversample='auto', device='cpu')
    obj_fine = torch.tensor(np.repeat(np.repeat(true_nat, sim.s, axis=0), sim.s, axis=1))[None]
    with torch.no_grad():
        conv = sim._bin_to_native(
            torch.fft.ifft2(sim.otf(sim.modes, sim.shifts) * torch.fft.fft2(obj_fine)[None]).real
        )[:, 0].numpy()
    frames = (alpha_true[:, None, None] * conv + b_true[:, None, None]
              + rng.normal(0.0, 0.5, size=(k_frames, n_nat, n_nat))).astype(np.float32)

    dec = PatchMFBD(
        frames, np.ones((1, n_nat, n_nat), np.float32), tel, (624.0,),
        border=4, oversample='auto', object_mode=mode, fit_photometry=True,
        sigma_map=np.full((k_frames, n_nat, n_nat), 0.5, np.float32), device='cpu',
    )
    dec.run(n_outer=6, shift_only_outer=2)
    if mode == 'unconstrained':
        assert abs(float(dec.b.mean())) < 1e-6
    else:
        assert abs(float(dec.b.mean())) < 0.05
    np.testing.assert_allclose(dec.alpha.numpy(), alpha_true, atol=0.02)
    np.testing.assert_allclose(dec.b.numpy(), b_true, atol=0.20)
    # Interior DC mean of restored target/object stays anchored to true_nat interior mean (zero DC drift!)
    s = dec.s
    in_fine = slice(4 * s, (n_nat - 4) * s)
    assert abs(float(dec.target_image()[0, in_fine, in_fine].mean()) - float(true_nat[4:-4, 4:-4].mean())) < 0.8
    if mode == 'positive':
        bg_est = float(dec.obj[0, 5 * s:6 * s, 5 * s:6 * s].mean())
        assert abs(bg_est - 25.0) < 0.8


def test_photometry_point_mode_retains_mean_sky_and_positive_mode_preserves_negative_sky():
    rng = np.random.default_rng(71)
    tel = Telescope.huntsman_200mm()
    k_frames, n_nat = 12, 24

    # (a) object_mode='point' with non-zero constant sky offset (+4.5 DN) retains b_mean and recovers flux
    sim_pt = PatchMFBD(np.zeros((k_frames, n_nat, n_nat), np.float32), np.ones((1, n_nat, n_nat), np.float32),
                       tel, (624.0,), border=3, oversample=4, object_mode='point', device='cpu')
    star = sim_pt.place_point_object(cy_nat=12.0, cx_nat=12.0, flux_per_channel=[800.0])
    with torch.no_grad():
        clean_pt = sim_pt._bin_to_native(
            torch.fft.ifft2(sim_pt.otf(sim_pt.modes, sim_pt.shifts) * torch.fft.fft2(star)[None]).real
        )[:, 0].numpy()
    b_pt_true = 4.5 + np.linspace(-0.8, 0.8, k_frames)
    frames_pt = (clean_pt + b_pt_true[:, None, None] + rng.normal(0.0, 0.3, clean_pt.shape)).astype(np.float32)
    dec_pt = PatchMFBD(frames_pt, np.ones((1, n_nat, n_nat), np.float32), tel, (624.0,),
                       border=3, oversample=4, object_mode='point', fit_photometry=True,
                       sigma_map=np.full_like(frames_pt, 0.3), device='cpu')
    dec_pt.obj = star.clone()
    dec_pt.update_photometry()
    dec_pt._update_point_flux()
    np.testing.assert_allclose(dec_pt.b.numpy(), b_pt_true, atol=0.15)
    assert abs(float(dec_pt.obj.sum()) / 16.0 - 800.0) < 15.0

    # (b) object_mode='positive' on zero-sky target (min(obj) == 0) with negative residual sky (b_mean = -2.2 < 0)
    b_neg_true = -2.2 + np.linspace(-0.5, 0.5, k_frames)
    frames_neg = (clean_pt + b_neg_true[:, None, None] + rng.normal(0.0, 0.3, clean_pt.shape)).astype(np.float32)
    dec_pos = PatchMFBD(frames_neg, np.ones((1, n_nat, n_nat), np.float32), tel, (624.0,),
                        border=3, oversample=4, object_mode='positive', fit_photometry=True,
                        sigma_map=np.full_like(frames_neg, 0.3), device='cpu')
    dec_pos.obj = torch.clamp(star.clone(), min=0.0)  # dark sky sits strictly at 0.0
    dec_pos.update_photometry()
    # Negative b_mean must NOT be subtracted from new_b or clamped off the target!
    np.testing.assert_allclose(dec_pos.b.numpy(), b_neg_true, atol=0.15)
    assert dec_pos.chi2() < 1.25


def test_bayer_adr_rejects_colour_temperature_dipole_and_emits_warnings(tmp_path):
    bands_rgb = preset_bands('bayer_starvis', n_wavelengths=5)
    h = w = 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    globe = np.exp(-0.5 * (((yy - 33.0) ** 2 + (xx - 32.0) ** 2) / (5.0 ** 2)))
    cap = 0.55 * np.exp(-0.5 * (((yy - 28.5) ** 2 + (xx - 32.0) ** 2) / (3.5 ** 2)))

    lam_grid = np.linspace(380.0, 720.0, 681)
    r_tr, g_tr, b_tr = starvis_bayer_rgb(lam_grid, uvir_cut=True)
    fw = [float(np.trapezoid(ch * blackbody_photon_sed(lam_grid, 3800.0), lam_grid)) for ch in (r_tr, g_tr, b_tr)]
    fc = [float(np.trapezoid(ch * blackbody_photon_sed(lam_grid, 8500.0), lam_grid)) for ch in (r_tr, g_tr, b_tr)]
    fill_dipole = np.stack([fw[c] * globe + fc[c] * cap for c in range(3)])

    _, raw_sh = align_channels(fill_dipole, ref=1)
    assert float(np.hypot(*(raw_sh[2] - raw_sh[0]))) > 1.0  # strong > 1 px chromatic centroid shift!
    assert estimate_bayer_adr_vector(fill_dipole, bands_rgb, pixel_scale_arcsec=0.1665) is None

    # Verify wide-band high-zenith warning AND Huntsman exptime >= 5 ms wind-blur warning in deconvolve()
    frames = np.full((6, 32, 32), 20.0, dtype=np.float32)
    frames[:, 14:18, 14:18] += 80.0
    np.save(tmp_path / 'aligned_stack.npy', frames)
    (tmp_path / 'prep.json').write_text(json.dumps({
        'capture': 'warn_check',
        'camera': 'mono',
        'pattern': None,
        'crop_size': [32, 32],
        'sky': [20.0],
        'noise': {'gain': [0.5], 'read_variance': [1.0]},
        'frame_indices': list(range(6)),
        'huntsman': {'exptime_s': 0.008, 'filter_name': 'luminance'},
    }))
    logs: list[str] = []
    deconvolve(
        tmp_path, Telescope.huntsman_70mm(), bandpass='luminance', adr='geometry',
        zenith_deg=45.0, oversample='auto', object_mode='positive',
        patch=32, stride=16, border=4, n_outer=0, plots=False, device='cpu', log=logs.append,
    )
    joined = '\n'.join(logs)
    assert 'fractional bandwidth > 0.30' in joined
    assert '8.0 ms >= 5 ms' in joined


def test_align_zero_gain_guard_and_frc_white_noise_gate_and_thresholds(tmp_path):
    # 1. Scale-invariant measure_shift: zero/constant safety AND extreme cross-scale sub-pixel accuracy
    yy_a, xx_a = np.indices((48, 48), dtype=np.float64) - 24.0
    disc_ref = 1.0 / (1.0 + np.exp((np.hypot(yy_a, xx_a) - 12.0) / 1.4))
    mask = disc_ref > 0.05
    dy0, dx0 = measure_shift(np.zeros((48, 48), dtype=np.float64), disc_ref, mask)
    assert math.isfinite(dy0) and math.isfinite(dx0)
    dy1, dx1 = measure_shift(disc_ref, np.zeros((48, 48), dtype=np.float64), mask)
    assert math.isfinite(dy1) and math.isfinite(dx1)

    shifted = shift_image(disc_ref, 1.35, -0.82)
    # Cross-scale (img * 1e9 vs ref * 1.0 -> a = 1e-9) and ultra-small physical flux (both * 1e-15)
    dy_hi, dx_hi = measure_shift(shifted * 1e9, disc_ref, mask)
    assert abs(dy_hi - 1.35) < 0.02 and abs(dx_hi + 0.82) < 0.02
    dy_lo, dx_lo = measure_shift(shifted * 1e-15, disc_ref * 1e-15, mask)
    assert abs(dy_lo - 1.35) < 0.02 and abs(dx_lo + 0.82) < 0.02

    # 2. Square planet_box expansion
    asym = np.zeros((64, 64), dtype=np.float64)
    asym[28:36, 20:44] = 100.0  # 8 px tall x 24 px wide
    y0, y1, x0, x1 = planet_box(asym, level=0.1, margin=4)
    assert (y1 - y0) == (x1 - x0)  # expanded shorter axis to square!

    # 3. Empirical Monte Carlo verification of noise_3sigma == 3 / sqrt(n / 2.25) on Hann white noise
    rng = np.random.default_rng(2026)
    mc_frcs = []
    for _ in range(400):
        _, fr_mc, n_mc = frc_curve(rng.normal(size=(48, 48)), rng.normal(size=(48, 48)))
        mc_frcs.append(fr_mc)
    emp_3sig = 3.0 * np.std(mc_frcs, axis=0)
    pred_3sig, _ = frc_thresholds(n_mc)
    rel_3sig_err = float(np.median(np.abs(emp_3sig[4:] - pred_3sig[4:]) / emp_3sig[4:]))
    assert rel_3sig_err < 0.15  # confirms 3 / sqrt(n_eff), NOT inflated sqrt(2) * 3 / sqrt(n_eff)!

    # 4. target_otf-filtered white noise at oversample=4 (Nf=128): passband N_{eff,0} prevents shift overfitting!
    s_ov, n_box = 4, 32
    nf = s_ov * n_box
    fr_nat = s_ov * np.hypot(np.fft.fftfreq(nf)[:, None], np.fft.fftfreq(nf)[None, :])
    otf_targ = ideal_otf(fr_nat / 1.37)
    ev_obj = rng.normal(0.0, 1.0, size=(1, nf, nf)).astype(np.float32)
    od_obj = rng.normal(0.0, 1.0, size=(1, nf, nf)).astype(np.float32)
    ev_targ = np.fft.ifft2(np.fft.fft2(ev_obj[0]) * otf_targ).real[None].astype(np.float32)
    od_targ = np.fft.ifft2(np.fft.fft2(od_obj[0]) * otf_targ).real[None].astype(np.float32)
    ev_path = tmp_path / 'ev_noise_s4.npz'
    od_path = tmp_path / 'od_noise_s4.npz'
    for p_out, ob, tg in ((ev_path, ev_obj, ev_targ), (od_path, od_obj, od_targ)):
        np.savez(
            p_out,
            object=ob,
            target=tg,
            mean=np.ones((1, n_box, n_box), dtype=np.float32),
            oversample=np.int64(s_ov),
            object_mode=np.asarray('positive'),
            cutoff_cycles_per_px=np.array([1.37]),
            cutoff_max_cycles_per_px=np.array([1.50]),
        )
    res = compare_halves(ev_path, od_path, out_dir=tmp_path, plot=True, log=lambda *_: None)
    assert res['alignment_shift_yx_px'] == [0.0, 0.0]
    assert 'f_half_bit' in res['channels']['mono']
    assert (tmp_path / 'frc.png').exists()

    with open(tmp_path / 'frc.csv', newline='') as fh:
        rows = list(csv.DictReader(fh))
    assert 'noise_3sigma' in rows[0] and 'half_bit' in rows[0]
