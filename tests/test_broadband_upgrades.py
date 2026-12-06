"""Unit tests for MFT propagation, Brillouin-folded marginal log-det, auto-r0, open-boundary TV,
refractive chromatic defocus, detector diffusion MTF, Bayer co-registration, beam shear, and FRC."""
from __future__ import annotations

import json
import math
import zipfile

import numpy as np
import pytest
import torch

from scipy.ndimage import gaussian_filter
from scipy.special import j1

from unlucky_imaging.align import align_channels
from unlucky_imaging.bandpass import (
    ARCSEC,
    SpectralBand,
    auto_n_wavelengths,
    chromatic_beam_shear_mm,
    ciddor_refractivity,
    preset_bands,
    resolve_bandpass,
)
from unlucky_imaging.cfa import channel_masks
from unlucky_imaging.cli import build_parser, main as cli_main
from unlucky_imaging.deconvolve import deconvolve
from unlucky_imaging.frc import compare_halves
from unlucky_imaging.huntsman import block_interleaved_indices, resolve_block_size
from unlucky_imaging.optics import Telescope, noll_cholesky
from unlucky_imaging.solver import PatchMFBD, _div_open_2d, _grad_open_2d, _pack_alias_blocks, estimate_initial_r0_500_mm


def _make_u8_fits_bytes(arr: np.ndarray, cards: dict[str, object]) -> bytes:
    raw = np.ascontiguousarray(arr, dtype=np.uint8)
    hdr_cards = [
        'SIMPLE  =                    T',
        'BITPIX  =                    8',
        f'NAXIS   =                    {raw.ndim}',
    ]
    for ax, dim in enumerate(reversed(raw.shape), start=1):
        hdr_cards.append(f'NAXIS{ax}  =             {dim:8d}')
    for k, v in cards.items():
        if isinstance(v, str):
            hdr_cards.append(f"{k:<8s}= '{v}'")
        elif isinstance(v, bool):
            hdr_cards.append(f"{k:<8s}=                    {'T' if v else 'F'}")
        elif isinstance(v, int):
            hdr_cards.append(f'{k:<8s}=             {v:8d}')
        else:
            hdr_cards.append(f'{k:<8s}=     {float(v):16.8f}')
    hdr_cards.append('END')
    padded = ''.join(f'{c:<80s}' for c in hdr_cards).encode('ascii')
    rem = len(padded) % 2880
    if rem:
        padded += b' ' * (2880 - rem)
    payload = raw.tobytes()
    prem = len(payload) % 2880
    if prem:
        payload += b'\x00' * (2880 - prem)
    return padded + payload


# ---------------------------------------------------------------------------
# 1. Soummer et al. (2007) Matrix Fourier Transform (MFT) Pupil Propagation
# ---------------------------------------------------------------------------
def test_mft_accuracy_beats_coarse_fft_by_10x_and_auto_mode():
    rng = np.random.default_rng(20261206)
    # Coarse planetary patch: N=32, s=1, cutoff(550 nm) = 0.292 -> pupil radius rc = 4.67 px
    tel_clear = Telescope(235.0, 0.0, 0.14)
    n_nat = 32
    n_ref = 512
    masks = np.ones((1, n_nat, n_nat), dtype=np.float32)
    zeros = np.zeros((1, n_nat, n_nat), dtype=np.float32)

    dec_fft = PatchMFBD(zeros, masks, tel_clear, (550.0,), j_max=21, border=4,
                        pupil_mode='fft', device='cpu')
    dec_mft = PatchMFBD(zeros, masks, tel_clear, (550.0,), j_max=21, border=4,
                        pupil_mode='mft', n_pupil=64, device='cpu')
    # Independent 512x512 FFT reference at the exact same pixel scale (rc = 74.8 pupil pixels!)
    dec_fft512 = PatchMFBD(np.zeros((1, n_ref, n_ref), np.float32),
                           np.ones((1, n_ref, n_ref), np.float32),
                           tel_clear, (550.0,), j_max=21, border=4,
                           pupil_mode='fft', device='cpu')
    idx_32 = (torch.fft.fftfreq(n_nat) * n_nat).to(torch.long) % n_ref

    # Analytical Airy PSF check [2 * J1(pi * r_airy) / (pi * r_airy)]^2 at zero aberration
    sh0 = torch.zeros((1, 2), dtype=torch.float64)
    m_zero = torch.zeros((1, len(dec_mft.js)), dtype=torch.float64)
    psf_mft0 = torch.fft.ifft2(dec_mft.otf(m_zero, sh0)[0, 0]).real.numpy()
    coords = np.fft.fftfreq(n_nat) * n_nat
    rr = np.hypot(coords[:, None], coords[None, :]) * tel_clear.cutoff(550.0)
    arg = np.pi * rr
    airy = np.where(arg < 1e-12, 1.0, (2.0 * j1(np.where(arg < 1e-12, 1.0, arg)) / np.where(arg < 1e-12, 1.0, arg)) ** 2)
    airy /= airy.sum()
    assert float(np.linalg.norm(psf_mft0 - airy) / np.linalg.norm(airy)) < 0.003

    L_d8 = noll_cholesky(dec_mft.js, d_over_r0=8.0)
    draws = rng.standard_normal((20, len(dec_mft.js))) @ L_d8.T

    err_mft, err_fft = [], []
    for m_vec in draws:
        mt = torch.as_tensor(m_vec[None, :], dtype=torch.float64)
        psf_512 = torch.fft.ifft2(dec_fft512.otf(mt, sh0)[0, 0]).real
        psf_ref = psf_512[idx_32[:, None], idx_32[None, :]]
        psf_ref = psf_ref / psf_ref.sum()
        psf_mft = torch.fft.ifft2(dec_mft.otf(mt, sh0)[0, 0]).real
        psf_fft = torch.fft.ifft2(dec_fft.otf(mt, sh0)[0, 0]).real
        err_mft.append(float(torch.linalg.norm(psf_mft - psf_ref) / torch.linalg.norm(psf_ref)))
        err_fft.append(float(torch.linalg.norm(psf_fft - psf_ref) / torch.linalg.norm(psf_ref)))

    mean_mft = float(np.mean(err_mft))
    mean_fft = float(np.mean(err_fft))
    assert mean_mft < 0.012
    assert mean_fft > 10.0 * mean_mft

    # Annular obstructed pupil (eps = 85 / 235) also matches independent 512x512 FFT to < 1.2%
    tel_obs = Telescope(235.0, 85.0, 0.14)
    dec_obs64 = PatchMFBD(zeros, masks, tel_obs, (550.0,), j_max=15, border=4,
                          pupil_mode='mft', n_pupil=64, device='cpu')
    dec_obs_fft512 = PatchMFBD(np.zeros((1, n_ref, n_ref), np.float32),
                               np.ones((1, n_ref, n_ref), np.float32),
                               tel_obs, (550.0,), j_max=15, border=4,
                               pupil_mode='fft', device='cpu')
    mt_obs = torch.as_tensor(draws[0:1, :len(dec_obs64.js)], dtype=torch.float64)
    p64 = torch.fft.ifft2(dec_obs64.otf(mt_obs, sh0)[0, 0]).real
    p512_full = torch.fft.ifft2(dec_obs_fft512.otf(mt_obs, sh0)[0, 0]).real
    p512 = p512_full[idx_32[:, None], idx_32[None, :]]
    p512 = p512 / p512.sum()
    assert float(torch.linalg.norm(p64 - p512) / torch.linalg.norm(p512)) < 0.012

    # 'auto' mode resolution and parameter validation
    dec_auto_small_rc = PatchMFBD(zeros, masks, tel_clear, (550.0,), pupil_mode='auto', device='cpu')
    assert dec_auto_small_rc.pupil_mode == 'mft'
    dec_auto_s2 = PatchMFBD(np.zeros((1, 16, 16), np.float32), np.ones((1, 16, 16), np.float32),
                            Telescope.huntsman_200mm(), (624.0,), border=2, oversample='auto',
                            pupil_mode='auto', device='cpu')
    assert dec_auto_s2.pupil_mode == 'mft'
    # Large patch N=160 with cutoff=0.35 -> rc = 28.0 >= 24.0 at s=1 selects 'fft'
    dec_auto_large = PatchMFBD(np.zeros((1, 160, 160), np.float32), np.ones((1, 160, 160), np.float32),
                               Telescope(235.0, 85.0, 0.1665), (500.0,), pupil_mode='auto', device='cpu')
    assert dec_auto_large.pupil_mode == 'fft'

    with pytest.raises(ValueError, match='pupil_mode'):
        PatchMFBD(zeros, masks, tel_clear, (550.0,), pupil_mode='bad', device='cpu')
    with pytest.raises(ValueError, match='n_pupil'):
        PatchMFBD(zeros, masks, tel_clear, (550.0,), pupil_mode='mft', n_pupil=8, device='cpu')


def test_mft_central_fd_gradcheck_and_estimate_r0_parity():
    rng = np.random.default_rng(77)
    # Heterogeneous Bayer bands at z=65 deg + oversample=2 + off-axis ADR + chromatic defocus
    bands_het = preset_bands('bayer_starvis', n_wavelengths='auto', aperture_mm=235.0, zenith_deg=65.0)
    k_frames, n_nat, s = 2, 16, 2
    nf = n_nat * s
    masks = channel_masks('RGGB', (n_nat, n_nat))
    frames = rng.uniform(12.0, 95.0, size=(k_frames, n_nat, n_nat)).astype(np.float32)
    tel = Telescope(235.0, 85.0, 0.22)
    dec = PatchMFBD(frames, masks, tel, bands=bands_het, j_max=8, border=2, oversample=s,
                    pupil_mode='mft', n_pupil=48, device='cpu')

    modes64 = torch.tensor(rng.normal(0.12, 0.38, size=(k_frames, len(dec.js))),
                           dtype=torch.float64, requires_grad=True)
    shifts64 = torch.tensor([[0.28, -0.41], [-0.19, 0.33]], dtype=torch.float64, requires_grad=True)
    adr64 = torch.tensor([0.52, -0.37], dtype=torch.float64, requires_grad=True)
    chr64 = torch.tensor(0.83, dtype=torch.float64, requires_grad=True)
    obj_ft64 = torch.fft.fft2(torch.tensor(rng.uniform(2.0, 45.0, size=(3, nf, nf)), dtype=torch.float64))
    target64 = torch.tensor(rng.uniform(1.0, 35.0, size=(k_frames, 3, n_nat, n_nat)), dtype=torch.float64)
    w64 = torch.tensor(rng.uniform(0.4, 1.8, size=(3, n_nat, n_nat)), dtype=torch.float64)

    def mft_loss(m, sh, av, cc):
        h = dec.otf(m, sh, adr_vec=av, chromatic_defocus=cc)
        pred = dec._bin_to_native(torch.fft.ifft2(h * obj_ft64[None]).real)
        return 0.5 * (w64[None] * (pred - target64) ** 2).mean()

    assert torch.autograd.gradcheck(mft_loss, (modes64, shifts64, adr64, chr64),
                                    eps=1e-6, atol=1e-8, rtol=1e-6)

    # Counterfactual: omitting rc_q in MFT ADR tilt under-shifts the PSF centroid by 1 / rc_q
    two_band = SpectralBand('two', wavelengths_nm=(430.0, 650.0), weights=(1.0, 1e-9))
    dec_c = PatchMFBD(np.zeros((1, 32, 32), np.float32), np.ones((1, 32, 32), np.float32),
                      Telescope(235.0, 0.0, 0.1665), bands=two_band, adr_vec=(0.9, -0.6),
                      pupil_mode='mft', n_pupil=64, device='cpu')
    m0 = torch.zeros((1, len(dec_c.js)), dtype=torch.float64)
    s0 = torch.zeros((1, 2), dtype=torch.float64)
    psf_mft_adr = torch.fft.ifft2(dec_c.otf(m0, s0)[0, 0]).real
    dec_fft_adr = PatchMFBD(np.zeros((1, 32, 32), np.float32), np.ones((1, 32, 32), np.float32),
                            Telescope(235.0, 0.0, 0.1665), bands=two_band, adr_vec=(0.9, -0.6),
                            pupil_mode='fft', device='cpu')
    psf_fft_adr = torch.fft.ifft2(dec_fft_adr.otf(m0, s0)[0, 0]).real
    m_bins = torch.fft.fftfreq(32, dtype=torch.float64) * 32
    cy_mft = float((m_bins[:, None] * psf_mft_adr).sum())
    cy_fft = float((m_bins[:, None] * psf_fft_adr).sum())
    assert abs(cy_mft - cy_fft) < 0.02

    # Verify estimate_r0() MFT vs FFT parity on fitted dynamic modes
    tel_h = Telescope.huntsman_400mm()
    k_r0, n_r0, s_r0 = 24, 24, 4
    L_r0 = noll_cholesky(list(range(4, 13)), d_over_r0=4.2)
    dyn_m = torch.tensor((rng.standard_normal((k_r0, 9)) - rng.standard_normal((k_r0, 9)).mean(0)) @ L_r0.T,
                         dtype=torch.float32)
    sh_r0 = torch.tensor(rng.normal(0.0, 0.25, size=(k_r0, 2)), dtype=torch.float32)
    sig_r0 = np.full((k_r0, n_r0, n_r0), 1.4, dtype=np.float32)

    est_modes = {}
    for pm in ('fft', 'mft'):
        d_est = PatchMFBD(np.ones((k_r0, n_r0, n_r0), np.float32), np.ones((1, n_r0, n_r0), np.float32),
                          tel_h, (624.0,), j_max=12, border=3, oversample=s_r0, object_mode='point',
                          sigma_map=sig_r0, r0_mm=35.0, pupil_mode=pm, n_pupil=64, device='cpu')
        d_est.obj = d_est.place_point_object(cy_nat=12.1, cx_nat=11.9, flux_per_channel=[650.0])
        d_est.modes_dynamic = dyn_m.clone()
        d_est.z_dynamic = dyn_m @ d_est.L_noll_inv.T
        d_est.modes = dyn_m.clone()
        d_est.shifts = sh_r0.clone()
        d_est._ever_fitted_modes = True
        d_est._active_mode_mask[:] = True
        est_modes[pm] = d_est.estimate_r0(j_fit_max=10)

    assert abs(est_modes['mft']['r0_500_mm'] - est_modes['fft']['r0_500_mm']) / est_modes['fft']['r0_500_mm'] < 0.03

    # Direct float64 central-FD check on estimate_r0()'s analytical MFT quotient-rule Jacobian dpsf_da!
    dec_jac = PatchMFBD(np.ones((1, 16, 16), np.float32), channel_masks('RGGB', (16, 16)),
                        tel, bands=bands_het, j_max=8, border=2, oversample=2,
                        adr_vec=(0.45, -0.31), chromatic_defocus=0.62, secondary_defocus=-0.48,
                        pupil_mode='mft', n_pupil=48, device='cpu')
    uy_p, ux_p, _, _, pupil_0, basis_0, z4_0, F_1d, rc_mat, w_mat, p_scale, dn_mat = (
        dec_jac._build_mft_tensors(torch.float64, torch.device('cpu'))
    )
    m_jac = modes64.detach()[:1].clone()
    sh_z = torch.zeros((1, 2), dtype=torch.float64)
    adr_pref = 2.0 * math.pi * dec_jac.oversample / dec_jac.Nf
    dpsf_ana = torch.zeros((len(dec_jac.js), 3, dec_jac.Nf, dec_jac.Nf), dtype=torch.float64)
    dpsf_no_quot = torch.zeros_like(dpsf_ana)
    opd_j = torch.einsum('kj,jpq->kpq', m_jac, basis_0)
    for q in range(dec_jac.M):
        w_np_q = dec_jac._band_weights_np[:, q]
        if w_np_q.max() <= 0.0:
            continue
        ps_q = p_scale[:, q][None, :, None, None]
        dn_rc_q = (dn_mat[:, q] * rc_mat[:, q])[None, :, None, None]
        phase = (opd_j[:, None] * ps_q
                 + 0.62 * (1.0 - ps_q) * z4_0[None, None]
                 + (-0.48) * ((1.0 - ps_q) ** 2) * z4_0[None, None]
                 - adr_pref * dn_rc_q * (0.45 * uy_p - 0.31 * ux_p))
        field = pupil_0[None, None] * torch.exp(1j * phase)
        Fq = F_1d[:, q]
        E_q = torch.matmul(torch.matmul(Fq.transpose(-2, -1)[None], field), Fq[None])
        psf_q = E_q.abs() ** 2
        denom = psf_q.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        psf_norm = psf_q / denom
        wt_q = w_mat[:, q][None, :, None, None]
        for j_i in range(len(dec_jac.js)):
            U_j = torch.matmul(torch.matmul(Fq.transpose(-2, -1)[None], field * basis_0[j_i][None, None]), Fq[None])
            d_raw = -2.0 * ps_q * (torch.conj(E_q) * U_j).imag
            d_norm = (d_raw - psf_norm * d_raw.sum(dim=(-2, -1), keepdim=True)) / denom
            dpsf_ana[j_i] += (wt_q * d_norm)[0]
            dpsf_no_quot[j_i] += (wt_q * (d_raw / denom))[0]
    eps_j = 1e-6
    for j_i in (0, 2, 4):
        mp = m_jac.clone(); mp[0, j_i] += eps_j
        mm = m_jac.clone(); mm[0, j_i] -= eps_j
        psf_p = torch.fft.ifft2(dec_jac.otf(mp, sh_z)[0]).real
        psf_m = torch.fft.ifft2(dec_jac.otf(mm, sh_z)[0]).real
        fd_psf = (psf_p - psf_m) / (2.0 * eps_j)
        rel_err_ana = float(torch.linalg.norm(dpsf_ana[j_i] - fd_psf) / torch.linalg.norm(fd_psf))
        rel_err_bad = float(torch.linalg.norm(dpsf_no_quot[j_i] - fd_psf) / torch.linalg.norm(fd_psf))
        assert rel_err_ana < 1e-8
        assert rel_err_bad > 1e5 * rel_err_ana


# ---------------------------------------------------------------------------
# 2. Exact B x B Brillouin-Zone Alias Gram Marginal Log-Det & Chunked Autograd
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('label,n_nat,border,s,cfa,c_idx,k_frames,tv_w', [
    ('mono_b0_s1_tv', 10, 0, 1, False, 0, 10, 0.02),
    ('mono_b0_s2_tv', 10, 0, 2, False, 0, 16, 0.02),
    ('huntsman_b0_s4_k40_tv', 8, 0, 4, False, 0, 42, 0.02),
    ('bayer_R_b0_s2_k24', 8, 0, 2, True, 0, 24, 0.0),
    ('bayer_G_b0_s2_k24', 8, 0, 2, True, 1, 24, 0.0),
    ('huntsman_b2_s3_k24', 12, 2, 3, False, 0, 24, 0.02),
    ('bayer_G_b2_s2_k20', 16, 2, 2, True, 1, 20, 0.0),
])
def test_brillouin_szego_marginal_logdet_vs_exact_dense_slogdet(label, n_nat, border, s, cfa, c_idx, k_frames, tv_w):
    rng = np.random.default_rng(1000 + n_nat + 10 * s + c_idx + k_frames)
    tel = (Telescope(235.0, 85.0, 0.1665) if (s == 1 or (cfa and border > 0))
           else Telescope.huntsman_200mm())
    wl = (630.0, 530.0, 460.0) if cfa else ((624.0,) if s >= 2 else (650.0,))
    masks = channel_masks('RGGB', (n_nat, n_nat)) if cfa else np.ones((1, n_nat, n_nat), np.float32)
    frames = rng.uniform(25.0, 95.0, size=(k_frames, n_nat, n_nat)).astype(np.float32)
    obj_mode = 'positive' if tv_w > 0.0 else 'unconstrained'
    pm_mode = 'fft' if s == 1 else 'mft'
    dec = PatchMFBD(frames, masks, tel, wl, j_max=8, border=border, oversample=s,
                    object_mode=obj_mode, sigma_map=np.full_like(frames, 1.5),
                    pupil_mode=pm_mode, n_pupil=48, marginal=True, device='cpu')
    dec._last_mu = 1e-3
    dec._last_p = 4.0
    dec._last_tv_weight = tv_w
    if tv_w > 0.0:
        # Constant positive object tests exact quadratic Huber-TV core scaling across s in {1, 2, 4}
        dec.obj = torch.full_like(dec.obj, 50.0)
    nf = dec.Nf

    modes_base = torch.tensor(rng.normal(0.05, 0.40, size=(k_frames, len(dec.js))), dtype=torch.float64)
    shifts = torch.tensor(rng.normal(0.0, 0.55, size=(k_frames, 2)), dtype=torch.float64)
    w_nat = dec.W[0].to(torch.float64) if dec.W.ndim == 4 else dec.W.to(torch.float64)
    inv_s2 = 1.0 / (s * s)
    reg = (1e-3 * 1500.0 * inv_s2 / dec._obj_power.to(torch.float64))[:, None, None] * (dec.rho.to(torch.float64) ** 4.0)
    if tv_w > 0.0:
        sig_o = torch.sqrt(dec._obj_power.to(torch.float64))[:, None, None]
        tv_eff = (30.0 * tv_w / s) / sig_o
        delta_fine = (0.05 / s) * sig_o
        w_tv = tv_eff / delta_fine
        f_fine = torch.fft.fftfreq(nf, dtype=torch.float64)
        lap_eig = 4.0 * (torch.sin(math.pi * f_fine)[:, None] ** 2 + torch.sin(math.pi * f_fine)[None, :] ** 2)
        reg = reg + w_tv * lap_eig[None]

    def exact_and_gram(a_scale: float):
        m = modes_base * a_scale
        h = dec.otf(m, shifts).clone()
        if border == 0:
            h[:, :, 0, 0] = 0.0  # pin fine DC mode (0,0) cleanly to match g_mult[0,0] = 0!
        al = torch.ones((k_frames, 1, 1, 1), dtype=torch.float64)
        gram_list = dec._init_alias_gram(torch.complex128, torch.device('cpu'))
        h_only = torch.zeros_like(h)
        h_only[:, c_idx] = h[:, c_idx]
        dec._accum_alias_gram_(gram_list, h_only, al)
        ld_gram, psi_list = dec._marginal_gram_logdet_and_psi(gram_list, torch.float64)

        # Rank-1 scalar Brillouin-folded approximation for counterfactual super-resolution collapse check
        S_only = torch.zeros((dec.C, nf, nf), dtype=torch.float64)
        S_only[c_idx] = (h[:, c_idx].abs() ** 2).sum(0)
        ld_rank1, G_rank1 = dec._marginal_logdet_and_grad(S_only)

        # Exact dense Hessian H_mat = A^T W A + R on (Nf^2, Nf^2)
        n_pix = nf * nf
        eye = torch.eye(n_pix, dtype=torch.float64).reshape(n_pix, nf, nf)
        V = torch.fft.fft2(eye)
        acc = torch.zeros_like(eye)
        for k in range(k_frames):
            conv = torch.fft.ifft2(h[k, c_idx][None] * V).real
            m_nat = dec._bin_to_native(conv)
            up = dec._upsample_adjoint(w_nat[c_idx][None] * m_nat)
            acc += torch.fft.ifft2(torch.conj(h[k, c_idx])[None] * torch.fft.fft2(up)).real
        reg_pin = reg[c_idx].clone()
        if border == 0:
            reg_pin[0, 0] = 1.0
        acc += torch.fft.ifft2(reg_pin[None] * V).real
        _, ld_exact = torch.linalg.slogdet(acc.reshape(n_pix, n_pix))
        ld_ex_rel = 0.5 * (float(ld_exact) - (float(torch.log(reg_pin).sum()) if border == 0 else 0.0))
        return ld_ex_rel, float(ld_gram), float(ld_rank1), psi_list[c_idx], G_rank1[c_idx]

    e1, g1, r1, psi1, gr1 = exact_and_gram(1.0)
    e2, g2, r2, _, _ = exact_and_gram(1.05)
    de = (e2 - e1) / 0.05
    dg = (g2 - g1) / 0.05
    dr = (r2 - r1) / 0.05
    if border == 0:
        # Exact block-Toeplitz equality across ALL s in {1, 2, 4}, Bayer R/G, K=42, and tv_weight > 0!
        assert abs(g1 - e1) / abs(e1) < 1e-6, f'{label}: val rel_err={abs(g1 - e1) / abs(e1):.3e}'
        assert abs(dg - de) / abs(de) < 1e-5, f'{label}: slope rel_err={abs(dg - de) / abs(de):.3e}'
        if s == 4:
            # Counterfactual: rank-1 alias folding suppresses super-resolved alias diagonal weights by > 50x!
            diag_psi = torch.diagonal(psi1, dim1=-2, dim2=-1).real  # (N_bz, 16)
            gr1_blk = _pack_alias_blocks(gr1, s, n_nat, 1.0)         # (N_bz, 16)
            assert float(diag_psi[1, 1]) > 50.0 * float(gr1_blk[1, 1])
    else:
        assert 0.85 <= (dg / de) <= 1.20, f'{label}: Brillouin Gram slope ratio {dg / de:.3f} out of bounds'
        if not cfa:
            assert abs(dr / de - 1.0) > abs(dg / de - 1.0)


def test_two_pass_chunked_marginal_autograd_parity_and_fd_gradcheck():
    rng = np.random.default_rng(314)
    tel = Telescope.huntsman_200mm()
    k_frames, n_nat, border, s = 7, 14, 2, 3
    bands = preset_bands('sloan_r', n_wavelengths=3, sed='antares')
    frames = rng.uniform(10.0, 95.0, size=(k_frames, n_nat, n_nat)).astype(np.float32)
    masks = np.ones((1, n_nat, n_nat), np.float32)

    dec_chunk = PatchMFBD(frames, masks, tel, bands=bands, j_max=8, border=border, oversample=s,
                          chunk=6, fit_photometry=True, pupil_mode='mft', n_pupil=48,
                          marginal=True, device='cpu')
    dec_full = PatchMFBD(frames, masks, tel, bands=bands, j_max=8, border=border, oversample=s,
                         chunk=200, fit_photometry=True, pupil_mode='mft', n_pupil=48,
                         marginal=True, device='cpu')
    assert len(list(dec_chunk._chunks())) == 4  # step = 6 // 3 = 2 -> 4 chunks across K=7
    assert len(list(dec_full._chunks())) == 1

    al_np = rng.uniform(0.75, 1.25, size=(k_frames,)).astype(np.float32)
    al_np /= al_np.mean()
    dec_chunk.alpha = torch.tensor(al_np)
    dec_full.alpha = torch.tensor(al_np)

    modes64 = torch.tensor(rng.normal(0.08, 0.32, size=(k_frames, len(dec_chunk.js))), dtype=torch.float64)
    shifts64 = torch.tensor(rng.normal(-0.15, 0.45, size=(k_frames, 2)), dtype=torch.float64)
    adr64 = torch.tensor([0.38, -0.24], dtype=torch.float64)

    def run_two_pass_grads(inst):
        m_v = modes64.clone().requires_grad_(True)
        sh_v = shifts64.clone().requires_grad_(True)
        av_v = adr64.clone().requires_grad_(True)
        with torch.no_grad():
            gram_list = inst._init_alias_gram(torch.complex128, torch.device('cpu'))
            for sl in inst._chunks():
                h_d = inst.otf(m_v.detach()[sl], sh_v.detach()[sl], adr_vec=av_v.detach())
                al_d = inst._slice_alpha(sl, None, torch.float64)
                inst._accum_alias_gram_(gram_list, h_d, al_d)
            ld_val, psi_list = inst._marginal_gram_logdet_and_psi(gram_list, torch.float64)
        for sl in inst._chunks():
            h_s = inst.otf(m_v[sl], sh_v[sl], adr_vec=av_v)
            al_s = inst._slice_alpha(sl, None, torch.float64)
            surr = inst._alias_gram_surrogate(psi_list, h_s, al_s)
            surr.backward()
        return float(ld_val), m_v.grad.clone(), sh_v.grad.clone(), av_v.grad.clone()

    ld_c, gm_c, gs_c, ga_c = run_two_pass_grads(dec_chunk)
    ld_f, gm_f, gs_f, ga_f = run_two_pass_grads(dec_full)
    assert abs(ld_c - ld_f) < 1e-13
    assert float((gm_c - gm_f).abs().max()) < 1e-13
    assert float((gs_c - gs_f).abs().max()) < 1e-13
    assert float((ga_c - ga_f).abs().max()) < 1e-13
    # Non-zero sub-pixel shift diversity gradient d(logdet)/d(shifts) != 0!
    assert float(gs_c.abs().max()) > 1e-2

    # Central-FD check against exact unchunked B x B alias-Gram log-det objective
    def exact_ld(m_in, sh_in, av_in):
        h = dec_full.otf(m_in, sh_in, adr_vec=av_in)
        al = dec_full._slice_alpha(slice(0, k_frames), None, torch.float64)
        gl = dec_full._init_alias_gram(torch.complex128, torch.device('cpu'))
        dec_full._accum_alias_gram_(gl, h, al)
        return float(dec_full._marginal_gram_logdet_and_psi(gl, torch.float64)[0])

    eps = 1e-6
    mp = modes64.clone(); mp[3, 2] += eps
    mm = modes64.clone(); mm[3, 2] -= eps
    fd_m = (exact_ld(mp, shifts64, adr64) - exact_ld(mm, shifts64, adr64)) / (2.0 * eps)
    assert abs(float(gm_c[3, 2]) - fd_m) / abs(fd_m) < 1e-7

    sp = shifts64.clone(); sp[2, 0] += eps
    sm = shifts64.clone(); sm[2, 0] -= eps
    fd_s = (exact_ld(modes64, sp, adr64) - exact_ld(modes64, sm, adr64)) / (2.0 * eps)
    assert abs(float(gs_c[2, 0]) - fd_s) / abs(fd_s) < 1e-6

    ap = adr64.clone(); ap[0] += eps
    am = adr64.clone(); am[0] -= eps
    fd_a = (exact_ld(modes64, shifts64, ap) - exact_ld(modes64, shifts64, am)) / (2.0 * eps)
    assert abs(float(ga_c[0]) - fd_a) / abs(fd_a) < 1e-6

    # Point mode disables marginal automatically; _total_objective includes ld_val when marginal=True
    dec_pt = PatchMFBD(frames, masks, tel, bands=bands, border=border, oversample=s,
                       object_mode='point', marginal=True, device='cpu')
    assert dec_pt.marginal is False
    dec_full.marginal = False
    obj_no_m = dec_full._total_objective()
    dec_full.marginal = True
    obj_with_m = dec_full._total_objective()
    assert obj_with_m > obj_no_m


def test_marginal_beats_joint_map_static_collapse_at_low_d_over_r0_and_zero_seed():
    rng = np.random.default_rng(2026)
    tel_low = Telescope.huntsman_200mm()  # D = 71.43 mm, obstruction = 0.0

    # (a) Symmetry-breaking seed escapes exact modes == 0 saddle on pure even Z4 defocus!
    k_s, n_s, s_s = 8, 20, 4
    sim_s = PatchMFBD(np.zeros((k_s, n_s, n_s), np.float32), np.ones((1, n_s, n_s), np.float32),
                      tel_low, (624.0,), j_max=4, border=3, oversample=s_s,
                      object_mode='point', pupil_mode='mft', device='cpu')
    star_s = sim_s.place_point_object(cy_nat=10.0, cx_nat=10.0, flux_per_channel=[800.0])
    m_even = torch.zeros((k_s, len(sim_s.js)), dtype=torch.float32)
    m_even[:, 0] = 1.1  # pure even Z4 defocus, zero odd modes, zero noise -> exact saddle at modes=0!
    sh_zero = torch.zeros((k_s, 2), dtype=torch.float32)
    with torch.no_grad():
        clean_even = sim_s._bin_to_native(
            torch.fft.ifft2(sim_s.otf(m_even, sh_zero) * torch.fft.fft2(star_s)[None]).real
        )[:, 0].numpy()

    dec_seeded = PatchMFBD(clean_even, np.ones((1, n_s, n_s), np.float32), tel_low, (624.0,),
                           j_max=4, border=3, oversample=s_s, object_mode='point',
                           sigma_map=np.ones_like(clean_even),
                           pupil_mode='mft', device='cpu')
    dec_seeded.obj = star_s.clone()
    # Counterfactual in float64: at exact modes == 0 on an unobstructed pupil, grad on even Z4 is identically 0!
    m_zero64 = torch.zeros((k_s, len(dec_seeded.js)), dtype=torch.float64, requires_grad=True)
    sh_zero64 = torch.zeros((k_s, 2), dtype=torch.float64)
    loss_origin = dec_seeded._residual_loss(slice(0, k_s), m_zero64, sh_zero64, star_s.to(torch.float64))
    grad_origin = torch.autograd.grad(loss_origin, m_zero64)[0]
    assert float(grad_origin.abs().max()) < 1e-12

    dec_seeded.fit_wavefronts(n_steps=75, lr_modes=0.05, lam_modes=1e-4, fit_modes=True)
    assert abs(float(dec_seeded.modes[:, 0].abs().mean()) - 1.1) < 0.05

    # Centrally obstructed pupil (Telescope(235.0, 85.0, 0.1665)) ALSO has exact zero grad on even modes at origin
    # and escapes cleanly under both r0_mm=None and r0_mm=45.0 coarse_to_fine stage 0 (max_radial_order=2)!
    tel_obs = Telescope(235.0, 85.0, 0.1665)
    n_obs_p = 32
    sim_obs = PatchMFBD(np.zeros((k_s, n_obs_p, n_obs_p), np.float32), np.ones((1, n_obs_p, n_obs_p), np.float32),
                        tel_obs, (624.0,), j_max=10, border=4, object_mode='point', pupil_mode='mft', device='cpu')
    star_obs = sim_obs.place_point_object(cy_nat=16.0, cx_nat=16.0, flux_per_channel=[1200.0])
    m_obs_true = torch.zeros((k_s, len(sim_obs.js)), dtype=torch.float32)
    m_obs_true[:, 0] = 1.05
    with torch.no_grad():
        clean_obs = torch.fft.ifft2(sim_obs.otf(m_obs_true, sh_zero) * torch.fft.fft2(star_obs)[None]).real[:, 0].numpy()
    dec_obs_r0 = PatchMFBD(clean_obs, np.ones((1, n_obs_p, n_obs_p), np.float32), tel_obs, (624.0,),
                           j_max=10, border=4, object_mode='point', sigma_map=np.ones_like(clean_obs),
                           r0_mm=45.0, lam_static=0.05, pupil_mode='mft', device='cpu')
    dec_obs_r0.obj = star_obs.clone()
    m_z_obs64 = torch.zeros((k_s, len(dec_obs_r0.js)), dtype=torch.float64, requires_grad=True)
    g_obs0 = torch.autograd.grad(dec_obs_r0._residual_loss(slice(0, k_s), m_z_obs64, sh_zero64, star_obs.to(torch.float64)),
                                 m_z_obs64)[0]
    assert float(g_obs0[:, :3].abs().max()) < 1e-12
    dec_obs_r0.fit_wavefronts(n_steps=80, lr_modes=0.06, fit_modes=True, max_radial_order=2)
    assert abs(float(dec_obs_r0.modes[:, 0].abs().mean()) - 1.05) < 0.15

    # (b) End-to-end low D/r0 (~1.05) extended-target static Z4 + Z7 recovery: marginal=True beats Joint MAP!
    n_low, s_low, b_low, k_low = 24, 4, 3, 24
    nf_low = n_low * s_low
    yy, xx = (np.mgrid[:nf_low, :nf_low] + 0.5) / s_low - n_low / 2.0
    obj_true = np.zeros((1, nf_low, nf_low), dtype=np.float32)
    obj_true[0, (np.abs(yy) <= 2.4) & (np.abs(xx + 1.6) <= 0.55)] = 150.0
    obj_true[0, (np.abs(yy) <= 2.4) & (np.abs(xx - 1.6) <= 0.55)] = 150.0
    obj_true[0, (np.abs(yy - 0.6) <= 0.45) & (np.abs(xx) <= 2.2)] = 120.0

    masks_low = np.ones((1, n_low, n_low), np.float32)
    sim_low = PatchMFBD(np.zeros((k_low, n_low, n_low), np.float32), masks_low, tel_low, (624.0,),
                        j_max=10, border=b_low, oversample=s_low, object_mode='positive',
                        r0_mm=52.0, lam_static=1.5, pupil_mode='mft', device='cpu')
    assert 0.9 < sim_low.d_over_r0 < 1.3
    a_stat_true = torch.zeros(len(sim_low.js), dtype=torch.float32)
    a_stat_true[0] = 0.90   # static Z4 defocus
    a_stat_true[3] = -0.60  # static Z7 coma
    z_dyn_true = torch.tensor(rng.standard_normal((k_low, len(sim_low.js))), dtype=torch.float32)
    z_dyn_true -= z_dyn_true.mean(0, keepdims=True)
    modes_low = z_dyn_true @ sim_low.L_noll.T + a_stat_true[None, :]
    shifts_low = torch.tensor(rng.normal(0.0, 0.25, size=(k_low, 2)), dtype=torch.float32)
    shifts_low -= shifts_low.mean(0)
    with torch.no_grad():
        clean_low = sim_low._bin_to_native(
            torch.fft.ifft2(sim_low.otf(modes_low, shifts_low) * torch.fft.fft2(torch.tensor(obj_true))[None]).real
        )[:, 0].numpy()
    sigma_low = 3.5
    data_low = (clean_low + rng.normal(0.0, sigma_low, size=clean_low.shape)).astype(np.float32)

    dec_jmap = PatchMFBD(data_low, masks_low, tel_low, (624.0,), j_max=10, border=b_low, oversample=s_low,
                         object_mode='positive', sigma_map=np.full_like(data_low, sigma_low),
                         r0_mm=52.0, lam_static=1.5, pupil_mode='mft', marginal=False, device='cpu')
    dec_jmap.run(n_outer=11, adam_steps=45, lr_modes=0.07, shift_only_outer=1, mu=2e-3)

    dec_marg = PatchMFBD(data_low, masks_low, tel_low, (624.0,), j_max=10, border=b_low, oversample=s_low,
                         object_mode='positive', sigma_map=np.full_like(data_low, sigma_low),
                         r0_mm=52.0, lam_static=1.5, pupil_mode='mft', marginal=True, device='cpu')
    dec_marg.run(n_outer=11, adam_steps=45, lr_modes=0.07, shift_only_outer=1, mu=2e-3)

    # Global even-order sign flip (a_even -> -a_even across all frames) leaves |E_k(x)|^2 identical on clear pupils
    even_t = torch.as_tensor((dec_marg.radial_orders % 2) == 0)

    def _gauge_inv_stat_err(a_rec: torch.Tensor) -> float:
        a_flip = torch.where(even_t, -a_rec, a_rec)
        return min(
            float(torch.linalg.norm(a_rec - a_stat_true)),
            float(torch.linalg.norm(a_flip - a_stat_true)),
        )

    err_jmap = _gauge_inv_stat_err(dec_jmap.modes_static)
    err_marg = _gauge_inv_stat_err(dec_marg.modes_static)
    assert err_marg < 0.85 * err_jmap
    assert abs(abs(float(dec_marg.modes_static[0])) - 0.90) < abs(abs(float(dec_jmap.modes_static[0])) - 0.90)


# ---------------------------------------------------------------------------
# 3. Empirical-Bayes r0_mm='auto'
# ---------------------------------------------------------------------------
def test_empirical_bayes_auto_r0_recovery_and_json_recording(tmp_path):
    rng = np.random.default_rng(404)
    tel = Telescope.huntsman_200mm()
    k_frames, n_nat, border, s = 36, 24, 3, 4
    r0_true = 22.0
    sim = PatchMFBD(np.zeros((k_frames, n_nat, n_nat), np.float32), np.ones((1, n_nat, n_nat), np.float32),
                    tel, (624.0,), j_max=10, border=border, oversample=s,
                    object_mode='point', r0_mm=r0_true, pupil_mode='mft', device='cpu')
    star = sim.place_point_object(cy_nat=12.0, cx_nat=12.0, flux_per_channel=[750.0])
    z_dyn = rng.standard_normal((k_frames, len(sim.js)))
    z_dyn -= z_dyn.mean(0, keepdims=True)
    modes = torch.tensor(z_dyn @ noll_cholesky(sim.js, sim.d_over_r0).T, dtype=torch.float32)
    shifts = torch.tensor(rng.normal(0.0, 0.25, size=(k_frames, 2)), dtype=torch.float32)
    shifts -= shifts.mean(0)
    with torch.no_grad():
        clean = sim._bin_to_native(
            torch.fft.ifft2(sim.otf(modes, shifts) * torch.fft.fft2(star)[None]).real
        )[:, 0].numpy()
    data = (clean + rng.normal(0.0, 1.0, size=clean.shape)).astype(np.float32)

    dec_auto = PatchMFBD(data, np.ones((1, n_nat, n_nat), np.float32), tel, (624.0,),
                         j_max=10, border=border, oversample=s, object_mode='point',
                         sigma_map=np.full_like(data, 1.0), r0_mm='auto', lam_static=1e3,
                         pupil_mode='mft', device='cpu')
    assert dec_auto.auto_r0 is True
    assert 20.0 <= dec_auto.r0_mm <= 120.0
    # Deliberately overwrite initial r0_mm with severely misspecified 110 mm prior before run()
    dec_auto._set_r0_mm(110.0)
    dec_auto.run(n_outer=8, adam_steps=45, shift_only_outer=1)
    assert 15.0 <= dec_auto.r0_mm <= 38.0
    # Verify in-place whitened coordinate re-projection consistency
    reproj_err = float((dec_auto.z_dynamic @ dec_auto.L_noll.T - dec_auto.modes_dynamic).abs().max())
    assert reproj_err < 1e-5

    # Verify deconvolve() records resolved r0_mm and r0_auto=True in mfbd.json
    np.save(tmp_path / 'aligned_stack.npy', data)
    np.save(tmp_path / 'sigma_cube.npy', np.full_like(data, 1.0))
    (tmp_path / 'prep.json').write_text(json.dumps({
        'capture': 'auto_r0_test', 'camera': 'mono', 'pattern': None,
        'crop_size': [n_nat, n_nat], 'sky': [0.0],
        'noise': {'gain': [0.2], 'read_variance': [1.0]},
        'frame_indices': list(range(k_frames)),
    }))
    summary = deconvolve(tmp_path, tel, wavelengths_nm=(624.0,), patch=n_nat, stride=12, border=border,
                         j_max=10, n_outer=6, oversample=s, object_mode='point', r0_mm='auto',
                         pupil_mode='mft', plots=False, device='cpu', log=lambda *_: None)
    assert summary['r0_auto'] is True
    assert summary['r0_auto_updated'] is True
    assert isinstance(summary['r0_mm'], float) and 10.0 <= summary['r0_mm'] <= 250.0

    # Resolved disk limb-width initializer does NOT mistake target angular diameter for 20 mm seeing!
    tel_c11 = Telescope(235.0, 85.0, 0.1665)
    yy_d, xx_d = np.mgrid[:64, :64] - 32.0
    disk24 = ((np.hypot(yy_d, xx_d) <= 12.0) * 100.0).astype(np.float64)
    blurred_disk = gaussian_filter(disk24, sigma=3.7)  # ~70 mm seeing at 550 nm
    r0_limb = estimate_initial_r0_500_mm(blurred_disk, tel_c11, 550.0, border=4, object_mode='positive')
    assert 50.0 <= r0_limb <= 90.0  # never clamped down to 20.0 mm!

    # Extended-object (`object_mode='positive'`) end-to-end r0_mm='auto' recovery + pure-noise fallback warning!
    nf_ext = n_nat * s
    ye, xe = (np.mgrid[:nf_ext, :nf_ext] + 0.5) / s - n_nat / 2.0
    ext_obj = np.zeros((1, nf_ext, nf_ext), dtype=np.float32)
    ext_obj[0, (np.abs(ye) <= 2.2) & (np.abs(xe) <= 0.6)] = 180.0
    ext_obj[0, (np.abs(ye) <= 0.6) & (np.abs(xe) <= 2.2)] = 180.0
    with torch.no_grad():
        clean_ext = sim._bin_to_native(
            torch.fft.ifft2(sim.otf(modes, shifts) * torch.fft.fft2(torch.tensor(ext_obj))[None]).real
        )[:, 0].numpy()
    data_ext = (clean_ext + rng.normal(0.0, 1.0, size=clean_ext.shape)).astype(np.float32)
    ext_dir = tmp_path / 'ext_auto_r0'
    ext_dir.mkdir()
    np.save(ext_dir / 'aligned_stack.npy', data_ext)
    np.save(ext_dir / 'sigma_cube.npy', np.full_like(data_ext, 1.0))
    (ext_dir / 'prep.json').write_text(json.dumps({
        'capture': 'ext_auto_r0', 'camera': 'mono', 'pattern': None,
        'crop_size': [n_nat, n_nat], 'sky': [0.0],
        'noise': {'gain': [0.2], 'read_variance': [1.0]},
        'frame_indices': list(range(k_frames)),
    }))
    sum_ext = deconvolve(ext_dir, tel, wavelengths_nm=(624.0,), patch=n_nat, stride=12, border=border,
                         j_max=10, n_outer=8, oversample=s, object_mode='positive', r0_mm='auto',
                         marginal=True, pupil_mode='mft', plots=False, device='cpu', log=lambda *_: None)
    assert sum_ext['r0_auto'] is True
    assert sum_ext['r0_auto_updated'] is True
    assert 12.0 <= sum_ext['r0_mm'] <= 48.0

    # Too-few-frame / noise-limited stack where estimate_r0() does not run warns and sets r0_auto_updated=False!
    fb_dir = tmp_path / 'fb_auto_r0'
    fb_dir.mkdir()
    tiny_noise = (rng.normal(20.0, 0.01, size=(3, 16, 16))).astype(np.float32)
    np.save(fb_dir / 'aligned_stack.npy', tiny_noise)
    np.save(fb_dir / 'sigma_cube.npy', np.full_like(tiny_noise, 50.0))
    (fb_dir / 'prep.json').write_text(json.dumps({
        'capture': 'fb_auto_r0', 'camera': 'mono', 'pattern': None,
        'crop_size': [16, 16], 'sky': [0.0],
        'noise': {'gain': [1.0], 'read_variance': [2500.0]},
        'frame_indices': list(range(3)),
    }))
    fb_logs: list[str] = []
    with pytest.warns(RuntimeWarning, match="r0_mm='auto'"):
        sum_fb = deconvolve(fb_dir, tel, wavelengths_nm=(624.0,), patch=16, stride=8, border=2,
                            j_max=10, n_outer=4, oversample=s, object_mode='positive', r0_mm='auto',
                            signal_threshold=0.0, pupil_mode='mft', plots=False, device='cpu', log=fb_logs.append)
    assert sum_fb['r0_auto_updated'] is False
    assert any("r0_mm='auto' could not fit" in m for m in fb_logs)


# ---------------------------------------------------------------------------
# 4. Open-Boundary Huber-TV, Reflect-Padded target_image & Guard-Band Warning
# ---------------------------------------------------------------------------
def test_open_boundary_huber_tv_adjoint_and_reflect_padded_target_image(tmp_path):
    rng = np.random.default_rng(515)
    v = torch.tensor(rng.normal(0.4, 1.5, size=(2, 22, 28)), dtype=torch.float64)
    wy = torch.tensor(rng.normal(-0.2, 1.1, size=(2, 22, 28)), dtype=torch.float64)
    wx = torch.tensor(rng.normal(0.3, 0.9, size=(2, 22, 28)), dtype=torch.float64)
    w_tv = torch.tensor(rng.uniform(0.2, 2.6, size=(2, 22, 28)), dtype=torch.float64)

    dy, dx = _grad_open_2d(v)
    # Zero gradient across outer boundary (no periodic torus wrap between index 0 and -1!)
    assert float(dy[..., -1, :].abs().max()) == 0.0
    assert float(dx[..., :, -1].abs().max()) == 0.0

    # Exact general inner-product adjoint <v, D_open^T(wy, wx)> == <(dy, dx), (wy, wx)>
    ip_fwd = float((dy * wy + dx * wx).sum())
    ip_adj = float((v * _div_open_2d(wy, wx)).sum())
    assert abs(ip_fwd - ip_adj) / max(abs(ip_fwd), 1.0) < 1e-14

    # Positive-semidefinite weighted quadratic form <v, D_open^T W D_open v> == <W D_open v, D_open v>
    q_grad = float((w_tv * (dy * dy + dx * dx)).sum())
    q_adj = float((v * _div_open_2d(w_tv * dy, w_tv * dx)).sum())
    assert q_grad > 0.0
    assert abs(q_grad - q_adj) / q_grad < 1e-14

    # Bright limb at left edge x=0 does NOT couple to right edge x=-1 under _div_open_2d (unlike roll!)
    limb = torch.zeros((1, 16, 16), dtype=torch.float64)
    limb[:, :, :2] = 500.0
    ly, lx = _grad_open_2d(limb)
    div_limb = _div_open_2d(ly, lx)
    assert float(div_limb[:, :, -1].abs().max()) == 0.0
    div_periodic = (torch.roll(limb, -1, -1) - limb) - (limb - torch.roll(limb, 1, -1))
    assert float(div_periodic[:, :, -1].abs().max()) > 400.0

    # Reflect-padded target_image(pad_border=True) eliminates interior leak from border oscillations
    tel = Telescope(235.0, 85.0, 0.1665)
    n_nat, border = 32, 6
    dec = PatchMFBD(np.ones((2, n_nat, n_nat), np.float32) * 50.0, np.ones((1, n_nat, n_nat), np.float32),
                    tel, (550.0,), border=border, object_mode='unconstrained', device='cpu')
    dec.obj.fill_(50.0)
    dec.obj[:, :2, :] = 2500.0  # unconstrained border spike on outer rows 0..1
    dec.obj[:, -2:, :] = -1500.0
    t_unpadded = dec.target_image(pad_border=False)[0, border:n_nat - border, border:n_nat - border]
    t_padded = dec.target_image(pad_border=True)[0, border:n_nat - border, border:n_nat - border]
    assert float((t_padded - 50.0).abs().max()) < 1e-4
    assert float((t_unpadded - 50.0).abs().max()) > 5.0  # periodic wrap leaks > 5 DN into interior!

    # Wide-border replicate fallback when b_f >= Nf - 2 * b_f (e.g. N=16, border=6 -> h_in=4 <= b_f=6)
    dec_wide_b = PatchMFBD(np.ones((2, 16, 16), np.float32) * 20.0, np.ones((1, 16, 16), np.float32),
                           tel, (550.0,), border=6, device='cpu')
    t_rep = dec_wide_b.target_image(pad_border=True)
    assert torch.isfinite(t_rep).all()

    # _native_gap_filled_mean() under non-float32 default dtype (float64) never raises RuntimeError
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        dec_f64_def = PatchMFBD(np.ones((2, 16, 16), np.float32) * 15.0, channel_masks('RGGB', (16, 16)),
                                tel, (650.0, 530.0, 460.0), border=2,
                                valid_mask=np.ones((2, 16, 16), dtype=bool), device='cpu')
        assert dec_f64_def.obj.dtype == torch.float32
    finally:
        torch.set_default_dtype(prev_dtype)

    # Guard-band warning in deconvolve() when border is too narrow for severe seeing + ADR
    logs: list[str] = []
    np.save(tmp_path / 'aligned_stack.npy', np.ones((4, 32, 32), dtype=np.float32) * 30.0)
    (tmp_path / 'prep.json').write_text(json.dumps({
        'capture': 'guard_warn', 'camera': 'mono', 'pattern': None,
        'crop_size': [32, 32], 'sky': [0.0],
        'noise': {'gain': [0.5], 'read_variance': [1.0]},
        'frame_indices': [0, 1, 2, 3],
    }))
    deconvolve(tmp_path, tel, bandpass='luminance', patch=32, stride=16, border=2,
               n_outer=0, r0_mm=20.0, adr='geometry', zenith_deg=55.0,
               plots=False, device='cpu', log=logs.append)
    assert any('narrower than recommended guard band' in m for m in logs)

    # r0_mm='auto' ALSO wires pilot r0 into deconvolve() guard-band & bandpass blue-edge checks!
    logs_auto: list[str] = []
    deconvolve(tmp_path, tel, bandpass='luminance', patch=32, stride=16, border=2,
               n_outer=0, r0_mm='auto', adr='geometry', zenith_deg=55.0,
               plots=False, device='cpu', log=logs_auto.append)
    assert any('narrower than recommended guard band' in m for m in logs_auto)


# ---------------------------------------------------------------------------
# 5. Chromatic Defocus, Charge Diffusion, Bayer Co-Registration & FRC
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('c_true,obs_mm', [(+1.45, 0.0), (-1.35, 70.0)])
def test_point_chromatic_defocus_recovery_and_validation(tmp_path, c_true, obs_mm):
    rng = np.random.default_rng(700 + int(10 * c_true) + int(obs_mm))
    tel_b = Telescope(200.0, obs_mm, 0.22)
    bands_b = preset_bands('bayer_starvis', n_wavelengths=5)
    k_frames, n_nat = 12, 32
    masks_b = channel_masks('RGGB', (n_nat, n_nat))

    if c_true > 0:
        with pytest.raises(ValueError, match='point'):
            PatchMFBD(np.zeros((2, 16, 16), np.float32), np.ones((1, 16, 16), np.float32),
                      Telescope.huntsman_200mm(), bands=preset_bands('luminance', n_wavelengths=5),
                      border=2, oversample=4, object_mode='positive',
                      fit_chromatic_defocus=True, device='cpu')
        with pytest.raises(ValueError, match='M >= 2'):
            PatchMFBD(np.zeros((2, 16, 16), np.float32), np.ones((1, 16, 16), np.float32),
                      Telescope.huntsman_200mm(), (624.0,), border=2, oversample=4, object_mode='point',
                      fit_chromatic_defocus=True, device='cpu')
        with pytest.raises(ValueError, match='M >= 3'):
            PatchMFBD(np.zeros((2, 16, 16), np.float32), np.ones((1, 16, 16), np.float32),
                      Telescope.huntsman_200mm(),
                      bands=SpectralBand('two', (480.0, 650.0), (0.5, 0.5)),
                      border=2, oversample=4, object_mode='point',
                      fit_secondary_defocus=True, device='cpu')

        # Folded quadratic secondary-spectrum recovery c_sec * (1 - lam_ref/lam)^2 * Z4 on 3-channel Bayer (M=5)!
        sim_sec = PatchMFBD(np.zeros((k_frames, n_nat, n_nat), np.float32), masks_b, tel_b, bands=bands_b,
                            j_max=10, border=4, object_mode='point', r0_mm=45.0,
                            secondary_defocus=4.5, pupil_mode='mft', device='cpu')
        star_sec = sim_sec.place_point_object(cy_nat=16.1, cx_nat=15.8, flux_per_channel=[1800.0, 2200.0, 1500.0])
        a_sec = torch.zeros(len(sim_sec.js), dtype=torch.float32); a_sec[0] = 0.65
        z_sec = torch.tensor(rng.standard_normal((k_frames, len(sim_sec.js))), dtype=torch.float32)
        z_sec -= z_sec.mean(0, keepdims=True)
        m_sec = z_sec @ sim_sec.L_noll.T + a_sec[None, :]
        sh_sec = torch.tensor(rng.normal(0.0, 0.25, size=(k_frames, 2)), dtype=torch.float32); sh_sec -= sh_sec.mean(0)
        with torch.no_grad():
            c_sec_fr = torch.fft.ifft2(sim_sec.otf(m_sec, sh_sec) * torch.fft.fft2(star_sec)[None]).real
            sec_mosaic = (sim_sec.masks[None] * c_sec_fr).sum(1).numpy()
        d_sec = (sec_mosaic + rng.normal(0.0, 0.8, size=sec_mosaic.shape)).astype(np.float32)
        dec_sec = PatchMFBD(d_sec, masks_b, tel_b, bands=bands_b, j_max=10, border=4,
                            object_mode='point', sigma_map=np.full_like(d_sec, 0.8), r0_mm=45.0,
                            fit_secondary_defocus=True, pupil_mode='mft', device='cpu')
        dec_sec.run(n_outer=10, adam_steps=45, shift_only_outer=1)
        sg_sec = math.copysign(1.0, float(dec_sec.modes_static[0]))
        assert abs(sg_sec * dec_sec.secondary_defocus - 4.5) < 0.75

    sim = PatchMFBD(np.zeros((k_frames, n_nat, n_nat), np.float32), masks_b, tel_b, bands=bands_b,
                    j_max=10, border=4, object_mode='point', r0_mm=45.0,
                    chromatic_defocus=c_true, pupil_mode='mft', device='cpu')
    star = sim.place_point_object(cy_nat=16.1, cx_nat=15.8, flux_per_channel=[1800.0, 2200.0, 1500.0])
    a_stat_in = torch.zeros(len(sim.js), dtype=torch.float32)
    a_stat_in[0] = 0.55  # simultaneous achromatic thermal defocus Z4 = +0.55 rad
    z = torch.tensor(rng.standard_normal((k_frames, len(sim.js))), dtype=torch.float32)
    z -= z.mean(0, keepdims=True)
    modes = z @ sim.L_noll.T + a_stat_in[None, :]
    shifts = torch.tensor(rng.normal(0.0, 0.25, size=(k_frames, 2)), dtype=torch.float32)
    shifts -= shifts.mean(0)
    with torch.no_grad():
        c_fr = torch.fft.ifft2(sim.otf(modes, shifts) * torch.fft.fft2(star)[None]).real
        mosaic = (sim.masks[None] * c_fr).sum(1).numpy()
    data = (mosaic + rng.normal(0.0, 0.8, size=mosaic.shape)).astype(np.float32)

    np.save(tmp_path / 'aligned_stack.npy', data)
    np.save(tmp_path / 'sigma_cube.npy', np.full_like(data, 0.8))
    (tmp_path / 'prep.json').write_text(json.dumps({
        'capture': 'chr_defocus', 'camera': 'bayer', 'pattern': 'RGGB',
        'crop_size': [n_nat, n_nat], 'sky': [0.0, 0.0, 0.0],
        'noise': {'gain': [0.2, 0.2, 0.2], 'read_variance': [0.64, 0.64, 0.64]},
        'frame_indices': list(range(k_frames)),
    }))
    summary = deconvolve(
        tmp_path, tel_b, bandpass='bayer_starvis', n_wavelengths=5, patch=n_nat, stride=16, border=4,
        j_max=10, n_outer=10, object_mode='point', r0_mm=45.0, adr='off',
        fit_chromatic_defocus=True, pupil_mode='mft', plots=False, device='cpu', log=lambda *_: None,
    )
    wf = np.load(tmp_path / 'mfbd_wavefronts.npz')
    # Verify exact Z_2 pupil-inversion equivalence (+a_even, +a_odd, +c_chr) <-> (-a_even, +a_odd, -c_chr)
    even_mask = (np.array([2, 2, 2, 3, 3, 3, 3]) % 2) == 0
    m64 = modes.to(torch.float64)
    m64_twin = m64.clone()
    m64_twin[:, even_mask] *= -1.0
    sh64 = shifts.to(torch.float64)
    otf_orig = sim.otf(m64, sh64, chromatic_defocus=torch.tensor(c_true, dtype=torch.float64))
    otf_twin = sim.otf(m64_twin, sh64, chromatic_defocus=torch.tensor(-c_true, dtype=torch.float64))
    assert float((otf_orig - otf_twin).abs().max()) < 1e-13

    # Under the Z_2 even-phase gauge `s_gauge = sign(modes_static[0])` (since true Z4_stat = +0.55 > 0),
    # both |c_chr|, |Z4_stat| and their relative sign `s_gauge * c_chr` match `c_true`!
    z4_rec = float(wf['modes_static'][0, 0])
    s_gauge = math.copysign(1.0, z4_rec)
    assert abs(s_gauge * z4_rec - 0.55) < 0.20
    assert abs(s_gauge * float(summary['chromatic_defocus']) - c_true) < 0.22


def test_diffusion_sigma_otf_wiener_consistency_and_coregister_bayer():
    rng = np.random.default_rng(808)
    tel = Telescope(235.0, 85.0, 0.1665)

    for bad_sig in (-0.1, float('nan'), (0.2, -0.1), (0.1, 0.2)):
        with pytest.raises(ValueError, match='diffusion_sigma_px'):
            PatchMFBD(np.zeros((2, 16, 16), np.float32), channel_masks('RGGB', (16, 16)),
                      tel, (650.0, 530.0, 460.0), border=2, diffusion_sigma_px=bad_sig, device='cpu')

    # (a) Exact OTF & Wiener preconditioner consistency on border=0, s=1 periodic grid
    n_nat = 24
    masks1 = np.ones((1, n_nat, n_nat), np.float32)
    frames1 = rng.uniform(20.0, 80.0, size=(3, n_nat, n_nat)).astype(np.float32)
    sig_px = 0.65
    dec0 = PatchMFBD(frames1, masks1, tel, (550.0,), border=0, sigma_map=np.full_like(frames1, 2.0),
                     diffusion_sigma_px=0.0, device='cpu')
    dec_d = PatchMFBD(frames1, masks1, tel, (550.0,), border=0, sigma_map=np.full_like(frames1, 2.0),
                      diffusion_sigma_px=sig_px, device='cpu')
    m_t = torch.tensor(rng.normal(0.0, 0.3, size=(3, len(dec0.js))), dtype=torch.float64)
    sh_t = torch.tensor(rng.normal(0.0, 0.2, size=(3, 2)), dtype=torch.float64)
    h0 = dec0.otf(m_t, sh_t)
    hd = dec_d.otf(m_t, sh_t)
    f = torch.fft.fftfreq(n_nat, dtype=torch.float64)
    f2 = f[:, None] ** 2 + f[None, :] ** 2
    m_diff_exact = torch.exp(-2.0 * (math.pi ** 2) * (sig_px ** 2) * f2)[None, None]
    assert float(torch.linalg.norm(hd - h0 * m_diff_exact) / torch.linalg.norm(hd)) < 1e-14

    # On border=0, constant sigma=2.0, s=1, the Fourier Wiener preconditioner is the EXACT inverse of normal(o)!
    dec_d.modes = m_t.to(torch.float32)
    dec_d.shifts = sh_t.to(torch.float32)
    H_list = [dec_d.otf(dec_d.modes, dec_d.shifts)]
    S = (H_list[0].abs() ** 2).sum(0)
    wbar = dec_d._mean_weight_per_channel()
    diag = wbar[:, None, None] * S * dec_d.mbox_sq[None]
    reg = (1e-2 * 1500.0 / dec_d._obj_power)[:, None, None] * (dec_d.rho ** 4.0)
    pinv = 1.0 / (diag + reg)
    test_v = torch.tensor(rng.normal(0.0, 1.0, size=(1, n_nat, n_nat)), dtype=torch.float32)
    V = torch.fft.fft2(test_v)
    norm_v = torch.fft.ifft2((torch.conj(H_list[0]) * torch.fft.fft2(
        dec_d.W * torch.fft.ifft2(H_list[0] * V[None]).real
    )).sum(0) + reg * V).real
    prec_norm_v = torch.fft.ifft2(torch.fft.fft2(norm_v) * pinv).real
    assert float(torch.linalg.norm(prec_norm_v - test_v) / torch.linalg.norm(test_v)) < 1e-5
    # Counterfactual: double-counting M_diff^2 inside mbox_sq breaks pinv * normal(v) == v by > 15%!
    pinv_double = 1.0 / (diag * (m_diff_exact[0].to(torch.float32) ** 2) + reg)
    bad_v = torch.fft.ifft2(torch.fft.fft2(norm_v) * pinv_double).real
    assert float(torch.linalg.norm(bad_v - test_v) / torch.linalg.norm(test_v)) > 0.15

    # (b) Co-registered Bayer ADR (`coregister_bayer=True`) keeps (o_R, o_G, o_B) aligned inside PatchMFBD!
    n_b, k_b = 48, 12
    bands_rgb = preset_bands('bayer_starvis', n_wavelengths=5)
    masks_rgb = channel_masks('RGGB', (n_b, n_b))
    adr_strong = (1.15, -0.75)
    yy, xx = np.mgrid[0:n_b, 0:n_b] - n_b / 2.0
    planet_true = np.stack([
        120.0 * np.exp(-0.5 * (np.hypot(yy, xx) / 4.2) ** 2),
        140.0 * np.exp(-0.5 * (np.hypot(yy, xx) / 4.2) ** 2),
        95.0 * np.exp(-0.5 * (np.hypot(yy, xx) / 4.2) ** 2),
    ]).astype(np.float32)

    # Simulate physical sky capture where all wavelengths refract relative to Green n_bar_G:
    sim_sky = PatchMFBD(np.zeros((k_b, n_b, n_b), np.float32), masks_rgb, tel, bands=bands_rgb,
                        border=6, adr_vec=adr_strong, coregister_bayer=True, pupil_mode='mft', device='cpu')
    m_sky = torch.tensor(rng.normal(0.0, 0.25, size=(k_b, len(sim_sky.js))), dtype=torch.float32)
    sh_sky = torch.tensor(rng.normal(0.0, 0.35, size=(k_b, 2)), dtype=torch.float32)
    sh_sky -= sh_sky.mean(0)
    with torch.no_grad():
        c_frames = torch.fft.ifft2(sim_sky.otf(m_sky, sh_sky) * torch.fft.fft2(torch.tensor(planet_true))[None]).real
        raw_mosaic = (sim_sky.masks[None] * c_frames).sum(1).numpy()
    noisy_mosaic = (raw_mosaic + rng.normal(0.0, 0.8, size=raw_mosaic.shape)).astype(np.float32)

    dec_coreg = PatchMFBD(noisy_mosaic, masks_rgb, tel, bands=bands_rgb, border=6,
                          adr_vec=adr_strong, coregister_bayer=True, pupil_mode='mft', device='cpu')
    dec_coreg.modes, dec_coreg.shifts = m_sky.clone(), sh_sky.clone()
    dec_coreg.solve_object(n_iter=25, mu=1e-3)
    _, sh_coreg = align_channels(dec_coreg.target_image(pad_border=True).numpy(), ref=1)

    dec_unreg = PatchMFBD(noisy_mosaic, masks_rgb, tel, bands=bands_rgb, border=6,
                          adr_vec=adr_strong, coregister_bayer=False, pupil_mode='mft', device='cpu')
    dec_unreg.modes, dec_unreg.shifts = m_sky.clone(), sh_sky.clone()
    dec_unreg.solve_object(n_iter=25, mu=1e-3)
    _, sh_unreg = align_channels(dec_unreg.target_image(pad_border=True).numpy(), ref=1)

    assert float(np.max(np.abs(sh_coreg))) < 0.08
    assert float(np.max(np.abs(sh_unreg))) > 0.80


def test_beam_shear_d_over_r0_quadrature_cadence_auto_block_and_post_null_frc(tmp_path):
    rng = np.random.default_rng(909)
    lum = preset_bands('luminance')
    sloan_r = preset_bands('sloan_r')
    ha = preset_bands('halpha')

    # (a) Chromatic beam shear physics & d_over_r0 > 13 quadrature node scaling
    assert chromatic_beam_shear_mm(lum, zenith_deg=0.0) == 0.0
    assert chromatic_beam_shear_mm(ha, zenith_deg=60.0) == 0.0
    sh45 = chromatic_beam_shear_mm(lum, zenith_deg=45.0)
    sh60 = chromatic_beam_shear_mm(lum, zenith_deg=60.0)
    ratio_geom = (math.tan(math.radians(60.0)) / math.cos(math.radians(60.0))) / (
        math.tan(math.radians(45.0)) / math.cos(math.radians(45.0))
    )
    assert sh60 == pytest.approx(sh45 * ratio_geom, rel=1e-12)
    assert sh60 > 80.0  # > 8 cm across 400-690 nm at z=60 deg, h=10 km
    assert chromatic_beam_shear_mm(lum, zenith_deg=60.0) > 2.0 * chromatic_beam_shear_mm(sloan_r, zenith_deg=60.0)

    r_mild = preset_bands('sloan_r', d_over_r0=8.0)
    r_severe = preset_bands('sloan_r', d_over_r0=28.0)
    assert len(r_mild.wavelengths_nm) == 5
    assert len(r_severe.wavelengths_nm) > len(r_mild.wavelengths_nm)
    rb_severe = resolve_bandpass(bandpass='sloan_r', camera='mono', d_over_r0=28.0)
    assert len(rb_severe[0].wavelengths_nm) == len(r_severe.wavelengths_nm)
    # Per-band blue-edge lambda_min scaling via r0_mm: Bayer Blue gets higher D/r0(lambda_min) than Red!
    rgb_r0 = preset_bands('bayer_starvis', aperture_mm=350.0, r0_mm=18.0)
    assert len(rgb_r0[2].wavelengths_nm) > len(rgb_r0[0].wavelengths_nm)
    lum_r0 = preset_bands('luminance', aperture_mm=235.0, r0_mm=16.0)
    lum_med = preset_bands('luminance', d_over_r0=235.0 / (16.0 * ((545.0 / 500.0) ** 1.2)))
    assert len(lum_r0.wavelengths_nm) > len(lum_med.wavelengths_nm)
    with pytest.raises(ValueError, match='d_over_r0'):
        auto_n_wavelengths([500.0, 600.0], [1.0, 1.0], d_over_r0=-2.0)

    # CLI huntsman --frc help accurately reflects --block-size auto default
    ap = build_parser()
    sub_h = [a for a in ap._actions if getattr(a, 'choices', None) and 'huntsman' in a.choices][0].choices['huntsman']
    frc_help = [a.help for a in sub_h._actions if '--frc' in a.option_strings][0]
    assert '--block-size auto default' in frc_help

    # (b) Cadence-aware resolve_block_size('auto') and short-clip clamping
    ts_300fps = np.arange(120, dtype=np.float64) / 300.0
    assert resolve_block_size('auto', 120, timestamps_s=ts_300fps) == 30
    ts_50fps = np.arange(120, dtype=np.float64) / 50.0
    assert resolve_block_size('auto', 120, timestamps_s=ts_50fps) == 10
    # Short clip of 14 frames at 300 fps clamps block_size to 7 so both halves have 7 frames!
    b_short = resolve_block_size('auto', 14, timestamps_s=ts_300fps[:14])
    assert b_short == 7
    ev_s, od_s = block_interleaved_indices(14, block_size=b_short)
    assert len(ev_s) == 7 and len(od_s) == 7

    # (c) End-to-end Huntsman CLI with new defaults + post-boxcar-null FRC metrics + beam-shear warning
    k_frames, h, w = 24, 48, 48
    tel_h = Telescope.huntsman_200mm()  # cutoff(sloan_r) ~ 1.37 > 1.05 -> straddles 1.0 cyc/px boxcar null!
    yy, xx = np.mgrid[0:h, 0:w]
    zip_path = tmp_path / 'huntsman_short_burst.zip'
    with zipfile.ZipFile(zip_path, 'w') as zf:
        for k in range(k_frames):
            dy, dx = rng.normal(0.0, 0.35, size=2)
            sig_star = (
                125.0 * np.exp(-0.5 * (((yy - 24.0 - dy) ** 2 + (xx - 23.5 - dx) ** 2) / (0.85 ** 2)))
                + 85.0 * np.exp(-0.5 * (((yy - 24.0 - dy) ** 2 + (xx - 26.2 - dx) ** 2) / (0.85 ** 2)))
            )
            fr_u8 = np.clip(np.rint(75.0 + sig_star + rng.normal(0.0, 1.0, size=(h, w))), 0, 255).astype(np.uint8)
            hdr = {
                'GAIN': 0, 'OFFSET': 7, 'EGAIN': 59.62, 'EXPTIME': 0.002,
                'FILTER': 'lum', 'JD_UTC': 2460746.5 + k * (0.0033 / 86400.0),
            }
            zf.writestr(f'Burst/frame_{k:05d}.fits', _make_u8_fits_bytes(fr_u8, hdr))

    workdir = tmp_path / 'work_cli_huntsman'
    cli_main([
        'huntsman', str(zip_path), '-o', str(workdir),
        '--preset', 'huntsman-200mm',
        '--run-prefix', 'Burst',
        '--crop-size', '24',
        '--adr', 'geometry',
        '--zenith-angle', '58',
        '--jmax', '10',
        '--outer', '4',
        '--frc',
        '--device', 'cpu',
    ])
    summary = json.loads((workdir / 'mfbd.json').read_text())
    assert summary['pupil_mode'] == 'mft'
    assert summary['marginal'] is True
    assert summary['r0_auto'] is True
    assert summary['pad_target_border'] is True
    assert summary['block_size'] == 12  # 24 frames clamped to 24 // 2 = 12 so both halves have 12 frames!

    frc_summary = json.loads((workdir / 'frc.json').read_text())
    mono_ch = frc_summary['channels']['mono']
    assert mono_ch['cutoff'] > 1.05
    assert 'frc_post_null_max' in mono_ch
    assert 'f_diagonal_half_bit' in mono_ch
    assert math.isfinite(mono_ch['frc_post_null_max'])

    # Synthetic post-null signal check: identical fine-grid sinusoidal pattern at f = 1.20 cyc/native-px
    # (> 1.05 boxcar null, < cutoff_max = 1.75) yields frc_post_null_max > 0.8 and finite f_diagonal_half_bit > 1.15!
    nf = 96
    yf, xf = np.mgrid[0:nf, 0:nf]
    carrier = (50.0 * np.exp(-0.5 * (np.hypot(yf - 48.0, xf - 48.0) / 14.0) ** 2)
               * (1.0 + 0.5 * np.cos(2.0 * math.pi * (1.20 / 4.0) * xf))).astype(np.float32)[None]
    mean_stub = np.ones((1, 24, 24), dtype=np.float32) * 10.0
    for half_tag, seed_h in (('even', 1), ('odd', 2)):
        rn = np.random.default_rng(seed_h)
        noisy_obj = carrier + rn.normal(0.0, 0.5, size=carrier.shape).astype(np.float32)
        np.savez(
            tmp_path / f'postnull_{half_tag}.npz',
            object=noisy_obj, target=noisy_obj, mean=mean_stub,
            oversample=np.int64(4), object_mode=np.asarray('positive'),
            cutoff_cycles_per_px=np.array([1.38]), cutoff_max_cycles_per_px=np.array([1.75]),
        )
    pn_res = compare_halves(tmp_path / 'postnull_even.npz', tmp_path / 'postnull_odd.npz',
                            out_dir=tmp_path, plot=True, log=lambda *_: None)
    assert pn_res['channels']['mono']['frc_post_null_max'] > 0.75
    f_clean_diag = pn_res['channels']['mono']['f_diagonal_half_bit']
    assert 1.15 < f_clean_diag <= 1.45

    # Spike immunity + cut_max > 1.05 gate (when cut_eff <= 1.05 < cut_max):
    # Adding a strong correlated ringing spike at f = 1.72 cyc/px AFTER the 1.20 lobe dropped to zero
    # must NOT jump f_diagonal_half_bit out to 1.72!
    spike = (18.0 * np.cos(2.0 * math.pi * (1.72 / 4.0) * yf)).astype(np.float32)[None]
    for half_tag, seed_h in (('even', 11), ('odd', 12)):
        rn = np.random.default_rng(seed_h)
        spiked_obj = carrier + spike + rn.normal(0.0, 1.4, size=carrier.shape).astype(np.float32)
        np.savez(
            tmp_path / f'spiked_{half_tag}.npz',
            object=spiked_obj, target=spiked_obj, mean=mean_stub,
            oversample=np.int64(4), object_mode=np.asarray('positive'),
            cutoff_cycles_per_px=np.array([0.98]), cutoff_max_cycles_per_px=np.array([1.85]),
        )
    sp_res = compare_halves(tmp_path / 'spiked_even.npz', tmp_path / 'spiked_odd.npz',
                            out_dir=tmp_path, plot=False, log=lambda *_: None)
    assert 'f_diagonal_half_bit' in sp_res['channels']['mono']  # gated on cut_max (1.85 > 1.05), not cut (0.98)!
    assert sp_res['channels']['mono']['f_diagonal_half_bit'] < 1.50


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS unavailable')
def test_mps_marginal_mft_auto_r0_positive_and_bayer():
    rng = np.random.default_rng(20261207)

    # (a) Mono positive + MFT + marginal + auto-r0 + photometry + Tobit floor + diffusion + TV + pad_border
    k_h, n_h, s_h = 8, 16, 2
    nf_h = n_h * s_h
    yf, xf = np.mgrid[0:nf_h, 0:nf_h]
    obj_true_h = (
        180.0 * np.exp(-0.5 * (((yf - 16.0) ** 2 + (xf - 14.5) ** 2) / (1.8 ** 2)))
        + 110.0 * np.exp(-0.5 * (((yf - 16.4) ** 2 + (xf - 19.5) ** 2) / (1.8 ** 2)))
    ).astype(np.float32)[None]
    masks_h = np.ones((1, n_h, n_h), dtype=np.float32)
    tel_h = Telescope.huntsman_200mm()
    bands_h = preset_bands('sloan_r', n_wavelengths=3)
    sim_h = PatchMFBD(
        np.zeros((k_h, n_h, n_h), np.float32), masks_h, tel_h, bands=bands_h,
        j_max=10, border=2, oversample=s_h, pupil_mode='mft', n_pupil=48,
        diffusion_sigma_px=0.05, device='cpu',
    )
    L_h = noll_cholesky(sim_h.js, d_over_r0=4.5)
    m_h = torch.tensor(rng.standard_normal((k_h, len(sim_h.js))) @ L_h.T, dtype=torch.float32)
    sh_h = torch.tensor(rng.normal(0.0, 0.3, size=(k_h, 2)), dtype=torch.float32)
    with torch.no_grad():
        conv_h = torch.fft.ifft2(sim_h.otf(m_h, sh_h) * torch.fft.fft2(torch.tensor(obj_true_h))[None]).real
        nat_h = sim_h._bin_to_native(conv_h)[:, 0].numpy()
    frames_h = np.maximum(-0.5, nat_h + rng.normal(0.0, 0.6, size=nat_h.shape)).astype(np.float32)

    dec_h = PatchMFBD(
        frames_h, masks_h, tel_h, bands=bands_h,
        j_max=10, border=2, oversample=s_h,
        object_mode='positive', pupil_mode='mft', n_pupil=48,
        marginal=True, r0_mm='auto', fit_photometry=True,
        floor_dn=-0.5, diffusion_sigma_px=0.05,
        sigma_map=torch.full((k_h, n_h, n_h), 0.6, dtype=torch.float64),
        device='mps',
    )
    hist_h = dec_h.run(
        n_outer=4, cg_iter=8, adam_steps=10, shift_only_outer=1,
        n_outer_admm=5, tv_weight=0.02,
    )
    assert len(hist_h) == 5
    assert all(math.isfinite(v) for v in hist_h)
    assert dec_h.obj.device.type == 'mps'
    assert dec_h.auto_r0_updated is True
    assert float(dec_h.obj.min()) >= 0.0
    tgt_h = dec_h.target_image(pad_border=True)
    assert tgt_h.device.type == 'mps'
    assert torch.isfinite(tgt_h).all()

    # Direct MPS-vs-CPU parity on _marginal_gram_logdet_and_psi for both b_sz == 1 (s=1) and b_sz > 1 (s=2)
    for s_chk, tel_chk in ((1, Telescope(235.0, 85.0, 0.22)), (2, tel_h)):
        dec_m = PatchMFBD(
            frames_h, masks_h, tel_chk, bands=bands_h,
            j_max=8, border=2, oversample=s_chk,
            object_mode='positive', pupil_mode='mft', n_pupil=48,
            marginal=True, device='mps',
        )
        dec_c = PatchMFBD(
            frames_h, masks_h, tel_chk, bands=bands_h,
            j_max=8, border=2, oversample=s_chk,
            object_mode='positive', pupil_mode='mft', n_pupil=48,
            marginal=True, device='cpu',
        )
        for d in (dec_m, dec_c):
            d._last_mu = 1e-3
            d._last_p = 4.0
            d._last_tv_weight = 0.02
        m_np = rng.normal(0.0, 0.3, size=(k_h, len(dec_m.js))).astype(np.float32)
        sh_np = rng.normal(0.0, 0.25, size=(k_h, 2)).astype(np.float32)
        al_m = torch.ones((k_h, 1, 1, 1), dtype=torch.float32, device='mps')
        al_c = torch.ones((k_h, 1, 1, 1), dtype=torch.float32, device='cpu')
        g_m = dec_m._init_alias_gram(torch.complex64, torch.device('mps'))
        g_c = dec_c._init_alias_gram(torch.complex64, torch.device('cpu'))
        dec_m._accum_alias_gram_(g_m, dec_m.otf(torch.tensor(m_np, device='mps'), torch.tensor(sh_np, device='mps')), al_m)
        dec_c._accum_alias_gram_(g_c, dec_c.otf(torch.tensor(m_np), torch.tensor(sh_np)), al_c)
        ld_m, psi_m = dec_m._marginal_gram_logdet_and_psi(g_m, torch.float32)
        ld_c, psi_c = dec_c._marginal_gram_logdet_and_psi(g_c, torch.float32)
        assert ld_m.device.type == 'mps' and ld_m.dtype == torch.float32
        assert psi_m[0].device.type == 'mps' and psi_m[0].dtype == torch.complex64
        assert abs(float(ld_m.cpu()) - float(ld_c)) / max(abs(float(ld_c)), 1e-12) < 5e-4
        assert float(torch.linalg.norm(psi_m[0].cpu() - psi_c[0]) / torch.linalg.norm(psi_c[0])) < 5e-4

    # (b) Bayer C=3 + coregister_bayer + MFT + marginal + auto-r0 + sky-offset photometry on MPS
    k_b, n_b = 8, 16
    tel_b = Telescope(235.0, 85.0, 0.22)
    bands_b = preset_bands('bayer_starvis', n_wavelengths=3)
    masks_b = channel_masks('RGGB', (n_b, n_b))
    yb, xb = np.mgrid[0:n_b, 0:n_b]
    obj_true_b = np.stack([
        140.0 * np.exp(-0.5 * (((yb - 8.0) ** 2 + (xb - 8.0) ** 2) / (2.0 ** 2))),
        160.0 * np.exp(-0.5 * (((yb - 8.0) ** 2 + (xb - 8.0) ** 2) / (2.0 ** 2))),
        110.0 * np.exp(-0.5 * (((yb - 8.0) ** 2 + (xb - 8.0) ** 2) / (2.0 ** 2))),
    ]).astype(np.float32)
    sim_b = PatchMFBD(
        np.zeros((k_b, n_b, n_b), np.float32), masks_b, tel_b, bands=bands_b,
        j_max=10, border=2, oversample=1, adr_vec=(0.5, -0.3),
        coregister_bayer=True, pupil_mode='mft', n_pupil=48, device='cpu',
    )
    L_b = noll_cholesky(sim_b.js, d_over_r0=4.0)
    m_b = torch.tensor(rng.standard_normal((k_b, len(sim_b.js))) @ L_b.T, dtype=torch.float32)
    sh_b = torch.tensor(rng.normal(0.0, 0.25, size=(k_b, 2)), dtype=torch.float32)
    with torch.no_grad():
        c_b = torch.fft.ifft2(sim_b.otf(m_b, sh_b) * torch.fft.fft2(torch.tensor(obj_true_b))[None]).real
        raw_b = (sim_b.masks[None] * c_b).sum(1).numpy()
    frames_b = (raw_b + 10.0 + rng.normal(0.0, 0.6, size=raw_b.shape)).astype(np.float32)

    dec_b = PatchMFBD(
        frames_b, masks_b, tel_b, bands=bands_b,
        j_max=10, border=2, oversample=1,
        adr_vec=(0.5, -0.3), coregister_bayer=True,
        pupil_mode='mft', n_pupil=48,
        marginal=True, r0_mm='auto', fit_photometry=True,
        device='mps',
    )
    hist_b = dec_b.run(n_outer=4, cg_iter=8, adam_steps=10, shift_only_outer=1)
    assert len(hist_b) == 5
    assert all(math.isfinite(v) for v in hist_b)
    assert dec_b.obj.shape[0] == 3
    assert dec_b.obj.device.type == 'mps'
    assert dec_b.auto_r0_updated is True
    tgt_b = dec_b.target_image(pad_border=True)
    assert tgt_b.device.type == 'mps'
    assert torch.isfinite(tgt_b).all()
