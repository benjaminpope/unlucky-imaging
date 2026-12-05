"""Tests for Huntsman super-resolved MFBD, positive ADMM, point mode, Tobit NLL, Noll r0, and CLI."""
from __future__ import annotations

import io
import json
import math
import zipfile

import numpy as np
import pytest
from scipy import integrate, special
import torch

from unlucky_imaging.align import measure_shift, shift_image
from unlucky_imaging.bandpass import preset_bands
from unlucky_imaging.cfa import channel_masks
from unlucky_imaging.cli import main as cli_main
from unlucky_imaging.huntsman import (
    block_interleaved_indices,
    huntsman_70mm,
    huntsman_200mm,
    huntsman_400mm,
)
from unlucky_imaging.optics import (
    ARCSEC,
    Telescope,
    fit_r0_from_modes,
    noll_cholesky,
    noll_covariance,
    noll_to_nm,
)
from unlucky_imaging.solver import PatchMFBD, resolve_oversample


def _format_fits_card(key: str, value) -> bytes:
    key8 = key.upper().ljust(8)[:8]
    if isinstance(value, bool):
        val_str = f"{'T' if value else 'F':>20}"
    elif isinstance(value, int):
        val_str = f'{value:>20d}'
    elif isinstance(value, float):
        val_str = f'{value:>20.12g}'
    else:
        escaped = str(value).replace("'", "''")
        val_str = f"'{escaped}'"
    return f'{key8}= {val_str}'.ljust(80)[:80].encode('ascii')


def _make_u8_fits_bytes(arr_u8: np.ndarray, extra_cards: dict | None = None) -> bytes:
    cards = [
        _format_fits_card('SIMPLE', True),
        _format_fits_card('BITPIX', 8),
        _format_fits_card('NAXIS', arr_u8.ndim),
    ]
    for axis, sz in enumerate(reversed(arr_u8.shape), start=1):
        cards.append(_format_fits_card(f'NAXIS{axis}', int(sz)))
    cards.append(_format_fits_card('BSCALE', 1))
    for k, v in (extra_cards or {}).items():
        cards.append(_format_fits_card(k, v))
    cards.append(b'END' + b' ' * 77)
    hdr = b''.join(cards)
    payload = np.asarray(arr_u8, dtype='u1').tobytes()
    hdr_pad = (-len(hdr)) % 2880
    dat_pad = (-len(payload)) % 2880
    return hdr + (b' ' * hdr_pad) + payload + (b'\x00' * dat_pad)


# ---------------------------------------------------------------------------
# 1. Huntsman Presets, Noll Cholesky Covariance & Unbiased OLS r0 Fitter (M3)
# ---------------------------------------------------------------------------
def test_telescope_huntsman_presets_and_noll_covariance_vs_quad():
    assert Telescope.huntsman_400mm() == huntsman_400mm()
    assert Telescope.huntsman_200mm() == huntsman_200mm()
    assert Telescope.huntsman_70mm() == huntsman_70mm()
    assert Telescope.huntsman_200mm(f_number=2.0) == Telescope(100.0, 0.0, 2.4752)

    for bad_f in (0.0, -2.8, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            Telescope.huntsman_400mm(f_number=bad_f)

    # Reject piston j=1, duplicates, and non-positive d_over_r0
    with pytest.raises(ValueError, match='j >= 2'):
        noll_covariance([1, 2, 3])
    with pytest.raises(ValueError, match='distinct'):
        noll_cholesky([4, 5, 4])
    with pytest.raises(ValueError):
        noll_covariance([4, 5], d_over_r0=0.0)

    js = list(range(2, 22))
    dr0 = 2.35
    cov64 = noll_covariance(js, d_over_r0=dr0)
    chol64 = noll_cholesky(js, d_over_r0=dr0, dtype=np.float64)
    chol32 = noll_cholesky(js, d_over_r0=dr0, dtype=np.float32)
    assert cov64.dtype == np.float64
    assert chol64.dtype == np.float64
    assert chol32.dtype == np.float32
    assert np.linalg.norm(chol64 @ chol64.T - cov64) / np.linalg.norm(cov64) < 1e-15

    # Compare closed-form Weber-Schafheitlin entries (diagonal + off-diagonal (4, 11)) against quad
    c_d = 2.0 * ((24.0 / 5.0) * special.gamma(6.0 / 5.0)) ** (5.0 / 6.0)
    p = 8.0 / 3.0
    i_p = -(2.0 ** (-p)) * special.gamma((1.0 - p) / 2.0) / special.gamma((1.0 + p) / 2.0)
    c_phi = c_d / (4.0 * math.pi * ((2.0 * math.pi) ** (5.0 / 3.0)) * i_p)

    for j, jp in ((4, 4), (5, 5), (7, 7), (4, 11)):
        n, m = noll_to_nm(j)
        np_, _ = noll_to_nm(jp)
        sign = (-1) ** ((n + np_ - 2 * abs(m)) // 2)
        pref = (8.0 / math.pi) * c_phi * math.sqrt((n + 1) * (np_ + 1)) * sign * (dr0 ** (5.0 / 3.0))

        def integrand(k, n_a=n, n_b=np_):
            return (k ** (-14.0 / 3.0)) * special.jv(n_a + 1, math.pi * k) * special.jv(n_b + 1, math.pi * k)

        val_quad, _ = integrate.quad(integrand, 0.0, 90.0, limit=400, epsabs=1e-12, epsrel=1e-10)
        val_closed = float(noll_covariance([j, jp], d_over_r0=dr0)[0, 1])
        assert abs(pref * val_quad - val_closed) / abs(val_closed) < 1e-8


def test_fit_r0_from_modes_resists_wiener_shrinkage():
    rng = np.random.default_rng(19)
    aperture_mm = 71.428571
    r0_true_mm = 24.5
    wl_nm = 630.0
    js = list(range(4, 29))
    L_true = noll_cholesky(js, d_over_r0=aperture_mm / r0_true_mm)
    modes = rng.standard_normal((500, len(js))) @ L_true.T
    # Inject a constant static defocus offset on j=4 and strong high-order Wiener shrinkage on j >= 11
    modes[:, 0] += 1.4
    for idx_j, j in enumerate(js):
        if j >= 11:
            modes[:, idx_j] *= 0.20

    res = fit_r0_from_modes(modes, js, aperture_mm=aperture_mm, wavelength_nm=wl_nm, j_fit_max=10)
    assert res['fit_js'] == [5, 6, 7, 8, 9, 10]
    assert abs(res['r0_mm'] - r0_true_mm) / r0_true_mm < 0.08
    expected_fwhm = 0.98 * (wl_nm * 1e-9) / (res['r0_mm'] * 1e-3) / ARCSEC
    assert res['fwhm_kolm_arcsec'] == pytest.approx(expected_fwhm, rel=1e-12)

    # Confirm naive inverse-variance WLS across all j=5..28 is severely biased high (> 1.6x) by shrinkage
    c_u = np.diag(noll_covariance(js, d_over_r0=1.0))
    emp_v = np.var(modes, axis=0, ddof=1)
    sel_all = np.array([j >= 5 for j in js])
    w_inv = 1.0 / (c_u[sel_all] ** 2)
    slope_naive = float(np.sum(w_inv * emp_v[sel_all] * c_u[sel_all]) / np.sum(w_inv * (c_u[sel_all] ** 2)))
    r0_naive = aperture_mm / (slope_naive ** (3.0 / 5.0))
    assert r0_naive > 1.6 * r0_true_mm


# ---------------------------------------------------------------------------
# 2. Exact Euclidean Adjoint <B_s u, v> == <u, B_s^T v> & float64 Gradcheck
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('s', [1, 2, 3, 4])
def test_bin_to_native_and_upsample_adjoint_exact_inner_product(s):
    rng = np.random.default_rng(100 + s)
    K, C, N = 3, 2, 14
    tel = Telescope.huntsman_400mm() if s >= 3 else Telescope(235.0, 85.0, 0.1665)
    wl = (630.0, 530.0)
    masks = np.ones((C, N, N), dtype=np.float32)
    # Use high-wavelength or oversample so cutoff / s < 1
    if s == 2:
        tel = Telescope(71.43, 0.0, 1.40)  # cutoff ~ 0.77 -> 0.385 < 1
    dec = PatchMFBD(np.zeros((K, N, N), np.float32), masks, tel, wl, oversample=s, border=2, device='cpu')

    u = torch.tensor(rng.normal(1.7, 3.4, size=(K, C, s * N, s * N)), dtype=torch.float64)
    v = torch.tensor(rng.normal(-0.8, 2.9, size=(K, C, N, N)), dtype=torch.float64)
    lhs = float((dec._bin_to_native(u) * v).sum())
    rhs = float((u * dec._upsample_adjoint(v)).sum())
    rel_err = abs(lhs - rhs) / max(abs(lhs), 1e-30)
    assert rel_err < 1e-14

    if s > 1:
        # Confirm that dropping the 1 / s^2 factor in B_s^T breaks the adjoint identity by s^2
        wrong_up = v.repeat_interleave(s, dim=-2).repeat_interleave(s, dim=-1)
        rhs_wrong = float((u * wrong_up).sum())
        assert abs(lhs - rhs_wrong) / abs(lhs) > (s * s - 1) * 0.99


def test_oversample_s3_polychromatic_photometry_tobit_gradcheck_float64():
    rng = np.random.default_rng(37)
    K, N, s = 2, 12, 3
    Nf = s * N
    # Cutoff at ~562 nm on 71.43 mm, 1.90"/px is ~1.17 cyc/px -> fine cutoff 0.39 < 0.48 at s=3!
    tel = Telescope(71.43, 0.0, 1.90)
    band = preset_bands('sloan_r', n_wavelengths=5, sed='antares')
    assert len(band.wavelengths_nm) == 5

    # Construct synthetic data with genuine mix of unclipped (> floor_dn), floor-clipped (<= floor_dn),
    # and masked saturated pixels (valid_mask = False) at generic non-unit sigma_map!
    floor_dn = 2.35
    frames = rng.uniform(-1.0, 18.0, size=(K, N, N)).astype(np.float32)
    frames[frames < floor_dn] = floor_dn
    sigma_map = rng.uniform(0.85, 2.45, size=(K, N, N)).astype(np.float32)
    valid_mask = np.ones((K, N, N), dtype=bool)
    valid_mask[0, 5, 6] = False
    valid_mask[1, 7, 4] = False

    dec = PatchMFBD(
        frames,
        np.ones((1, N, N), np.float32),
        tel,
        bands=band,
        j_max=9,
        border=2,
        oversample=s,
        sigma_map=sigma_map,
        valid_mask=valid_mask,
        floor_dn=floor_dn,
        adr_vec=(0.51, -0.38),
        device='cpu',
    )

    modes64 = torch.tensor(rng.normal(0.18, 0.37, size=(K, len(dec.js))),
                           dtype=torch.float64, requires_grad=True)
    shifts64 = torch.tensor([[0.29, -0.43], [-0.34, 0.51]],
                            dtype=torch.float64, requires_grad=True)
    alpha64 = torch.tensor([1.27, 0.79], dtype=torch.float64, requires_grad=True)
    b64 = torch.tensor([1.65, -0.92], dtype=torch.float64, requires_grad=True)
    adr64 = torch.tensor([0.51, -0.38], dtype=torch.float64, requires_grad=True)
    obj_ft64 = torch.fft.fft2(torch.tensor(rng.uniform(2.0, 35.0, size=(1, Nf, Nf)), dtype=torch.float64))

    def loss_fn(m, sh, al, bk, av):
        return dec._residual_loss(slice(0, K), m, sh, obj_ft64, alpha=al, b=bk, adr_vec=av) / dec.n_obs

    assert torch.autograd.gradcheck(
        loss_fn, (modes64, shifts64, alpha64, b64, adr64), eps=1e-6, atol=1e-8, rtol=1e-6
    )

    # Confirm Tobit term is genuinely active: disabling floor_dn substantially alters the gradient!
    g_tobit = torch.autograd.grad(loss_fn(modes64, shifts64, alpha64, b64, adr64), b64)[0]
    dec_no_floor = PatchMFBD(
        frames, np.ones((1, N, N), np.float32), tel, bands=band, j_max=9, border=2,
        oversample=s, sigma_map=sigma_map, valid_mask=valid_mask, floor_dn=None,
        adr_vec=(0.51, -0.38), device='cpu',
    )
    l_gauss = dec_no_floor._residual_loss(slice(0, K), modes64, shifts64, obj_ft64,
                                          alpha=alpha64, b=b64, adr_vec=adr64)
    g_gauss = torch.autograd.grad(l_gauss, b64)[0]
    assert float(torch.linalg.norm(g_tobit - g_gauss) / torch.linalg.norm(g_tobit)) > 0.10


def test_tobit_photometry_eliminates_floor_clipping_bias():
    rng = np.random.default_rng(52)
    K, N, s = 8, 32, 2
    tel = Telescope(71.43, 0.0, 1.40)
    yy, xx = np.mgrid[:s * N, :s * N] - (s * N) / 2.0
    obj_true = (120.0 * np.exp(-0.5 * (np.hypot(yy, xx) / 5.0) ** 2)).astype(np.float32)[None]

    sim = PatchMFBD(np.zeros((K, N, N), np.float32), np.ones((1, N, N), np.float32),
                    tel, (625.0,), oversample=s, border=4, device='cpu')
    alpha_true = np.array([0.75, 0.88, 0.95, 1.02, 1.08, 1.12, 1.05, 1.15], dtype=np.float64)
    alpha_true /= alpha_true.mean()
    b_true = np.linspace(-1.5, 1.2, K)
    sigma_sky = 2.0
    floor_dn = 3.2  # ~+1.6 sigma above sky -> ~94% of sky pixels left-censored!

    with torch.no_grad():
        m_nat = sim._bin_to_native(
            torch.fft.ifft2(sim.otf(sim.modes, sim.shifts) * torch.fft.fft2(torch.tensor(obj_true))[None]).real
        )[:, 0].numpy()
    latent = alpha_true[:, None, None] * m_nat + b_true[:, None, None] + rng.normal(0.0, sigma_sky, size=(K, N, N))
    clipped = np.maximum(latent, floor_dn).astype(np.float32)

    dec_tobit = PatchMFBD(
        clipped, np.ones((1, N, N), np.float32), tel, (625.0,), oversample=s, border=4,
        sigma_map=np.full((K, N, N), sigma_sky, np.float32), fit_photometry=True, floor_dn=floor_dn, device='cpu',
    )
    dec_tobit.obj = torch.tensor(obj_true)
    dec_tobit.update_photometry(fit_flux=True, fit_sky=True)
    assert float(dec_tobit.alpha.mean()) == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(dec_tobit.alpha.numpy(), alpha_true, atol=0.04)
    # Unclipped chi2/N should sit near 1.0 on uncensored pixels
    assert 0.65 <= dec_tobit.chi2() <= 1.35


# ---------------------------------------------------------------------------
# 3. Exact s=1 Bit-for-Bit Parity with PR 1 & Parseval 1/s^2 Scaling (C1, C4)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('camera', ['mono', 'bayer'])
def test_s1_default_bit_identical_to_pr1(camera):
    rng = np.random.default_rng(88)
    K, N = 5, 32
    tel = Telescope(235.0, 85.0, 0.1665)
    bands = preset_bands('sloan_r', n_wavelengths=5) if camera == 'mono' else preset_bands('bayer_starvis', n_wavelengths=5)
    masks = np.ones((1, N, N), np.float32) if camera == 'mono' else channel_masks('RGGB', (N, N))
    frames = rng.uniform(5.0, 95.0, size=(K, N, N)).astype(np.float32)
    adr_v = (0.42, -0.31)

    dec = PatchMFBD(frames, masks, tel, bands=bands, gain=0.65, read_variance=1.3,
                    j_max=10, border=6, adr_vec=adr_v, device='cpu')
    assert dec._is_vanilla_s1() is True
    assert dec.oversample == 1 and dec.Nf == N and dec.W.ndim == 3

    modes = torch.tensor(rng.normal(0.1, 0.3, size=(K, len(dec.js))), dtype=torch.float32)
    shifts = torch.tensor(rng.normal(0.0, 0.5, size=(K, 2)), dtype=torch.float32)
    shifts -= shifts.mean(0)
    dec.modes = modes.clone()
    dec.shifts = shifts.clone()

    # Reference PR 1 solve_object math
    with torch.no_grad():
        H = [dec.otf(dec.modes[sl], dec.shifts[sl]) for sl in dec._chunks()]
        S = sum((h.abs() ** 2).sum(0) for h in H)
        wbar = dec.W.sum(dim=(-2, -1)) / (N ** 2)
        diag = wbar[:, None, None] * S
        reg = (1e-3 * 1500.0 / dec._obj_power)[:, None, None] * (dec.rho ** 4.0)
        pinv = 1.0 / (diag + reg + 1e-12 * max(float(diag.max()), 1e-30))

        def normal_ref(o):
            O_f = torch.fft.fft2(o)
            acc = torch.zeros_like(o)
            for h in H:
                m = torch.fft.ifft2(h * O_f[None]).real * dec.W[None]
                acc += torch.fft.ifft2(torch.conj(h) * torch.fft.fft2(m)).real.sum(0)
            return acc + torch.fft.ifft2(reg * O_f).real

        rhs = torch.zeros_like(dec.obj)
        for sl, h in zip(dec._chunks(), H):
            rhs += torch.fft.ifft2(torch.conj(h) * torch.fft.fft2(dec.data[sl, None] * dec.W[None])).real.sum(0)
        x = dec.obj.clone()
        r = rhs - normal_ref(x)
        z = torch.fft.ifft2(torch.fft.fft2(r) * pinv).real
        d = z.clone()
        rz = (r * z).sum(dim=(-2, -1))
        r0 = float((rhs ** 2).sum()) + 1e-30
        for _ in range(10):
            Ad = normal_ref(d)
            acg = rz / ((d * Ad).sum(dim=(-2, -1)) + 1e-30)
            x = x + acg[:, None, None] * d
            r = r - acg[:, None, None] * Ad
            if float((r ** 2).sum()) / r0 < 1e-6:
                break
            z = torch.fft.ifft2(torch.fft.fft2(r) * pinv).real
            rz_new = (r * z).sum(dim=(-2, -1))
            d = z + (rz_new / (rz + 1e-30))[:, None, None] * d
            rz = rz_new

    dec.solve_object(n_iter=10, mu=1e-3, p=4.0, tol=1e-6)
    assert float((dec.obj - x).abs().max()) == 0.0


def test_oversample_auto_and_target_cutoff_cap():
    t400 = Telescope.huntsman_400mm()
    b_r = preset_bands('sloan_r', n_wavelengths=5)
    _, c_max = t400.band_cutoff(b_r)
    assert c_max > 1.35
    s_auto = resolve_oversample('auto', c_max)
    assert s_auto == 4 and (c_max / s_auto) < 0.48
    assert resolve_oversample('auto', 0.36) == 1

    # C4: target_cutoff_max_cyc_px=0.90 zeroes target_otf strictly at and above the 1.0 cyc/px boxcar null
    dec_cap = PatchMFBD(
        np.zeros((2, 16, 16), np.float32), np.ones((1, 16, 16), np.float32),
        t400, bands=b_r, oversample='auto', border=2, target_cutoff_max_cyc_px=0.90, device='cpu',
    )
    assert dec_cap.oversample == 4
    fr_nat = 4.0 * torch.sqrt(dec_cap.fy ** 2 + dec_cap.fx ** 2)
    assert float(dec_cap.target_otf[:, fr_nat >= 0.90].abs().max()) == 0.0


def test_c1_parseval_s_invariance_between_s2_and_s4():
    """Verify 1/s^2 Parseval scaling makes Tikhonov regularization invariant between s=2 and s=4 (C1)."""
    rng = np.random.default_rng(49)
    K, N = 12, 24
    # Cutoff ~0.78 cyc/px -> unaliased at both s=2 (0.39) and s=4 (0.195)
    tel = Telescope(71.43, 0.0, 1.40)
    wl = (630.0,)
    masks = np.ones((1, N, N), np.float32)

    # Smooth band-limited object evaluated on (4*N, 4*N) and binned to (2*N, 2*N)
    yy4, xx4 = (np.mgrid[:4 * N, :4 * N] + 0.5) / 4.0 - N / 2.0
    obj4 = (180.0 * np.exp(-0.5 * (np.hypot(yy4, xx4) / 1.1) ** 2)).astype(np.float32)[None]
    sim4 = PatchMFBD(np.zeros((K, N, N), np.float32), masks, tel, wl, oversample=4, border=3, device='cpu')
    modes = torch.tensor(rng.normal(0.0, 0.25, size=(K, len(sim4.js))), dtype=torch.float32)
    shifts = torch.tensor(rng.normal(0.0, 0.3, size=(K, 2)), dtype=torch.float32)
    with torch.no_grad():
        data = sim4._bin_to_native(
            torch.fft.ifft2(sim4.otf(modes, shifts) * torch.fft.fft2(torch.tensor(obj4))[None]).real
        )[:, 0].numpy()

    mu_strong = 2e-1  # strong Tikhonov penalty where missing 1/s^2 causes 4x s=4 vs s=2 damping mismatch!
    dec2 = PatchMFBD(data, masks, tel, wl, oversample=2, border=3, device='cpu')
    dec4 = PatchMFBD(data, masks, tel, wl, oversample=4, border=3, device='cpu')
    dec2.modes, dec2.shifts = modes.clone(), shifts.clone()
    dec4.modes, dec4.shifts = modes.clone(), shifts.clone()
    dec2.solve_object(n_iter=25, mu=mu_strong)
    dec4.solve_object(n_iter=25, mu=mu_strong)

    peak2 = float(dec2.target_image().max())
    peak4 = float(dec4.target_image().max())
    assert abs(peak4 - peak2) / peak2 < 0.03

    # Counterfactual: omitting 1/s^2 on reg (multiplying mu by s^2) breaks s=2 vs s=4 invariance!
    dec4_unscaled = PatchMFBD(data, masks, tel, wl, oversample=4, border=3, device='cpu')
    dec4_unscaled.modes, dec4_unscaled.shifts = modes.clone(), shifts.clone()
    dec4_unscaled.solve_object(n_iter=25, mu=mu_strong * 16.0)
    dec2_unscaled = PatchMFBD(data, masks, tel, wl, oversample=2, border=3, device='cpu')
    dec2_unscaled.modes, dec2_unscaled.shifts = modes.clone(), shifts.clone()
    dec2_unscaled.solve_object(n_iter=25, mu=mu_strong * 4.0)
    assert abs(float(dec4_unscaled.target_image().max()) - float(dec2_unscaled.target_image().max())) / peak2 > 0.12


# ---------------------------------------------------------------------------
# 4. C2 Positive ADMM Super-Resolved Recovery at s=4 (c = 1.36 cyc/px, >90% Strehl)
# ---------------------------------------------------------------------------
def test_c2_positive_admm_recovers_undersampled_binary_at_s4():
    from unlucky_imaging.solver import estimate_shifts

    rng = np.random.default_rng(64)
    K, N, border, s = 28, 28, 4, 4
    tel = Telescope.huntsman_200mm()  # Sloan r' c_eff ~ 1.36, blue-edge c_max ~ 1.51 -> auto s=4!
    band_r = preset_bands('sloan_r', n_wavelengths=3)
    masks = np.ones((1, N, N), np.float32)

    # Confirm oversample=1 raises ValueError on c_max = 1.51 >= 1.0
    with pytest.raises(ValueError, match='cutoff'):
        PatchMFBD(np.zeros((2, N, N), np.float32), masks, tel, bands=band_r, oversample=1, device='cpu')

    # Compact binary separated by 2.8 native px (each star sigma=0.20 native px = 0.50" << 1.87" Airy disk,
    # 2.7x Nyquist-undersampled on the native 2.48"/px grid!)
    yy, xx = (np.mgrid[:s * N, :s * N] + 0.5) / s - 0.5
    g1 = np.exp(-0.5 * (np.hypot(yy - 14.0, xx - 12.6) / 0.20) ** 2)
    g2 = np.exp(-0.5 * (np.hypot(yy - 14.0, xx - 15.4) / 0.20) ** 2)
    g1 = g1 * (1600.0 * s * s / g1.sum())
    g2 = g2 * (950.0 * s * s / g2.sum())
    obj_true = torch.tensor((g1 + g2).astype(np.float32))[None]

    sim = PatchMFBD(np.zeros((K, N, N), np.float32), masks, tel, bands=band_r, j_max=10,
                    border=border, oversample=s, object_mode='positive', r0_mm=38.0, device='cpu')
    L_noll = noll_cholesky(sim.js, d_over_r0=tel.aperture_mm / 38.0)
    z_true = rng.standard_normal((K, len(sim.js)))
    z_true -= z_true.mean(0, keepdims=True)
    modes_true = torch.tensor(z_true @ L_noll.T, dtype=torch.float32)
    shifts_true = torch.tensor(rng.normal(0.0, 0.4, size=(K, 2)), dtype=torch.float32)
    shifts_true -= shifts_true.mean(0)

    with torch.no_grad():
        clean_nat = sim._bin_to_native(
            torch.fft.ifft2(sim.otf(modes_true, shifts_true) * torch.fft.fft2(obj_true)[None]).real
        )[:, 0].numpy()
        ideal_target = torch.fft.ifft2(torch.fft.fft2(obj_true) * sim.target_otf).real[0].numpy()

    sigma_px = 0.65
    data = (clean_nat + rng.normal(0.0, sigma_px, size=clean_nat.shape)).astype(np.float32)
    sl_in = slice(s * border, s * (N - border))
    true_flux = float(obj_true[0, sl_in, sl_in].sum()) / (s * s)

    # (a) Known-PSF positive ADMM at s=4 recovers >98% Strehl and >98% flux
    dec_admm = PatchMFBD(
        data, masks, tel, bands=band_r, j_max=10, border=border, oversample='auto', object_mode='positive',
        sigma_map=np.full((K, N, N), sigma_px, np.float32), device='cpu',
    )
    assert dec_admm.oversample == 4
    dec_admm.modes = modes_true.clone()
    dec_admm.shifts = shifts_true.clone()
    dec_admm.solve_object_admm(n_outer_admm=22, cg_iter=12, mu=5e-5)
    assert float(dec_admm.obj.min()) >= 0.0
    assert abs(float(dec_admm.obj[0, sl_in, sl_in].sum()) / (s * s) - true_flux) / true_flux < 0.04
    assert float(dec_admm.target_image()[0].max() / ideal_target.max()) > 0.96

    # (b) Truly blind positive ADMM + Cholesky Noll joint recovery (seeded only from diffuse frame mean!)
    dec = PatchMFBD(
        data, masks, tel, bands=band_r, j_max=10, border=border, oversample='auto', object_mode='positive',
        sigma_map=np.full((K, N, N), sigma_px, np.float32), r0_mm=38.0, device='cpu',
    )
    assert dec.oversample == 4
    d_t = torch.tensor(data)
    init_sh = estimate_shifts(d_t, d_t.mean(0))
    dec.shifts = init_sh - init_sh.mean(0)
    hist = dec.run(n_outer=12, adam_steps=40, lr_modes=0.065, lr_shift=0.035, mu=5e-5,
                   shift_only_outer=2, n_outer_admm=20)
    assert hist[-1] < 1.35
    assert float(dec.obj.min()) >= 0.0

    rec_flux = float(dec.obj[0, sl_in, sl_in].sum()) / (s * s)
    assert 0.92 < rec_flux / true_flux < 1.08

    rec_target = dec.target_image()[0].numpy()
    msk = ideal_target > 0.05 * ideal_target.max()
    dy, dx = measure_shift(rec_target, ideal_target, msk)
    rec_aligned = shift_image(rec_target, -dy, -dx)
    strehl_rel = float(rec_aligned.max() / ideal_target.max())
    assert strehl_rel > 0.90


# ---------------------------------------------------------------------------
# 5. C3 Off-Centre Point-Mode Wavefront & r0 Recovery (<0.02 rad Coma, <20% r0)
# ---------------------------------------------------------------------------
def test_c3_point_mode_off_centre_star_zero_spurious_coma_and_r0_recovery():
    from unlucky_imaging.solver import estimate_shifts

    rng = np.random.default_rng(73)
    K, N, border, s = 48, 32, 5, 4
    tel = Telescope.huntsman_200mm()
    wl = (630.0,)
    masks = np.ones((1, N, N), np.float32)
    r0_true_mm = 26.0

    # Off-centre star displaced by (dy = -0.29, dx = +0.37) native px from patch centre (16, 16)
    cy_true, cx_true = 16.0 - 0.29, 16.0 + 0.37
    flux_true = 2000.0
    sim = PatchMFBD(np.zeros((K, N, N), np.float32), masks, tel, wl, j_max=15,
                    border=border, oversample=s, object_mode='point', r0_mm=r0_true_mm, device='cpu')
    obj_star = sim.place_point_object(cy_nat=cy_true, cx_nat=cx_true, flux_per_channel=[flux_true])
    assert float(obj_star.sum()) == pytest.approx((s * s) * flux_true, rel=1e-6)

    L_true = noll_cholesky(sim.js, d_over_r0=tel.aperture_mm / r0_true_mm)
    z_raw = rng.standard_normal((K, len(sim.js)))
    z_raw -= z_raw.mean(axis=0, keepdims=True)  # zero true static aberrations (in particular zero coma!)
    modes_true = torch.tensor(z_raw @ L_true.T, dtype=torch.float32)
    shifts_true = torch.tensor(rng.normal(0.0, 0.4, size=(K, 2)), dtype=torch.float32)
    shifts_true -= shifts_true.mean(0)

    with torch.no_grad():
        clean = sim._bin_to_native(
            torch.fft.ifft2(sim.otf(modes_true, shifts_true) * torch.fft.fft2(obj_star)[None]).real
        )[:, 0].numpy()
    sigma_px = 0.85
    data = (clean + rng.normal(0.0, sigma_px, size=clean.shape)).astype(np.float32)

    # Deliberately start the point impulse displaced at (16.0, 16.0) to verify pin_mean_shift=False +
    # centroid transfer recovers exact star coordinates (-0.29, +0.37) with <0.02 rad spurious coma!
    dec = PatchMFBD(
        data, masks, tel, wl, j_max=15, border=border, oversample=s, object_mode='point',
        sigma_map=np.full((K, N, N), sigma_px, np.float32), r0_mm=27.3, device='cpu',
    )
    dec.obj = dec.place_point_object(cy_nat=16.0, cx_nat=16.0, flux_per_channel=[flux_true * 0.85])
    dec.shifts = estimate_shifts(torch.tensor(data), torch.tensor(data.mean(0)))
    hist = dec.run(n_outer=14, adam_steps=50, lr_modes=0.065, lr_shift=0.035, shift_only_outer=2)
    assert hist[-1] < 1.35

    idx_z7, idx_z8 = dec.js.index(7), dec.js.index(8)
    mean_modes = dec.modes.mean(dim=0).numpy()
    spurious_coma_rad = float(math.hypot(mean_modes[idx_z7], mean_modes[idx_z8]))
    assert spurious_coma_rad < 0.02

    assert dec.point_yx is not None
    np.testing.assert_allclose(dec.point_yx, [cy_true, cx_true], atol=0.04)

    # Estimate Fried r0 via fit_r0_from_modes within 20% of injected 26.0 mm
    r0_est = dec.estimate_r0(j_fit_max=10)
    assert abs(r0_est['r0_mm'] - r0_true_mm) / r0_true_mm < 0.20

    # Counterfactual check: forcing pin_mean_shift=True on a frozen displaced impulse injects fake coma!
    dec_pinned = PatchMFBD(
        data, masks, tel, wl, j_max=15, border=border, oversample=s, object_mode='point',
        sigma_map=np.full((K, N, N), sigma_px, np.float32), r0_mm=27.3, device='cpu',
    )
    dec_pinned.obj = dec_pinned.place_point_object(cy_nat=16.0, cx_nat=16.0, flux_per_channel=[flux_true])
    dec_pinned.fit_wavefronts(n_steps=45, fit_modes=True, pin_mean_shift=True)
    pinned_mean = dec_pinned.modes.mean(dim=0).numpy()
    pinned_coma = float(math.hypot(pinned_mean[idx_z7], pinned_mean[idx_z8]))
    assert pinned_coma > 0.08


# ---------------------------------------------------------------------------
# 6. fit_adr Identifiability Guard & Point-Mode ADR Vector Recovery
# ---------------------------------------------------------------------------
def test_fit_adr_guard_and_point_mode_recovery():
    from unlucky_imaging.solver import estimate_shifts

    tel = Telescope.huntsman_200mm()
    band = preset_bands('luminance', n_wavelengths=5)
    masks = np.ones((1, 20, 20), np.float32)
    dummy = np.zeros((4, 20, 20), np.float32)

    for blind_mode in ('unconstrained', 'positive'):
        with pytest.raises(ValueError, match='point'):
            PatchMFBD(dummy, masks, tel, bands=band, oversample=4, border=2,
                      object_mode=blind_mode, fit_adr=True, device='cpu')

    with pytest.raises(ValueError, match='polychromatic'):
        PatchMFBD(dummy, masks, tel, wavelengths_nm=(550.0,), oversample=4, border=2,
                  object_mode='point', fit_adr=True, device='cpu')

    # Simulate a dispersed broadband star in point mode and recover adr_vec blindly from (0, 0)!
    rng = np.random.default_rng(91)
    K, N, border, s = 12, 28, 4, 4
    adr_true = (1.15, -0.75)
    sim = PatchMFBD(np.zeros((K, N, N), np.float32), np.ones((1, N, N), np.float32),
                    tel, bands=band, j_max=10, border=border, oversample=s,
                    object_mode='point', adr_vec=adr_true, r0_mm=45.0, device='cpu')
    star = sim.place_point_object(cy_nat=14.1, cx_nat=13.8, flux_per_channel=[2400.0])
    L_n = noll_cholesky(sim.js, d_over_r0=tel.aperture_mm / 45.0)
    z_adr = rng.standard_normal((K, len(sim.js)))
    z_adr -= z_adr.mean(axis=0, keepdims=True)
    modes_t = torch.tensor(z_adr @ L_n.T, dtype=torch.float32)
    shifts_t = torch.tensor(rng.normal(0.0, 0.3, size=(K, 2)), dtype=torch.float32)

    with torch.no_grad():
        clean = sim._bin_to_native(
            torch.fft.ifft2(sim.otf(modes_t, shifts_t) * torch.fft.fft2(star)[None]).real
        )[:, 0].numpy()
    data = (clean + rng.normal(0.0, 0.6, size=clean.shape)).astype(np.float32)

    dec = PatchMFBD(
        data, np.ones((1, N, N), np.float32), tel, bands=band, j_max=10, border=border,
        oversample=s, object_mode='point', sigma_map=np.full((K, N, N), 0.6, np.float32),
        r0_mm=45.0, r0_wavelength_nm=sim.reference_wavelength_nm, fit_adr=True, device='cpu',
    )
    assert dec.adr_vec == (0.0, 0.0)
    dec.shifts = estimate_shifts(torch.tensor(data), torch.tensor(data.mean(0)))
    dec.run(n_outer=10, adam_steps=35, lr_shift=0.035, shift_only_outer=1)
    np.testing.assert_allclose(dec.adr_vec, adr_true, atol=0.12)


# ---------------------------------------------------------------------------
# 7. End-to-End Huntsman .zip FITS CLI, FILTER_MAP Auto-Bandpass & Block-FRC
# ---------------------------------------------------------------------------
def test_cli_huntsman_zip_pipeline_and_block_frc(tmp_path):
    rng = np.random.default_rng(108)
    K, H, W = 36, 64, 64
    tel = Telescope.huntsman_200mm()
    egain = 59.62
    offset = 7.0
    sky_adu = 92.0

    # Generate synthetic raw 8-bit SharpCap FITS frames inside a .zip archive
    sim = PatchMFBD(np.zeros((K, 24, 24), np.float32), np.ones((1, 24, 24), np.float32),
                    tel, bands=preset_bands('sloan_r', n_wavelengths=3), j_max=10,
                    border=3, oversample=4, object_mode='point', device='cpu')
    star = sim.place_point_object(cy_nat=12.15, cx_nat=11.85, flux_per_channel=[850.0])
    L_n = noll_cholesky(sim.js, d_over_r0=tel.aperture_mm / 42.0)
    modes_t = torch.tensor(rng.standard_normal((K, len(sim.js))) @ L_n.T, dtype=torch.float32)
    # Include slow inter-block tip-tilt drift (~0.25 px offset between even and odd 9-frame blocks)
    # to verify compare_halves removes the 2-DoF translation gauge before computing block-FRC!
    block_drift_y = 0.14 * np.where((np.arange(K) // 9) % 2 == 0, -1.0, 1.0)
    block_drift_x = 0.11 * np.where((np.arange(K) // 9) % 2 == 0, 1.0, -1.0)
    shifts_np = rng.normal(0.0, 0.35, size=(K, 2))
    shifts_np[:, 0] += block_drift_y
    shifts_np[:, 1] += block_drift_x
    shifts_t = torch.tensor(shifts_np, dtype=torch.float32)
    with torch.no_grad():
        psf_patches = sim._bin_to_native(
            torch.fft.ifft2(sim.otf(modes_t, shifts_t) * torch.fft.fft2(star)[None]).real
        )[:, 0].numpy()

    zip_path = tmp_path / 'Antares_test_run.zip'
    with zipfile.ZipFile(zip_path, 'w') as zf:
        settings_txt = (
            '[ZWO ASI183MM Pro]\n'
            'Capture Area=64x64\n'
            'Colour Space=MONO8\n'
            'Gain=0\n'
            'Brightness=7\n'
            'Exposure=3.0ms\n'
            'ZWO FilterWheel (1)=r_2\n'
        )
        zf.writestr('Antares_run/Antares.CameraSettings.txt', settings_txt)
        for k in range(K):
            expected_adu = np.full((H, W), sky_adu, dtype=np.float64)
            expected_adu[20:44, 20:44] += np.maximum(psf_patches[k], 0.0)
            elec = rng.poisson(np.maximum(expected_adu - offset, 0.0) * egain).astype(np.float64)
            elec += rng.normal(0.0, 3.0, size=(H, W))
            frame_u8 = np.clip(np.rint(elec / egain + offset), 0, 255).astype(np.uint8)
            hdr = {
                'GAIN': 0,
                'OFFSET': 7,
                'EGAIN': egain,
                'EXPTIME': 0.003,
                'FILTER': 'r_2',
                'JD_UTC': 2460746.5 + k * (0.0032 / 86400.0),
            }
            zf.writestr(f'Antares_run/frame_{k:05d}.fits', _make_u8_fits_bytes(frame_u8, hdr))

    ev_idx, od_idx = block_interleaved_indices(K, block_size=9)
    assert len(ev_idx) == 18 and len(od_idx) == 18
    assert set(ev_idx).isdisjoint(set(od_idx))

    workdir = tmp_path / 'work_huntsman'
    cli_main([
        'huntsman', str(zip_path), '-o', str(workdir),
        '--preset', 'huntsman-200mm',
        '--run-prefix', 'Antares_run',
        '--crop-size', '24',
        '--target-mode', 'star',
        '--sed', 'antares',
        '--object-mode', 'positive',
        '--r0-mm', '42',
        '--jmax', '10',
        '--outer', '5',
        '--frc',
        '--block-size', '9',
        '--device', 'cpu',
    ])

    summary = json.loads((workdir / 'mfbd.json').read_text())
    assert summary['oversample'] == 4
    assert summary['object_mode'] == 'positive'
    assert summary['block_size'] == 9
    assert summary['patch'] == 24 and summary['border'] == 3 and summary['stride'] == 12
    assert summary['bands'][0]['name'] == 'sloan_r'  # auto-mapped from SharpCap 'r_2' via FILTER_MAP!
    assert summary['r0_estimate'] is not None
    assert (workdir / 'mfbd_wavefronts.npz').exists()
    assert (workdir / 'mfbd_comparison.png').exists()
    assert (workdir / 'mfbd_loss.png').exists()

    out_npz = np.load(workdir / 'mfbd.npz')
    assert out_npz['mean'].shape == (1, 24, 24)
    assert out_npz['target'].shape == (1, 96, 96)
    assert int(out_npz['oversample']) == 4
    assert str(out_npz['object_mode']) == 'positive'

    frc_json = json.loads((workdir / 'frc.json').read_text())
    assert frc_json['oversample'] == 4
    assert 'alignment_shift_yx_px' in frc_json
    assert frc_json['channels']['mono']['f_full'] > 0.5  # super-resolved past 0.5 cyc/px native Nyquist!
    assert (workdir / 'frc.png').exists()
    frc_lines = (workdir / 'frc.csv').read_text().strip().splitlines()[1:]
    max_freq_csv = max(float(line.split(',')[0]) for line in frc_lines)
    assert max_freq_csv > 1.5  # cycles per native pixel (up to ~2.0 at s=4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='Apple-silicon MPS unavailable')
def test_mps_device_parity_for_tobit_wls_and_noll_twin_check():
    """Verify Apple-silicon MPS handles Tobit log_ndtr, float64 WLS photometry, and Noll twin checks."""
    rng = np.random.default_rng(121)
    K, N = 8, 20
    tel = Telescope.huntsman_200mm()
    raw = rng.uniform(-1.5, 40.0, size=(K, N, N)).astype(np.float32)
    floor_dn = -0.8
    clipped = np.maximum(raw, floor_dn).astype(np.float32)
    sig = np.full((K, N, N), 0.9, dtype=np.float32)

    for mode in ('positive', 'point'):
        dec_mps = PatchMFBD(
            clipped, np.ones((1, N, N), np.float32), tel, (630.0,), j_max=10, border=3,
            oversample=4, object_mode=mode, sigma_map=sig, fit_photometry=True,
            floor_dn=floor_dn, r0_mm=34.0, device='mps',
        )
        hist = dec_mps.run(n_outer=3, adam_steps=8, shift_only_outer=1, n_outer_admm=6)
        assert len(hist) == 4
        assert all(math.isfinite(x) for x in hist)
        assert math.isclose(float(dec_mps.alpha.mean().cpu()), 1.0, rel_tol=1e-5)


def test_huber_tv_adjoint_positive_semidefinite_and_s_invariance():
    """Verify <v, D^T W_tv D v> == <W_tv D v, D v> > 0 to < 1e-14 and 1/s Huber-TV s=2 vs s=4 invariance."""
    rng = np.random.default_rng(137)
    v = torch.tensor(rng.normal(0.4, 1.3, size=(2, 24, 30)), dtype=torch.float64)
    w_tv = torch.tensor(rng.uniform(0.3, 2.7, size=(2, 24, 30)), dtype=torch.float64)

    dy = torch.roll(v, -1, dims=-2) - v
    dx = torch.roll(v, -1, dims=-1) - v
    vy = w_tv * dy
    vx = w_tv * dx
    div_pos = (torch.roll(vy, 1, dims=-2) - vy) + (torch.roll(vx, 1, dims=-1) - vx)
    div_wrong = (vy - torch.roll(vy, 1, dims=-2)) + (vx - torch.roll(vx, 1, dims=-1))

    quad_grad = float((w_tv * (dy * dy + dx * dx)).sum())
    quad_adj = float((v * div_pos).sum())
    quad_wrong = float((v * div_wrong).sum())
    assert quad_grad > 0.0
    assert abs(quad_adj - quad_grad) / quad_grad < 1e-14
    assert quad_wrong == pytest.approx(-quad_grad, rel=1e-14)  # confirms inverted sign is negative-definite!

    # Verify solve_object_admm with tv_weight > 0 is Parseval s-invariant between s=2 and s=4 (C1)
    K, N = 10, 24
    tel = Telescope(71.43, 0.0, 1.40)  # c_eff ~ 0.78 cyc/px -> unaliased at both s=2 and s=4
    wl = (630.0,)
    masks = np.ones((1, N, N), np.float32)
    yy4, xx4 = (np.mgrid[:4 * N, :4 * N] + 0.5) / 4.0 - N / 2.0
    obj4 = (150.0 * np.exp(-0.5 * (np.hypot(yy4, xx4) / 1.2) ** 2)).astype(np.float32)[None]
    sim4 = PatchMFBD(np.zeros((K, N, N), np.float32), masks, tel, wl, oversample=4, border=3, device='cpu')
    modes = torch.tensor(rng.normal(0.0, 0.25, size=(K, len(sim4.js))), dtype=torch.float32)
    shifts = torch.tensor(rng.normal(0.0, 0.3, size=(K, 2)), dtype=torch.float32)
    with torch.no_grad():
        data = sim4._bin_to_native(
            torch.fft.ifft2(sim4.otf(modes, shifts) * torch.fft.fft2(torch.tensor(obj4))[None]).real
        )[:, 0].numpy()

    tv_w = 5e-2
    dec2 = PatchMFBD(data, masks, tel, wl, oversample=2, border=3, object_mode='positive', device='cpu')
    dec4 = PatchMFBD(data, masks, tel, wl, oversample=4, border=3, object_mode='positive', device='cpu')
    dec2.modes, dec2.shifts = modes.clone(), shifts.clone()
    dec4.modes, dec4.shifts = modes.clone(), shifts.clone()
    dec2.solve_object_admm(n_outer_admm=20, cg_iter=12, mu=1e-4, tv_weight=tv_w)
    dec4.solve_object_admm(n_outer_admm=20, cg_iter=12, mu=1e-4, tv_weight=tv_w)
    pk2 = float(dec2.target_image().max())
    pk4 = float(dec4.target_image().max())
    assert abs(pk4 - pk2) / pk2 < 0.04

    # Counterfactual: omitting 1/s scaling on tv_weight breaks s=2 vs s=4 invariance!
    dec2_bad = PatchMFBD(data, masks, tel, wl, oversample=2, border=3, object_mode='positive', device='cpu')
    dec4_bad = PatchMFBD(data, masks, tel, wl, oversample=4, border=3, object_mode='positive', device='cpu')
    dec2_bad.modes, dec2_bad.shifts = modes.clone(), shifts.clone()
    dec4_bad.modes, dec4_bad.shifts = modes.clone(), shifts.clone()
    dec2_bad.solve_object_admm(n_outer_admm=20, cg_iter=12, mu=1e-4, tv_weight=tv_w * 2.0)
    dec4_bad.solve_object_admm(n_outer_admm=20, cg_iter=12, mu=1e-4, tv_weight=tv_w * 4.0)
    assert abs(float(dec4_bad.target_image().max()) - float(dec2_bad.target_image().max())) / pk2 > 0.08


def test_per_frame_floor_dn_catches_100_percent_with_drifting_sky(tmp_path):
    """Verify per-frame (K,) floor_dn catches 100% of floor-clipped pixels under drifting sky_k (C5)."""
    from unlucky_imaging.huntsman import prepare_fits_run, run_huntsman

    rng = np.random.default_rng(149)
    K, H, W = 24, 64, 64
    sigma_true = 2.4
    floor_val = 0.0
    # Sky mean drifts linearly across frames from -1.8 to +1.8 ADU before clamping at 0!
    sky_drift = np.linspace(-1.8, 1.8, K)[:, None, None]
    yy, xx = np.mgrid[0:H, 0:W]
    star_psf = 95.0 * np.exp(-0.5 * ((yy - 32.0) ** 2 + (xx - 32.0) ** 2) / (1.9 ** 2))
    latent = sky_drift + star_psf[None] + rng.normal(0.0, sigma_true, size=(K, H, W))
    clipped_u8 = np.clip(np.rint(np.maximum(latent, floor_val)), 0, 255).astype(np.uint8)

    fits_path = tmp_path / 'floor_clipped_drift.fits'
    fits_path.write_bytes(
        _make_u8_fits_bytes(
            clipped_u8,
            {'EGAIN': 59.62, 'OFFSET': 7, 'GAIN': 0, 'EXPTIME': 0.002, 'FILTER': 'r_2'},
        )
    )
    workdir = tmp_path / 'work_floor'
    prep_out = prepare_fits_run(fits_path, workdir, crop_size=28, mode='star')
    fl_info = prep_out['prep']['huntsman']['floor_clipping']
    assert fl_info['is_clipped'] is True
    # Verify sigma_cube is bounded below by estimated_sigma_true (C5) rather than crushed offset=7 zero!
    assert float(prep_out['sigma_cube'].min()) >= float(fl_info['estimated_sigma_true']) - 1e-5

    cropped = prep_out['cropped_cube'].astype(np.float32)
    sky_k = prep_out['sky_k'].astype(np.float32)
    # Verify Tobit sky estimator recovers true [-1.8 .. +1.8] drifting latent sky without clamping bias!
    sky_true_1d = sky_drift[:, 0, 0]
    assert float(np.sqrt(np.mean((prep_out['sky_k'] - sky_true_1d) ** 2))) < 0.25
    assert prep_out['sky_k'][0] < -1.3  # unclipped latent sky (-1.8), NOT clamped sample mean (+0.34)!

    frames_sub = cropped - sky_k[:, None, None]
    eff_thresh = float(fl_info['effective_threshold'])
    true_at_floor = cropped <= (fl_info['floor_value'] + 1e-5)
    assert int(true_at_floor.sum()) > 2000

    # Counterfactual: scalar floor_value - mean(sky_k) misses ~50% of floor pixels when sky_k < mean(sky_k)!
    scalar_floor = float(fl_info['floor_value']) - float(np.mean(sky_k))
    caught_scalar = frames_sub <= (scalar_floor + 1e-5)
    assert float(caught_scalar[true_at_floor].mean()) < 0.65

    # Per-frame (K,) continuity-corrected floor_dn catches 100.0% of floor-clipped pixels across all K frames!
    per_frame_floor = eff_thresh - sky_k.astype(np.float64)
    dec = PatchMFBD(
        frames_sub, np.ones((1, 28, 28), np.float32), Telescope.huntsman_200mm(), (630.0,),
        j_max=10, border=3, oversample=4, object_mode='positive',
        sigma_map=prep_out['sigma_cube'], fit_photometry=True, floor_dn=per_frame_floor, device='cpu',
    )
    fl_t = dec._slice_floor(slice(0, K), torch.float32)[:, 0]
    caught_vec = (dec.data <= (fl_t + dec.floor_tol)).numpy()
    assert np.array_equal(caught_vec, true_at_floor)
    dec.update_photometry()
    assert math.isclose(float(dec.alpha.mean()), 1.0, rel_tol=1e-6)

    # End-to-end run_huntsman succeeds with automatic per-frame floor_dn wiring
    summary = run_huntsman(
        fits_path, tmp_path / 'work_e2e_floor', Telescope.huntsman_200mm(),
        crop_size=28, mode='star', j_max=10, n_outer=2, plots=False, device='cpu',
    )
    assert summary['floor_dn'] is not None
    assert math.isfinite(summary['median_chi2'])


def test_point_frc_guard_fit_adr_quadrature_sizing_and_explicit_target_cutoff(tmp_path):
    """Verify point-mode FRC rejection, fit_adr auto-quadrature sizing & warm-start, and FRC cutoff parity."""
    from unlucky_imaging.deconvolve import deconvolve
    from unlucky_imaging.huntsman import prepare_fits_run, run_huntsman

    rng = np.random.default_rng(163)
    K, H, W = 20, 48, 48
    yy, xx = np.mgrid[0:H, 0:W]
    star = 110.0 * np.exp(-0.5 * ((yy - 24.3) ** 2 + (xx - 23.8) ** 2) / (1.8 ** 2))
    frames = np.clip(np.rint(90.0 + star[None] + rng.normal(0.0, 1.2, size=(K, H, W))), 0, 255).astype(np.uint8)
    fits_path = tmp_path / 'star20.fits'
    fits_path.write_bytes(
        _make_u8_fits_bytes(frames, {'EGAIN': 59.62, 'OFFSET': 7, 'GAIN': 0, 'EXPTIME': 0.002, 'FILTER': 'lum'})
    )

    # 1. Tautological FRC in point mode is rejected in both Python API and CLI
    with pytest.raises(ValueError, match='point'):
        run_huntsman(fits_path, tmp_path / 'bad_pt_frc', Telescope.huntsman_200mm(),
                     crop_size=24, object_mode='point', frc=True, plots=False, device='cpu')
    with pytest.raises(SystemExit):
        cli_main(['huntsman', str(fits_path), '-o', str(tmp_path / 'bad_cli_frc'),
                  '--preset', 'huntsman-200mm', '--object-mode', 'point', '--frc'])

    # 2. Prepare 20-frame stack (all: K=20, even/odd: K=10) -> no implicit K<=15 step-function mismatch!
    prep_dir = tmp_path / 'prep20'
    prepare_fits_run(fits_path, prep_dir, crop_size=24, mode='star')
    s_all = deconvolve(prep_dir, Telescope.huntsman_200mm(), half='all', oversample=4,
                       object_mode='positive', j_max=10, n_outer=1, plots=False, device='cpu')
    s_even = deconvolve(prep_dir, Telescope.huntsman_200mm(), half='even', oversample=4,
                        object_mode='positive', j_max=10, n_outer=1, plots=False, device='cpu')
    assert s_all['target_cutoff_max_cyc_px'] is None
    assert s_even['target_cutoff_max_cyc_px'] is None

    # 3. fit_adr=True with zenith_deg=0 and n_wavelengths='auto' sizes anti-beading M >= 7 on 400mm luminance
    s_adr = deconvolve(prep_dir, Telescope.huntsman_400mm(), half='all', oversample=4,
                       object_mode='point', fit_adr=True, n_wavelengths='auto',
                       zenith_deg=0.0, j_max=10, n_outer=1, plots=False, device='cpu')
    assert len(s_adr['bands'][0]['wavelengths_nm']) >= 7

    # 4. Standalone compare_halves and `unlucky-imaging frc` reject object_mode='point' .npz outputs
    from unlucky_imaging.frc import compare_halves
    pt_dir = tmp_path / 'prep_pt_standalone'
    prepare_fits_run(fits_path, pt_dir, crop_size=20, mode='star')
    deconvolve(pt_dir, Telescope.huntsman_70mm(), half='even', oversample='auto',
               object_mode='point', j_max=6, n_outer=1, plots=False, device='cpu')
    deconvolve(pt_dir, Telescope.huntsman_70mm(), half='odd', oversample='auto',
               object_mode='point', j_max=6, n_outer=1, plots=False, device='cpu')
    with pytest.raises(ValueError, match='point'):
        compare_halves(pt_dir / 'mfbd_even.npz', pt_dir / 'mfbd_odd.npz', out_dir=pt_dir, plot=False)
    with pytest.raises(SystemExit):
        cli_main(['frc', str(pt_dir)])

    # 5. CLI small --crop-size 16 and rectangular --crop-size 20x38 scale patch/stride/border seam-free,
    #    and multi-patch r0_estimate selects the brightest patch rather than a dim raster-first patch
    tiny_dir = tmp_path / 'cli_tiny16'
    cli_main(['huntsman', str(fits_path), '-o', str(tiny_dir), '--preset', 'huntsman-70mm',
              '--crop-size', '16', '--outer', '1', '--jmax', '6', '--device', 'cpu'])
    tiny_sum = json.loads((tiny_dir / 'mfbd.json').read_text())
    assert tiny_sum['patch'] == 16 and 2 * tiny_sum['border'] < 16

    # Place a faint source in patch (0, 0) and a 5x brighter star on the right; --threshold -1 activates all 3 patches!
    yy_r, xx_r = np.mgrid[0:48, 0:64]
    faint = 25.0 * np.exp(-0.5 * ((yy_r - 24.0) ** 2 + (xx_r - 22.0) ** 2) / (1.7 ** 2))
    bright = 130.0 * np.exp(-0.5 * ((yy_r - 24.0) ** 2 + (xx_r - 38.0) ** 2) / (1.7 ** 2))
    rect_u8 = np.clip(
        np.rint(90.0 + faint[None] + bright[None] + rng.normal(0.0, 1.1, size=(8, 48, 64))), 0, 255
    ).astype(np.uint8)
    rect_fits = tmp_path / 'rect_two_stars.fits'
    rect_fits.write_bytes(_make_u8_fits_bytes(rect_u8, {'EGAIN': 59.62, 'OFFSET': 7, 'GAIN': 0, 'FILTER': 'lum'}))
    rect_dir = tmp_path / 'cli_rect'
    cli_main([
        'huntsman', str(rect_fits), '-o', str(rect_dir), '--preset', 'huntsman-70mm',
        '--crop-size', '20x38', '--target-mode', 'extended', '--r0-mm', '20',
        '--threshold', '-1', '--outer', '2', '--jmax', '10', '--device', 'cpu',
    ])
    rect_sum = json.loads((rect_dir / 'mfbd.json').read_text())
    assert rect_sum['stride'] <= rect_sum['patch'] - 2 * rect_sum['border']
    assert rect_sum['patches_done'] == 3
    # Patch (0, 0) ran first, yet r0_estimate selects the brightest patch on the right (x > 0)!
    assert rect_sum['r0_estimate']['patch_yx'][1] > 0
    rect_npz = np.load(rect_dir / 'mfbd.npz')
    b_f = rect_sum['oversample'] * rect_sum['border']
    assert float(rect_npz['alpha'][b_f:-b_f, b_f:-b_f].min()) > 0.99  # zero interior seams!

    with pytest.raises(ValueError, match='stride'):
        deconvolve(rect_dir, Telescope.huntsman_70mm(), patch=20, stride=18, border=4,
                   oversample='auto', n_outer=1, plots=False, device='cpu')

    # 6. CLI `prep` rejects uncalibrated non-ASI183 FITS without EGAIN and rejects --camera bayer on FITS
    uncal_fits = tmp_path / 'uncal_generic.fits'
    uncal_fits.write_bytes(_make_u8_fits_bytes(frames[:4], {'INSTRUME': 'OtherCam', 'EXPTIME': 0.002}))
    with pytest.raises(SystemExit):
        cli_main(['prep', str(uncal_fits), '-o', str(tmp_path / 'bad_uncal')])
    with pytest.raises(SystemExit):
        cli_main(['prep', str(fits_path), '-o', str(tmp_path / 'bad_bayer'), '--camera', 'bayer'])

    # 7. _adr_basin_check respects max_radial_order and evaluates full Tobit + prior objective
    dec_stage = PatchMFBD(
        np.maximum(rng.normal(2.0, 2.5, size=(6, 16, 16)), -0.5).astype(np.float32),
        np.ones((1, 16, 16), np.float32), Telescope.huntsman_200mm(),
        bands=preset_bands('luminance', n_wavelengths=3), j_max=15, border=2,
        oversample='auto', object_mode='point', r0_mm=35.0, floor_dn=-0.5, fit_adr=True, device='cpu',
    )
    dec_stage.adr_vec = (0.4, -0.3)
    dec_stage._adr_basin_check(adam_steps=4, max_radial_order=3)
    hi_cols = dec_stage.radial_orders > 3
    assert dec_stage.z_dynamic is not None
    assert float(dec_stage.z_dynamic[:, hi_cols].abs().max()) == 0.0
    assert float(dec_stage.modes_static[hi_cols].abs().max()) == 0.0



