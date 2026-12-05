"""Tests for broadband passbands, Stieltjes wavenumber quadrature, polychromatic OTFs, and ADR."""
import json
import math

import numpy as np
import pytest
from scipy import integrate, special
import torch

from unlucky_imaging.align import align_channels, measure_shift, shift_image
from unlucky_imaging.bandpass import (
    ARCSEC,
    SpectralBand,
    adr_shifts_arcsec,
    auto_n_wavelengths,
    blackbody_photon_sed,
    canon_l_transmission,
    ciddor_refractivity,
    imx183_mono_qe,
    preset_bands,
    resolve_bandpass,
    starvis_bayer_rgb,
    stieltjes_wavenumber_quadrature,
)
from unlucky_imaging.cfa import bilinear_demosaic, channel_masks
from unlucky_imaging.cli import main as cli_main
from unlucky_imaging.deconvolve import deconvolve, estimate_bayer_adr_vector
from unlucky_imaging.optics import Telescope, ideal_otf, noll_to_nm, polychromatic_ideal_otf, zernike
from unlucky_imaging.prep import prepare
from unlucky_imaging.solver import PatchMFBD, estimate_shifts
from unlucky_imaging.synthetic import make_video, write_ser

TEL = Telescope(235.0, 85.0, 0.1665)


# ---------------------------------------------------------------------------
# 1. Stieltjes-Golub-Welsch Quadrature Moment Exactness & Passband Presets
# ---------------------------------------------------------------------------
def _trapezoid_moments_check(lam, curve, m_nodes):
    nodes, weights = stieltjes_wavenumber_quadrature(lam, curve, m_nodes)
    assert nodes.shape == weights.shape == (m_nodes,)
    assert np.all(np.diff(nodes) > 0)
    assert np.all(weights > 0)
    assert float(np.sum(weights)) == pytest.approx(1.0, abs=1e-15)

    # Exact trapezoidal reference probability measure
    dl = np.empty_like(lam)
    dl[0] = 0.5 * (lam[1] - lam[0])
    dl[-1] = 0.5 * (lam[-1] - lam[-2])
    dl[1:-1] = 0.5 * (lam[2:] - lam[:-2])
    pmf = np.maximum(curve, 0.0) * dl
    pmf /= np.sum(pmf)

    for deg in range(2 * m_nodes):
        m_exact = float(np.sum(pmf * ((550.0 / lam) ** deg)))
        m_quad = float(np.sum(weights * ((550.0 / nodes) ** deg)))
        rel_err = abs(m_quad - m_exact) / abs(m_exact)
        assert rel_err < 1e-13, f'moment degree {deg} relative error {rel_err:.2e} >= 1e-13'


@pytest.mark.parametrize('m_nodes', [1, 3, 5, 7])
def test_stieltjes_quadrature_wavenumber_moments_exact(m_nodes):
    lam = np.linspace(380.0, 900.0, 1041)
    qe = imx183_mono_qe(lam) * canon_l_transmission(lam)
    # (a) Sharp-edged Sloan r' x Antares M-supergiant SED
    sloan_r = 0.25 * (1 + np.tanh((lam - 562.0) / 3.0)) * (1 - np.tanh((lam - 695.0) / 3.0))
    w_sloan = sloan_r * qe * blackbody_photon_sed(lam, 'antares')
    _trapezoid_moments_check(lam, w_sloan, m_nodes)

    # (b) Skewed Sony Starvis Bayer Green + secondary red bump
    _, bayer_g, _ = starvis_bayer_rgb(lam, uvir_cut=True)
    _trapezoid_moments_check(lam, bayer_g * blackbody_photon_sed(lam, 'solar'), m_nodes)

    # (c) Wide 400-690 nm UV/IR-cut Luminance (53% fractional bandwidth)
    lum = 0.25 * (1 + np.tanh((lam - 400.0) / 4.5)) * (1 - np.tanh((lam - 690.0) / 4.5)) * qe
    _trapezoid_moments_check(lam, lum * blackbody_photon_sed(lam, 'achernar'), m_nodes)


def test_stieltjes_quadrature_matches_continuous_scipy_quad():
    # Smooth compactly supported curve on [420, 720] nm -> compare against scipy.integrate.quad
    def w_fn(x):
        t = (x - 420.0) / 300.0
        return (t ** 3) * ((1.0 - t) ** 4) * (1.0 + 0.4 * math.sin(5.0 * t))

    lam = np.linspace(420.0, 720.0, 6001)
    w_arr = np.array([w_fn(x) for x in lam])
    nodes, weights = stieltjes_wavenumber_quadrature(lam, w_arr, 5)
    norm, _ = integrate.quad(w_fn, 420.0, 720.0, epsabs=1e-14, epsrel=1e-13)
    for deg in range(10):
        num, _ = integrate.quad(lambda x: w_fn(x) * ((550.0 / x) ** deg), 420.0, 720.0,
                                epsabs=1e-14, epsrel=1e-13)
        m_cont = num / norm
        m_quad = float(np.sum(weights * ((550.0 / nodes) ** deg)))
        assert abs(m_quad - m_cont) / abs(m_cont) < 1e-13


def test_m1_degenerates_to_harmonic_centroid():
    lam = np.linspace(450.0, 700.0, 501)
    w = np.exp(-0.5 * ((lam - 580.0) / 35.0) ** 2)
    nodes, weights = stieltjes_wavenumber_quadrature(lam, w, 1)
    assert weights == pytest.approx([1.0], abs=1e-15)
    b = SpectralBand.from_throughput(lam, w, n_wavelengths=1, name='g1')
    assert len(b.wavelengths_nm) == 1
    assert b.effective_wavelength_nm == pytest.approx(nodes[0], rel=1e-15)


def test_preset_bands_and_auto_node_counts():
    r_b, g_b, b_b = preset_bands('bayer_starvis')
    assert (len(r_b.wavelengths_nm), len(g_b.wavelengths_nm), len(b_b.wavelengths_nm)) == (5, 5, 5)
    assert r_b.effective_wavelength_nm > g_b.effective_wavelength_nm > b_b.effective_wavelength_nm

    assert len(preset_bands('halpha').wavelengths_nm) == 1
    assert len(preset_bands('sii').wavelengths_nm) == 1
    assert len(preset_bands('sloan_r').wavelengths_nm) == 5
    assert len(preset_bands('sloan_i').wavelengths_nm) == 5
    assert len(preset_bands('zwo_g').wavelengths_nm) == 5
    assert preset_bands('green') == preset_bands('zwo_g')
    assert len(preset_bands('zwo_r').wavelengths_nm) == 5
    assert len(preset_bands('zwo_b').wavelengths_nm) == 5
    assert len(preset_bands('ir685').wavelengths_nm) == 5
    assert len(preset_bands('sloan_g').wavelengths_nm) == 7
    assert len(preset_bands('luminance').wavelengths_nm) == 9

    # High zenith angle on a broadband blue filter strictly escalates node count via ADR guard
    g_zenith = preset_bands('sloan_g', aperture_mm=235.0, zenith_deg=0.0)
    g_low = preset_bands('sloan_g', aperture_mm=235.0, zenith_deg=68.0)
    assert len(g_low.wavelengths_nm) > len(g_zenith.wavelengths_nm)

    # Wide luminance band at z = 70 deg on 235 mm escalates beyond 11 up to <= 31
    lum_low = preset_bands('luminance', aperture_mm=235.0, zenith_deg=70.0)
    assert 11 < len(lum_low.wavelengths_nm) <= 31

    # Extreme dispersion emits RuntimeWarning and clamps at 31
    with pytest.warns(RuntimeWarning, match='31'):
        lum_extreme = preset_bands('luminance', aperture_mm=500.0, zenith_deg=85.0)
    assert len(lum_extreme.wavelengths_nm) == 31


def test_from_file_csv_and_sed(tmp_path):
    csv_path = tmp_path / 'custom_filter.csv'
    lam = np.linspace(500.0, 620.0, 241)
    thr = 0.9 * np.exp(-0.5 * ((lam - 560.0) / 22.0) ** 2)
    lines = ['# synthetic filter curve', 'wavelength_nm,throughput']
    lines += [f'{l:.16e}, {t:.16e}' for l, t in zip(lam, thr)]
    csv_path.write_text('\n'.join(lines))

    b_file = SpectralBand.from_file(csv_path, n_wavelengths=5)
    b_ref = SpectralBand.from_throughput(lam, thr, n_wavelengths=5, name='custom_filter')
    np.testing.assert_allclose(b_file.wavelengths_nm, b_ref.wavelengths_nm, rtol=1e-13)
    np.testing.assert_allclose(b_file.weights, b_ref.weights, rtol=1e-13)

    b_blue = SpectralBand.from_file(csv_path, n_wavelengths=5, sed='achernar')
    b_red = SpectralBand.from_file(csv_path, n_wavelengths=5, sed='antares')
    assert b_blue.effective_wavelength_nm < b_red.effective_wavelength_nm


def test_ciddor_refractivity_physics():
    # Blue light refracts more strongly than green and red; scales linearly with P / T
    n_b = ciddor_refractivity(450.0)
    n_g = ciddor_refractivity(530.0)
    n_r = ciddor_refractivity(650.0)
    assert n_b > n_g > n_r > 2.5e-4
    # Standard dry air at 15 C, 1013.25 hPa at 550 nm is ~2.779e-4
    assert ciddor_refractivity(550.0, pressure_hpa=1013.25, temp_c=15.0) == pytest.approx(2.7785e-4, rel=2e-3)
    assert ciddor_refractivity(550.0, pressure_hpa=506.625, temp_c=15.0) == pytest.approx(
        0.5 * ciddor_refractivity(550.0, pressure_hpa=1013.25, temp_c=15.0), rel=1e-14
    )
    band = preset_bands('sloan_r')
    shifts = adr_shifts_arcsec(band, zenith_deg=50.0)
    assert shifts[0] > 0.0 and shifts[-1] < 0.0  # blue node shifts + (toward zenith), red node shifts -


# ---------------------------------------------------------------------------
# 2. M = 1 Upstream Bit-Parity & Blue-Edge Cutoff Validation
# ---------------------------------------------------------------------------
def _single_wavelength_reference_patch_mfbd(frames, masks, telescope, wavelengths_nm, modes, shifts):
    """Standalone single-wavelength (M = 1) forward propagation reference with corrected (cover > 0)
    pupil rim phase support, verifying bit-for-bit parity of SpectralBand.monochromatic."""
    data = torch.as_tensor(np.asarray(frames, np.float32), dtype=torch.float32)
    K, N, _ = data.shape
    masks_t = torch.as_tensor(np.asarray(masks, np.float32), dtype=torch.float32)
    C = masks_t.shape[0]
    wl = np.asarray(wavelengths_nm, dtype=float).ravel()
    cut = [telescope.cutoff(lam) for lam in wl]

    interior = torch.zeros(N, N)
    interior[8:N - 8, 8:N - 8] = 1.0
    mean = data.mean(0)
    var0 = 0.655 * torch.clamp(mean, min=0.0)[None] + 1.2
    W = masks_t * interior / var0
    n_obs = float((masks_t * interior).sum()) * K

    f = torch.fft.fftfreq(N)
    fy, fx = f[:, None].expand(N, N), f[None, :].expand(N, N)
    fr = torch.sqrt(fy ** 2 + fx ** 2)
    target_otf = torch.stack([ideal_otf(fr / c) for c in cut])

    u = torch.fft.fftfreq(N) * N
    uy, ux = u[:, None].expand(N, N), u[None, :].expand(N, N)
    eps = telescope.obstruction_mm / telescope.aperture_mm
    js = list(range(4, 16))
    sub = (torch.arange(4) + 0.5) / 4 - 0.5
    pupils, bases = [], []
    for c in range(C):
        rc = 0.5 * cut[c] * N
        cover = torch.zeros(N, N)
        for sy in sub:
            for sx in sub:
                r = torch.sqrt((uy + sy) ** 2 + (ux + sx) ** 2) / rc
                cover += ((r <= 1.0) & (r >= eps)).float()
        pupils.append(cover / 16.0)
        r = torch.sqrt(uy ** 2 + ux ** 2) / rc
        th = torch.atan2(uy, ux)
        inside = (cover > 0).float()
        bases.append(torch.stack([zernike(j, torch.clamp(r, max=1.0), th) * inside for j in js]))
    pupil = torch.stack(pupils)
    basis = torch.stack(bases)
    lam_ref = float(np.median(wl))
    phase_scale = torch.tensor(lam_ref / wl, dtype=torch.float32)

    phase = torch.einsum('kj,cjxy->kcxy', modes, basis) * phase_scale[None, :, None, None]
    field = pupil[None] * torch.exp(1j * phase)
    psf = torch.fft.ifft2(field).abs() ** 2
    psf = psf / psf.sum(dim=(-2, -1), keepdim=True)
    ramp = torch.exp(-2j * math.pi * (fy[None] * shifts[:, 0, None, None] + fx[None] * shifts[:, 1, None, None]))
    otf = torch.fft.fft2(psf) * ramp[:, None]
    return otf, target_otf, W, n_obs


@pytest.mark.parametrize('camera,wl', [('mono', (550.0,)), ('bayer', (650.0, 530.0, 460.0))])
def test_m1_bit_parity_with_upstream_patch_mfbd(camera, wl):
    rng = np.random.default_rng(7)
    K, N = 6, 32
    C = len(wl)
    frames = rng.uniform(5.0, 120.0, size=(K, N, N)).astype(np.float32)
    masks = np.ones((1, N, N), np.float32) if C == 1 else channel_masks('RGGB', (N, N))
    modes = torch.tensor(rng.normal(0.15, 0.35, size=(K, 12)), dtype=torch.float32)
    shifts = torch.tensor(rng.normal(-0.2, 0.8, size=(K, 2)), dtype=torch.float32)

    dec = PatchMFBD(frames, masks, TEL, wl, gain=0.655, read_variance=1.2, device='cpu')
    dec.modes = modes.clone()
    dec.shifts = shifts.clone()

    otf_ref, totf_ref, W_ref, n_obs_ref = _single_wavelength_reference_patch_mfbd(
        frames, masks, TEL, wl, modes, shifts
    )
    otf_new = dec.otf(modes, shifts)

    assert torch.allclose(otf_new, otf_ref, atol=1e-7, rtol=1e-7)
    assert torch.allclose(dec.target_otf, totf_ref, atol=1e-7, rtol=1e-7)
    target_ref = torch.fft.ifft2(torch.fft.fft2(dec.obj) * totf_ref).real
    assert torch.allclose(dec.target_image(), target_ref, atol=1e-7, rtol=1e-7)

    model_ref = torch.fft.ifft2(otf_ref * torch.fft.fft2(dec.obj)[None]).real
    chi2_ref = float((W_ref[None] * (model_ref - torch.tensor(frames)[:, None]) ** 2).sum()) / n_obs_ref
    assert dec.chi2() == pytest.approx(chi2_ref, rel=1e-6, abs=1e-7)


def test_pupil_rim_phase_matches_soummer_mft_reference():
    """Verify (cover > 0) rim phase matches a 256x256 Soummer et al. (2007) MFT reference (< 3% L2)
    at N = 32, D / r0 = 5, whereas the old binary (r <= 1.0) phase mask exceeds 9% L2 error."""
    N = 32
    n_pup = 256
    cutoff = 0.40  # rc = 6.4 px on N = 32
    tel_mft = Telescope(200.0, 0.0, cutoff * (550e-9 / 0.2) / ARCSEC)
    js = list(range(4, 16))

    fac_noll = (
        ((24.0 / 5.0) * special.gamma(6.0 / 5.0)) ** (5.0 / 6.0)
        * (special.gamma(11.0 / 6.0) ** 2)
        * special.gamma(14.0 / 3.0)
        / (2.0 * (math.pi ** 2) * (special.gamma(17.0 / 6.0) ** 2))
    )
    var_d5 = np.array([
        (5.0 ** (5.0 / 3.0)) * fac_noll * (noll_to_nm(j)[0] + 1)
        * special.gamma(noll_to_nm(j)[0] - 5.0 / 6.0) / special.gamma(noll_to_nm(j)[0] + 23.0 / 6.0)
        for j in js
    ])
    rng = np.random.default_rng(123)
    draws = torch.tensor(rng.normal(0.0, np.sqrt(var_d5), size=(12, len(js))), dtype=torch.float64)
    shifts0 = torch.zeros((12, 2), dtype=torch.float64)

    dec = PatchMFBD(np.zeros((12, N, N), np.float32), np.ones((1, N, N), np.float32),
                    tel_mft, (550.0,), device='cpu')
    psfs_fixed = torch.fft.ifft2(dec.otf(draws, shifts0)[:, 0]).real

    # Buggy binary (r <= 1.0) phase mask with identical 4x4 anti-aliased pupil amplitude
    uy, ux, _, _, pup, _, _, _, _ = dec._build_optics_tensors(torch.float64, torch.device('cpu'))
    rc = 0.5 * tel_mft.cutoff(550.0) * N
    r_g = torch.hypot(uy, ux) / rc
    th_g = torch.atan2(uy, ux)
    bas_buggy = torch.stack([zernike(j, torch.clamp(r_g, max=1.0), th_g) * (r_g <= 1.0).to(torch.float64) for j in js])
    psfs_buggy = torch.fft.ifft2(pup[0, 0][None] * torch.exp(1j * torch.einsum('kj,jxy->kxy', draws, bas_buggy))).abs() ** 2
    psfs_buggy = psfs_buggy / psfs_buggy.sum(dim=(-2, -1), keepdim=True)

    # 256x256 Soummer et al. (2007) Matrix Fourier Transform reference
    xi = -1.0 + 2.0 * (torch.arange(n_pup, dtype=torch.float64) + 0.5) / n_pup
    eta_y, eta_x = xi[:, None].expand(n_pup, n_pup), xi[None, :].expand(n_pup, n_pup)
    r_p = torch.hypot(eta_y, eta_x)
    th_p = torch.atan2(eta_y, eta_x)
    pup_mft = (r_p <= 1.0).to(torch.float64)
    bas_mft = torch.stack([zernike(j, torch.clamp(r_p, max=1.0), th_p) * pup_mft for j in js])
    y_idx = torch.fft.fftfreq(N, dtype=torch.float64) * N
    my = torch.exp(1j * math.pi * cutoff * y_idx[:, None] * xi[None, :])
    mx = torch.exp(1j * math.pi * cutoff * xi[:, None] * y_idx[None, :])

    errs_fixed, errs_buggy = [], []
    for k in range(12):
        field_mft = pup_mft * torch.exp(1j * torch.einsum('j,jxy->xy', draws[k], bas_mft))
        psf_mft = (my @ field_mft @ mx).abs() ** 2
        psf_mft = psf_mft / psf_mft.sum()
        errs_fixed.append(float(torch.linalg.norm(psfs_fixed[k] - psf_mft) / torch.linalg.norm(psf_mft)))
        errs_buggy.append(float(torch.linalg.norm(psfs_buggy[k] - psf_mft) / torch.linalg.norm(psf_mft)))

    assert float(np.mean(errs_fixed)) < 0.03
    assert float(np.mean(errs_buggy)) > 0.09


def test_blue_edge_min_wavelength_cutoff_validation():
    # Effective wavelength 600 nm has cutoff < 1.0, but blue node at 410 nm has cutoff > 1.0!
    band = SpectralBand('wide', wavelengths_nm=(410.0, 620.0, 780.0), weights=(0.2, 0.5, 0.3))
    # Choose pixel scale so D/600nm * scale < 1.0 while D/410nm * scale > 1.0
    tel_edge = Telescope(200.0, 0.0, 0.50)  # cutoff(615 nm) ~ 0.79 < 1, cutoff(410 nm) ~ 1.18 >= 1
    c_eff, c_max = tel_edge.band_cutoff(band)
    assert c_eff < 1.0 and c_max > 1.0
    with pytest.raises(ValueError, match='cutoff'):
        PatchMFBD(np.zeros((2, 32, 32)), np.ones((1, 32, 32)), tel_edge, bands=band, device='cpu')


# ---------------------------------------------------------------------------
# 3. Exact Pupil-Tilt vs Focal-Ramp ADR Identity & Autograd Gradcheck (float64)
# ---------------------------------------------------------------------------
def test_pupil_tilt_adr_matches_focal_ramp_to_machine_precision():
    rng = np.random.default_rng(11)
    K, N = 3, 48
    bands = preset_bands('bayer_starvis', n_wavelengths=5)
    masks = channel_masks('RGGB', (N, N))
    frames = rng.uniform(10.0, 100.0, size=(K, N, N)).astype(np.float32)
    adr_vec = (0.62, -0.44)  # generic off-axis dispersion vector

    dec_adr = PatchMFBD(frames, masks, TEL, bands=bands, adr_vec=adr_vec, device='cpu')
    assert max(dec_adr.cutoff_max) < 0.5  # strictly unaliased grid

    modes64 = torch.tensor(rng.normal(0.12, 0.42, size=(K, len(dec_adr.js))), dtype=torch.float64)
    shifts64 = torch.tensor(rng.normal(-0.25, 0.55, size=(K, 2)), dtype=torch.float64)

    # Method A: PatchMFBD single-forward-FFT with pupil-embedded ADR phase tilt
    h_pupil = dec_adr.otf(modes64, shifts64)

    # Method B: Explicit M separate forward FFTs with focal-plane Fourier shift ramps
    _, _, fy, fx, pupil, basis, w_mat, p_scale, dn_mat = dec_adr._build_optics_tensors(
        torch.float64, torch.device('cpu')
    )
    h_focal = torch.zeros_like(h_pupil)
    for q in range(dec_adr.M):
        w_q = w_mat[:, q]
        phase_wf = torch.einsum('kj,cjxy->kcxy', modes64, basis[:, q]) * p_scale[:, q][None, :, None, None]
        field_q = pupil[:, q][None] * torch.exp(1j * phase_wf)
        psf_q = torch.fft.ifft2(field_q).abs() ** 2
        psf_q = psf_q / psf_q.sum(dim=(-2, -1), keepdim=True)
        dy_q = dn_mat[:, q] * adr_vec[0]
        dx_q = dn_mat[:, q] * adr_vec[1]
        ramp_adr = torch.exp(-2j * math.pi * (fy[None, :, :] * dy_q[:, None, None]
                                              + fx[None, :, :] * dx_q[:, None, None]))
        h_focal = h_focal + w_q[None, :, None, None] * torch.fft.fft2(psf_q) * ramp_adr[None]

    ramp_shift = torch.exp(-2j * math.pi * (fy[None] * shifts64[:, 0, None, None]
                                            + fx[None] * shifts64[:, 1, None, None]))
    h_focal = h_focal * ramp_shift[:, None]

    rel_diff = float(torch.linalg.norm(h_pupil - h_focal) / torch.linalg.norm(h_focal))
    assert rel_diff < 1e-13


def test_adr_sign_bends_blue_toward_zenith_in_otf_and_synthetic():
    # Zenith pointing along (+0.8, -0.6) in (row y, col x): blue must shift in (+0.8, -0.6) direction!
    N = 64
    psi_deg = -36.86989765  # cos(psi) = +0.8, sin(psi) = -0.6
    zenith_deg = 55.0
    tan_z = math.tan(math.radians(zenith_deg))
    adr_vec = (tan_z * math.cos(math.radians(psi_deg)), tan_z * math.sin(math.radians(psi_deg)))

    # 1) Check intra-band blue vs red PSF centroid shift directly inside PatchMFBD.otf()
    two_node = SpectralBand('two', wavelengths_nm=(430.0, 650.0), weights=(0.5, 0.5))
    dec_blue = PatchMFBD(np.zeros((1, N, N), np.float32), np.ones((1, N, N), np.float32),
                         TEL, bands=two_node, adr_vec=adr_vec, device='cpu')
    # Isolate blue node (q=0, 430 nm) vs red node (q=1, 650 nm) inside dec.otf()
    dec_blue._band_weights_np[:] = [[1.0, 0.0]]
    dec_blue._dtype_cache.clear()
    dec_red = PatchMFBD(np.zeros((1, N, N), np.float32), np.ones((1, N, N), np.float32),
                        TEL, bands=two_node, adr_vec=adr_vec, device='cpu')
    dec_red._band_weights_np[:] = [[0.0, 1.0]]
    dec_red._dtype_cache.clear()

    imp = torch.zeros((1, N, N), dtype=torch.float64)
    imp[0, N // 2, N // 2] = 100.0
    m0 = torch.zeros((1, len(dec_blue.js)), dtype=torch.float64)
    s0 = torch.zeros((1, 2), dtype=torch.float64)
    img_blue = torch.fft.ifft2(dec_blue.otf(m0, s0)[0, 0] * torch.fft.fft2(imp[0])).real.numpy()
    img_red = torch.fft.ifft2(dec_red.otf(m0, s0)[0, 0] * torch.fft.fft2(imp[0])).real.numpy()
    yy, xx = np.mgrid[:N, :N] - N // 2
    win = np.hypot(yy, xx) <= 20.0
    cen_blue = np.array([np.sum(yy[win] * img_blue[win]), np.sum(xx[win] * img_blue[win])]) / np.sum(img_blue[win])
    cen_red = np.array([np.sum(yy[win] * img_red[win]), np.sum(xx[win] * img_red[win])]) / np.sum(img_red[win])
    expected_blue = float(dec_blue._delta_n_rad_to_px_np[0, 0]) * np.asarray(adr_vec)
    expected_red = float(dec_red._delta_n_rad_to_px_np[0, 1]) * np.asarray(adr_vec)
    # Blue node must shift along +adr_vec (toward zenith); red node along -adr_vec!
    assert float(np.dot(cen_blue, adr_vec)) > 0.0
    assert float(np.dot(cen_red, adr_vec)) < 0.0
    np.testing.assert_allclose(cen_blue, expected_blue, rtol=0.02, atol=0.02)
    np.testing.assert_allclose(cen_red, expected_red, rtol=0.02, atol=0.02)

    # 2) Check synthetic.make_video inter-channel (B - G, R - G) shifts & estimate_bayer_adr_vector!
    vid = make_video('bayer', n_frames=8, size=64, telescope=TEL, bands='bayer_starvis',
                     r0_cm=1e4, sub_exposures=1, jitter_px=0.0, read_noise_e=0.1,
                     peak_electrons=5000.0, bit_depth=16, zenith_deg=zenith_deg,
                     dispersion_deg=psi_deg, n_truth_wavelengths=9, seed=3)
    mean_mosaic = vid['frames'].astype(np.float32).mean(0) - vid['sky_dn']
    fill = bilinear_demosaic(mean_mosaic, 'RGGB').numpy()
    _, ch_shifts = align_channels(fill, ref=1)
    # Blue channel (index 2) must shift along +adr_vec; Red channel (index 0) along -adr_vec!
    assert np.dot(ch_shifts[2], adr_vec) > 0.0
    assert np.dot(ch_shifts[0], adr_vec) < 0.0
    kappa_hat = estimate_bayer_adr_vector(fill, preset_bands('bayer_starvis'), TEL.pixel_scale_arcsec)
    assert kappa_hat is not None
    np.testing.assert_allclose(kappa_hat, adr_vec, rtol=0.06, atol=0.05)


def test_polychromatic_adr_otf_gradcheck_float64():
    rng = np.random.default_rng(23)
    K, N = 2, 24
    bands = preset_bands('bayer_starvis', n_wavelengths=5)
    masks = channel_masks('RGGB', (N, N))
    frames = rng.uniform(5.0, 80.0, size=(K, N, N)).astype(np.float32)
    dec = PatchMFBD(frames, masks, TEL, bands=bands, j_max=8, border=4,
                    adr_vec=(0.47, -0.39), device='cpu')

    modes64 = torch.tensor(rng.normal(0.15, 0.35, size=(K, len(dec.js))),
                           dtype=torch.float64, requires_grad=True)
    shifts64 = torch.tensor([[0.31, -0.44], [-0.27, 0.52]],
                            dtype=torch.float64, requires_grad=True)
    obj_ft64 = torch.fft.fft2(torch.tensor(rng.uniform(1.0, 40.0, size=(3, N, N)), dtype=torch.float64))
    data64 = torch.tensor(rng.uniform(0.5, 35.0, size=(K, 3, N, N)), dtype=torch.float64)
    w64 = torch.tensor(rng.uniform(0.3, 1.9, size=(3, N, N)), dtype=torch.float64)

    def scalar_loss(m, s):
        h = dec.otf(m, s)
        pred = torch.fft.ifft2(h * obj_ft64[None]).real
        return 0.5 * (w64[None] * (pred - data64) ** 2).mean()

    assert torch.autograd.gradcheck(scalar_loss, (modes64, shifts64), eps=1e-6, atol=1e-8, rtol=1e-6)

    # Confirm dropping phase_scale = lam_ref / lam_q changes the gradient substantially
    loss_exact = scalar_loss(modes64, shifts64)
    g_modes_exact = torch.autograd.grad(loss_exact, modes64)[0]
    dec_wrong = PatchMFBD(frames, masks, TEL, bands=bands, j_max=8, border=4,
                          adr_vec=(0.47, -0.39), device='cpu')
    dec_wrong._phase_scale_np[:] = 1.0
    dec_wrong._dtype_cache.clear()
    pred_wrong = torch.fft.ifft2(dec_wrong.otf(modes64, shifts64) * obj_ft64[None]).real
    loss_wrong = 0.5 * (w64[None] * (pred_wrong - data64) ** 2).mean()
    g_modes_wrong = torch.autograd.grad(loss_wrong, modes64)[0]
    assert float(torch.linalg.norm(g_modes_exact - g_modes_wrong) / torch.linalg.norm(g_modes_exact)) > 0.02


def test_heterogeneous_band_node_counts_no_nan_and_gradcheck():
    # Regression test: at high zenith angle (z = 65 deg), auto M_c produces heterogeneous
    # node counts across R, G, B (e.g. M = [5, 11, 11]); inactive q >= M_c slots must never
    # trigger 0 / 0 = NaN in forward otf(), solve_object(), fit_wavefronts(), or float64 gradcheck.
    rng = np.random.default_rng(41)
    bands_het = preset_bands('bayer_starvis', n_wavelengths='auto', aperture_mm=235.0, zenith_deg=65.0)
    lengths = [len(b.wavelengths_nm) for b in bands_het]
    assert min(lengths) < max(lengths)  # genuinely heterogeneous M_c < self.M

    K, N = 2, 24
    masks = channel_masks('RGGB', (N, N))
    frames = rng.uniform(8.0, 90.0, size=(K, N, N)).astype(np.float32)
    dec = PatchMFBD(frames, masks, TEL, bands=bands_het, j_max=7, border=4,
                    adr_vec=(1.55, -0.85), device='cpu')

    h32 = dec.otf(dec.modes, dec.shifts)
    assert torch.isfinite(h32).all()
    dec.solve_object(n_iter=4)
    assert torch.isfinite(dec.obj).all()
    loss_val = dec.fit_wavefronts(n_steps=2, fit_modes=True)
    assert math.isfinite(loss_val)
    assert torch.isfinite(dec.modes).all() and torch.isfinite(dec.shifts).all()

    modes64 = torch.tensor(rng.normal(0.1, 0.3, size=(K, len(dec.js))),
                           dtype=torch.float64, requires_grad=True)
    shifts64 = torch.tensor([[0.22, -0.35], [-0.18, 0.41]],
                            dtype=torch.float64, requires_grad=True)
    obj_ft64 = torch.fft.fft2(torch.tensor(rng.uniform(1.0, 30.0, size=(3, N, N)), dtype=torch.float64))
    data64 = torch.tensor(rng.uniform(0.5, 25.0, size=(K, 3, N, N)), dtype=torch.float64)

    def het_loss(m, s):
        pred = torch.fft.ifft2(dec.otf(m, s) * obj_ft64[None]).real
        return 0.5 * ((pred - data64) ** 2).mean()

    assert torch.autograd.gradcheck(het_loss, (modes64, shifts64), eps=1e-6, atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize('bad_z', [-5.0, -0.01, 89.0, 90.0, 120.0, float('nan'), float('inf')])
def test_zenith_angle_bounds_validation(bad_z):
    lam = np.linspace(500.0, 650.0, 151)
    thr = np.ones_like(lam)
    band = SpectralBand.monochromatic(550.0)
    with pytest.raises(ValueError, match='zenith_deg'):
        auto_n_wavelengths(lam, thr, zenith_deg=bad_z)
    with pytest.raises(ValueError, match='zenith_deg'):
        adr_shifts_arcsec(band, zenith_deg=bad_z)
    with pytest.raises(ValueError, match='zenith_deg'):
        preset_bands('sloan_r', zenith_deg=bad_z)
    with pytest.raises(ValueError, match='zenith_deg'):
        make_video('mono', n_frames=1, size=32, zenith_deg=bad_z)
    if math.isfinite(bad_z):
        with pytest.raises(SystemExit):
            cli_main(['synthetic', 'out.ser', '--zenith-angle', str(bad_z)])


def test_input_validation_nan_inf_duplicates_and_sequences(tmp_path):
    lam = np.linspace(450.0, 650.0, 201)
    for bad_sed in ('nan', 'inf', '-inf', float('nan'), float('inf'), -100.0, 0.0):
        with pytest.raises(ValueError):
            blackbody_photon_sed(lam, bad_sed)
    with pytest.raises(ValueError, match='distinct'):
        SpectralBand('dup', wavelengths_nm=(530.0, 530.0), weights=(0.5, 0.5))

    # resolve_bandpass resolves per-channel preset strings and rejects invalid element types
    rgb = resolve_bandpass(bandpass=('zwo_r', 'zwo_g', 'zwo_b'), camera='bayer')
    assert len(rgb) == 3 and all(isinstance(b, SpectralBand) for b in rgb)
    with pytest.raises(TypeError):
        resolve_bandpass(bandpass=(123, 456, 789), camera='bayer')
    with pytest.raises(ValueError):
        resolve_bandpass(bandpass=('bayer_starvis', 'zwo_g', 'zwo_b'), camera='bayer')

    # make_video returns 'bands' and 'adr_vec' on both fast monochromatic and broadband/ADR paths
    v_fast = make_video('mono', n_frames=1, size=32, seed=1)
    assert 'bands' in v_fast and len(v_fast['bands']) == 1 and v_fast['adr_vec'] is None
    # adr_scale scales z_eff passed into auto node count when n_truth_wavelengths='auto'
    v_adc = make_video('mono', n_frames=1, size=48, bands='sloan_g', zenith_deg=70.0,
                       adr_scale=0.05, n_truth_wavelengths='auto', seed=1)
    v_noadc = make_video('mono', n_frames=1, size=48, bands='sloan_g', zenith_deg=70.0,
                         adr_scale=1.0, n_truth_wavelengths='auto', seed=1)
    assert len(v_adc['bands'][0].wavelengths_nm) < len(v_noadc['bands'][0].wavelengths_nm)

    # CLI validation for --sed nan/inf, --dispersion-angle, --pressure, --temperature, and truth.npz
    for bad_args in (
        ['synthetic', str(tmp_path / 'a.ser'), '--sed', 'nan'],
        ['synthetic', str(tmp_path / 'a.ser'), '--sed', 'inf'],
        ['synthetic', str(tmp_path / 'a.ser'), '--dispersion-angle', 'nan'],
        ['synthetic', str(tmp_path / 'a.ser'), '--pressure', '0'],
        ['synthetic', str(tmp_path / 'a.ser'), '--temperature', '-300'],
    ):
        with pytest.raises(SystemExit):
            cli_main(bad_args)

    ser_out = tmp_path / 'sim.ser'
    cli_main(['synthetic', str(ser_out), '--camera', 'mono', '--frames', '2', '--size', '32',
              '--bandpass', 'sloan_r', '--zenith-angle', '45', '--dispersion-angle', '30',
              '--pressure', '780', '--temperature', '8'])
    truth = np.load(tmp_path / 'sim_truth.npz')
    assert bool(truth['adr_active']) is True
    assert np.linalg.norm(truth['adr_vec']) == pytest.approx(1.0, rel=1e-6)


# ---------------------------------------------------------------------------
# 4. Bayer ADR Estimation & Mars Polar-Cap Non-Collinearity Guard
# ---------------------------------------------------------------------------
def test_estimate_bayer_adr_vector_and_mars_polar_cap_rejection():
    n = 128
    yy, xx = np.indices((n, n), dtype=np.float64) - n / 2.0
    rr = np.hypot(yy, xx)
    disc = 1.0 / (1.0 + np.exp((rr - 30.0) / 1.3))
    stripes = 1.0 + 0.18 * np.sin(2.0 * math.pi * yy / 10.0) + 0.12 * np.cos(2.0 * math.pi * xx / 13.0)
    base_rgb = np.stack([140.0 * disc * stripes, 110.0 * disc * stripes, 75.0 * disc * stripes])

    bands = preset_bands('bayer_starvis', n_wavelengths=5)
    px_rad = TEL.pixel_scale_arcsec * ARCSEC
    n_bars = [float(np.sum(np.asarray(b.weights) * ciddor_refractivity(b.wavelengths_nm))) for b in bands]

    # (a) Partial-ADC dispersion at z = 60 deg with 65% cancellation at 37 deg angle
    kappa_true = 0.35 * math.tan(math.radians(60.0)) * np.array([math.cos(math.radians(37.0)),
                                                                  math.sin(math.radians(37.0))])
    disp_rgb = np.stack([
        shift_image(base_rgb[c], *((n_bars[c] - n_bars[1]) / px_rad * kappa_true))
        for c in range(3)
    ])
    kappa_rec = estimate_bayer_adr_vector(disp_rgb, bands, TEL.pixel_scale_arcsec)
    assert kappa_rec is not None
    np.testing.assert_allclose(kappa_rec, kappa_true, atol=0.03)

    # (b) Sub-threshold dispersion (|dx_{B-R}| < 0.5 px) -> returns None
    tiny_rgb = np.stack([
        shift_image(base_rgb[c], *((n_bars[c] - n_bars[1]) / px_rad * (0.04 * kappa_true)))
        for c in range(3)
    ])
    assert estimate_bayer_adr_vector(tiny_rgb, bands, TEL.pixel_scale_arcsec) is None

    # (c) Mars bright polar cap / non-collinear albedo gradient with ZERO atmospheric dispersion:
    # A bright blue-white cap on the southern limb shifts Blue centroid strongly (+y) while Red has
    # dark equatorial maria / orthogonal albedo asymmetry, violating the opposite-sign Ciddor ratio!
    cap = 160.0 * np.exp(-0.5 * ((yy - 25.0) / 3.5) ** 2 - 0.5 * (xx / 9.0) ** 2) * disc
    maria = -45.0 * np.exp(-0.5 * ((yy + 6.0) / 8.0) ** 2 - 0.5 * ((xx - 12.0) / 10.0) ** 2) * disc
    mars_no_adr = np.stack([
        base_rgb[0] + maria,      # Red shifted toward (-x / -y) away from dark maria
        base_rgb[1],              # Green reference
        base_rgb[2] + cap,        # Blue pulled strongly toward +y polar cap
    ])
    _, mars_shifts = align_channels(mars_no_adr, ref=1)
    assert float(np.hypot(*(mars_shifts[2] - mars_shifts[0]))) >= 0.5  # exceeds magnitude threshold
    assert estimate_bayer_adr_vector(mars_no_adr, bands, TEL.pixel_scale_arcsec) is None

    # (d) Zero-ADR (z = 0) 3800 K + 8500 K colour-temperature dipole spoofing guard:
    # Monotonic blackbody shift passes Ciddor collinearity (< 0.15) but fails soft-silhouette check!
    yy64, xx64 = np.mgrid[0:64, 0:64].astype(np.float64)
    globe = np.exp(-0.5 * (((yy64 - 33.0) ** 2 + (xx64 - 32.0) ** 2) / 5.0 ** 2))
    cap_cool = 0.55 * np.exp(-0.5 * (((yy64 - 28.5) ** 2 + (xx64 - 32.0) ** 2) / 3.5 ** 2))
    lam_grid = np.linspace(380.0, 720.0, 681)
    r_tr, g_tr, b_tr = starvis_bayer_rgb(lam_grid, uvir_cut=True)
    s_warm = blackbody_photon_sed(lam_grid, 3800.0)
    s_cool = blackbody_photon_sed(lam_grid, 8500.0)
    fw = [float(np.trapezoid(ch * s_warm, lam_grid)) for ch in (r_tr, g_tr, b_tr)]
    fc = [float(np.trapezoid(ch * s_cool, lam_grid)) for ch in (r_tr, g_tr, b_tr)]
    fill_dipole = np.stack([fw[c] * globe + fc[c] * cap_cool for c in range(3)])
    _, dip_shifts = align_channels(fill_dipole, ref=1)
    assert float(np.hypot(*(dip_shifts[2] - dip_shifts[0]))) > 1.0  # > 1 px colour-centroid span
    assert estimate_bayer_adr_vector(fill_dipole, bands, TEL.pixel_scale_arcsec) is None

    # (e) Mars polar cap + dark maria WITH genuine atmospheric dispersion AND moderate-SNR sky noise:
    # Limb silhouette saturates interior albedo features and recovers true kappa without sky flooding!
    rng = np.random.default_rng(29)
    mars_disp = np.stack([
        shift_image(mars_no_adr[c], *((n_bars[c] - n_bars[1]) / px_rad * kappa_true))
        + rng.normal(0.0, 2.5, (n, n))
        for c in range(3)
    ])
    kappa_mars = estimate_bayer_adr_vector(mars_disp, bands, TEL.pixel_scale_arcsec)
    assert kappa_mars is not None
    np.testing.assert_allclose(kappa_mars, kappa_true, atol=0.04)


def test_wide_bandpass_high_zenith_emits_dcr_warning(tmp_path):
    stk = np.zeros((4, 96, 96), dtype=np.float32)
    stk[:, 32:64, 32:64] = 120.0
    np.save(tmp_path / 'aligned_stack.npy', stk)
    (tmp_path / 'prep.json').write_text(json.dumps({
        'camera': 'mono', 'pattern': None, 'sky': [0.0],
        'noise': {'gain': [0.5], 'read_variance': [1.0]},
    }))
    logs_lum_hi, logs_lum_off_hi, logs_lum_lo, logs_sloan = [], [], [], []
    deconvolve(tmp_path, TEL, bandpass='luminance', adr='geometry', zenith_deg=45.0,
               n_outer=0, cg_iter=2, plots=False, tag='_hi', log=logs_lum_hi.append, device='cpu')
    deconvolve(tmp_path, TEL, bandpass='luminance', adr='off', zenith_deg=45.0,
               n_outer=0, cg_iter=2, plots=False, tag='_offhi', log=logs_lum_off_hi.append, device='cpu')
    deconvolve(tmp_path, TEL, bandpass='luminance', adr='geometry', zenith_deg=20.0,
               n_outer=0, cg_iter=2, plots=False, tag='_lo', log=logs_lum_lo.append, device='cpu')
    deconvolve(tmp_path, TEL, bandpass='sloan_r', adr='geometry', zenith_deg=45.0,
               n_outer=0, cg_iter=2, plots=False, tag='_sr', log=logs_sloan.append, device='cpu')
    assert any('warning: wide passband' in line for line in logs_lum_hi)
    assert any('warning: wide passband' in line for line in logs_lum_off_hi)
    assert not any('warning: wide passband' in line for line in logs_lum_lo)
    assert not any('warning: wide passband' in line for line in logs_sloan)


# ---------------------------------------------------------------------------
# 5. Broadband Wing Ringing Suppression & End-to-End Deconvolution Recovery
# ---------------------------------------------------------------------------
def test_broadband_psf_suppresses_monochromatic_airy_wing_ringing():
    N = 128
    rng = np.random.default_rng(31)
    modes = torch.tensor(rng.normal(0.0, 0.25, size=(1, 12)), dtype=torch.float64)
    shifts = torch.zeros((1, 2), dtype=torch.float64)

    b_true = preset_bands('luminance', n_wavelengths=11)
    b_m5 = preset_bands('luminance', n_wavelengths=5)
    b_m1 = SpectralBand.monochromatic(b_true.effective_wavelength_nm)

    def get_psf(band):
        dec = PatchMFBD(np.zeros((1, N, N), np.float32), np.ones((1, N, N), np.float32),
                        TEL, bands=band, device='cpu')
        return torch.fft.ifft2(dec.otf(modes, shifts)[0, 0]).real.numpy()

    psf_true = get_psf(b_true)
    psf_m5 = get_psf(b_m5)
    psf_m1 = get_psf(b_m1)

    yy, xx = np.mgrid[:N, :N]
    rr = np.hypot(np.minimum(yy, N - yy), np.minimum(xx, N - xx))
    wings = rr >= 6.0
    mse_m5 = float(np.mean((psf_m5[wings] - psf_true[wings]) ** 2))
    mse_m1 = float(np.mean((psf_m1[wings] - psf_true[wings]) ** 2))
    assert mse_m5 < 0.1 * mse_m1  # > 10x lower outer-wing MSE than monochromatic M=1


def test_broadband_adr_blind_patch_recovery_beats_m1():
    rng = np.random.default_rng(12)
    K, N = 20, 64
    b_truth = preset_bands('luminance', n_wavelengths=21)
    b_fit = preset_bands('luminance', aperture_mm=235.0, zenith_deg=55.0)
    b_mono = preset_bands('luminance', n_wavelengths=1)
    yy, xx = np.mgrid[:N, :N] - N / 2
    obj_true = (8000.0 * np.exp(-0.5 * (np.hypot(yy, xx) / 1.3) ** 2)
                + 5500.0 * np.exp(-0.5 * (np.hypot(yy - 5.0, xx + 4.0) / 1.2) ** 2)).astype(np.float32)[None]
    masks = np.ones((1, N, N), np.float32)
    adr_v = (math.tan(math.radians(55.0)) * 0.8, math.tan(math.radians(55.0)) * 0.6)
    sim = PatchMFBD(np.zeros((K, N, N), np.float32), masks, TEL, bands=b_truth, adr_vec=adr_v, device='cpu')
    modes_t = torch.tensor(rng.normal(0.0, 0.75, (K, len(sim.js))), dtype=torch.float32)
    shifts_t = torch.tensor(rng.normal(0.0, 0.6, (K, 2)), dtype=torch.float32)
    shifts_t -= shifts_t.mean(0)
    with torch.no_grad():
        clean = torch.fft.ifft2(
            sim.otf(modes_t, shifts_t) * torch.fft.fft2(torch.tensor(obj_true))[None]
        ).real[:, 0].numpy()
    data = (rng.poisson(np.clip(clean, 0, None) / 0.25) * 0.25 + rng.normal(0, 0.8, clean.shape)).astype(np.float32)

    d_t = torch.tensor(data)
    init = estimate_shifts(d_t, d_t.mean(0))
    init = init - init.mean(0)
    dec_poly = PatchMFBD(data, masks, TEL, bands=b_fit, adr_vec=adr_v, gain=0.25, read_variance=0.64, device='cpu')
    dec_mono = PatchMFBD(data, masks, TEL, bands=b_mono, adr_vec=None, gain=0.25, read_variance=0.64, device='cpu')
    dec_poly.shifts = init.clone()
    dec_mono.shifts = init.clone()
    hist_poly = dec_poly.run(n_outer=8, mu=5e-5)
    hist_mono = dec_mono.run(n_outer=8, mu=5e-5)

    assert hist_poly[-1] < hist_mono[-1]
    sl = slice(12, -12)
    # Filter BOTH restored 'obj' arrays through the common ground-truth sim.target_otf (M=21)!
    common_otf = sim.target_otf
    truth_target = torch.fft.ifft2(torch.fft.fft2(torch.tensor(obj_true)) * common_otf).real.numpy()[0, sl, sl]
    poly_common = torch.fft.ifft2(torch.fft.fft2(dec_poly.obj) * common_otf).real.numpy()[0, sl, sl]
    mono_common = torch.fft.ifft2(torch.fft.fft2(dec_mono.obj) * common_otf).real.numpy()[0, sl, sl]
    err_poly = float(np.linalg.norm(poly_common - truth_target) / np.linalg.norm(truth_target))
    err_mono = float(np.linalg.norm(mono_common - truth_target) / np.linalg.norm(truth_target))
    assert err_poly < 0.75 * err_mono


def test_synthetic_broadband_partial_adc_deconvolution_beats_m1(tmp_path):
    # 32-frame Bayer RGB planetary capture at z = 65 deg with partial ADC cancellation at 37 deg roll
    vid = make_video(
        camera='bayer', n_frames=32, size=128, telescope=TEL,
        bands='bayer_starvis', zenith_deg=65.0, dispersion_deg=37.0, adr_scale=0.65,
        n_truth_wavelengths=15, r0_cm=6.5, sub_exposures=1, jitter_px=0.5,
        peak_electrons=24000.0, gain_dn_per_e=0.5, read_noise_e=1.2, bit_depth=16, seed=5,
    )
    ser_path = tmp_path / 'planet_broadband.ser'
    write_ser(ser_path, vid)
    work = tmp_path / 'work'
    prep = prepare(ser_path, work, keep=28, margin=16, log=lambda *_: None)

    # 0) Verify --adr off with high --zenith-angle does NOT wastefully escalate node counts above (5, 5, 5)
    sum_off = deconvolve(
        work, TEL, bandpass='bayer_starvis', n_wavelengths='auto', adr='off', zenith_deg=65.0,
        patch=64, stride=32, border=8, n_outer=0, cg_iter=5,
        device='cpu', plots=False, tag='_off', log=lambda *_: None,
    )
    assert [len(b['wavelengths_nm']) for b in sum_off['bands']] == [5, 5, 5]
    assert sum_off['adr_vec'] is None

    # 1) Broadband + automatic 3-channel Ciddor ADR recovery (auto-escalates M_c from inferred adr_vec!)
    sum_poly = deconvolve(
        work, TEL, bandpass='bayer_starvis', n_wavelengths='auto', adr='auto',
        patch=64, stride=32, border=8, n_outer=6, cg_iter=25,
        device='cpu', plots=False, tag='_poly', log=lambda *_: None,
    )
    # 2) Legacy M=1 monochromatic without intra-band ADR
    sum_mono = deconvolve(
        work, TEL, wavelengths_nm=(650.0, 530.0, 460.0), adr='off',
        patch=64, stride=32, border=8, n_outer=6, cg_iter=25,
        device='cpu', plots=False, tag='_mono', log=lambda *_: None,
    )

    assert sum_poly['adr_vec'] is not None
    # Inferred adr_vec automatically escalated Blue channel above M = 5 even with zenith_deg=0 default!
    poly_m_counts = [len(b['wavelengths_nm']) for b in sum_poly['bands']]
    assert poly_m_counts[2] > 5

    kappa_true = vid['adr_vec']
    # Intra-band Green dispersion error corresponding to recovered kappa_hat must be < 0.05 px
    g_band = preset_bands('bayer_starvis')[1]
    n_g = ciddor_refractivity(g_band.wavelengths_nm)
    n_g_bar = float(np.sum(np.asarray(g_band.weights) * n_g))
    sig_n_asec = math.sqrt(float(np.sum(np.asarray(g_band.weights) * ((n_g - n_g_bar) ** 2)))) / ARCSEC
    intra_err_px = 2.355 * sig_n_asec * float(np.linalg.norm(np.asarray(sum_poly['adr_vec']) - kappa_true)) / TEL.pixel_scale_arcsec
    assert intra_err_px < 0.05

    # Filter BOTH restored 'object' arrays through the common ground-truth polychromatic_ideal_otf
    # of vid['bands'] and compare against vid['target'] cropped at prep['crop_origin']!
    o_poly = np.load(work / 'mfbd_poly.npz')['object']
    o_mono = np.load(work / 'mfbd_mono.npz')['object']
    y0, x0 = prep['crop_origin']
    h, w = prep['crop_size']
    ref_crop = vid['target'][:, y0:y0 + h, x0:x0 + w]
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    fr = np.hypot(fy, fx)
    otf_true = np.stack([polychromatic_ideal_otf(fr, TEL, b) for b in vid['bands']])
    filt_poly = np.fft.ifft2(np.fft.fft2(o_poly) * otf_true).real
    filt_mono = np.fft.ifft2(np.fft.fft2(o_mono) * otf_true).real

    msk = ref_crop[1] > 0.05 * ref_crop[1].max()
    dy_p, dx_p = measure_shift(filt_poly[1], ref_crop[1], msk)
    dy_m, dx_m = measure_shift(filt_mono[1], ref_crop[1], msk)

    def channel_rel_rmses(img_c, dy, dx):
        errs = []
        for c in range(3):
            sh = shift_image(img_c[c], -dy, -dx)[10:-10, 10:-10]
            rt = ref_crop[c][10:-10, 10:-10]
            scale_c = float(np.sum(sh * rt) / np.sum(rt * rt))
            errs.append(float(np.linalg.norm(sh - scale_c * rt) / np.linalg.norm(rt)))
        return errs

    rmses_poly = channel_rel_rmses(filt_poly, dy_p, dx_p)
    rmses_mono = channel_rel_rmses(filt_mono, dy_m, dx_m)
    assert float(np.mean(rmses_poly)) < float(np.mean(rmses_mono))
    assert rmses_poly[2] < 0.99 * rmses_mono[2]  # clearest gain in strongly dispersed Blue channel

    # Check saved metadata & CLI + FRC broadband cutoff_max integration
    out_npz = np.load(work / 'mfbd_poly.npz')
    assert bool(out_npz['adr_active']) is True
    assert out_npz['band_wavelengths_nm'].shape == (3, max(poly_m_counts))
    assert np.all(out_npz['cutoff_max_cycles_per_px'] > out_npz['cutoff_cycles_per_px'])

    cli_main([
        'deconvolve', str(work), '--half', 'even', '--aperture', '235', '--obstruction', '85',
        '--pixel-scale', '0.1665', '--bandpass', 'bayer_starvis', '--n-wavelengths', '3',
        '--sed', 'solar', '--adr', 'auto', '--outer', '1', '--patch', '64', '--stride', '32',
        '--device', 'cpu', '--tag', '_cli',
    ])
    cli_main([
        'deconvolve', str(work), '--half', 'odd', '--aperture', '235', '--obstruction', '85',
        '--pixel-scale', '0.1665', '--bandpass', 'bayer_starvis', '--n-wavelengths', '3',
        '--sed', 'solar', '--adr', 'auto', '--outer', '1', '--patch', '64', '--stride', '32',
        '--device', 'cpu', '--tag', '_cli',
    ])
    cli_main(['frc', str(work), '--tag', '_cli'])
    frc_summary = json.loads((work / 'frc.json').read_text())
    assert 'cutoff_max' in frc_summary['channels']['G']
    assert frc_summary['channels']['G']['cutoff_max'] > frc_summary['channels']['G']['cutoff']
    assert (work / 'frc.png').exists()
