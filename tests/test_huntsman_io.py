"""Unit and real-data integration tests for `unlucky_imaging.huntsman`."""
from __future__ import annotations

import json
import math
from pathlib import Path
import zipfile

import numpy as np
import pytest

from unlucky_imaging.huntsman import (
    ASI183NoiseModel,
    FILTER_MAP,
    asi183_noise_model,
    block_interleaved_indices,
    detect_floor_clipping,
    empirical_sky_variance,
    estimate_sky_annulus,
    huntsman_70mm,
    huntsman_200mm,
    huntsman_400mm,
    load_fits_run,
    normalize_filter_name,
    parse_sharpcap_settings,
    prepare_fits_run,
    saturation_mask,
    sigma_cube,
    split_aspect_windows,
    track_and_crop_cube,
)
from unlucky_imaging.optics import Telescope

SAMPLE_DIR = Path('/Users/benpope/Downloads/Daytime_PSF_sample_2025-03-12UT')
HAS_SAMPLE_DATA = (SAMPLE_DIR / 'data' / 'Achenar' / '08_38_23').is_dir()


# ----------------------------------------------------------------- pure-NumPy FITS writer for tests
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
    card = f'{key8}= {val_str}'.ljust(80)[:80]
    return card.encode('ascii')


def _make_fits_bytes(data: np.ndarray, extra_cards: dict | None = None) -> bytes:
    """Serialize a 2-D or 3-D NumPy array into a standards-compliant FITS byte buffer."""
    arr = np.asarray(data)
    bzero = 0
    bscale = 1
    if arr.dtype == np.uint8:
        bitpix = 8
        payload = arr.astype('u1').tobytes()
    elif arr.dtype == np.uint16:
        bitpix = 16
        bzero = 32768
        payload = (arr.astype(np.int32) - 32768).astype('>i2').tobytes()
    elif arr.dtype == np.int16:
        bitpix = 16
        payload = arr.astype('>i2').tobytes()
    elif arr.dtype == np.float32:
        bitpix = -32
        payload = arr.astype('>f4').tobytes()
    else:
        raise TypeError(f'Unsupported test FITS dtype: {arr.dtype}')

    cards = [
        _format_fits_card('SIMPLE', True),
        _format_fits_card('BITPIX', bitpix),
        _format_fits_card('NAXIS', arr.ndim),
    ]
    for axis, size in enumerate(reversed(arr.shape), start=1):
        cards.append(_format_fits_card(f'NAXIS{axis}', int(size)))
    if bzero != 0:
        cards.append(_format_fits_card('BZERO', bzero))
    cards.append(_format_fits_card('BSCALE', bscale))
    for k, v in (extra_cards or {}).items():
        cards.append(_format_fits_card(k, v))
    cards.append(b'END' + b' ' * 77)

    hdr = b''.join(cards)
    hdr_pad = (-len(hdr)) % 2880
    dat_pad = (-len(payload)) % 2880
    return hdr + (b' ' * hdr_pad) + payload + (b'\x00' * dat_pad)


# ------------------------------------------------------------------ 1. presets and filter mapping
def test_huntsman_telescope_presets():
    t400 = huntsman_400mm()
    assert t400 == Telescope(142.857, 0.0, 1.2376)
    assert t400.obstruction_mm == 0.0

    t200 = huntsman_200mm()
    assert t200 == Telescope(200.0 / 2.8, 0.0, 2.4752)
    assert huntsman_200mm(f_number=2.0) == Telescope(100.0, 0.0, 2.4752)

    t70 = huntsman_70mm()
    assert t70 == Telescope(70.0 / 2.8, 0.0, 7.0719)

    # All three f/2.8 Canon lenses share the same ~1.37 cyc/px diffraction cutoff at 625 nm.
    for t in (t400, t200, t70):
        assert math.isclose(t.cutoff(625.0), 1.372, rel_tol=5e-3)
        assert t.sampling(625.0) < 0.5

    with pytest.raises(ValueError):
        huntsman_400mm(f_number=0.0)
    with pytest.raises(ValueError):
        huntsman_200mm(f_number=-2.8)
    with pytest.raises(ValueError):
        huntsman_70mm(f_number=0.0)


def test_filter_map_and_normalization():
    expected = {
        'green': 'zwo_g',
        'r': 'sloan_r',
        'r_2': 'sloan_r',
        '1': 'sloan_r',
        'g': 'sloan_g',
        'g_2': 'sloan_g',
        'i': 'sloan_i',
        'i_2': 'sloan_i',
        'ha': 'halpha',
        'halpha': 'halpha',
        'sii': 'sii',
        'l': 'luminance',
        'lum': 'luminance',
    }
    for raw, canonical in expected.items():
        assert FILTER_MAP[raw] == canonical
        assert normalize_filter_name(raw) == canonical

    assert normalize_filter_name('  GREEN ') == 'zwo_g'
    assert normalize_filter_name("r'") == 'sloan_r'
    assert normalize_filter_name(None) is None
    assert normalize_filter_name('   ') is None


# ------------------------------------------------------------ 2. ASI183MM noise model & closure
def test_asi183_noise_model_exact_formulas():
    # Real SharpCap MONO8 Gain-0 header cards
    hdr8 = {'BITPIX': 8, 'GAIN': 0, 'OFFSET': 7, 'EGAIN': 59.62}
    nm8 = asi183_noise_model(hdr8)
    assert isinstance(nm8, ASI183NoiseModel)
    assert nm8.bit_depth == 8
    assert nm8.egain == pytest.approx(59.62)
    assert nm8.gain_dn_per_e == pytest.approx(1.0 / 59.62)
    assert nm8.offset_adu == pytest.approx(7.0)
    assert nm8.read_noise_e == pytest.approx(3.0)
    assert nm8.saturation_adu == pytest.approx(254.0)
    expected_rvar = (3.0 / 59.62) ** 2 + (1.0 / 12.0)
    assert nm8.read_variance_dn2 == pytest.approx(expected_rvar, rel=1e-12)

    sky = 101.4
    expected_sky_var = (sky - 7.0) / 59.62 + (3.0 / 59.62) ** 2 + (1.0 / 12.0)
    assert nm8.sky_variance_dn2(sky) == pytest.approx(expected_sky_var, rel=1e-12)

    # Unshifted 12-bit-in-16-bit container using BLKLEVEL fallback (EGAIN=1.0 == egain12 at Gain 111)
    hdr16 = {'BITPIX': 16, 'GAIN': 111, 'BLKLEVEL': 50, 'EGAIN': 1.0}
    nm16 = asi183_noise_model(hdr16)
    assert nm16.bit_depth == 16
    assert nm16.offset_adu == pytest.approx(50.0)
    assert nm16.read_noise_e == pytest.approx(2.0)
    assert nm16.gain_dn_per_e == pytest.approx(1.0)
    assert nm16.quantization_step == pytest.approx(1.0)
    assert nm16.read_variance_dn2 == pytest.approx(2.0 ** 2 + 1.0 / 12.0, rel=1e-12)
    assert nm16.saturation_adu == pytest.approx(4094.0)

    # Standard SharpCap left-shifted RAW16 (4-bit left shift: qstep=16, egain=egain12/16, sat=65504)
    # Brightness=50 in CameraSettings.txt is in unshifted 12-bit units -> 50 * 16 = 800 ADU in 16-bit container
    nm16_sh = asi183_noise_model(
        {'BITPIX': 16}, mono16_shifted=True, camera_settings={'gain': 111.0, 'offset': 50.0}
    )
    assert nm16_sh.gain_setting == pytest.approx(111.0)
    assert nm16_sh.offset_adu == pytest.approx(800.0)
    assert nm16_sh.egain == pytest.approx(1.0 / 16.0)
    assert nm16_sh.quantization_step == pytest.approx(16.0)
    assert nm16_sh.read_variance_dn2 == pytest.approx((2.0 * 16.0) ** 2 + (16.0 ** 2) / 12.0, rel=1e-12)
    assert nm16_sh.saturation_adu == pytest.approx(65504.0)
    # Explicit offset_adu kwarg is already in container ADU and must not be multiplied by 16 again
    nm16_explicit = asi183_noise_model({'BITPIX': 16}, mono16_shifted=True, gain_setting=111.0, offset_adu=800.0)
    assert nm16_explicit.offset_adu == pytest.approx(800.0)

    # Datasheet fallback without EGAIN card
    nm_ds8 = asi183_noise_model(gain_setting=0, bit_depth=8)
    assert nm_ds8.egain == pytest.approx(3.66 * 16.0, rel=1e-6)
    nm_ds12 = asi183_noise_model(gain_setting=111, bit_depth=12)
    assert nm_ds12.egain == pytest.approx(1.0, rel=1e-6)


def test_empirical_sky_variance_and_sigma_cube_closure():
    """Monte Carlo closure: paired-frame empirical variance matches theory to < 2% despite flat gradient."""
    rng = np.random.default_rng(42)
    K, H, W = 120, 96, 96
    egain = 59.62
    offset = 7.0
    rn_e = 3.0
    sky_base = 104.0

    # Add both a strong static spatial flat gradient (+-8 ADU) and slow temporal sky drift (+-3 ADU)
    yy, xx = np.mgrid[0:H, 0:W]
    flat_grad = 8.0 * ((yy - H / 2) / H) - 5.0 * ((xx - W / 2) / W)
    drift = np.linspace(-3.0, 3.0, K)[:, None, None]
    mean_adu = sky_base + flat_grad[None] + drift

    # Exact Poisson photoelectrons + Gaussian read noise + 8-bit integer ADC quantization
    electrons = rng.poisson(np.maximum(mean_adu - offset, 0.0) * egain).astype(np.float64)
    electrons += rng.normal(0.0, rn_e, size=electrons.shape)
    cube_u8 = np.clip(np.rint(electrons / egain + offset), 0, 255).astype(np.uint8)

    sky_mask = np.ones((H, W), dtype=bool)
    sky_mask[32:64, 32:64] = False

    emp_var = empirical_sky_variance(cube_u8, sky_mask)
    sky_k, _ = estimate_sky_annulus(cube_u8, center_yx=(48.0, 48.0), r_inner=24.0, r_outer=44.0)
    pred_var = float(np.mean(sky_k) - offset) / egain + (rn_e / egain) ** 2 + (1.0 / 12.0)

    # Naive spatial variance is destroyed by the flat gradient; paired-frame variance closes to < 2%.
    naive_var = float(np.var(cube_u8[:, sky_mask].astype(np.float64)))
    assert naive_var > 4.0 * pred_var
    assert abs(emp_var - pred_var) / pred_var < 0.02

    # Check sigma_cube at generic non-unit inputs (sky + localized star excess)
    star_cube = cube_u8.astype(np.float64)
    star_cube[:, 48, 48] += 60.0
    sig = sigma_cube(star_cube, sky_k, offset_adu=offset, egain=egain, read_noise_e=rn_e)
    assert sig.shape == (K, H, W)
    assert sig.dtype == np.float32
    expected_star_sig = math.sqrt((sky_k[10] - offset + 60.0) / egain + (rn_e / egain) ** 2 + 1.0 / 12.0)
    assert sig[10, 48, 48] == pytest.approx(expected_star_sig, rel=0.03)
    expected_sky_sig = math.sqrt((sky_k[10] - offset) / egain + (rn_e / egain) ** 2 + 1.0 / 12.0)
    assert sig[10, 5, 5] == pytest.approx(expected_sky_sig, rel=0.05)


# -------------------------------------------------- 3. saturation mask (C5) & floor clipping (C5)
def test_saturation_mask_undilated_default():
    cube = np.full((3, 15, 15), 100, dtype=np.uint8)
    cube[0, 7, 7] = 255
    cube[1, 7, 7] = 254
    cube[1, 7, 8] = 253  # linear neighbour strictly below 254

    # Default sat_dilate=0 preserves all 8 immediate neighbours (Carbon rule C5)
    valid0 = saturation_mask(cube)
    assert valid0.dtype == np.bool_
    assert not valid0[0, 7, 7]
    assert not valid0[1, 7, 7]
    assert valid0[1, 7, 8]
    assert valid0[0, 6:9, 6:9].sum() == 8
    assert valid0[2].all()

    # Optional sat_dilate=1 masks the 3x3 neighbourhood around saturated pixels
    valid1 = saturation_mask(cube, sat_dilate=1)
    assert valid1[0, 6:9, 6:9].sum() == 0
    assert not valid1[1, 7, 8]
    assert valid1[2].all()


def test_detect_floor_clipping_unclipped_vs_tobit_censored():
    rng = np.random.default_rng(123)
    # Unclipped Gaussian daytime sky around 100 ADU, sigma = 1.3 ADU
    clean = np.clip(np.rint(rng.normal(100.0, 1.3, size=(40, 64, 64))), 0, 255).astype(np.uint8)
    res_clean = detect_floor_clipping(clean, border=12)
    assert res_clean['is_clipped'] is False
    assert res_clean['floor_fraction'] < 0.05

    # Unclipped night-sky / narrowband MONO8 around OFFSET = 7 (sky < 5 e-, coarse integer ADC bins)
    for egain_test, rn_test in ((59.62, 3.0), (16.0, 2.0)):
        elec_dark = rng.poisson(2.5, size=(40, 64, 64)) + rng.normal(0.0, rn_test, size=(40, 64, 64))
        night_u8 = np.clip(np.rint(7.0 + elec_dark / egain_test), 0, 255).astype(np.uint8)
        res_night = detect_floor_clipping(night_u8, border=12)
        assert res_night['is_clipped'] is False

    # Floor-clipped video cube: sky mean = -1.8 * sigma -> ~96.4% pixels clamped to floor = 3.0
    sigma_true = 2.5
    floor_val = 3.0
    latent = rng.normal(floor_val - 1.8 * sigma_true, sigma_true, size=(60, 64, 64))
    clipped = np.maximum(latent, floor_val)
    res_clip = detect_floor_clipping(clipped, border=12, tol=1e-6)
    assert res_clip['is_clipped'] is True
    assert res_clip['floor_value'] == pytest.approx(floor_val)
    assert 0.94 < res_clip['floor_fraction'] < 0.98
    assert res_clip['variance_crush_ratio'] > 20.0
    assert abs(res_clip['estimated_sigma_true'] - sigma_true) / sigma_true < 0.08


# ----------------------------------------- 4. SharpCap settings & FITS dir / 3D cube / zip stream
def test_parse_sharpcap_settings():
    sample_txt = (
        '[ZWO ASI183MM Pro]\r\n'
        'CameraSerialNumber=2014420013090900\r\n'
        'Capture Area=216x190\r\n'
        'Colour Space=MONO8\r\n'
        'Binning=1\r\n'
        'High Speed Mode=On\r\n'
        'Gain=0\r\n'
        'Exposure=2.0470ms(Auto)\r\n'
        'Brightness=7\r\n'
        'Temperature=-15.5\r\n'
        'Target Temperature=-40\r\n'
        'ZWO FilterWheel (1)=green\r\n'
        'TimeStamp=2025-03-12T21:38:23.5295920Z\r\n'
        'SharpCapVersion=4.1.12489.0\r\n'
    )
    parsed = parse_sharpcap_settings(sample_txt)
    assert parsed['camera'] == 'ZWO ASI183MM Pro'
    assert parsed['capture_area'] == (216, 190)
    assert parsed['colour_space'] == 'MONO8'
    assert parsed['gain'] == 0.0
    assert parsed['offset'] == 7.0
    assert parsed['exposure_ms'] == pytest.approx(2.047)
    assert parsed['exptime_s'] == pytest.approx(0.002047)
    assert parsed['auto_exposure'] is True
    assert parsed['high_speed_mode'] is True
    assert parsed['filter_raw'] == 'green'
    assert parsed['filter_name'] == 'zwo_g'
    assert parsed['temperature_c'] == pytest.approx(-15.5)


def test_load_fits_run_directory_cube_and_zip_stream(tmp_path):
    rng = np.random.default_rng(7)
    K, H, W = 12, 48, 64
    frames_u8 = rng.integers(80, 120, size=(K, H, W), dtype=np.uint8)
    dt_s = 0.005  # 200 fps
    jd0 = 2460747.4000000

    # 1. Directory of per-frame FITS + CameraSettings.txt (including unpadded names for natural sort)
    run_dir = tmp_path / 'run_dir'
    run_dir.mkdir()
    settings_text = '[ZWO ASI183MM Pro]\nGain=0\nBrightness=7\nExposure=5.0000ms\nZWO FilterWheel (1)=1\n'
    (run_dir / 'Antares_00001.CameraSettings.txt').write_text(settings_text)

    for k in range(K):
        sec = 10.0 + k * dt_s
        hdr = {
            'EGAIN': 59.62,
            'OFFSET': 7,
            'GAIN': 0,
            'EXPTIME': 0.005,
            'FILTER': '1',
            'JD_UTC': jd0 + k * dt_s / 86400.0,
            'DATE-AVG': f'2025-03-12T21:45:{sec:010.7f}',
        }
        (run_dir / f'frame_{k + 1}.fits').write_bytes(_make_fits_bytes(frames_u8[k], hdr))

    dir_run = load_fits_run(run_dir)
    assert np.array_equal(dir_run.cube, frames_u8)
    assert dir_run.cube.dtype == np.uint8
    assert dir_run.fps == pytest.approx(200.0, rel=1e-4)
    assert dir_run.exptime_s == pytest.approx(0.005)
    assert dir_run.filter_raw == '1'
    assert dir_run.filter_name == 'sloan_r'
    assert dir_run.camera_settings is not None
    assert dir_run.camera_settings['filter_name'] == 'sloan_r'
    assert dir_run.jd_utc is not None
    assert dir_run.timestamps_s[-1] == pytest.approx((K - 1) * dt_s, abs=1e-6)

    # 2. Zip stream (with two run prefixes + AppleDouble junk ignored, zero disk extraction)
    zip_path = tmp_path / 'runs.zip'
    with zipfile.ZipFile(zip_path, 'w') as zf:
        zf.writestr('__MACOSX/runA/._frame_1.fits', b'junk')
        zf.writestr('runA/Antares.CameraSettings.txt', settings_text)
        for k in range(K):
            sec = 10.0 + k * dt_s
            hdr = {
                'EGAIN': 59.62,
                'OFFSET': 7,
                'GAIN': 0,
                'EXPTIME': 0.005,
                'FILTER': '1',
                'JD_UTC': jd0 + k * dt_s / 86400.0,
                'DATE-AVG': f'2025-03-12T21:45:{sec:010.7f}',
            }
            zf.writestr(f'runA/frame_{k + 1}.fits', _make_fits_bytes(frames_u8[k], hdr))
        # Second run in same archive
        zf.writestr('runB/frame_1.fits', _make_fits_bytes(frames_u8[0], {'EGAIN': 59.62, 'FILTER': 'green'}))

    with pytest.raises(ValueError, match='multiple run directories'):
        load_fits_run(zip_path)

    zip_run = load_fits_run(zip_path, run_prefix='runA/')
    assert np.array_equal(zip_run.cube, dir_run.cube)
    assert np.allclose(zip_run.timestamps_s, dir_run.timestamps_s, atol=1e-7)
    assert zip_run.fps == pytest.approx(200.0, rel=1e-4)
    assert zip_run.camera_settings is not None

    # Slicing inside zip stream
    zip_slice = load_fits_run(zip_path, run_prefix='runA/', start_frame=3, max_frames=5)
    assert np.array_equal(zip_slice.cube, frames_u8[3:8])

    # 3. Single 3-D unsigned 16-bit FITS cube (BITPIX=16, BZERO=32768)
    frames_u16 = rng.integers(1000, 50000, size=(8, 32, 40), dtype=np.uint16)
    cube_path = tmp_path / 'mono16_cube.fits'
    cube_path.write_bytes(
        _make_fits_bytes(frames_u16, {'EGAIN': 1.0, 'GAIN': 111, 'OFFSET': 50, 'EXPTIME': 0.002, 'FPS': 250.0, 'FILTER': 'r_2'})
    )
    cube_run = load_fits_run(cube_path)
    assert cube_run.cube.dtype == np.uint16
    assert np.array_equal(cube_run.cube, frames_u16)
    assert cube_run.fps == pytest.approx(250.0)
    assert cube_run.filter_name == 'sloan_r'
    assert cube_run.noise_model.egain == pytest.approx(1.0)
    assert cube_run.noise_model.saturation_adu == pytest.approx(65504.0)

    # 4. Left-shifted 12-bit-in-16-bit SharpCap RAW16 cube without EGAIN/GAIN/OFFSET header cards
    sh_dir = tmp_path / 'raw16_shifted_dir'
    sh_dir.mkdir()
    (sh_dir / 'Cap.CameraSettings.txt').write_text('[ZWO ASI183MM Pro]\nGain=111\nBrightness=50\nExposure=2.0ms\n')
    u12_vals = rng.integers(60, 3200, size=(6, 32, 32), dtype=np.uint16)
    u16_shifted = (u12_vals << 4).astype(np.uint16)
    (sh_dir / 'raw16.fits').write_bytes(_make_fits_bytes(u16_shifted, {'EXPTIME': 0.002}))
    sh_run = load_fits_run(sh_dir / 'raw16.fits')
    assert sh_run.noise_model.quantization_step == pytest.approx(16.0)
    assert sh_run.noise_model.egain == pytest.approx(1.0 / 16.0)
    assert sh_run.noise_model.offset_adu == pytest.approx(800.0)
    assert sh_run.noise_model.saturation_adu == pytest.approx(65504.0)
    # Sky=60 unshifted 12-bit ADU -> 960 shifted 16-bit ADU -> 10 e- Poisson + (32 ADU)^2 read + 16^2/12 quant
    assert sh_run.noise_model.sky_variance_dn2(960.0) == pytest.approx(
        (960.0 - 800.0) * 16.0 + (2.0 * 16.0) ** 2 + (16.0 ** 2) / 12.0, rel=1e-12
    )

    # 5. Frame slicing (start_frame > 0, max_frames) on a single 3-D FITS cube inside a directory AND a .zip
    cube_dir = tmp_path / 'single_cube_dir'
    cube_dir.mkdir()
    cube_bytes = _make_fits_bytes(
        frames_u16, {'EGAIN': 1.0, 'GAIN': 111, 'OFFSET': 50, 'EXPTIME': 0.002, 'FPS': 250.0, 'FILTER': 'r_2'}
    )
    (cube_dir / 'burst3d.fits').write_bytes(cube_bytes)
    sub_dir_run = load_fits_run(cube_dir, start_frame=2, max_frames=4)
    assert sub_dir_run.cube.shape == (4, 32, 40)
    assert np.array_equal(sub_dir_run.cube, frames_u16[2:6])

    cube_zip = tmp_path / 'single_cube.zip'
    with zipfile.ZipFile(cube_zip, 'w') as zf:
        zf.writestr('run3d/burst3d.fits', cube_bytes)
    sub_zip_run = load_fits_run(cube_zip, start_frame=2, max_frames=4)
    assert sub_zip_run.cube.shape == (4, 32, 40)
    assert np.array_equal(sub_zip_run.cube, frames_u16[2:6])

    # 6. Bayer CFA FITS and uncalibrated non-ASI183 FITS rejection in prepare_fits_run
    bayer_fits = tmp_path / 'bayer_cfa.fits'
    bayer_fits.write_bytes(_make_fits_bytes(frames_u16[:4], {'EGAIN': 1.0, 'BAYERPAT': 'RGGB'}))
    with pytest.raises(ValueError, match='Bayer'):
        prepare_fits_run(bayer_fits, crop_size=16)

    mystery_fits = tmp_path / 'mystery_cam.fits'
    mystery_fits.write_bytes(_make_fits_bytes(frames_u16[:4], {'INSTRUME': 'GenericCMOS', 'EXPTIME': 0.002}))
    with pytest.raises(ValueError, match='EGAIN'):
        prepare_fits_run(mystery_fits, crop_size=16, require_calibrated_gain=True)


# ---------------------------------------- 5. integer-pixel tracking, zero interpolation & workdir
def test_track_and_crop_cube_star_zero_resampling():
    rng = np.random.default_rng(19)
    K, H, W = 15, 110, 120
    crop_n = 32
    yy, xx = np.mgrid[0:H, 0:W]

    # Star drifting diagonally by 14 px with jitter and a saturated core in frame 0
    true_y = np.linspace(45.2, 59.4, K) + rng.normal(0.0, 0.4, K)
    true_x = np.linspace(50.7, 62.1, K) + rng.normal(0.0, 0.4, K)

    cube = np.zeros((K, H, W), dtype=np.uint8)
    for k in range(K):
        psf = 130.0 * np.exp(-0.5 * ((yy - true_y[k]) ** 2 + (xx - true_x[k]) ** 2) / (1.8 ** 2))
        frame = 95.0 + psf + rng.normal(0.0, 1.2, size=(H, W))
        if k == 0:
            frame[int(round(true_y[0])), int(round(true_x[0]))] = 255.0
        cube[k] = np.clip(np.rint(frame), 0, 255).astype(np.uint8)

    cropped, offsets_yx, sky_k, sig, valid, meta = track_and_crop_cube(
        cube, crop_n, mode='star', egain=59.62, offset_adu=7.0, read_noise_e=3.0
    )

    assert cropped.shape == (K, crop_n, crop_n)
    assert cropped.dtype == np.uint8
    assert offsets_yx.shape == (K, 2)
    assert np.issubdtype(offsets_yx.dtype, np.integer)

    # Bit-exact verification: every cropped frame is an unmodified integer slice (zero interpolation!)
    for k in range(K):
        y0, x0 = int(offsets_yx[k, 0]), int(offsets_yx[k, 1])
        assert np.array_equal(cropped[k], cube[k, y0:y0 + crop_n, x0:x0 + crop_n])

        # Star peak stays locked to crop centre within <= 1 px despite 14 px drift
        rel_y = true_y[k] - y0
        rel_x = true_x[k] - x0
        assert abs(rel_y - (crop_n - 1) / 2.0) <= 1.0
        assert abs(rel_x - (crop_n - 1) / 2.0) <= 1.0

    # Undilated saturation mask preserved (C5): frame 0 has 1 saturated pixel, not 9
    assert meta['sat_dilate'] == 0
    assert int((~valid[0]).sum()) == 1
    assert sky_k.shape == (K,)
    assert sig.shape == (K, crop_n, crop_n)
    assert np.all(sig > 0.5)


def test_track_and_crop_cube_extended_thin_iss_wings():
    """Extended tracker preserves thin 2-px H-shaped ISS solar wings and slices by integers only."""
    rng = np.random.default_rng(31)
    K, H, W = 10, 128, 128
    crop_n = 48

    # Build a crisp thin-truss H-shaped ISS template (2-px wide solar wings + central truss)
    tpl = np.zeros((31, 31), dtype=np.float64)
    tpl[14:17, 6:25] = 85.0   # 3-px main truss
    tpl[4:27, 6:8] = 70.0     # 2-px left solar wing
    tpl[4:27, 23:25] = 70.0   # 2-px right solar wing
    tpl[12:19, 13:18] = 105.0  # central habitable module

    shift_y = np.array([0, 2, -3, 5, -4, 7, 1, -6, 4, 8])
    shift_x = np.array([0, -2, 4, -5, 6, -3, 7, 2, -4, 5])
    base_y, base_x = 64, 64

    cube = np.zeros((K, H, W), dtype=np.uint8)
    for k in range(K):
        frame = 80.0 + rng.normal(0.0, 1.1, size=(H, W))
        cy, cx = base_y + shift_y[k], base_x + shift_x[k]
        frame[cy - 15:cy + 16, cx - 15:cx + 16] += tpl
        cube[k] = np.clip(np.rint(frame), 0, 255).astype(np.uint8)

    cropped, offsets_yx, sky_k, sig, valid, meta = track_and_crop_cube(
        cube, crop_n, mode='extended', egain=59.62, offset_adu=7.0
    )

    assert cropped.dtype == np.uint8
    for k in range(K):
        y0, x0 = int(offsets_yx[k, 0]), int(offsets_yx[k, 1])
        assert np.array_equal(cropped[k], cube[k, y0:y0 + crop_n, x0:x0 + crop_n])

    # Relative integer offsets track the known shifts to within <= 1 px
    rel_y = offsets_yx[:, 0] - offsets_yx[0, 0]
    rel_x = offsets_yx[:, 1] - offsets_yx[0, 1]
    assert np.max(np.abs(rel_y - shift_y)) <= 1
    assert np.max(np.abs(rel_x - shift_x)) <= 1


def test_prepare_fits_run_writes_deconvolve_compatible_workdir(tmp_path):
    rng = np.random.default_rng(5)
    K, H, W = 10, 80, 80
    yy, xx = np.mgrid[0:H, 0:W]
    psf = 110.0 * np.exp(-0.5 * ((yy - 40.0) ** 2 + (xx - 40.0) ** 2) / 4.0)
    frames = np.clip(np.rint(90.0 + psf[None] + rng.normal(0.0, 1.2, size=(K, H, W))), 0, 255).astype(np.uint8)

    fits_cube = tmp_path / 'star_cube.fits'
    fits_cube.write_bytes(
        _make_fits_bytes(frames, {'EGAIN': 59.62, 'OFFSET': 7, 'GAIN': 0, 'EXPTIME': 0.002, 'FPS': 300.0, 'FILTER': 'green'})
    )

    out_dir = tmp_path / 'workdir'
    res = prepare_fits_run(fits_cube, out_dir=out_dir, crop_size=32, mode='star')

    for fname in ('aligned_stack.npy', 'prep.json', 'valid_mask.npy', 'sigma_cube.npy', 'sky_k.npy', 'timestamps_s.npy'):
        assert (out_dir / fname).is_file()

    stack = np.load(out_dir / 'aligned_stack.npy')
    assert stack.shape == (K, 32, 32)
    assert stack.dtype == np.uint8

    prep = json.loads((out_dir / 'prep.json').read_text())
    assert prep['camera'] == 'mono'
    assert prep['pattern'] is None
    assert prep['crop_size'] == [32, 32]
    assert len(prep['shifts']) == K
    assert len(prep['residual_shifts']) == K

    # Verify prep.json noise model matches exact ASI183 variance when deconvolve.py evaluates it:
    # var_deconvolve = gain * max(raw - sky, 0) + read_variance
    sky = prep['sky'][0]
    gain = prep['noise']['gain'][0]
    rvar_eff = prep['noise']['read_variance'][0]
    raw_test = 160.0
    var_from_prep = gain * max(raw_test - sky, 0.0) + rvar_eff
    var_exact = (raw_test - 7.0) / 59.62 + (3.0 / 59.62) ** 2 + (1.0 / 12.0)
    assert var_from_prep == pytest.approx(var_exact, rel=1e-10)
    assert res['prep']['huntsman']['filter_name'] == 'zwo_g'


# ----------------------------------------- 6. LEO aspect windows & block-interleaved FRC (M1)
def test_split_aspect_windows():
    # 300 frames at 100 fps -> 2.99 s pass sliced with max_duration_s=1.5, step_s=0.75
    t = np.arange(300, dtype=np.float64) * 0.01
    wins = split_aspect_windows(t, max_duration_s=1.5, step_s=0.75, min_frames=5)
    assert len(wins) == 3
    for w in wins:
        assert w.dtype == np.int64
        assert len(w) >= 150
        assert (t[w[-1]] - t[w[0]]) <= 1.5 + 1e-9
    # Full coverage from first to last frame
    assert wins[0][0] == 0
    assert wins[-1][-1] == 299

    # Short burst <= max_duration_s returns a single window covering all frames
    t_short = np.linspace(0.0, 1.0, 20)
    wins_short = split_aspect_windows(t_short, max_duration_s=1.5, step_s=0.75, min_frames=5)
    assert len(wins_short) == 1
    assert np.array_equal(wins_short[0], np.arange(20))

    # Timestamp gap: empty windows skipped cleanly, both clusters covered
    t_gap = np.concatenate([np.linspace(0.0, 0.8, 10), np.linspace(5.0, 5.8, 10)])
    wins_gap = split_aspect_windows(t_gap, max_duration_s=1.5, step_s=0.75, min_frames=5)
    assert len(wins_gap) == 2
    assert np.array_equal(wins_gap[0], np.arange(0, 10))
    assert np.array_equal(wins_gap[1], np.arange(10, 20))

    # Too few frames returns empty list
    assert split_aspect_windows(np.array([0.0, 0.1, 0.2]), min_frames=5) == []

    # Non-monotonic timestamps raise ValueError
    with pytest.raises(ValueError, match='non-decreasing'):
        split_aspect_windows(np.array([0.0, 0.2, 0.1, 0.3]), min_frames=2)


def test_block_interleaved_indices():
    even, odd = block_interleaved_indices(100, block_size=25)
    assert np.array_equal(even, np.concatenate([np.arange(0, 25), np.arange(50, 75)]))
    assert np.array_equal(odd, np.concatenate([np.arange(25, 50), np.arange(75, 100)]))

    # Non-multiple length: disjoint, complete, chronological, and minimal lag-1 cross-half pairs
    even2, odd2 = block_interleaved_indices(137, block_size=25)
    assert len(set(even2.tolist()) & set(odd2.tolist())) == 0
    assert np.array_equal(np.sort(np.concatenate([even2, odd2])), np.arange(137))
    assert np.all(np.diff(even2) > 0) and np.all(np.diff(odd2) > 0)
    # Count adjacent (k, k+1) pairs split across halves: should be 5 (at 25, 50, 75, 100, 125)
    is_even = np.isin(np.arange(137), even2)
    n_cross = int(np.sum(is_even[1:] != is_even[:-1]))
    assert n_cross == 5

    # block_size=1 reduces to standard 0::2 / 1::2 interleaving
    e1, o1 = block_interleaved_indices(10, block_size=1)
    assert np.array_equal(e1, np.arange(0, 10, 2))
    assert np.array_equal(o1, np.arange(1, 10, 2))

    with pytest.raises(ValueError):
        block_interleaved_indices(10, block_size=0)
    with pytest.raises(ValueError):
        block_interleaved_indices(-1, block_size=25)


# ------------------------------------- 7. real Huntsman daytime FITS integration tests (CI-safe)
@pytest.mark.skipif(not HAS_SAMPLE_DATA, reason='Local Huntsman Daytime_PSF_sample_2025-03-12UT dataset not present')
def test_real_huntsman_achernar_and_antares_fits(tmp_path):
    # Unsaturated 400 mm Achernar (371 fps, 2.05 ms, FILTER='green')
    ach_dir = SAMPLE_DIR / 'data' / 'Achenar' / '08_38_23'
    run = load_fits_run(ach_dir)
    assert run.cube.shape == (100, 190, 216)
    assert run.cube.dtype == np.uint8
    assert run.filter_raw == 'green'
    assert run.filter_name == 'zwo_g'
    assert run.noise_model.egain == pytest.approx(59.62, rel=1e-3)
    assert run.noise_model.offset_adu == pytest.approx(7.0)
    assert run.exptime_s == pytest.approx(0.002047, rel=1e-3)
    assert run.fps is not None and 360.0 < run.fps < 385.0
    assert run.camera_settings is not None
    assert run.camera_settings['camera'] == 'ZWO ASI183MM Pro'

    # Prepare & verify noise closure, unclipped floor, and bit-exact integer slicing
    res = prepare_fits_run(ach_dir, out_dir=tmp_path / 'ach_prep', crop_size=36, mode='star')
    emp_std = math.sqrt(res['metadata']['empirical_sky_variance_dn2'])
    pred_std = math.sqrt(res['metadata']['predicted_sky_variance_dn2'])
    assert abs(emp_std - pred_std) / pred_std < 0.04
    assert res['metadata']['floor_clipping']['is_clipped'] is False

    offsets = res['integer_offsets_yx']
    cropped = res['cropped_cube']
    for k in (0, 25, 50, 99):
        y0, x0 = int(offsets[k, 0]), int(offsets[k, 1])
        assert np.array_equal(cropped[k], run.cube[k, y0:y0 + 36, x0:x0 + 36])

    # Core-saturated 400 mm Antares (5.44 ms, ~8 sat px/frame): verify C5 sat_dilate=0 preserves neighbours
    ant4_dir = SAMPLE_DIR / 'data' / 'Antares' / '08_45_37'
    run_ant = load_fits_run(ant4_dir)
    _, _, _, _, valid0, _ = track_and_crop_cube(run_ant.cube, 36, mode='star', header=run_ant.header, sat_dilate=0)
    _, _, _, _, valid1, _ = track_and_crop_cube(run_ant.cube, 36, mode='star', header=run_ant.header, sat_dilate=1)
    sat0_med = float(np.median((~valid0).sum(axis=(1, 2))))
    sat1_med = float(np.median((~valid1).sum(axis=(1, 2))))
    assert 4.0 <= sat0_med <= 15.0
    assert sat1_med > 2.0 * sat0_med

    # 200 mm Antares 3 ms (308 fps, FILTER='1' -> 'sloan_r')
    ant2_dir = SAMPLE_DIR / 'data' / 'Antares_small_200mm_3ms' / '09_42_53'
    run_200 = load_fits_run(ant2_dir)
    assert run_200.cube.shape == (100, 240, 320)
    assert run_200.filter_raw == '1'
    assert run_200.filter_name == 'sloan_r'
    assert run_200.fps is not None and 295.0 < run_200.fps < 320.0
    sky_k, sky_mask = estimate_sky_annulus(run_200.cube)
    emp2_std = math.sqrt(empirical_sky_variance(run_200.cube, sky_mask))
    pred2_std = math.sqrt(float(run_200.noise_model.sky_variance_dn2(float(np.mean(sky_k)))))
    assert abs(emp2_std - pred2_std) / pred2_std < 0.05
