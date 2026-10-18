import numpy as np
import pytest

from unlucky_imaging import cfa, ser, synthetic
from unlucky_imaging.optics import Telescope

PATTERNS = ('RGGB', 'GRBG', 'GBRG', 'BGGR')


@pytest.fixture(scope='module')
def bayer():
    return synthetic.make_video('bayer', n_frames=24, size=64, seed=3)


@pytest.fixture(scope='module')
def mono():
    return synthetic.make_video('mono', n_frames=12, size=48, seed=5)


def test_bayer_shapes_and_metadata(bayer):
    assert bayer['frames'].shape == (24, 64, 64) and bayer['frames'].dtype == np.uint8
    assert bayer['objects'].shape == bayer['target'].shape == (3, 64, 64)
    assert bayer['objects'].dtype == bayer['target'].dtype == np.float32
    assert bayer['shifts'].shape == (24, 2)
    assert bayer['camera'] == 'bayer' and bayer['pattern'] == 'RGGB'
    assert tuple(bayer['wavelengths_nm']) == (650.0, 530.0, 460.0)
    assert bayer['telescope'] == Telescope(235, 85, 0.1665)
    assert bayer['sky_dn'] == 7.0 and bayer['gain_dn_per_e'] == 0.655
    assert bayer['read_noise_dn'] == pytest.approx(2.3 * 0.655)


def test_mono_shapes_and_metadata(mono):
    assert mono['frames'].shape == (12, 48, 48) and mono['frames'].dtype == np.uint8
    assert mono['objects'].shape == mono['target'].shape == (1, 48, 48)
    assert mono['camera'] == 'mono' and mono['pattern'] is None
    assert tuple(mono['wavelengths_nm']) == (550.0,)


def test_frames_stay_in_range_and_are_not_clipped(bayer):
    f = bayer['frames']
    assert f.min() >= 0 and f.max() < 255
    assert f.max() > 100                                    # the planet is actually in the frame


def test_bit_depth_sets_dtype_and_range():
    v = synthetic.make_video('mono', n_frames=3, size=32, bit_depth=12, peak_electrons=4000, seed=1)
    assert v['frames'].dtype == np.uint16 and v['frames'].max() <= 4095
    assert v['frames'].max() > 255 and v['bit_depth'] == 12
    v = synthetic.make_video('mono', n_frames=3, size=32, bit_depth=8, peak_electrons=1e5, seed=1)
    assert v['frames'].dtype == np.uint8 and v['frames'].max() == 255      # bright scene saturates at 255


def test_objects_are_scaled_to_the_requested_peak(bayer):
    assert bayer['objects'].max() == pytest.approx(300.0 * 0.655, rel=1e-5)
    v = synthetic.make_video('mono', n_frames=1, size=32, peak_electrons=1000, gain_dn_per_e=0.5)
    assert v['objects'].max() == pytest.approx(500.0, rel=1e-5)


def test_object_brightness_differs_per_colour(bayer):
    peaks = bayer['objects'].max(axis=(1, 2))               # R, G, B
    assert peaks[0] > peaks[1] > peaks[2] > 0.2 * peaks[0]
    assert (bayer['objects'] >= 0).all()


def test_target_conserves_flux_and_is_smoother_than_objects(bayer):
    obj, tgt = bayer['objects'], bayer['target']
    # OTF(0) = 1 conserves flux; the diffraction wings of the ring edges carry a couple of percent out of the frame
    np.testing.assert_allclose(tgt.sum(axis=(1, 2)), obj.sum(axis=(1, 2)), rtol=0.04)
    assert (tgt.max(axis=(1, 2)) < obj.max(axis=(1, 2))).all()
    sharp = lambda a: np.abs(np.diff(a, axis=-1)).sum(axis=(1, 2))
    assert (sharp(tgt) < sharp(obj)).all()


def test_bayer_site_means_follow_object_brightness(bayer):
    masks = cfa.channel_masks('RGGB', (64, 64)) > 0
    # Blurring conserves flux, so the mean over the sites of one colour (pedestal removed) is about
    # the mean of that colour's truth, slightly less because a little light leaves the frame.
    means = np.array([bayer['frames'][:, m].mean() - bayer['sky_dn'] for m in masks])
    truth = bayer['objects'].mean(axis=(1, 2))
    np.testing.assert_allclose(means, truth, rtol=0.05)
    assert means[0] > means[1] > means[2]


@pytest.mark.parametrize('pattern', PATTERNS)
def test_pattern_decides_which_pixels_are_red_and_blue(pattern):
    v = synthetic.make_video('bayer', n_frames=6, size=48, pattern=pattern, seed=2)
    assert v['pattern'] == pattern
    masks = cfa.channel_masks(pattern, (48, 48)) > 0
    r, g, b = (v['frames'][:, m].mean() for m in masks)
    assert r > g > b


def test_noise_variance_follows_gain_times_signal_plus_read_variance():
    # A nearly aberration-free, motionless scene has the same expected image in every frame, so the
    # variance over time of each pixel is pure detector noise: gain * signal + read^2 (+ 1/12 DN^2 of rounding).
    v = synthetic.make_video('mono', n_frames=40, size=64, r0_cm=1e4, sub_exposures=1, jitter_px=0, seed=1)
    f = v['frames'].astype(float)
    signal, var = f.mean(0) - v['sky_dn'], f.var(0, ddof=1)
    n_checked = 0
    for lo, hi in [(-5, 2), (2, 20), (20, 60), (60, 120), (120, 250)]:
        sel = (signal >= lo) & (signal < hi)
        if sel.sum() < 100:
            continue
        expected = v['gain_dn_per_e'] * np.clip(signal[sel], 0, None).mean() + v['read_noise_dn'] ** 2 + 1 / 12
        assert var[sel].mean() == pytest.approx(expected, rel=0.08), (lo, hi)
        n_checked += 1
    assert n_checked >= 4


def test_add_detector_noise_statistics():
    rng = np.random.default_rng(0)
    for level in (50.0, 400.0):
        out = synthetic.add_detector_noise(np.full((300, 300), level), rng, gain_dn_per_e=0.5, read_noise_e=3.0,
                                           sky_dn=10.0, bit_depth=12)
        assert out.dtype == np.uint16
        assert out.mean() == pytest.approx(level + 10.0, abs=0.1)
        assert out.var() == pytest.approx(0.5 * level + (3.0 * 0.5) ** 2 + 1 / 12, rel=0.03)


def test_add_detector_noise_clips_and_rounds():
    rng = np.random.default_rng(0)
    out = synthetic.add_detector_noise(np.array([-5.0, 1e6]), rng, read_noise_e=0.0, sky_dn=0.0, bit_depth=8)
    assert out.dtype == np.uint8 and out[0] == 0 and out[1] == 255
    zero = synthetic.add_detector_noise(np.zeros(10), rng, gain_dn_per_e=1.0, read_noise_e=0.0, sky_dn=7.4, bit_depth=8)
    assert (zero == 7).all()


def test_same_seed_reproduces_everything(bayer):
    again = synthetic.make_video('bayer', n_frames=24, size=64, seed=3)
    np.testing.assert_array_equal(again['frames'], bayer['frames'])
    np.testing.assert_array_equal(again['shifts'], bayer['shifts'])
    np.testing.assert_array_equal(again['objects'], bayer['objects'])
    other = synthetic.make_video('bayer', n_frames=24, size=64, seed=4)
    assert not np.array_equal(other['frames'], bayer['frames'])
    assert not np.array_equal(other['shifts'], bayer['shifts'])
    np.testing.assert_array_equal(other['objects'], bayer['objects'])      # the truth does not depend on the seed


def test_frames_do_not_depend_on_how_many_frames_are_made():
    a = synthetic.make_video('mono', n_frames=7, size=32, seed=9)
    b = synthetic.make_video('mono', n_frames=12, size=32, seed=9)
    np.testing.assert_array_equal(a['frames'], b['frames'][:7])


def test_jitter_statistics_and_zero_jitter():
    v = synthetic.make_video('mono', n_frames=200, size=32, jitter_px=2.0, seed=2)
    assert v['shifts'].std(axis=0) == pytest.approx([2.0, 2.0], rel=0.2)
    assert np.abs(v['shifts'].mean(axis=0)).max() < 0.5
    assert (synthetic.make_video('mono', n_frames=3, size=32, jitter_px=0.0)['shifts'] == 0).all()


def test_worse_seeing_gives_lower_peaks():
    peaks = [synthetic.make_video('mono', n_frames=12, size=48, r0_cm=r0, seed=2)['frames'].max(axis=(1, 2)).mean()
             for r0 in (3.0, 30.0)]
    assert peaks[1] > 1.15 * peaks[0]


def _near_ideal(camera, aperture_mm=235.0, **kw):
    """Frames made almost noise-free and aberration-free, with no obstruction."""
    return synthetic.make_video(camera, n_frames=3, size=96, telescope=Telescope(aperture_mm, 0.0, 0.1665), r0_cm=1e4,
                                sub_exposures=1, peak_electrons=1e6, gain_dn_per_e=0.03, read_noise_e=0.0,
                                sky_dn=0.0, bit_depth=16, **kw)


def _misfit(frames, target, mask=None):
    """rms of (mean frame - a * target) over the masked pixels, relative to the target peak, where the gain
    a absorbs the small difference in light spilling out of the frame."""
    mask = np.ones(target.shape) if mask is None else mask
    f, t = frames.astype(float).mean(axis=0) * mask, target * mask
    a = (f * t).sum() / (t * t).sum()
    return np.sqrt(((f - a * t) ** 2).sum() / mask.sum()) / target.max()


def test_ideal_conditions_reproduce_the_target_mono():
    # A perfect unobstructed aperture has a diffraction-limited PSF, whose transfer function is the one
    # used for the target. So the frames match the target unless the PSF scale disagrees with the pixel
    # scale; a 5 % larger aperture (a 5 % wider transfer function) is visibly worse.
    v = _near_ideal('mono', jitter_px=0.0)
    wrong = _near_ideal('mono', aperture_mm=235.0 * 1.05, jitter_px=0.0)
    np.testing.assert_array_equal(v['objects'], wrong['objects'])
    good = _misfit(v['frames'], v['target'][0])
    assert good < 0.0012
    assert _misfit(v['frames'], wrong['target'][0]) > 1.8 * good


def test_ideal_conditions_reproduce_the_target_in_every_bayer_colour():
    v = _near_ideal('bayer', jitter_px=0.0)
    wrong = _near_ideal('bayer', aperture_mm=235.0 * 1.05, jitter_px=0.0)
    masks = cfa.channel_masks('RGGB', (96, 96))
    for c in range(3):                                      # each colour has its own diffraction scale
        good = _misfit(v['frames'], v['target'][c], masks[c])
        assert good < 0.0012, c
        assert _misfit(v['frames'], wrong['target'][c], masks[c]) > 1.8 * good, c


def test_shifts_move_the_image_to_larger_indices():
    v = _near_ideal('mono', jitter_px=2.0)
    y, x = np.mgrid[:96, :96]
    centroid = lambda a: np.array([(a * y).sum(), (a * x).sum()]) / a.sum()
    for f, s in zip(v['frames'].astype(float), v['shifts']):
        np.testing.assert_allclose(centroid(f) - centroid(v['target'][0]), s, atol=0.15)
    assert np.abs(v['shifts']).max() > 1.0


@pytest.mark.parametrize('camera, size', [('mono', 40), ('mono', 33), ('bayer', 40)])
def test_other_sizes_work(camera, size):
    v = synthetic.make_video(camera, n_frames=2, size=size, seed=1)
    assert v['frames'].shape == (2, size, size) and v['objects'].shape[1:] == (size, size)


def test_custom_telescope_and_wavelengths():
    tel = Telescope(150.0, 40.0, 0.25)
    v = synthetic.make_video('bayer', n_frames=2, size=32, telescope=tel, wavelengths_nm=(620, 540, 470), seed=1)
    assert v['telescope'] is tel and tuple(v['wavelengths_nm']) == (620.0, 540.0, 470.0)


@pytest.mark.parametrize('kwargs', [
    dict(camera='rgb'),
    dict(camera='bayer', size=33),
    dict(camera='bayer', pattern='RGBG'),
    dict(camera='bayer', wavelengths_nm=(650, 530)),
    dict(camera='mono', wavelengths_nm=(650, 530, 460)),
    dict(camera='mono', telescope=Telescope(235, 85, 0.4)),          # under-sampled: cutoff above Nyquist
    dict(camera='mono', bit_depth=17),
    dict(camera='mono', sub_exposures=0),
])
def test_invalid_arguments_are_rejected(kwargs):
    with pytest.raises(ValueError):
        synthetic.make_video(n_frames=1, **{'size': 32, **kwargs})


@pytest.mark.parametrize('camera, pattern, color_id', [('bayer', 'RGGB', 8), ('bayer', 'GRBG', 9),
                                                       ('bayer', 'GBRG', 10), ('bayer', 'BGGR', 11), ('mono', None, 0)])
def test_write_ser_round_trip(tmp_path, camera, pattern, color_id):
    v = synthetic.make_video(camera, n_frames=5, size=32, pattern=pattern or 'RGGB', seed=1)
    path = str(tmp_path / 'v.ser')
    synthetic.write_ser(path, v)
    h = ser.read_header(path)
    assert (h.color_id, h.width, h.height, h.frame_count, h.bit_depth) == (color_id, 32, 32, 5, 8)
    assert h.bayer_pattern == pattern
    np.testing.assert_array_equal(ser.read_frames(path), v['frames'])


def test_write_ser_round_trip_16bit(tmp_path):
    v = synthetic.make_video('bayer', n_frames=4, size=32, bit_depth=12, peak_electrons=4000, seed=1)
    path = str(tmp_path / 'v.ser')
    synthetic.write_ser(path, v)
    h = ser.read_header(path)
    assert h.bit_depth == 12 and h.is_bayer
    np.testing.assert_array_equal(ser.read_frames(path), v['frames'])


def test_written_ser_demosaics_to_a_colour_image(tmp_path):
    v = synthetic.make_video('bayer', n_frames=8, size=64, seed=3)
    path = str(tmp_path / 'v.ser')
    synthetic.write_ser(path, v)
    h = ser.read_header(path)
    rgb = ser.debayer(ser.read_frames(path), h.bayer_pattern).astype(float).mean(axis=0)[8:-8, 8:-8]
    assert rgb[..., 0].mean() > rgb[..., 1].mean() > rgb[..., 2].mean()      # warm-toned planet: R > G > B
