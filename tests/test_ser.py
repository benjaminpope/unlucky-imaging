import struct

import numpy as np
import pytest

from unlucky_imaging import cfa, ser

PATTERNS = ('RGGB', 'GRBG', 'GBRG', 'BGGR')


def _frames(n, h, w, depth=8, planes=1, seed=0):
    rng = np.random.default_rng(seed)
    shape = (n, h, w) if planes == 1 else (n, h, w, planes)
    return rng.integers(0, 2 ** depth, shape).astype(np.uint8 if depth <= 8 else np.uint16)


def _write(path, frames, color_id, bit_depth, batches=1):
    with ser.SerWriter(str(path), frames.shape[2], frames.shape[1], color_id=color_id, bit_depth=bit_depth) as w:
        for part in np.array_split(frames, batches):
            w.write(part)


def test_mono_8bit_round_trip(tmp_path):
    frames = _frames(5, 12, 16)
    _write(tmp_path / 'a.ser', frames, ser.MONO, 8)
    h = ser.read_header(str(tmp_path / 'a.ser'))
    assert (h.color_id, h.width, h.height, h.frame_count, h.bit_depth) == (ser.MONO, 16, 12, 5, 8)
    assert h.is_mono and not h.is_bayer and h.bayer_pattern is None
    out = ser.read_frames(str(tmp_path / 'a.ser'))
    assert out.shape == (5, 12, 16) and out.dtype == np.uint8
    np.testing.assert_array_equal(out, frames)


def test_mono_16bit_round_trip(tmp_path):
    frames = _frames(4, 10, 14, depth=16)
    _write(tmp_path / 'a.ser', frames, ser.MONO, 16)
    out = ser.read_frames(str(tmp_path / 'a.ser'))
    assert out.shape == (4, 10, 14) and out.dtype.itemsize == 2 and out.dtype.isnative
    np.testing.assert_array_equal(out, frames)


def test_12bit_stored_in_16bit(tmp_path):
    frames = _frames(3, 8, 8, depth=12)
    _write(tmp_path / 'a.ser', frames, ser.MONO, 12)
    h = ser.read_header(str(tmp_path / 'a.ser'))
    assert h.bit_depth == 12 and h.bytes_per_sample == 2
    np.testing.assert_array_equal(ser.read_frames(str(tmp_path / 'a.ser')), frames)


@pytest.mark.parametrize('pattern', PATTERNS)
def test_bayer_8bit_round_trip(tmp_path, pattern):
    frames = _frames(3, 8, 10)
    _write(tmp_path / 'a.ser', frames, ser.PATTERN_TO_ID[pattern], 8)
    path = str(tmp_path / 'a.ser')
    h = ser.read_header(path)
    assert h.is_bayer and h.bayer_pattern == pattern and h.color_id == {'RGGB': 8, 'GRBG': 9, 'GBRG': 10, 'BGGR': 11}[pattern]
    out = ser.read_frames(path)
    assert out.shape == (3, 8, 10)           # raw mosaic, not demosaiced
    np.testing.assert_array_equal(out, frames)


def test_rgb_8bit_round_trip_keeps_channel_order(tmp_path):
    frames = _frames(3, 6, 7, planes=3)
    frames[..., 0], frames[..., 1], frames[..., 2] = 10, 20, 30      # R, G, B constants
    _write(tmp_path / 'a.ser', frames, ser.RGB, 8)
    out = ser.read_frames(str(tmp_path / 'a.ser'))
    assert out.shape == (3, 6, 7, 3)
    np.testing.assert_array_equal(out, frames)
    assert (out[..., 0] == 10).all() and (out[..., 2] == 30).all()


def test_bgr_file_is_returned_in_rgb_order(tmp_path):
    frames = _frames(2, 6, 7, planes=3)
    _write(tmp_path / 'a.ser', frames, ser.BGR, 8)
    path = str(tmp_path / 'a.ser')
    np.testing.assert_array_equal(ser.read_frames(path), frames)
    np.testing.assert_array_equal(ser.read_frames_at(path, [1, 0]), frames[[1, 0]])
    # on disk the first sample of a pixel is blue
    raw = np.fromfile(path, np.uint8, offset=ser.HEADER_SIZE)
    assert raw[0] == frames[0, 0, 0, 2]


def test_frame_count_is_fixed_up_on_close(tmp_path):
    frames = _frames(7, 6, 8)
    path = str(tmp_path / 'a.ser')
    w = ser.SerWriter(path, 8, 6)
    w.write(frames[:2])
    w.write(frames[2])                         # a single (h, w) frame is accepted too
    w.write(frames[3:])
    w.close()
    w.close()                                  # closing twice is harmless
    assert ser.read_header(path).frame_count == 7
    assert (tmp_path / 'a.ser').stat().st_size == ser.HEADER_SIZE + 7 * 6 * 8
    np.testing.assert_array_equal(ser.read_frames(path), frames)


def test_writer_rejects_wrong_frame_shape(tmp_path):
    with ser.SerWriter(str(tmp_path / 'a.ser'), 8, 6) as w:
        with pytest.raises(ValueError):
            w.write(np.zeros((2, 8, 6), np.uint8))


def test_read_frames_start_and_count(tmp_path):
    frames = _frames(9, 5, 6)
    path = str(tmp_path / 'a.ser')
    _write(path, frames, ser.MONO, 8)
    np.testing.assert_array_equal(ser.read_frames(path, start=3, count=4), frames[3:7])
    np.testing.assert_array_equal(ser.read_frames(path, start=7), frames[7:])
    np.testing.assert_array_equal(ser.read_frames(path, start=6, count=100), frames[6:])   # count is clipped
    with pytest.raises(IndexError):
        ser.read_frames(path, start=9)


def test_read_frames_at_keeps_order(tmp_path):
    frames = _frames(8, 5, 6, depth=16)
    path = str(tmp_path / 'a.ser')
    _write(path, frames, ser.MONO, 16)
    idx = [5, 0, 3, 3, 7]
    np.testing.assert_array_equal(ser.read_frames_at(path, idx), frames[idx])
    assert ser.open_frames(path).shape == (8, 5, 6)


def test_open_frames_matches_read_frames(tmp_path):
    frames = _frames(4, 5, 6)
    path = str(tmp_path / 'a.ser')
    _write(path, frames, ser.MONO, 8)
    np.testing.assert_array_equal(np.asarray(ser.open_frames(path)[1:3]), frames[1:3])


def _craft(path, data_big_endian, header_flag, w=20, h=16, n=2):
    """16-bit mono file with a smooth gradient, big- or little-endian data, and a chosen (possibly
    wrong) LittleEndian flag in the header."""
    yy, xx = np.mgrid[:h, :w]
    frames = np.stack([3000 + 40 * k + 8 * yy + 5 * xx for k in range(n)]).astype(np.uint16)
    header = struct.pack('<14s i i i i i i i 40s 40s 40s q q', b'LUCAM-RECORDER', 0, ser.MONO, header_flag,
                         w, h, 16, n, b'', b'', b'', 0, 0)
    with open(path, 'wb') as f:
        f.write(header)
        f.write(frames.astype('>u2' if data_big_endian else '<u2').tobytes())
    return frames


@pytest.mark.parametrize('data_big_endian, flag', [(False, 0), (True, 1), (False, 1), (True, 0)])
def test_byte_order_is_detected_from_data_not_header_flag(tmp_path, data_big_endian, flag):
    path = str(tmp_path / 'a.ser')
    frames = _craft(path, data_big_endian, flag)
    h = ser.read_header(path)
    assert h.little_endian == (not data_big_endian)
    out = ser.read_frames(path)
    np.testing.assert_array_equal(out, frames)
    np.testing.assert_array_equal(ser.read_frames_at(path, [1, 0]), frames[[1, 0]])


def test_byte_order_overrides(tmp_path):
    path = str(tmp_path / 'a.ser')
    frames = _craft(path, data_big_endian=True, header_flag=0)       # honest flag
    assert not ser.read_header(path, byte_order='header').little_endian
    np.testing.assert_array_equal(ser.read_frames(path, header=ser.read_header(path, byte_order='header')), frames)
    # forcing the wrong order scrambles the data, and forcing the right one does not
    assert not np.array_equal(ser.read_frames(path, header=ser.read_header(path, byte_order='little')), frames)
    np.testing.assert_array_equal(ser.read_frames(path, header=ser.read_header(path, byte_order='big')), frames)


def test_header_flag_alone_would_be_wrong(tmp_path):
    """Guards the crafted files above: trusting the flag really does give scrambled data."""
    path = str(tmp_path / 'a.ser')
    frames = _craft(path, data_big_endian=False, header_flag=0)
    wrong = ser.read_frames(path, header=ser.read_header(path, byte_order='header'))
    assert not np.array_equal(wrong, frames)


def test_not_a_ser_file(tmp_path):
    (tmp_path / 'junk.ser').write_bytes(b'x' * 300)
    with pytest.raises(ValueError):
        ser.read_header(str(tmp_path / 'junk.ser'))
    (tmp_path / 'short.ser').write_bytes(b'LUCAM-RECORDER')
    with pytest.raises(ValueError):
        ser.read_header(str(tmp_path / 'short.ser'))


COLOURS = (200, 100, 50)    # R, G, B values of the constant-colour test scene


def _constant_colour_mosaic(pattern, shape=(16, 18)):
    masks = cfa.channel_masks(pattern, shape)
    return sum(masks[c] * COLOURS[c] for c in range(3)).astype(np.uint8)


@pytest.mark.parametrize('pattern', PATTERNS)
@pytest.mark.parametrize('method', ['bilinear', 'ea', 'vng'])
def test_debayer_constant_colour_mosaic(pattern, method):
    """A scene of one uniform colour must come out uniform, whatever the pattern: this fails if the
    pattern name is mapped to the wrong OpenCV code."""
    mosaic = _constant_colour_mosaic(pattern)
    rgb = ser.debayer(mosaic, pattern, method)
    assert rgb.shape == (16, 18, 3)
    interior = rgb[2:-2, 2:-2].astype(int)
    for c in range(3):
        assert np.abs(interior[..., c] - COLOURS[c]).max() <= 1, (pattern, method, c)


@pytest.mark.parametrize('pattern', PATTERNS)
def test_debayer_bilinear_everywhere_and_batch(pattern):
    mosaic = _constant_colour_mosaic(pattern)
    rgb = ser.debayer(np.stack([mosaic, mosaic]), pattern)
    assert rgb.shape == (2, 16, 18, 3)
    assert (rgb == np.array(COLOURS, np.uint8)).all()          # edges included


@pytest.mark.parametrize('pattern', PATTERNS)
def test_debayer_keeps_the_measured_sample_of_each_site(pattern):
    # OpenCV interpolates the outermost ring of pixels differently, so only the interior is compared
    mosaic = np.random.default_rng(1).integers(0, 256, (16, 18)).astype(np.uint8)
    rgb = ser.debayer(mosaic, pattern)
    masks = cfa.channel_masks(pattern, mosaic.shape) > 0
    for c in range(3):
        keep = masks[c][1:-1, 1:-1]
        np.testing.assert_array_equal(rgb[1:-1, 1:-1, c][keep], mosaic[1:-1, 1:-1][keep])
