"""Reading and writing SER video files.

SER is the uncompressed video format written by most planetary capture programs (FireCapture,
SharpCap, ...). A file is a fixed 178-byte header, the frames back to back, and an optional
trailer of per-frame timestamps, which is ignored here. Frames are read by byte offset, so any
frame can be read without scanning the file.

Pixel layouts handled:
  * mono (ColorID 0): one value per pixel, returned as (n, height, width);
  * raw Bayer (ColorID 8-11): one value per pixel, the colour filter pattern given by the ColorID,
    returned undemosaiced as (n, height, width);
  * RGB / BGR (ColorID 100 / 101): three values per pixel, returned as (n, height, width, 3) in
    RGB order.

Byte order of 16-bit files: the header's LittleEndian flag is unreliable in practice (several
capture programs write it inverted), so by default the byte order is decided from the data, by
picking the interpretation in which neighbouring pixels differ least.
"""
import struct
from dataclasses import dataclass

import numpy as np

HEADER_SIZE = 178
_HEADER_FMT = '<14s i i i i i i i 40s 40s 40s q q'

MONO = 0
BAYER_RGGB, BAYER_GRBG, BAYER_GBRG, BAYER_BGGR = 8, 9, 10, 11
RGB, BGR = 100, 101
BAYER_PATTERNS = {BAYER_RGGB: 'RGGB', BAYER_GRBG: 'GRBG', BAYER_GBRG: 'GBRG', BAYER_BGGR: 'BGGR'}
PATTERN_TO_ID = {v: k for k, v in BAYER_PATTERNS.items()}


@dataclass
class SerHeader:
    """The fields of a SER header needed to locate and decode frames."""
    color_id: int
    little_endian: bool      # byte order actually used for 16-bit data (after auto-detection)
    width: int
    height: int
    bit_depth: int           # bits per sample as recorded by the capture program
    frame_count: int
    observer: str = ''
    instrument: str = ''
    telescope: str = ''

    @property
    def is_mono(self):
        return self.color_id == MONO

    @property
    def is_bayer(self):
        return self.color_id in BAYER_PATTERNS

    @property
    def bayer_pattern(self):
        """Colour filter at pixels (0,0), (0,1), (1,0), (1,1), e.g. 'RGGB'; None if not Bayer."""
        return BAYER_PATTERNS.get(self.color_id)

    @property
    def num_planes(self):
        return 3 if self.color_id in (RGB, BGR) else 1

    @property
    def bytes_per_sample(self):
        return 1 if self.bit_depth <= 8 else 2

    @property
    def frame_bytes(self):
        return self.width * self.height * self.num_planes * self.bytes_per_sample

    @property
    def dtype(self):
        if self.bytes_per_sample == 1:
            return np.dtype('u1')
        return np.dtype('<u2' if self.little_endian else '>u2')

    @property
    def frame_shape(self):
        if self.num_planes == 1:
            return (self.height, self.width)
        return (self.height, self.width, self.num_planes)


def _text(b):
    return b.split(b'\x00', 1)[0].decode('latin-1').strip()


def read_header(path, byte_order='auto'):
    """Parse the header of a SER file.

    byte_order: 'auto' (decide from the data, recommended), 'header' (trust the LittleEndian flag),
    'little' or 'big'. Only matters for 16-bit files.
    """
    with open(path, 'rb') as f:
        raw = f.read(HEADER_SIZE)
    if len(raw) < HEADER_SIZE:
        raise ValueError(f'{path} is too short to be a SER file')
    (file_id, _lu_id, color_id, little_endian, width, height, bit_depth, frame_count,
     observer, instrument, telescope, _t_local, _t_utc) = struct.unpack(_HEADER_FMT, raw)
    if not file_id.startswith(b'LUCAM-RECORDER'):
        raise ValueError(f'{path} does not look like a SER file (FileID {file_id!r})')
    header = SerHeader(color_id=color_id, little_endian=bool(little_endian), width=width,
                       height=height, bit_depth=bit_depth, frame_count=frame_count,
                       observer=_text(observer), instrument=_text(instrument), telescope=_text(telescope))
    if header.bytes_per_sample == 2:
        if byte_order == 'little':
            header.little_endian = True
        elif byte_order == 'big':
            header.little_endian = False
        elif byte_order == 'auto':
            header.little_endian = _detect_little_endian(path, header)
    return header


def _detect_little_endian(path, header):
    """True if 16-bit samples are little-endian: the right byte order gives a smooth image, the
    wrong one turns every small intensity step into a jump of ~256 DN."""
    n = header.width * header.height * header.num_planes
    with open(path, 'rb') as f:
        f.seek(HEADER_SIZE)
        raw = np.fromfile(f, dtype='<u2', count=n)
    img = raw.reshape(header.frame_shape).astype(np.float64)
    swapped = raw.byteswap().reshape(header.frame_shape).astype(np.float64)
    rough = lambda a: np.mean(np.abs(np.diff(a, axis=0))) + np.mean(np.abs(np.diff(a, axis=1)))
    return rough(img) <= rough(swapped)


def open_frames(path, header=None):
    """Read-only memory map of all frames, shape (n, height, width[, 3]) in file channel order.

    Slicing the map reads only what is needed, so this works for captures larger than memory.
    For BGR files the channels are NOT reordered here (use read_frames for RGB order).
    """
    header = header or read_header(path)
    return np.memmap(path, dtype=header.dtype, mode='r', offset=HEADER_SIZE,
                     shape=(header.frame_count,) + header.frame_shape)


def read_frames(path, start=0, count=None, header=None):
    """Read frames [start, start + count) into memory with plain file reads.

    Returns (n, height, width) for mono and raw Bayer data, (n, height, width, 3) in RGB order for
    RGB/BGR files. 16-bit data are returned in native byte order.
    """
    header = header or read_header(path)
    if start < 0 or start >= header.frame_count:
        raise IndexError(f'start frame {start} outside 0..{header.frame_count - 1}')
    count = header.frame_count - start if count is None else min(count, header.frame_count - start)
    with open(path, 'rb') as f:
        f.seek(HEADER_SIZE + start * header.frame_bytes)
        raw = np.fromfile(f, dtype=header.dtype, count=count * header.frame_bytes // header.bytes_per_sample)
    frames = raw.reshape((count,) + header.frame_shape)
    if header.color_id == BGR:
        frames = frames[..., ::-1]
    return frames.astype(frames.dtype.newbyteorder('='), copy=False)


def read_frames_at(path, indices, header=None):
    """Read an arbitrary list of frame indices (in the order given)."""
    header = header or read_header(path)
    mm = open_frames(path, header)
    out = np.empty((len(indices),) + header.frame_shape, dtype=header.dtype.newbyteorder('='))
    for i, k in enumerate(indices):
        out[i] = mm[int(k)]
    if header.color_id == BGR:
        out = out[..., ::-1]
    return out


def debayer(frames, pattern, method='bilinear'):
    """Demosaic raw Bayer frames (n, h, w) or (h, w) to RGB (..., h, w, 3) with OpenCV.

    method: 'bilinear', 'ea' (edge-aware) or 'vng' (variable number of gradients; 8-bit only).
    OpenCV names a Bayer layout by the 2x2 cell that starts at pixel (1, 1), not (0, 0), so a
    sensor whose pixel (0, 0) is red ('RGGB') needs OpenCV's 'BG' code.
    """
    import cv2
    suffix = {'bilinear': '', 'ea': '_EA', 'vng': '_VNG'}[method]
    opencv_name = {'RGGB': 'BG', 'GRBG': 'GB', 'GBRG': 'GR', 'BGGR': 'RG'}[pattern]
    code = getattr(cv2, f'COLOR_Bayer{opencv_name}2RGB{suffix}')
    frames = np.asarray(frames)
    if frames.ndim == 2:
        return cv2.cvtColor(np.ascontiguousarray(frames), code)
    return np.stack([cv2.cvtColor(np.ascontiguousarray(f), code) for f in frames])


class SerWriter:
    """Write a SER file frame batch by frame batch (always little-endian).

    Use as a context manager; the frame count in the header is fixed up on close, so the number
    of frames does not need to be known in advance:

        with SerWriter('out.ser', width, height, color_id=RGB, bit_depth=8) as w:
            w.write(frames)          # (n, h, w) or (n, h, w, 3) in RGB order
    """

    def __init__(self, path, width, height, color_id=MONO, bit_depth=8):
        self.path, self.width, self.height = path, width, height
        self.color_id, self.bit_depth = color_id, bit_depth
        self.planes = 3 if color_id in (RGB, BGR) else 1
        self.dtype = np.dtype('u1' if bit_depth <= 8 else '<u2')
        self.count = 0
        self._f = open(path, 'wb')
        self._f.write(self._header(0))

    def _header(self, count):
        return struct.pack(_HEADER_FMT, b'LUCAM-RECORDER', 0, self.color_id, 1, self.width,
                           self.height, self.bit_depth, count, b'\x00' * 40, b'\x00' * 40,
                           b'unlucky-imaging'.ljust(40, b'\x00'), 0, 0)

    def write(self, frames):
        frames = np.asarray(frames)
        if frames.ndim == len(self._shape()):
            frames = frames[None]
        if frames.shape[1:] != self._shape():
            raise ValueError(f'frame shape {frames.shape[1:]} != {self._shape()}')
        if self.color_id == BGR:
            frames = frames[..., ::-1]
        np.ascontiguousarray(frames, dtype=self.dtype).tofile(self._f)
        self.count += frames.shape[0]

    def _shape(self):
        return (self.height, self.width) if self.planes == 1 else (self.height, self.width, 3)

    def close(self):
        if self._f is not None:
            self._f.seek(0)
            self._f.write(self._header(self.count))
            self._f.close()
            self._f = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
