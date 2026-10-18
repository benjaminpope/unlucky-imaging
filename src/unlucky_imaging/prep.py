"""Frame selection, alignment and noise calibration of a raw planetary video.

``prepare`` turns a raw SER capture (monochrome, or raw Bayer from a colour camera) into a small
stack of the sharpest frames, cut out around the planet and lined up to the pixel, ready for
multi-frame deconvolution. Nothing is resampled: every frame is moved only by whole pixels, by
slicing, so each pixel keeps the value the sensor recorded. For a colour camera this matters
because every pixel sees one colour; moving a frame by an odd number of pixels would put the
wrong colour filter on every pixel. Shifts are therefore even for a Bayer camera, which keeps the
filter pattern identical in every frame. The leftover sub-pixel offset of each frame is recorded,
so the deconvolution can start from it.

Both camera types go through the same steps on a half-resolution "registration image": the mean
of the two green pixels of every 2x2 cell for a Bayer camera, the 2x2 mean for a mono camera.

  1. Score: the sharpness of every frame is the variance of the Laplacian of the (lightly blurred)
     registration image inside a region of interest around the planet. The planet drifts, so the
     region follows the planet's own centre in each frame. Scores are cached in ``scores.npy``.
  2. Select the sharpest ``keep`` frames.
  3. Register: each frame is cut into a window around its planet, then its translation relative
     to a reference is found by FFT cross-correlation followed by OpenCV's ECC refinement
     (sub-pixel). The reference is the sharpest frame first, then the mean of the best aligned
     frames.
  4. Crop: a fixed box with ``margin`` pixels around the planet is cut from every frame at its
     whole-pixel shift. Frames in which the planet itself would run off the sensor are dropped;
     if the box would leave any remaining frame, it is shrunk to the part common to all of them.
  5. Noise: photon transfer (pixel variance against signal, from pairs of similar frames) gives
     the gain and read noise of the camera for the noise model used in the deconvolution.

Shift convention. All shifts are (dy, dx) in native (full-resolution) pixels, +y down, +x right.
For frame j, shift_j is the position of the planet in frame j minus its position in the
reference frame (the sharpest frame, ``frame_indices[0]``). With the fixed crop box of origin
(y0, x0) and size (H, W) given in the reference frame,

    aligned_j = frame_j[y0 + dy : y0 + dy + H, x0 + dx : x0 + dx + W]

where (dy, dx) is the whole-pixel shift actually applied. The remainder
``residual_j = shift_j - applied_j`` is what is left over: in the aligned frame the planet sits at
its reference position plus the residual, aligned_j(y, x) ~ reference(y - res_y, x - res_x). The
residual is within +-1 px for a Bayer camera (even shifts) and +-0.5 px for a mono camera.

Noise model written to ``prep.json`` (per colour channel, in raw data numbers, DN):

    variance = gain * (signal - sky) + read_variance

where ``gain`` is in DN per electron, ``sky`` is the dark background level and ``read_variance``
(DN^2) is the signal-independent part, never allowed below the quantisation variance step^2/12.
"""
import contextlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import __version__, cfa, ser

_BLUR_SIGMA = 1.0        # half-resolution px; blur applied before thresholding and the Laplacian
_MASK_FRACTION = 0.2     # planet = pixels brighter than sky + this fraction of (peak - sky)
_MIN_AREA = 20           # smallest planet mask (half-resolution px) that counts as a detection
_CORE_FRACTION = 0.10    # region of interest: mean planet image above this fraction of its peak ...
_CROP_FRACTION = 0.03    # ... crop box: mean aligned image above this fraction of its peak
_FLAT_FRACTIONS = (0.004, 0.01, 0.02, 0.04)   # photon transfer: use pixels whose gradient is below
                         # this fraction of the peak signal per native pixel (steep edges would leak
                         # signal into the variance); the first value that gives a usable fit wins
_ECC_SEARCH = 8          # half-resolution px searched by the FFT cross-correlation


# --------------------------------------------------------------------------------- capture access
@dataclass
class Capture:
    """An opened SER file: its header, camera type and Bayer pattern."""
    path: Path
    header: ser.SerHeader
    camera: str              # 'bayer' or 'mono'
    pattern: str = None      # Bayer pattern at pixel (0, 0); None for mono

    @property
    def n_frames(self):
        return self.header.frame_count

    @property
    def dtype(self):
        """Integer dtype of the frames in native byte order."""
        return self.header.dtype.newbyteorder('=')

    def reg_image(self, frames):
        """Half-resolution registration image (float32): green superpixel, or 2x2 binned mono."""
        frames = np.asarray(frames)
        h, w = frames.shape[-2] // 2 * 2, frames.shape[-1] // 2 * 2   # a Bayer cell needs even size
        frames = frames[..., :h, :w]
        if self.camera == 'bayer':
            return cfa.green_superpixel(frames, self.pattern)
        return cfa.bin2(frames)

    def batch_size(self, cap_bytes=96e6):
        """Frames per read so that one batch is about cap_bytes."""
        return int(np.clip(cap_bytes // self.header.frame_bytes, 8, 250))

    def batches(self, start, stop, batch=None):
        """Yield (first_index, frames) over [start, stop), reading the next batch in the background."""
        batch = batch or self.batch_size()
        spans = [(s, min(s + batch, stop) - s) for s in range(start, stop, batch)]
        if not spans:
            return
        with ThreadPoolExecutor(1) as io:
            fut = io.submit(ser.read_frames, self.path, *spans[0], self.header)
            for i, (s, _) in enumerate(spans):
                frames = fut.result()
                if i + 1 < len(spans):
                    fut = io.submit(ser.read_frames, self.path, *spans[i + 1], self.header)
                yield s, frames


def open_capture(capture, camera='auto', pattern=None, byte_order='auto'):
    """Open a raw SER file and decide how to treat it (see ``prepare`` for the arguments)."""
    if camera not in ('auto', 'mono', 'bayer'):
        raise ValueError(f"camera must be 'auto', 'mono' or 'bayer', not {camera!r}")
    path = Path(capture).expanduser().resolve()
    header = ser.read_header(path, byte_order)
    if header.color_id in (ser.RGB, ser.BGR):
        raise ValueError(
            f'{path.name} is an RGB/BGR video: the capture program has already demosaiced it, which '
            'cannot be undone. Record the camera\'s raw output instead (mono, or raw Bayer / RAW '
            'colour mode in the capture program).')
    if not (header.is_mono or header.is_bayer):
        raise ValueError(f'{path.name}: unsupported SER ColorID {header.color_id}')
    if pattern is not None:
        pattern = cfa.check_pattern(pattern.upper())
    if camera == 'auto':
        # some capture programs label raw Bayer data as mono; an explicit pattern settles it
        camera = 'bayer' if (header.is_bayer or pattern) else 'mono'
    if camera == 'bayer':
        pattern = pattern or header.bayer_pattern
        if pattern is None:
            raise ValueError("the SER header gives no Bayer pattern: pass one, e.g. pattern='RGGB'")
    elif pattern is not None:
        raise ValueError("a Bayer pattern was given but camera='mono'")
    # a capture interrupted while recording can have fewer frames than its header claims
    on_disk = (path.stat().st_size - ser.HEADER_SIZE) // header.frame_bytes
    header.frame_count = int(min(header.frame_count, on_disk) if header.frame_count else on_disk)
    if header.frame_count < 1:
        raise ValueError(f'{path.name} contains no frames')
    return Capture(path, header, camera, pattern)


@contextlib.contextmanager
def opencv_single_threaded():
    """Parallelism here is across frames, so keep OpenCV itself to one thread meanwhile."""
    n = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(n)


# ------------------------------------------------------------------------------------ planet finding
def planet_track(img):
    """Find the planet in a half-resolution image.

    Returns (blurred, sky, mask, cy, cx): the blurred image, the sky level, the planet mask and the
    centroid of the mask in half-resolution pixels (NaN if no planet is found). The planet is every
    pixel brighter than sky + 20% of (peak - sky) after blurring; a 5x5 morphological opening drops
    hot pixels and noise specks.
    """
    blurred = cv2.GaussianBlur(img, (0, 0), _BLUR_SIGMA)
    # lower quartile of a coarse sample: robust even if the planet covers a good part of the frame
    sky = float(np.percentile(img[::4, ::4], 25))
    threshold = sky + _MASK_FRACTION * (float(blurred.max()) - sky)
    mask = cv2.morphologyEx((blurred > threshold).astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((5, 5), np.uint8))
    m = cv2.moments(mask, binaryImage=True)
    if m['m00'] < _MIN_AREA:
        return blurred, sky, mask.astype(bool), np.nan, np.nan
    return blurred, sky, mask.astype(bool), m['m01'] / m['m00'], m['m10'] / m['m00']


def extract_window(img, ic, jc, radius, fill=0.0):
    """(2R, 2R) window of img centred on pixel (ic, jc); the part outside the image is `fill`."""
    h, w = img.shape
    out = np.full((2 * radius, 2 * radius), fill, img.dtype)
    y0, x0 = ic - radius, jc - radius
    ys0, xs0, ys1, xs1 = max(y0, 0), max(x0, 0), min(y0 + 2 * radius, h), min(x0 + 2 * radius, w)
    if ys1 > ys0 and xs1 > xs0:
        out[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = img[ys0:ys1, xs0:xs1]
    return out


@dataclass
class PlanetModel:
    """What a spread of sample frames says about the planet (all in half-resolution pixels)."""
    radius: float            # distance from the centroid that contains the planet mask
    window: int              # half-size of the windows cut around the planet
    template: np.ndarray     # (2*window, 2*window) bool: planet plus a rim, centred on the centroid
    mean: np.ndarray         # (2*window, 2*window) mean sky-subtracted planet image, centroid-aligned


def sample_planet(cap, start, stop, n_sample=200):
    """Measure the planet's size and mean appearance from frames spread over [start, stop).

    The sampled frames are centred on their own centroids and averaged. Thresholding that mean
    (and growing it by a small rim for the seeing wander and the blur) gives the template of the
    region of interest used for scoring.
    """
    hh, ww = cap.header.height // 2, cap.header.width // 2
    per_frame = hh * ww * (cap.header.bytes_per_sample + 4)
    n_sample = int(np.clip(6e8 // per_frame, 30, n_sample))
    idx = np.unique(np.linspace(start, stop - 1, n_sample).astype(int))
    frames = ser.read_frames_at(cap.path, idx, cap.header)
    tracks = []
    for f in frames:
        blurred, sky, mask, cy, cx = planet_track(cap.reg_image(f))
        if np.isfinite(cy):
            ys, xs = np.nonzero(mask)
            tracks.append((blurred - sky, int(round(cy)), int(round(cx)), np.hypot(ys - cy, xs - cx).max()))
    if len(tracks) < 5:
        raise RuntimeError(f'the planet was found in only {len(tracks)} of {len(idx)} sampled frames; '
                           'is it in the field of view and bright enough?')
    radius = float(np.percentile([t[3] for t in tracks], 90))
    window = max(24, math.ceil(1.25 * radius) + 8)
    mean = np.mean([extract_window(img, ic, jc, window) for img, ic, jc, _ in tracks], axis=0)
    rim = int(np.clip(round(0.08 * radius), 3, 8))
    core = (mean > _CORE_FRACTION * mean.max()).astype(np.uint8)
    template = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim + 1, 2 * rim + 1)))
    return PlanetModel(radius, window, template.astype(bool), mean.astype(np.float32))


# ------------------------------------------------------------------------------------- 1. scoring
def _roi_values(lap, template, ic, jc, radius):
    """Values of `lap` inside the template placed on pixel (ic, jc); the part off the image is skipped."""
    h, w = lap.shape
    y0, x0 = ic - radius, jc - radius
    ys0, xs0, ys1, xs1 = max(y0, 0), max(x0, 0), min(y0 + 2 * radius, h), min(x0 + 2 * radius, w)
    if ys1 <= ys0 or xs1 <= xs0:
        return lap[:0, 0]
    return lap[ys0:ys1, xs0:xs1][template[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0]]


def score_frames(cap, n, model, threads, log):
    """Sharpness score of each of the first n frames (NaN where the planet is not found)."""
    def score(frame):
        blurred, _, _, cy, cx = planet_track(cap.reg_image(frame))
        if not np.isfinite(cy):
            return np.nan
        lap = cv2.Laplacian(blurred, cv2.CV_32F, ksize=1)
        vals = _roi_values(lap, model.template, int(round(cy)), int(round(cx)), model.window)
        return float(np.var(vals)) if vals.size > 10 else np.nan

    scores = np.full(n, np.nan, np.float32)
    t0 = time.time()
    with ThreadPoolExecutor(threads) as pool:
        for i, (s, frames) in enumerate(cap.batches(0, n)):
            scores[s:s + len(frames)] = list(pool.map(score, frames))
            if i % 10 == 0:
                log(f'  scored {s + len(frames)}/{n} frames ({time.time() - t0:.0f} s)')
    log(f'scored {n} frames in {time.time() - t0:.1f} s; {int(np.isnan(scores).sum())} without a planet')
    return scores


def _cache_key(cap, n):
    st = cap.path.stat()
    return dict(capture=str(cap.path), file_size=st.st_size, mtime=st.st_mtime, frames_scored=int(n),
                camera=cap.camera, pattern=cap.pattern, little_endian=bool(cap.header.little_endian))


def load_or_score(cap, n, model, out_dir, threads, log):
    """Scores from out_dir/scores.npy if scores.json says they belong to this capture, else computed."""
    f_npy, f_json = out_dir / 'scores.npy', out_dir / 'scores.json'
    key = _cache_key(cap, n)
    try:
        if json.loads(f_json.read_text()) == key:
            scores = np.load(f_npy)
            if scores.shape == (n,):
                log(f'using cached scores from {f_npy}')
                return scores
    except (OSError, ValueError):
        pass
    scores = score_frames(cap, n, model, threads, log)
    np.save(f_npy, scores)
    f_json.write_text(json.dumps(key, indent=1))
    return scores


# ---------------------------------------------------------------------------------- 3. registration
def register(cap, idx, window, threads, log):
    """Sub-pixel translation of the frames `idx` (sharpest first) relative to the first one.

    Each frame is cut into a (2*window)^2 half-resolution window around its integer planet centroid
    (sky-subtracted, blurred). The window's shift relative to a reference is found in two steps:
    the peak of an FFT cross-correlation (Hann-windowed, within +-8 px) as a starting point, then
    OpenCV's ECC maximisation of the correlation over a translation, which weights the image by its
    gradient and so by its signal-to-noise. Pass 1 uses the sharpest frame as reference; pass 2
    the mean of the best 100 frames aligned by pass 1.

    Returns (ic, jc, shift, cc, reference): integer centroids (half-res px), shift (K, 2) = (dy, dx)
    of the planet relative to frame idx[0] in half-resolution pixels, ECC correlation per frame
    (0 where ECC failed and the integer FFT start was kept), and the pass-2 reference window.
    """
    K, R = len(idx), window
    wins = np.empty((K, 2 * R, 2 * R), np.float32)
    ic, jc = np.empty(K, int), np.empty(K, int)
    order = np.argsort(idx)                       # read in file order
    batch = cap.batch_size() // 2
    for c in range(0, K, batch):
        pos = order[c:c + batch]
        frames = ser.read_frames_at(cap.path, idx[pos], cap.header)
        for p, frame in zip(pos, frames):
            blurred, sky, _, cy, cx = planet_track(cap.reg_image(frame))
            ic[p], jc[p] = int(round(cy)), int(round(cx))
            wins[p] = extract_window(blurred - np.float32(sky), ic[p], jc[p], R)
    hann = np.outer(np.hanning(2 * R), np.hanning(2 * R)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    s = _ECC_SEARCH

    def estimate(ref, ref_ft, win, init=None):
        """(dy, dx, cc) such that win(x) = ref(x - shift)."""
        if init is None:
            corr = np.fft.fftshift(np.fft.ifft2(np.conj(ref_ft) * np.fft.fft2(win * hann)).real)
            sub = corr[R - s:R + s + 1, R - s:R + s + 1]
            iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
            init = (iy - s, ix - s)
        warp = np.float32([[1, 0, init[1]], [0, 1, init[0]]])
        try:
            cc, warp = cv2.findTransformECC(ref, win, warp, cv2.MOTION_TRANSLATION, criteria, None, 5)
        except cv2.error:
            return float(init[0]), float(init[1]), 0.0
        return float(warp[1, 2]), float(warp[0, 2]), float(cc)

    def run(pool, ref, inits=None):
        ref_ft = np.fft.fft2(ref * hann)
        jobs = [(wins[k], None if inits is None else inits[k]) for k in range(K)]
        return np.array(list(pool.map(lambda j: estimate(ref, ref_ft, *j), jobs)))

    with ThreadPoolExecutor(threads) as pool:
        p1 = run(pool, wins[0])
        n_ref = min(100, K)
        acc = np.zeros((2 * R, 2 * R), np.float64)
        for k in range(n_ref):                    # move each of the best frames onto the first
            acc += cv2.warpAffine(wins[k], np.float32([[1, 0, -p1[k, 1]], [0, 1, -p1[k, 0]]]),
                                  (2 * R, 2 * R), flags=cv2.INTER_CUBIC)
        reference = (acc / n_ref).astype(np.float32)
        p2 = run(pool, reference, inits=[(a, b) for a, b, _ in p1])
    shift = np.stack([ic - ic[0], jc - jc[0]], axis=1) + p2[:, :2]
    log(f'registered {K} frames: ECC correlation median {np.median(p2[:, 2]):.3f}, '
        f'min {p2[:, 2].min():.3f}, {int((p2[:, 2] == 0).sum())} ECC failures')
    return ic, jc, shift, p2[:, 2], reference


def planet_bbox(mean):
    """Bounding box (row_min, row_max, col_min, col_max), maxima exclusive, of the planet in a mean
    planet image: the pixels above 3% of its peak, after subtracting the background found at the
    image border."""
    ref = mean - np.median(np.concatenate([mean[0], mean[-1], mean[:, 0], mean[:, -1]]))
    mask = (ref > _CROP_FRACTION * ref.max()).astype(np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))   # drop hot pixels
    rr, cc = np.nonzero(opened if opened.any() else mask)
    return rr.min(), rr.max() + 1, cc.min(), cc.max() + 1


def crop_box(reference, window, ic0, jc0, margin, shape, bayer):
    """Fixed crop box (y0, x0, H, W) in native pixels of the reference frame.

    The box encloses the planet in the mean reference (pixels above 3% of its peak) plus `margin`
    native pixels. Its size is even; its origin is even for a Bayer camera so that the colour filter
    pattern is unchanged. It is clamped to lie inside the frame.
    """
    r0, r1, c0, c1 = planet_bbox(reference)
    origin = 2 * np.array([ic0 - window, jc0 - window])        # native pixel of window pixel (0, 0)
    lo = origin + 2 * np.array([r0, c0]) - margin
    hi = origin + 2 * np.array([r1, c1]) + margin
    quantum = 2 if bayer else 1
    size = hi - lo
    size = np.minimum(size + size % 2, np.array(shape) // 2 * 2)
    y0x0 = np.clip(lo, 0, np.array(shape) - size) // quantum * quantum
    return int(y0x0[0]), int(y0x0[1]), int(size[0]), int(size[1])


def fit_box(box, applied, shape, bayer):
    """Shrink box (y0, x0, H, W) to the part that lies inside every frame after that frame's
    whole-pixel shift; keeps an even origin (Bayer) and an even size."""
    y0, x0, h, w = box
    q = 2 if bayer else 1
    lo = np.maximum([y0, x0], -applied.min(axis=0))                          # frame start >= 0
    hi = np.minimum([y0 + h, x0 + w], np.array(shape) - applied.max(axis=0))  # frame end <= size
    lo = -(-lo // q) * q                                                       # round up to the quantum
    size = (hi - lo) // 2 * 2
    return int(lo[0]), int(lo[1]), int(size[0]), int(size[1])


# ----------------------------------------------------------------------------------------- 5. noise
def channel_sites(pattern):
    """Pixel positions (dy, dx) within a 2x2 cell for each of R, G, B; one site (0, 0) for mono."""
    if pattern is None:
        return [[(0, 0)]]
    return [[(int(y), int(x)) for y, x in np.argwhere(m)] for m in cfa.channel_masks(pattern, (2, 2))]


def far_sky(cap, frame, centre, exclude):
    """Sky level of one frame per channel: median of the pixels farther than `exclude` native px
    (in y or in x) from the planet centre, taken on a coarse grid of pixels of each channel."""
    stride = 8 if cap.camera == 'bayer' else 4
    cy, cx = centre
    levels = []
    for chan_sites in channel_sites(cap.pattern):
        samples = []
        for r0, c0 in chan_sites:
            sub = frame[r0::stride, c0::stride]
            far = ((np.abs(r0 + stride * np.arange(sub.shape[0]) - cy) > exclude)[:, None]
                   | (np.abs(c0 + stride * np.arange(sub.shape[1]) - cx) > exclude)[None, :])
            samples.append(sub[far])
        samples = np.concatenate(samples)
        # no far pixels (planet fills the frame): fall back on the darkest quarter
        levels.append(np.median(samples) if samples.size >= 100 else np.percentile(frame, 25))
    return levels


def pair_frames(residual):
    """Greedy pairing of frames with similar sub-pixel position and similar sharpness rank.

    Frames are sharpest first, so the index is the rank. Pairs of similar frames share nearly the
    same seeing blur and sub-pixel position, so their difference is almost pure noise.
    """
    from scipy.spatial import cKDTree
    K = len(residual)
    X = np.column_stack([residual[:, 0], residual[:, 1], 0.5 * np.arange(K) / K])
    k = min(8, K)
    dist, nbr = cKDTree(X).query(X, k=k)
    edges = sorted((dist[i, j], i, nbr[i, j]) for i in range(K) for j in range(1, k) if i < nbr[i, j])
    used, pairs = set(), []
    for _, i, j in edges:
        if i not in used and j not in used:
            used.update((i, j))
            pairs.append((i, j))
    return np.array(pairs)


def _pair_variance(sub, pa, pb):
    """Noise variance per pixel of `sub` (K, h, w) from the paired frames pa, pb.

    Half the 4-sigma-clipped mean of (a - b)^2 over the pairs; the clipping keeps the occasional
    seeing outlier from inflating the variance. Done in blocks of rows to bound memory.
    """
    K, h, w = sub.shape
    out = np.empty((h, w), np.float32)
    rows = max(1, int(6e7 // (len(pa) * w * 4)))
    for r in range(0, h, rows):
        d = sub[pa, r:r + rows].astype(np.float32) - sub[pb, r:r + rows]
        d2 = d * d
        v = d2.mean(0)
        for _ in range(2):
            keep = d2 <= 16 * v
            v = (d2 * keep).sum(0) / np.maximum(keep.sum(0), 1)
        out[r:r + rows] = v / 2
    return out


def fit_photon_transfer(mean, var, flat, sky, n_bins=24, min_bins=6):
    """Fit var = gain * (mean - sky) + read_variance to binned pixel variances.

    Pixels are binned by mean signal (equal-width bins from the 1st to the 99.5th percentile of the
    flat pixels); the variance of a bin is the median over its pixels, weighted in the fit by its
    standard error. Returns (gain, read_variance, chi2_per_bin), or None if fewer than `min_bins` bins
    have enough (30) pixels.
    """
    edges = np.linspace(np.percentile(mean, 1), np.percentile(mean[flat], 99.5), n_bins + 1)
    x, y, se = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = flat & (mean >= lo) & (mean < hi)
        if sel.sum() >= 30:
            x.append(mean[sel].mean())
            y.append(np.median(var[sel]))
            se.append(1.2533 * var[sel].std() / np.sqrt(sel.sum()))   # standard error of a median
    if len(x) < min_bins:
        return None
    x, y, se = np.array(x) - sky, np.array(y), np.maximum(se, 1e-6)
    A = np.column_stack([x, np.ones_like(x)]) / se[:, None]
    coef = np.linalg.lstsq(A, y / se, rcond=None)[0]
    chi2 = float(np.sum((A @ coef - y / se) ** 2))
    return float(coef[0]), float(coef[1]), chi2 / len(x)


def photon_transfer(stack, pattern, residual, sky, step, log):
    """Gain (DN/e-) and read variance (DN^2) per channel; None entries where the fit failed."""
    lattice = 1 if pattern is None else 2         # spacing of one channel's pixels in the stack
    sites = channel_sites(pattern)
    names = 'RGB' if pattern else ['mono']
    gains, read_vars = [], []
    pairs = pair_frames(residual) if len(stack) >= 4 else np.empty((0, 2), int)
    for ch, chan_sites in enumerate(sites):
        result = None
        if len(pairs) >= 2:
            means, variances, grads = [], [], []
            for r0, c0 in chan_sites:
                sub = stack[:, r0::lattice, c0::lattice]
                m = sub.mean(0, dtype=np.float64)
                means.append(m)
                variances.append(_pair_variance(sub, pairs[:, 0], pairs[:, 1]))
                grads.append(np.hypot(*np.gradient(m)) / lattice)          # DN per native pixel
            m, v, g = (np.concatenate([a.ravel() for a in arrs]) for arrs in (means, variances, grads))
            peak = np.percentile(m, 99.5) - sky[ch]
            for fraction in _FLAT_FRACTIONS:
                result = fit_photon_transfer(m, v, g < fraction * peak, sky[ch])
                if result is not None:
                    break
        if result is None or result[0] <= 0:
            log(f'  photon transfer {names[ch]}: fit failed (too few frames or flat pixels)')
            gains.append(None)
            read_vars.append(None)
            continue
        gain, read_var, chi2 = result
        read_var = max(read_var, step ** 2 / 12)         # the data cannot show less than quantisation noise
        log(f'  photon transfer {names[ch]}: gain {gain:.4g} DN/e-, read variance {read_var:.3g} DN^2 '
            f'(fit chi2/N_bins {chi2:.2f})')
        gains.append(gain)
        read_vars.append(read_var)
    return gains, read_vars


def quantization_step(cap, n, n_sample=16):
    """Spacing of the values the camera can output: the gcd of the distinct values in sample frames.

    8-bit data give 1; 12-bit data stored in 16 bits (shifted left by 4) give 16.
    """
    idx = np.unique(np.linspace(0, n - 1, n_sample).astype(int))
    present = np.flatnonzero(np.bincount(ser.read_frames_at(cap.path, idx, cap.header).ravel()))
    present = present[present > 0]
    return int(np.gcd.reduce(present)) if len(present) >= 8 else 1


# ---------------------------------------------------------------------------------------- preview
def display_rgb(rgb, low=None):
    """(H, W, 3) -> [0, 1] display image: per channel, `low` (default the 1st percentile) to the 99.9th."""
    low = np.percentile(rgb, 1, axis=(0, 1)) if low is None else np.asarray(low)
    high = np.percentile(rgb, 99.9, axis=(0, 1))
    return np.clip((rgb - low) / np.maximum(high - low, 1e-9), 0, 1)


def write_preview(path, mean, pattern, sky):
    """Mean of the aligned stack: colour composite and per-channel panels for Bayer, one panel for mono."""
    from matplotlib.figure import Figure
    if pattern is None:
        fig = Figure(figsize=(6.5, 5.5))
        ax = fig.subplots()
        im = ax.imshow(mean - sky[0], cmap='gray', vmin=0, vmax=np.percentile(mean - sky[0], 99.9))
        ax.set_title('Mean of aligned frames (sky subtracted)')
        fig.colorbar(im, ax=ax, label='signal [DN]')
        axes = [ax]
    else:
        rgb = cfa.bilinear_demosaic(mean, pattern).numpy().transpose(1, 2, 0) - np.asarray(sky, np.float32)
        fig = Figure(figsize=(17, 4.6))
        axes = fig.subplots(1, 4)
        axes[0].imshow(display_rgb(rgb, low=0))
        axes[0].set_title('Bilinear demosaic, each channel scaled to its 99.9th percentile', fontsize=8)
        for ch, ax in enumerate(axes[1:]):
            im = ax.imshow(rgb[..., ch], cmap='gray', vmin=0, vmax=np.percentile(rgb[..., ch], 99.9))
            ax.set_title('RGB'[ch] + ' (sky subtracted)')
            fig.colorbar(im, ax=ax, label=f"{'RGB'[ch]} signal [DN]")
    for ax in axes:
        ax.set_xlabel('x [px]')
        ax.set_ylabel('y [px]')
    fig.tight_layout()
    fig.savefig(path, dpi=100)


# --------------------------------------------------------------------------------------- entry point
def prepare(capture, out_dir, keep=1000, max_frames=None, camera='auto', pattern=None,
            byte_order='auto', threads=4, margin=24, log=print):
    """Select, align and crop the sharpest frames of a raw SER video and calibrate its noise.

    capture: path to a raw SER video, mono (ColorID 0) or raw Bayer (ColorID 8-11). RGB videos are
        rejected: the camera's raw output is needed.
    out_dir: output directory (created); see below for the files written.
    keep: number of sharpest frames to align and save.
    max_frames: only consider the first N frames (quick tests).
    camera: 'auto' (from the SER header; a given `pattern` also means Bayer), 'mono' or 'bayer'.
    pattern: Bayer pattern at pixel (0, 0), e.g. 'RGGB', to override a wrong header.
    byte_order: 'auto', 'header', 'little' or 'big' (16-bit data only; see ser.read_header).
    threads: worker threads for scoring and registration.
    margin: native pixels kept around the planet in the crop.
    log: function called with progress messages.

    Writes to out_dir:
      scores.npy, scores.json   sharpness of every considered frame, and what they were computed from;
                                a rerun on the same capture skips scoring
      aligned_stack.npy         (K, H, W) integer array, sharpest frame first (the raw mosaic for a
                                Bayer camera)
      prep.json                 frame indices, scores, shifts (module docstring), crop, sky, noise
      preview.png               mean of the aligned stack
    Returns the contents of prep.json as a dict.
    """
    cap = open_capture(capture, camera, pattern, byte_order)
    bayer = cap.camera == 'bayer'
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = cap.n_frames if max_frames is None else min(int(max_frames), cap.n_frames)
    log(f'{cap.path.name}: {cap.header.width}x{cap.header.height}, {cap.header.bit_depth}-bit, '
        f'{cap.camera}{" " + cap.pattern if bayer else ""}, {n} of {cap.n_frames} frames considered')
    with opencv_single_threaded():
        step = quantization_step(cap, n)
        model = sample_planet(cap, 0, n)
        log(f'planet radius ~{2 * model.radius:.0f} native px; quantisation step {step} DN')
        scores = load_or_score(cap, n, model, out_dir, threads, log)

        # 2. the sharpest frames, best first
        valid = np.flatnonzero(np.isfinite(scores))
        idx = valid[np.argsort(scores[valid])[::-1][:max(1, int(keep))]]

        # 3. registration
        ic, jc, shift_half, cc, reference = register(cap, idx, model.window, threads, log)
        shift = 2 * shift_half                                    # native pixels, sub-pixel
        # whole-pixel shifts: even for Bayer (so the filter pattern is unchanged), else nearest
        applied = 2 * np.rint(shift_half).astype(int) if bayer else np.rint(shift).astype(int)
        residual = shift - applied
        shape = (cap.header.height, cap.header.width)
        box = crop_box(reference, model.window, ic[0], jc[0], margin, shape, bayer)
        planet = crop_box(reference, model.window, ic[0], jc[0], 0, shape, bayer)

        # 4. drop frames in which the planet itself would leave the frame, then shrink the box (if
        # needed) so that it lies inside every remaining frame at that frame's shift
        py0, px0, ph, pw = planet
        inside = ((py0 + applied[:, 0] >= 0) & (px0 + applied[:, 1] >= 0)
                  & (py0 + ph + applied[:, 0] <= shape[0]) & (px0 + pw + applied[:, 1] <= shape[1]))
        if not inside.any():
            raise RuntimeError('no frame can be cropped around the planet inside the frame')
        if not inside.all():
            log(f'  dropped {int((~inside).sum())} frames in which the planet runs off the frame edge')
        idx, ic, jc, cc, residual, applied = (a[inside] for a in (idx, ic, jc, cc, residual, applied))
        y0, x0, H, W = fit_box(box, applied, shape, bayer)
        if (H, W) != tuple(box[2:]):
            log(f'  crop box reduced from {box[2]}x{box[3]} to {H}x{W} px to stay inside every frame')
        ys, xs = y0 + applied[:, 0], x0 + applied[:, 1]
        K = len(idx)
        if K == 0:
            raise RuntimeError('no frame can be cropped around the planet inside the frame')
        stack = np.empty((K, H, W), cap.dtype)
        exclude = 1.3 * 2 * model.radius + margin          # sky: farther than this from the planet
        sky_per_frame = np.empty((K, 3 if bayer else 1))
        order = np.argsort(idx)
        batch = cap.batch_size() // 2
        for c in range(0, K, batch):
            pos = order[c:c + batch]
            frames = ser.read_frames_at(cap.path, idx[pos], cap.header)
            for p, frame in zip(pos, frames):
                stack[p] = frame[ys[p]:ys[p] + H, xs[p]:xs[p] + W]        # whole-pixel slice only
                # planet centre in native pixel coordinates (middle of its half-resolution pixel)
                sky_per_frame[p] = far_sky(cap, frame, (2 * ic[p] + 0.5, 2 * jc[p] + 0.5), exclude)
        sky = np.median(sky_per_frame, axis=0)

        # 5. noise
        crop_pattern = cfa.pattern_at(cap.pattern, y0, x0) if bayer else None
        log(f'crop {H}x{W} px at (y0, x0) = ({y0}, {x0}); {K} frames; sky '
            f'{", ".join(f"{s:.2f}" for s in sky)} DN; residual std (dy, dx) '
            f'{residual[:, 0].std():.3f}, {residual[:, 1].std():.3f} px')
        gains, read_vars = photon_transfer(stack, crop_pattern, residual, sky, step, log)

    np.save(out_dir / 'aligned_stack.partial.npy', stack)
    (out_dir / 'aligned_stack.partial.npy').replace(out_dir / 'aligned_stack.npy')
    write_preview(out_dir / 'preview.png', stack.mean(0, dtype=np.float64).astype(np.float32), crop_pattern, sky)

    result = {
        'capture': str(cap.path),
        'camera': cap.camera,
        'pattern': crop_pattern,
        'bit_depth': int(cap.header.bit_depth),
        'dtype': str(cap.dtype),
        'quantization_step': step,
        'frames_scored': int(n),
        'frame_indices': idx.tolist(),
        'scores': [float(scores[i]) for i in idx],
        'shifts': applied.tolist(),
        'residual_shifts': residual.tolist(),
        'registration_cc': cc.tolist(),
        'crop_origin': [y0, x0],
        'crop_size': [H, W],
        'sky': [float(s) for s in sky],
        'noise': {'gain': gains, 'read_variance': read_vars,
                  'model': 'variance = gain * (signal - sky) + read_variance'},
        'version': __version__,
    }
    (out_dir / 'prep.json').write_text(json.dumps(result, indent=1))
    log(f'wrote {out_dir / "aligned_stack.npy"}, prep.json, preview.png')
    return result
