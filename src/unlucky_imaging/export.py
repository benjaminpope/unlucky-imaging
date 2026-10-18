"""Centre and crop a planetary video on the planet, to stack it in other software.

``export_centered`` does what PIPP's "centre object and crop" step does. Every frame of the video is
kept, in order. The planet is located in each frame, and a box of fixed size that follows it is cut
out and written to a new SER file. Stacking programs such as AutoStakkert then no longer have to cope
with a planet that drifts across a large frame.

The box only ever moves by whole pixels (slicing, no resampling), and by an even number of pixels for
a Bayer camera so that the colour filter pattern of every pixel is the same in every frame. The
colour data can be written as the original raw mosaic (``demosaic='raw'``, best for stacking programs
that debayer themselves) or demosaiced to RGB. A monochrome camera always writes a monochrome file.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import cfa, ser
from .prep import (open_capture, opencv_single_threaded, planet_bbox, planet_track, sample_planet,
                   display_rgb)

_MARGIN = 24        # native pixels between the planet and the edge of the default box
_JUMP = 8           # half-resolution px: a centroid farther than this from its neighbours is an outlier
_THREADS = 4
_PAD = 4            # native pixels (even) read beyond the box so the demosaic sees real neighbours


def track_planet(cap, start, stop, log):
    """Planet centroid (cy, cx) in half-resolution pixels of each frame in [start, stop); NaN if lost."""
    centroid = np.full((stop - start, 2), np.nan)

    def find(frame):
        _, _, _, cy, cx = planet_track(cap.reg_image(frame))
        return cy, cx

    t0 = time.time()
    with ThreadPoolExecutor(_THREADS) as pool:
        for i, (s, frames) in enumerate(cap.batches(start, stop)):
            centroid[s - start:s - start + len(frames)] = list(pool.map(find, frames))
            if i % 10 == 0:
                log(f'  tracked {s - start + len(frames)}/{stop - start} frames ({time.time() - t0:.0f} s)')
    return centroid


def robust_centroids(centroid):
    """Fill the gaps and remove the outliers of a centroid track.

    Frames where the planet was lost (NaN) are filled by linear interpolation in time. A centroid
    more than 8 half-resolution px from the median of its 11 neighbouring frames (a wrong detection)
    is replaced by that median. Returns the cleaned track and the number of frames changed.
    """
    from scipy.ndimage import median_filter
    clean = centroid.copy()
    changed = np.zeros(len(clean), bool)
    for axis in range(2):
        a = clean[:, axis]
        bad = ~np.isfinite(a)
        if bad.all():
            raise RuntimeError('the planet was not found in any frame')
        a[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), a[~bad])
        median = median_filter(a, size=11, mode='nearest')
        jump = np.abs(a - median) > _JUMP
        a[jump] = median[jump]
        changed |= bad | jump
    return clean, int(changed.sum())


def default_box_size(cap, start, stop, shape):
    """Even (H, W) that holds the planet around its centroid, from frames spread over the range.

    Uses the mean planet image of ``sample_planet`` (centroid-aligned, so the box centre is the
    centroid): the farthest extent of the planet from the centre on each axis, plus a margin.
    """
    model = sample_planet(cap, start, stop)
    r0, r1, c0, c1 = planet_bbox(model.mean)
    centre = model.window + 0.5                                    # centroid pixel centre, window coords
    half = 2 * np.array([max(centre - r0, r1 - centre), max(centre - c0, c1 - centre)])
    size = 2 * np.ceil(half + _MARGIN).astype(int)
    return tuple(int(v) for v in np.minimum(size, np.array(shape) // 2 * 2))


def box_origins(centroid, size, shape, bayer):
    """Top-left corner (y0, x0) of the box in every frame, as whole native pixels.

    The box is centred on the planet; its origin is rounded to an even pixel for a Bayer camera and
    clamped so that the box stays inside the frame. Returns (origins, number of boxes clamped).
    """
    quantum = 2 if bayer else 1
    centre = 2 * centroid + 1                  # native pixel-edge coordinates of the planet centre
    wanted = np.rint((centre - np.array(size) / 2) / quantum).astype(int) * quantum
    clamped = np.clip(wanted, 0, np.array(shape) - size) // quantum * quantum
    return clamped, int((clamped != wanted).any(axis=1).sum())


def crop_frame(frame, y0, x0, H, W, pattern, method):
    """The (H, W) box at (y0, x0): a plain slice, or demosaiced to RGB if `method` is not None.

    The demosaic is run on the box plus a few pixels of surroundings so that the box edge is
    interpolated from real neighbours, and the surroundings are then cut off again.
    """
    if method is None:
        return frame[y0:y0 + H, x0:x0 + W]
    h, w = frame.shape
    top, left = min(_PAD, y0), min(_PAD, x0)
    bottom, right = min(_PAD, h - (y0 + H)), min(_PAD, w - (x0 + W))
    rgb = ser.debayer(np.ascontiguousarray(frame[y0 - top:y0 + H + bottom, x0 - left:x0 + W + right]),
                      pattern, method)
    return rgb[top:top + H, left:left + W]


def write_preview(path, shots, pattern, title):
    """Quick look at a few output frames: a colour composite (colour output) above signal panels with
    colour bars. `shots` is a list of (label, frame) with a mono or raw mosaic frame (H, W), or an
    RGB frame (H, W, 3)."""
    from matplotlib.figure import Figure
    colour = shots[0][1].ndim == 3 or pattern is not None
    rows = 2 if colour else 1
    fig = Figure(figsize=(4.6 * len(shots), 4.3 * rows))
    axes = np.atleast_2d(fig.subplots(rows, len(shots), squeeze=False))
    for k, (label, frame) in enumerate(shots):
        if colour:
            rgb = frame if frame.ndim == 3 else cfa.bilinear_demosaic(frame.astype(np.float32), pattern).numpy().transpose(1, 2, 0)
            axes[0, k].imshow(display_rgb(rgb.astype(np.float32)))
            axes[0, k].set_title(label + ' (colour composite)', fontsize=9)
        signal = frame[..., 1] if frame.ndim == 3 else frame            # green of RGB, else the mosaic / mono
        im = axes[-1, k].imshow(signal, cmap='gray', vmin=0, vmax=np.percentile(signal, 99.9))
        axes[-1, k].set_title(label + (' (G channel)' if frame.ndim == 3 else ''), fontsize=9)
        fig.colorbar(im, ax=axes[-1, k], label='signal [DN]')
    for ax in axes.ravel():
        ax.set_xlabel('x [px]')
        ax.set_ylabel('y [px]')
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=90)


def export_centered(capture, out_path, size=None, demosaic='ea', start=0, count=None,
                    byte_order='auto', log=print):
    """Write a SER file of fixed-size boxes cut around the planet in every frame (see module docstring).

    capture: raw SER video, mono or raw Bayer (RGB videos are rejected).
    out_path: the SER file to write; a preview PNG is written next to it (<name>_preview.png).
    size: (H, W) of the box in pixels (even for a Bayer camera). Default: the planet's extent over
        frames sampled across the range, plus a margin, rounded to even numbers.
    demosaic: 'raw' keeps the undemosaiced Bayer mosaic; 'bilinear', 'ea' (edge-aware) or 'vng'
        write RGB. 'vng' needs 8-bit data. Ignored for a monochrome camera, which writes mono.
    start, count: first frame and number of frames to export (default: through the end).
    byte_order: 'auto', 'header', 'little' or 'big' (16-bit data only; see ser.read_header).
    log: function called with progress messages.

    The output has the bit depth of the input. Frames are streamed in batches, so memory does not
    depend on the number of frames. Returns a summary dict.
    """
    if demosaic not in ('raw', 'bilinear', 'ea', 'vng'):
        raise ValueError(f"demosaic must be 'raw', 'bilinear', 'ea' or 'vng', not {demosaic!r}")
    cap = open_capture(capture, byte_order=byte_order)
    h = cap.header
    bayer = cap.camera == 'bayer'
    if bayer and demosaic == 'vng' and h.bytes_per_sample > 1:
        raise ValueError("demosaic='vng' works on 8-bit data only; use 'ea' or 'bilinear'")
    if not 0 <= start < cap.n_frames:
        raise ValueError(f'start={start} is outside the {cap.n_frames} frames of the video')
    stop = cap.n_frames if count is None else min(start + int(count), cap.n_frames)
    n = stop - start
    shape = (h.height, h.width)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log(f'{cap.path.name}: exporting frames {start}..{stop - 1} ({cap.camera}'
        f'{" " + cap.pattern if bayer else ""}, {h.bit_depth}-bit)')

    with opencv_single_threaded():
        # 1. where is the planet in every frame
        centroid, n_fixed = robust_centroids(track_planet(cap, start, stop, log))
        # 2. the box
        if size is None:
            size = default_box_size(cap, start, stop, shape)
        H, W = (int(v) for v in size)
        quantum = 2 if bayer else 1
        if H % quantum or W % quantum or H < 2 or W < 2:
            raise ValueError(f'size {size} must be at least 2x2 and even for a Bayer camera')
        if H > h.height or W > h.width:
            raise ValueError(f'size {size} is larger than the frame {shape}')
        origins, n_clamped = box_origins(centroid, (H, W), shape, bayer)
        log(f'box {H}x{W} px; origin y {origins[:, 0].min()}..{origins[:, 0].max()}, '
            f'x {origins[:, 1].min()}..{origins[:, 1].max()}; {n_fixed} centroids repaired, '
            f'{n_clamped} boxes clamped to the frame')

        # 3. write: raw mosaic and mono keep the data as recorded; RGB is demosaiced per frame
        method = demosaic if bayer and demosaic != 'raw' else None
        if not bayer:
            color_id, pattern = ser.MONO, None
        elif method is None:
            pattern = cfa.pattern_at(cap.pattern, int(origins[0, 0]), int(origins[0, 1]))
            color_id = ser.PATTERN_TO_ID[pattern]
        else:
            pattern, color_id = cap.pattern, ser.RGB      # even origins leave the capture's pattern unchanged
        shot_ids = sorted({0, n // 2, n - 1})
        shots = []
        t0 = time.time()
        with ser.SerWriter(out_path, W, H, color_id=color_id, bit_depth=h.bit_depth) as writer:
            for s, frames in cap.batches(start, stop):
                boxes = [crop_frame(f, *origins[s - start + k], H, W, cap.pattern, method)
                         for k, f in enumerate(frames)]
                writer.write(np.stack(boxes))
                shots += [(f'output frame {i} (capture frame {start + i})', boxes[i - (s - start)].copy())
                          for i in shot_ids if 0 <= i - (s - start) < len(boxes)]
                if ((s - start) // cap.batch_size()) % 10 == 0:
                    log(f'  wrote {s - start + len(frames)}/{n} frames ({time.time() - t0:.0f} s)')
    preview = out_path.with_name(out_path.stem + '_preview.png')
    write_preview(preview, shots, pattern if bayer and method is None else None,
                  f'{cap.path.name}: centred box {H}x{W} px, '
                  + ('mono' if not bayer else f'raw {pattern}' if method is None else f'{method} RGB'))
    log(f'wrote {out_path} ({out_path.stat().st_size / 1e6:.0f} MB) and {preview.name}')
    return {
        'output': str(out_path),
        'preview': str(preview),
        'frames_written': n,
        'first_frame': start,
        'box_size': [H, W],
        'origin_min': [int(v) for v in origins.min(axis=0)],
        'origin_max': [int(v) for v in origins.max(axis=0)],
        'color_id': int(color_id),
        'bit_depth': int(h.bit_depth),
        'centroids_repaired': n_fixed,
        'boxes_clamped': n_clamped,
    }
