"""Colour filter array (Bayer pattern) helpers.

A colour CMOS sensor puts a red, green or blue filter over each pixel in a repeating 2x2 cell.
The pattern is named by the filters at pixels (0,0), (0,1), (1,0), (1,1) of that cell, e.g.
'RGGB'. Red and blue are each sampled on one pixel in four, green on two in four.

Channel order everywhere in this package is (R, G, B).
"""
import numpy as np
import torch

PATTERNS = ('RGGB', 'GRBG', 'GBRG', 'BGGR')
_CHANNEL = {'R': 0, 'G': 1, 'B': 2}
_SITES = ((0, 0), (0, 1), (1, 0), (1, 1))


def check_pattern(pattern):
    if pattern not in PATTERNS:
        raise ValueError(f'unknown Bayer pattern {pattern!r}; expected one of {PATTERNS}')
    return pattern


def pattern_at(pattern, y0, x0):
    """Pattern of a crop of a mosaic whose top-left corner is pixel (y0, x0) of the original.

    Even offsets leave the pattern unchanged; odd offsets swap rows and/or columns of the cell.
    """
    check_pattern(pattern)
    cell = {site: pattern[i] for i, site in enumerate(_SITES)}
    return ''.join(cell[((y0 + dy) % 2, (x0 + dx) % 2)] for dy, dx in _SITES)


def channel_masks(pattern, shape):
    """(3, H, W) float32 masks, 1 where the pixel sees R, G or B respectively."""
    check_pattern(pattern)
    h, w = shape
    masks = np.zeros((3, h, w), np.float32)
    for (dy, dx), colour in zip(_SITES, pattern):
        masks[_CHANNEL[colour], dy::2, dx::2] = 1.0
    return masks


def _site(pattern, colour, which=0):
    return [s for s, c in zip(_SITES, pattern) if c == colour][which]


def green_superpixel(frames, pattern):
    """Half-resolution green image: the mean of the two green pixels of every 2x2 cell.

    Input (..., H, W) with H, W even; output (..., H/2, W/2) float32. Used for frame scoring and
    registration, where an image with no colour structure is wanted.
    """
    f = np.asarray(frames, dtype=np.float32)
    (y1, x1), (y2, x2) = _site(pattern, 'G', 0), _site(pattern, 'G', 1)
    return 0.5 * (f[..., y1::2, x1::2] + f[..., y2::2, x2::2])


def superpixel_rgb(frames, pattern):
    """Half-resolution RGB (..., H/2, W/2, 3): each 2x2 cell becomes one pixel, no interpolation."""
    f = np.asarray(frames, dtype=np.float32)
    (ry, rx), (by, bx) = _site(pattern, 'R'), _site(pattern, 'B')
    return np.stack([f[..., ry::2, rx::2], green_superpixel(f, pattern), f[..., by::2, bx::2]], axis=-1)


def bin2(frames):
    """2x2 mean binning (..., H, W) -> (..., H/2, W/2): the monochrome counterpart of green_superpixel."""
    f = np.asarray(frames, dtype=np.float32)
    h, w = f.shape[-2] // 2 * 2, f.shape[-1] // 2 * 2
    f = f[..., :h, :w]
    return 0.25 * (f[..., 0::2, 0::2] + f[..., 0::2, 1::2] + f[..., 1::2, 0::2] + f[..., 1::2, 1::2])


def bilinear_demosaic(mosaic, pattern):
    """Float bilinear demosaic, (..., H, W) -> (..., 3, H, W) torch tensor, periodic edges.

    Only used for quick looks, frame registration and the plain-mean fallback image; the
    deconvolution itself never interpolates missing colour pixels.
    """
    t = torch.as_tensor(np.asarray(mosaic) if not torch.is_tensor(mosaic) else mosaic, dtype=torch.float32)
    masks = torch.as_tensor(channel_masks(pattern, t.shape[-2:]), device=t.device)
    k_rb = ((0.25, 0.5, 0.25), (0.5, 1.0, 0.5), (0.25, 0.5, 0.25))   # R, B: one pixel in four
    k_g = ((0.0, 0.25, 0.0), (0.25, 1.0, 0.25), (0.0, 0.25, 0.0))    # G: quincunx, two in four
    out = []
    for c, ker in enumerate((k_rb, k_g, k_rb)):
        x = t * masks[c]
        acc = torch.zeros_like(x)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                w = ker[dy + 1][dx + 1]
                if w:
                    acc = acc + w * torch.roll(x, shifts=(dy, dx), dims=(-2, -1))
        out.append(acc)
    return torch.stack(out, dim=-3)
