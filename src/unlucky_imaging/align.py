"""Rigid sub-pixel alignment of the output color channels (atmospheric dispersion).

Atmospheric dispersion displaces the red and blue images of the planet relative to green by a
fixed amount over a capture. Inside the deconvolution each color has its own object, so a constant
color shift is simply absorbed by the objects and does not degrade the fit; only the output
channels are misregistered. They are realigned here, after deconvolution:

1. Each channel's offset from the reference channel is found by FFT cross-correlation (integer
   peak, mean-subtracted images) and refined by Gauss-Newton least squares,
   ref ~ a * shift(img, d) + b, inside a mask around the planet. The gain a and offset b absorb
   the brightness difference between colors.
2. The channel is moved by -d with a Fourier shift (exact for band-limited images), after edge
   padding so nothing wraps around.

Shifts are in pixels, (dy, dx), positive meaning the channel's features lie at larger y / x than
the reference's.
"""
import numpy as np
from scipy.ndimage import binary_dilation


def shift_image(img, dy, dx, pad=16):
    """img (H, W) moved by (+dy, +dx) px with a Fourier shift; edges padded to avoid wrap-around."""
    p = pad + int(np.ceil(max(abs(dy), abs(dx))))
    a = np.pad(np.asarray(img, np.float64), p, mode='edge')
    ky = np.fft.fftfreq(a.shape[0])[:, None]
    kx = np.fft.fftfreq(a.shape[1])[None, :]
    out = np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (ky * dy + kx * dx))).real
    return out[p:-p, p:-p].astype(np.asarray(img).dtype)


def _gradients(img):
    ky = np.fft.fftfreq(img.shape[0])[:, None]
    kx = np.fft.fftfreq(img.shape[1])[None, :]
    F = np.fft.fft2(img)
    return np.fft.ifft2(2j * np.pi * ky * F).real, np.fft.ifft2(2j * np.pi * kx * F).real


def measure_shift(img, ref, mask, max_shift=16, n_iter=8):
    """Offset (dy, dx) of img relative to ref: img ~ ref moved by +(dy, dx). mask selects the
    pixels used in the least-squares refinement."""
    img = np.asarray(img, np.float64)
    ref = np.asarray(ref, np.float64)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any() or not (np.all(np.isfinite(img[mask])) and np.all(np.isfinite(ref[mask]))):
        return 0.0, 0.0
    img_scale = max(float(np.max(np.abs(img[mask]))), 1e-300)
    ref_scale = max(float(np.max(np.abs(ref[mask]))), 1e-300)
    img_std = float(np.std(img[mask]))
    ref_std = float(np.std(ref[mask]))
    if img_std <= 1e-12 * img_scale or ref_std <= 1e-12 * ref_scale:
        return 0.0, 0.0

    h, w = ref.shape
    ref_z = (ref[mask] - float(np.mean(ref[mask]))) / ref_std
    # Integer start: cross-correlation peak within +-max_shift
    xc = np.fft.ifft2(np.fft.fft2(img - img[mask].mean()) * np.conj(np.fft.fft2(ref - ref[mask].mean()))).real
    yy = np.fft.fftfreq(h) * h
    xx = np.fft.fftfreq(w) * w
    xc[(np.abs(yy)[:, None] > max_shift) | (np.abs(xx)[None, :] > max_shift)] = -np.inf
    py, px = np.unravel_index(np.argmax(xc), xc.shape)
    d = np.array([yy[py], xx[px]])
    # Dimensionless mean-centred Gauss-Newton on (ref - mean_ref)/ref_std ~ a * (s - mean_s)/s_std + e . grad(s)/s_std
    for _ in range(n_iter):
        s = shift_image(img, -d[0], -d[1])
        s_scale = max(float(np.max(np.abs(s[mask]))), 1e-300)
        s_std = float(np.std(s[mask]))
        if not np.isfinite(s_std) or s_std <= 1e-12 * s_scale:
            break
        gy, gx = _gradients(s)
        s_z = (s[mask] - float(np.mean(s[mask]))) / s_std
        gy_m = (gy[mask] - float(np.mean(gy[mask]))) / s_std
        gx_m = (gx[mask] - float(np.mean(gx[mask]))) / s_std
        A = np.stack([s_z, gy_m, gx_m], 1)
        (a_hat, cy_hat, cx_hat), *_ = np.linalg.lstsq(A, ref_z, rcond=None)
        if not np.isfinite(a_hat) or abs(a_hat) <= 1e-8:
            break
        # s(x + e) ~ s + e . grad s, so fitted normalized coefficients give e = (cy_hat, cx_hat) / a_hat
        step = np.array([cy_hat, cx_hat]) / a_hat
        if not np.all(np.isfinite(step)):
            break
        d = np.clip(d + step, -float(max_shift), float(max_shift))
        if np.abs(step).max() < 1e-3:
            break
    return float(d[0]), float(d[1])


def planet_mask(img, level=0.1, grow=6):
    """Pixels brighter than level * (99.9th percentile), dilated by `grow` px (keeps the limb)."""
    m = img > level * np.percentile(img, 99.9)
    return binary_dilation(m, iterations=grow)


def align_channels(images, ref=1, mask=None, shifts=None):
    """Align channels of (C, H, W) images to channel `ref`. Returns (aligned, shifts) with shifts
    (C, 2) the measured offset of each channel (zero for ref). Pass `shifts` to apply known
    offsets instead of measuring them."""
    images = np.asarray(images)
    C = images.shape[0]
    if C == 1:
        return images.copy(), np.zeros((1, 2))
    if shifts is None:
        if mask is None:
            mask = planet_mask(images.mean(0))
        shifts = np.zeros((C, 2))
        for c in range(C):
            if c != ref:
                shifts[c] = measure_shift(images[c], images[ref], mask)
    shifts = np.asarray(shifts, float)
    out = np.stack([images[c] if not shifts[c].any() else shift_image(images[c], -shifts[c, 0], -shifts[c, 1])
                    for c in range(C)])
    return out, shifts
