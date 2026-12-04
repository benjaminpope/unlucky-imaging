"""Synthetic planetary video with known truth.

make_video() simulates what a camera behind a telescope records when it films a small planet
through turbulence, and returns the frames together with the exact answer, so that a
reconstruction can be scored against it. write_ser() saves the frames as a SER file that the rest
of the package reads like a real capture.

Forward model, for every frame:
  1. Object: a limb-darkened globe with latitude bands and a thin multi-gap ring, rendered
     analytically on a 4x finer grid and binned to pixels. Each color gets its own brightness
     (a warm-toned planet: dimmest in blue). Units are DN before any blurring.
  2. Atmosphere: a von Karman phase screen at 500 nm, shared by all colors. The phase seen at
     wavelength lambda is the screen times 500 nm / lambda, so the Fried parameter grows as
     lambda^(6/5). Every frame sees an independent screen. During the exposure the screen slides
     across the aperture and the frame is the average of `sub_exposures` instantaneous images,
     so the wavefront changes within the exposure.
  3. Optics: the pupil (with the central obstruction) is sampled so that the PSF pixel equals the
     camera pixel at each wavelength; the PSF is |FFT(pupil x exp(i phase))|^2. Tip and tilt come
     out of the screen as image motion.
  4. Jitter: the whole image is moved by a random sub-pixel shift (mount and wind shake).
  5. Detector: Poisson photon noise, Gaussian read noise, gain, a constant pedestal and rounding
     to `bit_depth`. A color camera samples one color per pixel through the Bayer pattern.

Images are (row, column) arrays, row 0 at the top. A positive shift moves the image towards larger
row / column index. The scene has no sky orientation. Convolutions are done with FFTs on a canvas
larger than the frame, so nothing wraps around into the visible area.
"""
import math
import numpy as np
import scipy.fft as sfft

from . import cfa, ser
from .bandpass import ARCSEC, SpectralBand, ciddor_refractivity, resolve_bandpass, validate_zenith_deg
from .optics import Telescope, ideal_otf, polychromatic_ideal_otf

SCREEN_DX_M = 2.5e-3     # sampling of the phase screen [m]; also the unit of wind_px_per_frame
SCREEN_N = 512           # smallest FFT phase screen [px]; Lane sub-harmonics add the larger scales
OUTER_SCALE_M = 10.0     # von Karman outer scale L0 [m]
REF_NM = 500.0           # wavelength at which r0_cm and the phase screen are defined
MARGIN_PX = 16           # canvas border around the frame, before adding room for the jitter
OVERSAMPLE = 4           # object rendering grid is this much finer than the pixel grid

# Relative brightness of the object at 460, 530 and 650 nm; other wavelengths are interpolated.
_color_NM = (460.0, 530.0, 650.0)
_color_WEIGHT = (0.45, 0.9, 1.0)

# Planet geometry, as fractions of the globe radius R (= 0.14 x frame size, so the rings span
# about 63% of the frame and leave a sky margin). _BANDS: latitude of each
# band and its relative contrast. _RING_B, _RING_A: inner and outer radius of a dense inner ring and
# a fainter outer ring, with an empty gap between them. The ring plane is tilted RING_TILT_DEG from
# edge-on and the whole planet is rotated by ROT_DEG in the image.
_BANDS = ((-0.8, 0.05), (-0.55, -0.04), (-0.3, 0.09), (-0.05, -0.03), (0.2, 0.07), (0.45, -0.10), (0.7, 0.05))
_RING_B, _RING_A = (1.5, 1.95), (2.05, 2.25)
_THIN_GAP_ARCSEC = 0.05
RING_TILT_DEG, ROT_DEG = 22.0, 12.0


def _edge(dist, width):
    """Fraction of a pixel covered by a straight edge `dist` inside it (> 0 inside, < 0 outside),
    for a pixel of footprint `width`: a linear ramp from 0 to 1 over one footprint."""
    return np.clip(0.5 + dist / width, 0.0, 1.0)


def _planet_pixels(y, x, radius, thin_gap_px):
    """Relative brightness of the planet at points (y, x) [px from the frame centre, y down]."""
    foot = 1.3 / OVERSAMPLE                       # edge softening ~ the footprint of one fine pixel
    rot = np.deg2rad(ROT_DEG)
    u = x * np.cos(rot) + y * np.sin(rot)         # along the equator
    v = -x * np.sin(rot) + y * np.cos(rot)        # towards the pole
    r = np.hypot(u, v)

    # Globe: quadratic limb darkening, Gaussian latitude bands.
    disc = _edge(radius - r, foot)
    mu = np.sqrt(np.clip(1.0 - (r / radius) ** 2, 0.0, None))
    limb = 1.0 - 0.6 * (1.0 - mu) - 0.15 * (1.0 - mu) ** 2
    sigma = max(0.06 * radius, 1.5)
    bands = 1.0 + sum(a * np.exp(-0.5 * ((v - f * radius) / sigma) ** 2) for f, a in _BANDS)
    globe = 0.9 * limb * bands * disc

    # Ring: concentric ellipses. q is the radius in the ring plane, in pixels along the major axis;
    # the edge width follows the local gradient of q so every edge is about one pixel wide.
    sin_t = np.sin(np.deg2rad(RING_TILT_DEG))
    q = np.hypot(u, v / sin_t) + 1e-9
    w = foot * np.hypot(u, v / sin_t ** 2) / q

    def band(a, b):
        return _edge(q - a * radius, w) - _edge(q - b * radius, w)

    gap_q = 0.5 * (_RING_A[0] + _RING_A[1]) * radius       # thin gap in the middle of the outer ring
    thin = _edge(q - gap_q + 0.5 * thin_gap_px, w) - _edge(q - gap_q - 0.5 * thin_gap_px, w)
    opacity = 0.95 * band(*_RING_B) + 0.80 * band(*_RING_A) * (1.0 - 0.8 * thin)
    ring_light = 0.9
    # The near half of the ring (v > 0) passes in front of the globe, the far half is hidden by it.
    return np.where(v > 0, opacity * ring_light + (1.0 - opacity) * globe,
                    globe + (1.0 - disc) * opacity * ring_light)


def _render_planet(size, canvas, pixel_scale_arcsec):
    """Relative brightness on a (canvas, canvas) pixel grid. The scene is centred on the central
    (size, size) frame, so a larger canvas just shows more of the same analytic scene."""
    off = (canvas - size) // 2
    fine = (np.arange(canvas * OVERSAMPLE) + 0.5) / OVERSAMPLE - 0.5 - off - (size - 1) / 2
    radius = 0.14 * size
    thin_px = _THIN_GAP_ARCSEC / pixel_scale_arcsec
    out = np.empty((canvas, canvas))
    for r0 in range(0, canvas, 64):                 # row blocks keep the fine grid's memory small
        r1 = min(canvas, r0 + 64)
        img = _planet_pixels(fine[r0 * OVERSAMPLE:r1 * OVERSAMPLE, None], fine[None, :], radius, thin_px)
        out[r0:r1] = img.reshape(r1 - r0, OVERSAMPLE, canvas, OVERSAMPLE).mean(axis=(1, 3))
    return out


def _keys_matrix(t, n_src):
    """Cubic-convolution interpolation matrix: row i evaluates a length-n_src signal at t[i]."""
    t = np.asarray(t, float)
    i0 = np.floor(t).astype(int)
    m = np.zeros((t.size, n_src))
    rows = np.arange(t.size)
    for o in (-1, 0, 1, 2):
        d = np.abs(t - (i0 + o))
        k = np.where(d < 1, 1.5 * d ** 3 - 2.5 * d ** 2 + 1,
                     np.where(d < 2, -0.5 * d ** 3 + 2.5 * d ** 2 - 4 * d + 2, 0.0))
        m[rows, i0 + o] += k
    return m


class _Turbulence:
    """Von Karman phase screens [rad at 500 nm] and their sampling onto each color's pupil grid."""

    def __init__(self, r0_m, pupil_dx_m, pupil_half_px, wind_px, n_sub, seed):
        self.r0, self.seed = r0_m, seed
        # Window of the screen that covers the pupil at every sub-exposure (sizes in screen pixels).
        r_px = pupil_dx_m / SCREEN_DX_M                       # one pupil pixel, per color
        half = float(np.max(pupil_half_px * r_px))
        step = wind_px / n_sub                                # slide per sub-exposure
        sweep = step * (n_sub - 1)
        self.hh, self.ww = int(np.ceil(2 * half)) + 12, int(np.ceil(2 * half + sweep)) + 12
        self.n = max(SCREEN_N, sfft.next_fast_len(self.ww))
        yc, xc0 = (self.hh - 1) / 2, (self.ww - 1) / 2 - sweep / 2
        # Separable cubic interpolation of the window onto each color's pupil grid.
        self.wy, self.wxt = [], []
        for c in range(len(r_px)):
            off = np.arange(-pupil_half_px[c], pupil_half_px[c] + 1) * r_px[c]
            self.wy.append(_keys_matrix(yc + off, self.hh))
            self.wxt.append(np.stack([_keys_matrix(xc0 + j * step + off, self.ww).T for j in range(n_sub)]))
        # FFT amplitudes, and Lane sub-harmonics: extra low-frequency terms that restore the tip and
        # tilt power of the large outer scale that the finite FFT box cannot hold.
        f = np.fft.fftfreq(self.n, SCREEN_DX_M)
        df = 1.0 / (self.n * SCREEN_DX_M)
        self.amp = np.sqrt(self._psd(f[:, None] ** 2 + f[None, :] ** 2)) * df
        self.amp[0, 0] = 0.0                                  # no piston
        self.sub = []
        for p in (1, 2, 3):
            dfp = df / 3 ** p
            for m in (-1, 0, 1):
                for l in (-1, 0, 1):
                    if m or l:
                        self.sub.append((m * dfp, l * dfp, np.sqrt(self._psd((m * dfp) ** 2 + (l * dfp) ** 2)) * dfp))

    def _psd(self, f2):
        """Phase power spectrum [rad^2 m^2] at squared spatial frequency f2 [1/m^2]."""
        return 0.023 * self.r0 ** (-5.0 / 3) * (f2 + OUTER_SCALE_M ** -2) ** (-11.0 / 6)

    def screen_pair(self, p):
        """Two independent screens (2, hh, ww): the real and imaginary parts of one complex FFT."""
        rng = np.random.default_rng((self.seed, 0, p))
        noise = rng.standard_normal((self.n, self.n)) + 1j * rng.standard_normal((self.n, self.n))
        scr = sfft.ifft2(noise * self.amp) * self.n ** 2
        win = np.stack([scr.real[:self.hh, :self.ww], scr.imag[:self.hh, :self.ww]])
        coef = rng.standard_normal((2, len(self.sub))) + 1j * rng.standard_normal((2, len(self.sub)))
        y, x = np.arange(self.hh) * SCREEN_DX_M, np.arange(self.ww) * SCREEN_DX_M
        for i, (fy, fx, a) in enumerate(self.sub):
            wave = np.exp(2j * np.pi * fy * y)[:, None] * np.exp(2j * np.pi * fx * x)[None, :]
            win += np.real(coef[:, i, None, None] * a * wave[None])
        return win

    def screens(self, k0, k1):
        """Screens (k1 - k0, hh, ww) for frames k0 .. k1 - 1; frame k uses half of pair k // 2."""
        pairs = [self.screen_pair(p) for p in range(k0 // 2, (k1 - 1) // 2 + 1)]
        return np.concatenate(pairs)[k0 % 2:k0 % 2 + k1 - k0]


def _pupils(telescope, wavelengths_nm, canvas):
    """Amplitude pupils (with obstruction) for each wavelength, on a grid whose Fourier transform
    has the camera's pixel scale. Returns the pupils, their half-widths [grid px] and the pupil
    grid spacing [m]."""
    diam_px = canvas * np.array([telescope.cutoff(w) for w in wavelengths_nm])   # pupil diameter on the grid
    half = np.ceil(diam_px / 2).astype(int) + 1
    pupils = []
    for d, h in zip(diam_px, half):
        o = np.arange(-h, h + 1)
        rho = np.hypot(o[:, None], o[None, :])
        r_out = d / 2
        r_in = r_out * telescope.obstruction_mm / telescope.aperture_mm
        pupils.append(_edge(r_out - rho, 1.0) - _edge(r_in - rho, 1.0))   # anti-aliased edges
    return pupils, half, telescope.aperture_mm * 1e-3 / diam_px


def _frame_psfs(win, turb, pupils, half, wavelengths_nm, canvas):
    """Exposure-averaged PSFs (C, nb, canvas, canvas), peak at index 0, each summing to 1."""
    out = []
    for c, lam in enumerate(wavelengths_nm):
        # phase at 500 nm for every sub-exposure: (nb, n_sub, n, n)
        phase = np.matmul(np.matmul(turb.wy[c], win)[:, None], turb.wxt[c])
        field = pupils[c] * np.exp(1j * phase * (REF_NM / lam))
        big = np.zeros(field.shape[:-2] + (canvas, canvas), complex)
        lo = canvas // 2 - half[c]
        big[..., lo:lo + field.shape[-1], lo:lo + field.shape[-1]] = field
        psf = np.abs(sfft.fft2(big)) ** 2
        psf /= psf.sum(axis=(-2, -1), keepdims=True)
        out.append(psf.mean(axis=1))                      # the exposure averages the sub-exposures
    return np.stack(out)


def add_detector_noise(expected_dn, rng, gain_dn_per_e=0.655, read_noise_e=2.3, sky_dn=7.0, bit_depth=8):
    """Turn an expected image [DN, without pedestal] into what the camera outputs.

    Photon (Poisson) noise is drawn in electrons, converted with the gain, Gaussian read noise and
    the constant pedestal `sky_dn` are added, and the result is rounded and clipped to
    0 .. 2**bit_depth - 1 (uint8 up to 8 bits, uint16 above). The pedestal itself carries no noise.
    """
    electrons = rng.poisson(np.clip(expected_dn, 0.0, None) / gain_dn_per_e)
    dn = gain_dn_per_e * electrons + rng.normal(0.0, read_noise_e * gain_dn_per_e, np.shape(expected_dn)) + sky_dn
    return np.clip(np.rint(dn), 0, 2 ** bit_depth - 1).astype(np.uint8 if bit_depth <= 8 else np.uint16)


def make_video(camera='bayer', n_frames=100, size=128, telescope=None, wavelengths_nm=None,
               pattern='RGGB', r0_cm=10.0, wind_px_per_frame=80.0, sub_exposures=4, jitter_px=1.0,
               peak_electrons=300.0, gain_dn_per_e=0.655, read_noise_e=2.3, sky_dn=7.0, bit_depth=8,
               seed=0, bands=None, sed='solar', zenith_deg=0.0, dispersion_deg=0.0,
               adr_scale=1.0, n_truth_wavelengths=15, pressure_hpa=1006.0, temp_c=20.0):
    """Simulate a planetary video and return it with the truth.

    camera: 'bayer' (raw color mosaic, three wavelengths ordered R, G, B) or 'mono' (one wavelength).
    n_frames, size: number of frames and their width = height in pixels (even for 'bayer').
    telescope: optics.Telescope; default 235 mm aperture, 85 mm obstruction, 0.1665 arcsec/px.
    wavelengths_nm: default (650, 530, 460) for 'bayer', (550,) for 'mono'.
    bands: optional broadband preset name (e.g. 'bayer_starvis', 'sloan_r'), CSV path, or SpectralBand(s),
        simulated at `n_truth_wavelengths` (default 15) quadrature sub-wavelengths per channel.
    zenith_deg, dispersion_deg, adr_scale: atmospheric differential refraction parameters (Ciddor 1996);
        `adr_scale` in [0, 1] models residual dispersion after a partial ADC (e.g. 0.35 = 65% cancelled).
    pattern: Bayer pattern of the sensor (ignored for 'mono').
    r0_cm: Fried parameter at 500 nm; it grows as wavelength^(6/5) for the other colors.
    wind_px_per_frame: how far the turbulence slides across the aperture during one exposure, in
        phase-screen pixels of 2.5 mm (the default 80 is 0.2 m: 10 m/s over a 20 ms exposure).
    sub_exposures: instantaneous images averaged into one frame (>= 1; 1 freezes the wavefront).
    jitter_px: rms of the random whole-image shift per axis [px]; each frame's shift is in "shifts".
    peak_electrons: electrons collected in the brightest object pixel per frame, before blurring.
    gain_dn_per_e, read_noise_e, sky_dn: camera gain [DN/e-], read noise [e- rms] and the constant
        pedestal [DN] (bias plus sky glow).
    bit_depth: frames are integers 0 .. 2**bit_depth - 1; scale peak_electrons yourself for >8 bits.
    seed: any non-negative integer; the same arguments and seed give the same video.

    Returns a dict:
      frames        (n, size, size) uint8 / uint16: raw mosaic ('bayer') or monochrome image
      objects       (C, size, size) float32 truth [DN] before blurring, channels in wavelength order
      target        (C, size, size) float32 objects convolved with the ideal unobstructed telescope
                    (the best a deconvolution could hope to recover)
      shifts        (n, 2) the (dy, dx) shift applied to each frame [px]
      bands         tuple of C SpectralBand objects used to generate the video
      adr_vec       (kappa_y, kappa_x) atmospheric dispersion vector, or None when zero
      camera, pattern (None for mono), wavelengths_nm (tuple), telescope, sky_dn, gain_dn_per_e,
      read_noise_dn (noise per pixel in DN), bit_depth, r0_cm, seed
    """
    if camera not in ('bayer', 'mono'):
        raise ValueError(f"camera must be 'bayer' or 'mono', not {camera!r}")
    bayer = camera == 'bayer'
    if bayer:
        cfa.check_pattern(pattern)
        if size % 2:
            raise ValueError('size must be even for a Bayer camera')
    else:
        pattern = None
    telescope = telescope or Telescope(235.0, 85.0, 0.1665)
    z_deg = validate_zenith_deg(zenith_deg)
    disp_deg = float(dispersion_deg)
    scale_adr = float(adr_scale)
    if not math.isfinite(disp_deg):
        raise ValueError(f'dispersion_deg must be finite, got {dispersion_deg!r}')
    if not math.isfinite(scale_adr) or scale_adr < 0.0:
        raise ValueError(f'adr_scale must be finite and >= 0, got {adr_scale!r}')
    ciddor_refractivity(550.0, pressure_hpa=pressure_hpa, temp_c=temp_c)
    if not 1 <= bit_depth <= 16 or sub_exposures < 1:
        raise ValueError('need 1 <= bit_depth <= 16 and sub_exposures >= 1')

    # Exact bit-identical upstream monochromatic path when neither bands nor ADR are requested
    if bands is None and (z_deg == 0.0 or scale_adr == 0.0):
        if wavelengths_nm is None:
            wavelengths_nm = (650, 530, 460) if bayer else (550,)
        wavelengths_nm = tuple(float(w) for w in wavelengths_nm)
        if len(wavelengths_nm) != (3 if bayer else 1):
            raise ValueError(f'{camera} camera needs {3 if bayer else 1} wavelength(s) ({"R, G, B" if bayer else "one"})')
        if telescope.cutoff(min(wavelengths_nm)) >= 0.5:
            raise ValueError('pixels too large: the optics pass frequencies above the pixel Nyquist limit '
                             f'(cutoff {telescope.cutoff(min(wavelengths_nm)):.2f} cycles/px at {min(wavelengths_nm):g} nm)')

        margin = MARGIN_PX + int(np.ceil(4 * jitter_px))      # room for the PSF wings and the jitter
        canvas = sfft.next_fast_len(size + 2 * margin)
        off = (canvas - size) // 2
        peak_dn = peak_electrons * gain_dn_per_e

        with sfft.set_workers(4):
            # Truth, in DN, scaled so the brightest pixel of any color in the frame is peak_dn.
            weight = np.interp(wavelengths_nm, _color_NM, _color_WEIGHT)
            scene = weight[:, None, None] * _render_planet(size, canvas, telescope.pixel_scale_arcsec)
            scene *= peak_dn / scene[:, off:off + size, off:off + size].max()
            scene_ft = sfft.rfft2(scene)
            fy, fx = np.fft.fftfreq(canvas), np.fft.rfftfreq(canvas)
            radial = np.hypot(fy[:, None], fx[None, :])      # spatial frequency [cycles/px]

            crop = (Ellipsis, slice(off, off + size), slice(off, off + size))
            otf = ideal_otf(radial[None] / np.array([telescope.cutoff(w) for w in wavelengths_nm])[:, None, None])
            target = sfft.irfft2(scene_ft * otf, s=(canvas, canvas))

            pupils, half, pupil_dx = _pupils(telescope, wavelengths_nm, canvas)
            turb = _Turbulence(r0_cm * 1e-2, pupil_dx, half, wind_px_per_frame, sub_exposures, seed)
            shifts = np.random.default_rng((seed, 1)).normal(0.0, jitter_px, (n_frames, 2))
            masks = cfa.channel_masks(pattern, (size, size))[:, None] if bayer else None

            frames = np.empty((n_frames, size, size), np.uint8 if bit_depth <= 8 else np.uint16)
            batch = int(np.clip(4e6 // (sub_exposures * canvas ** 2), 1, 16)) // 2 * 2 or 2
            for k0 in range(0, n_frames, batch):
                k1 = min(k0 + batch, n_frames)
                psf = _frame_psfs(turb.screens(k0, k1), turb, pupils, half, wavelengths_nm, canvas)
                ramp = np.exp(-2j * np.pi * (fy[None, :, None] * shifts[k0:k1, 0, None, None]
                                             + fx[None, None, :] * shifts[k0:k1, 1, None, None]))
                img = sfft.irfft2(scene_ft[:, None] * ramp[None] * sfft.rfft2(psf), s=(canvas, canvas))[crop]
                expected = (img * masks).sum(0) if bayer else img[0]
                for k in range(k0, k1):
                    frames[k] = add_detector_noise(expected[k - k0], np.random.default_rng((seed, 2, k)),
                                                   gain_dn_per_e, read_noise_e, sky_dn, bit_depth)

        mono_bands = tuple(SpectralBand.monochromatic(w) for w in wavelengths_nm)
        return {'frames': frames, 'objects': scene[crop].astype(np.float32), 'target': target[crop].astype(np.float32),
                'shifts': shifts, 'camera': camera, 'pattern': pattern, 'wavelengths_nm': wavelengths_nm,
                'bands': mono_bands, 'adr_vec': None,
                'telescope': telescope, 'sky_dn': float(sky_dn), 'gain_dn_per_e': float(gain_dn_per_e),
                'read_noise_dn': float(read_noise_e * gain_dn_per_e), 'bit_depth': int(bit_depth),
                'r0_cm': float(r0_cm), 'seed': int(seed)}

    # Broadband polychromatic + Ciddor (1996) inter- and intra-band ADR forward simulation
    if bands is not None and wavelengths_nm is not None:
        raise ValueError('give either wavelengths_nm or bands, not both')
    tan_z = scale_adr * math.tan(math.radians(z_deg))
    z_eff = min(math.degrees(math.atan(tan_z)), 88.99)
    psi = math.radians(disp_deg)
    adr_vec = (tan_z * math.cos(psi), tan_z * math.sin(psi)) if tan_z > 0.0 else None

    if bands is None:
        wl_def = (650.0, 530.0, 460.0) if bayer else (550.0,)
        wl_in = tuple(float(w) for w in (wavelengths_nm if wavelengths_nm is not None else wl_def))
        if len(wl_in) != (3 if bayer else 1):
            raise ValueError(f'{camera} camera needs {3 if bayer else 1} wavelength(s)')
        truth_bands = tuple(SpectralBand.monochromatic(w) for w in wl_in)
    else:
        truth_bands = resolve_bandpass(bandpass=bands, camera=camera, n_wavelengths=n_truth_wavelengths,
                                       sed=sed, aperture_mm=telescope.aperture_mm, zenith_deg=z_eff,
                                       pressure_hpa=pressure_hpa, temp_c=temp_c)

    wavelengths_nm = tuple(b.effective_wavelength_nm for b in truth_bands)
    min_wl = min(b.min_wavelength_nm for b in truth_bands)
    if telescope.cutoff(min_wl) >= 0.5:
        raise ValueError('pixels too large: the optics pass frequencies above the pixel Nyquist limit '
                         f'(cutoff {telescope.cutoff(min_wl):.2f} cycles/px at {min_wl:g} nm)')

    px_rad = telescope.pixel_scale_arcsec * ARCSEC
    n_bars = [
        float(np.sum(np.asarray(b.weights, dtype=np.float64)
                     * ciddor_refractivity(b.wavelengths_nm, pressure_hpa=pressure_hpa, temp_c=temp_c)))
        for b in truth_bands
    ]
    n_ref = n_bars[1] if bayer else n_bars[0]
    flat_lams = [lam for b in truth_bands for lam in b.wavelengths_nm]
    sub_shifts = []
    for lam in flat_lams:
        if adr_vec is not None:
            dn_px = (ciddor_refractivity(lam, pressure_hpa=pressure_hpa, temp_c=temp_c) - n_ref) / px_rad
            sub_shifts.append((dn_px * adr_vec[0], dn_px * adr_vec[1]))
        else:
            sub_shifts.append((0.0, 0.0))
    max_adr_px = max((math.hypot(dy, dx) for dy, dx in sub_shifts), default=0.0)

    margin = MARGIN_PX + int(np.ceil(4 * jitter_px + max_adr_px))
    canvas = sfft.next_fast_len(size + 2 * margin)
    off = (canvas - size) // 2
    peak_dn = peak_electrons * gain_dn_per_e

    with sfft.set_workers(4):
        weight = np.array([
            float(np.sum(np.asarray(b.weights) * np.interp(b.wavelengths_nm, _color_NM, _color_WEIGHT)))
            for b in truth_bands
        ])
        scene = weight[:, None, None] * _render_planet(size, canvas, telescope.pixel_scale_arcsec)
        scene *= peak_dn / scene[:, off:off + size, off:off + size].max()
        scene_ft = sfft.rfft2(scene)
        fy, fx = np.fft.fftfreq(canvas), np.fft.rfftfreq(canvas)
        radial = np.hypot(fy[:, None], fx[None, :])

        crop = (Ellipsis, slice(off, off + size), slice(off, off + size))
        otf = np.stack([polychromatic_ideal_otf(radial, telescope, b) for b in truth_bands])
        target = sfft.irfft2(scene_ft * otf, s=(canvas, canvas))

        pupils, half, pupil_dx = _pupils(telescope, flat_lams, canvas)
        turb = _Turbulence(r0_cm * 1e-2, pupil_dx, half, wind_px_per_frame, sub_exposures, seed)
        shifts = np.random.default_rng((seed, 1)).normal(0.0, jitter_px, (n_frames, 2))
        masks = cfa.channel_masks(pattern, (size, size))[:, None] if bayer else None

        adr_ramps = np.stack([
            np.exp(-2j * np.pi * (fy[:, None] * dy + fx[None, :] * dx))
            for dy, dx in sub_shifts
        ])
        frames = np.empty((n_frames, size, size), np.uint8 if bit_depth <= 8 else np.uint16)
        batch = int(np.clip(4e6 // (sub_exposures * canvas ** 2), 1, 8)) // 2 * 2 or 2
        for k0 in range(0, n_frames, batch):
            k1 = min(k0 + batch, n_frames)
            psfs_all = _frame_psfs(turb.screens(k0, k1), turb, pupils, half, flat_lams, canvas)
            h_channels = []
            idx_flat = 0
            for b in truth_bands:
                h_c = 0.0
                for w_q in b.weights:
                    h_c = h_c + w_q * sfft.rfft2(psfs_all[idx_flat]) * adr_ramps[idx_flat][None]
                    idx_flat += 1
                h_channels.append(h_c)
            h_poly = np.stack(h_channels)
            ramp = np.exp(-2j * np.pi * (fy[None, :, None] * shifts[k0:k1, 0, None, None]
                                         + fx[None, None, :] * shifts[k0:k1, 1, None, None]))
            img = sfft.irfft2(scene_ft[:, None] * ramp[None] * h_poly, s=(canvas, canvas))[crop]
            expected = (img * masks).sum(0) if bayer else img[0]
            for k in range(k0, k1):
                frames[k] = add_detector_noise(expected[k - k0], np.random.default_rng((seed, 2, k)),
                                               gain_dn_per_e, read_noise_e, sky_dn, bit_depth)

    return {'frames': frames, 'objects': scene[crop].astype(np.float32), 'target': target[crop].astype(np.float32),
            'shifts': shifts, 'camera': camera, 'pattern': pattern, 'wavelengths_nm': wavelengths_nm,
            'bands': truth_bands, 'adr_vec': adr_vec,
            'telescope': telescope, 'sky_dn': float(sky_dn), 'gain_dn_per_e': float(gain_dn_per_e),
            'read_noise_dn': float(read_noise_e * gain_dn_per_e), 'bit_depth': int(bit_depth),
            'r0_cm': float(r0_cm), 'seed': int(seed)}


def write_ser(path, video):
    """Write video["frames"] as a raw SER file: mono (ColorID 0) or Bayer with the pattern's ColorID."""
    frames = video['frames']
    color_id = ser.PATTERN_TO_ID[video['pattern']] if video['camera'] == 'bayer' else ser.MONO
    with ser.SerWriter(path, frames.shape[2], frames.shape[1], color_id=color_id,
                       bit_depth=video.get('bit_depth', 8 * frames.dtype.itemsize)) as w:
        w.write(frames)
