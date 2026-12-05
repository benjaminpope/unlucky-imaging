"""Multi-frame blind deconvolution (MFBD) of one image patch.

Forward model
-------------
Each of the K frames of a small patch (typically 64x64 px, smaller than the isoplanatic patch, so
one point-spread function (PSF) per frame describes the whole patch) is modelled as

    frame_k(x) = sum_c  M_c(x) * [ o_c  *  psf_{k,c}  *  delta(x - d_k) ](x)  +  noise

* o_c is the unknown object (the planet) in color channel c: one channel for a monochrome camera,
  three (R, G, B) for a color camera.
* M_c is the observation mask of channel c: all ones for a monochrome camera; for a color camera
  the Bayer mask, 1 on the pixels that carry that color filter and 0 elsewhere. Missing color
  pixels are therefore never interpolated (no demosaicing); seeing jitter dithers the frames, so
  together they sample every color at every pixel phase.
* psf_{k,c} is computed from a model of the telescope pupil: an annulus (aperture with central
  obstruction) carrying the wavefront phase of frame k, a sum of Zernike polynomials (Noll index
  j = 4 .. j_max: defocus, astigmatism, coma, ...). The wavefront is a physical optical path
  difference shared by all colors, so its phase in radians scales as lambda_ref / lambda_c.
  The PSF pixel equals the camera pixel at each wavelength, i.e. the pupil radius on the FFT grid
  is set by the diffraction cutoff D/lambda in cycles per pixel.
* d_k is a per-frame sub-pixel image shift (dy, dx), fitted explicitly instead of the Zernike
  tip/tilt terms (j = 2, 3). The mean shift over frames is held at zero: a shift common to all
  frames is indistinguishable from a shift of the object, and pinning it keeps neighbouring
  patches registered to each other.
* Convolutions are evaluated with FFTs and are therefore periodic. Pixels within `border` px of
  the patch edge get zero weight in the fit, so the wrap-around never touches the data; the object
  there is free padding.

Noise model and fit statistic
-----------------------------
Each pixel's variance is gain_c * mean + read_variance_c (photon transfer: gain in DN per
photo-electron, read variance in DN^2), evaluated on the temporal mean of the frames. The fit
minimises the weighted squared residuals (chi^2) over observed interior pixels; `chi2()` reports
the raw chi^2 / N with N the number of data points, so values near 1 mean the model explains the
data to the noise level.

Algorithm
---------
Alternating minimisation:
* Object step: for fixed PSFs the problem is linear least squares in the objects, solved by
  preconditioned conjugate gradients (CG, an iterative solver for large symmetric linear systems).
  The preconditioner is the Fourier-diagonal approximation of the normal operator, and a Parseval-
  calibrated Wiener / Tikhonov penalty (pi * cutoff_c^2 * (mu / eps_cut) / P_obj,c) * (|f| / cutoff_c)^p
  damps frequencies near and beyond the diffraction cutoff invariants to ADU gain, frame count K,
  channel wavelength, and focal-plane oversampling.
* Wavefront step: for fixed objects, the per-frame Zernike coefficients and shifts are updated
  with the Adam gradient optimiser (gradients by automatic differentiation through the PSF
  computation), frames processed in chunks to bound memory. An exact Noll (1976) Kolmogorov
  inverse-variance quadratic prior on the Zernike coefficients resolves the sign ambiguity of even
  modes and damps high radial orders physically (~ n^(11/3)) independently of patch size.
* The first few outer iterations fit shifts only: registration first, otherwise the blurry initial
  object lets the wavefronts absorb image motion and the joint problem stalls.
* The object starts from the mean of the frames (missing color pixels filled), not from zero.
  The free border pixels are barely constrained, so CG leaves them near their start; at zero they
  force a bright rim on the patch interior's edge, which shows up as seams between patches.

Output
------
`obj` is the restored object (sampled by the pixel grid and limited to the passband by the
regularisation). `target_image()` multiplies it by the optical transfer function (OTF) of an ideal,
unobstructed telescope (by default of the same aperture): what a single exposure through perfect
optics and no atmosphere would show. This OTF falls smoothly to zero at D/lambda, so the image has
no ringing from a hard frequency cut-off.
"""
import math

import numpy as np
import torch

from .bandpass import normalize_bands
from .optics import ARCSEC, Telescope, ciddor_refractivity, noll_to_nm, polychromatic_ideal_otf, zernike


def _noll_inverse_variance_weight(j: int) -> float:
    """Exact Noll (1976, J. Opt. Soc. Am. 66, 207, Eq. 25) Kolmogorov inverse-variance ratio
    sigma_4^2 / sigma_j^2, normalized to 1.0 on radial order n = 2 (j = 4, 5, 6) and growing
    asymptotically as ((n + 1) / 3)^(11/3) on higher radial orders."""
    n, _ = noll_to_nm(j)
    return math.exp(
        math.log(3.0) + math.lgamma(7.0 / 6.0) - math.lgamma(35.0 / 6.0)
        - math.log(n + 1.0) - math.lgamma(n - 5.0 / 6.0) + math.lgamma(n + 23.0 / 6.0)
    )


def select_device(device=None):
    """torch device: the one requested, else CUDA, then Apple-silicon MPS, then CPU."""
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def estimate_shifts(frames, ref):
    """Sub-pixel shifts of frames (K, H, W) relative to ref (H, W), torch tensors.

    FFT cross-correlation of Hann-windowed, mean-subtracted images, refined by a parabola through
    the correlation peak and its neighbours. Returns (K, 2) float32 shifts (dy, dx) such that each
    frame is approximately ref shifted by +(dy, dx).
    """
    h, w = ref.shape[-2:]
    win = (torch.hann_window(h, periodic=False, device=frames.device)[:, None]
           * torch.hann_window(w, periodic=False, device=frames.device)[None, :])
    F = torch.fft.fft2((frames - frames.mean(dim=(-2, -1), keepdim=True)) * win)
    R = torch.fft.fft2((ref - ref.mean()) * win)
    xc = torch.fft.ifft2(F * torch.conj(R)).real  # peaks at +d
    k = torch.arange(xc.shape[0], device=xc.device)
    flat = xc.reshape(xc.shape[0], -1).argmax(dim=1)
    py, px = flat // w, flat % w

    def at(dy, dx):
        return xc[k, (py + dy) % h, (px + dx) % w]

    c0 = at(0, 0)
    ym, yp, xm, xp = at(-1, 0), at(1, 0), at(0, -1), at(0, 1)
    sy = 0.5 * (ym - yp) / (ym - 2 * c0 + yp + 1e-12)
    sx = 0.5 * (xm - xp) / (xm - 2 * c0 + xp + 1e-12)
    yy = py.float() + sy
    xx = px.float() + sx
    yy = torch.where(yy > h / 2, yy - h, yy)  # wrap to (-h/2, h/2]
    xx = torch.where(xx > w / 2, xx - w, xx)
    return torch.stack([yy, xx], dim=1).float()


class PatchMFBD:
    """Joint MFBD of one square patch, for monochrome or raw color (Bayer) frames.

    frames:      (K, N, N) float array or tensor in DN, sky/bias already subtracted. For a color
                 camera this is the raw mosaic; every pixel belongs to exactly one channel mask.
    masks:       (C, N, N) observation masks: np.ones((1, N, N)) for monochrome, the Bayer masks
                 (cfa.channel_masks) for color.
    telescope:   optics.Telescope (aperture, central obstruction, pixel scale).
    wavelengths_nm: monochromatic wavelength of each channel in nm (length C); optional when
                 `bands` is provided. When `bands=None`, wrapped in `SpectralBand.monochromatic`
                 so single-wavelength runs remain bit-identical.
    gain, read_variance: photon-transfer noise parameters, scalars or one value per channel.
    j_max:       highest Noll index of the Zernike wavefront basis (j = 4 .. j_max are fitted).
    border:      width in px of the zero-weight frame around the patch.
    target_aperture_mm: aperture of the ideal telescope used for target_image() (default: the
                 real aperture).
    reference_wavelength_nm: wavelength at which the wavefront coefficients are expressed in
                 radians (default: the median channel effective wavelength).
    chunk:       base frames per batch in the wavefront step (scaled as max(1, chunk // M)).
    bands:       optional `SpectralBand` or sequence of `C` `SpectralBand` objects defining the
                 polychromatic quadrature nodes and weights of each channel.
    adr_vec:     optional deterministic atmospheric dispersion vector `(kappa_y, kappa_x)` =
                 `tan(z) * (cos psi, sin psi)` pointing toward zenith in detector `(row, col)`
                 coordinates; shifts bluer sub-wavelengths along `+adr_vec` via Ciddor (1996).
    pressure_hpa, temp_c: ambient dry-air pressure [hPa] and temperature [C] for Ciddor ADR.
    """

    def __init__(self, frames, masks, telescope: Telescope, wavelengths_nm=None, gain=1.0, read_variance=1.0,
                 j_max=15, border=8, target_aperture_mm=None, reference_wavelength_nm=None,
                 device=None, chunk=200, bands=None, adr_vec=None, pressure_hpa=1006.0, temp_c=20.0):
        self.device = select_device(device)
        dev = self.device
        self.data = torch.as_tensor(np.asarray(frames, np.float32) if not torch.is_tensor(frames) else frames,
                                    dtype=torch.float32).to(dev)
        self.K, self.N, n2 = self.data.shape
        N = self.N
        if n2 != N:
            raise ValueError('patches must be square')
        self.masks = torch.as_tensor(np.asarray(masks, np.float32), dtype=torch.float32).to(dev)
        self.C = self.masks.shape[0]
        self.bands = normalize_bands(wavelengths_nm=wavelengths_nm, bands=bands, n_channels=self.C)
        self.wavelengths = np.array([b.effective_wavelength_nm for b in self.bands], dtype=float)
        self.M = max(len(b.wavelengths_nm) for b in self.bands)
        self.chunk = chunk
        self.telescope = telescope
        self.pressure_hpa = float(pressure_hpa)
        self.temp_c = float(temp_c)

        if adr_vec is not None:
            av = np.asarray(adr_vec, dtype=np.float64).ravel()
            if av.size != 2 or not np.all(np.isfinite(av)):
                raise ValueError('adr_vec must be a finite 2-element sequence (kappa_y, kappa_x)')
            self.adr_vec = (float(av[0]), float(av[1]))
        else:
            self.adr_vec = None

        cut_pairs = [telescope.band_cutoff(b) for b in self.bands]
        cut = [c_e for c_e, _ in cut_pairs]
        cut_max = [c_m for _, c_m in cut_pairs]
        if max(cut_max) >= 1.0:
            raise ValueError(f'diffraction cutoff {max(cut_max):.2f} cycles/px >= 1: the pixel scale is too coarse '
                             'for this aperture and wavelength (check the telescope parameters)')
        self.cutoff = cut
        self.cutoff_max = cut_max

        # Inverse-variance weights on observed interior pixels
        self.border = int(border)
        if self.border < 0 or 2 * self.border >= N:
            raise ValueError(f'border must satisfy 0 <= 2 * border < N ({N}), got {border}')
        interior = torch.zeros(N, N, device=dev)
        sl_int = slice(self.border, N - self.border) if self.border > 0 else slice(None)
        interior[sl_int, sl_int] = 1.0
        gain = torch.as_tensor(np.broadcast_to(np.asarray(gain, np.float32), (self.C,)).copy(), device=dev)
        rvar = torch.as_tensor(np.broadcast_to(np.asarray(read_variance, np.float32), (self.C,)).copy(), device=dev)
        mean = self.data.mean(0)
        var0 = gain[:, None, None] * torch.clamp(mean, min=0.0)[None] + rvar[:, None, None]
        obs = self.masks * interior
        self.W = obs / var0  # (C, N, N)
        self.n_obs = float(obs.sum()) * self.K
        self._obj_power = self._estimate_object_power(obs, mean, var0)
        self._cutoff_area = torch.tensor([math.pi * (c ** 2) for c in cut], dtype=torch.float32, device=dev)

        # Frequency grids (cycles/px) in FFT order
        f = torch.fft.fftfreq(N, device=dev)
        self.fy, self.fx = f[:, None].expand(N, N), f[None, :].expand(N, N)
        fr = torch.sqrt(self.fy ** 2 + self.fx ** 2)
        self.rho = torch.stack([fr / c for c in cut])  # frequency in units of each channel's effective cutoff
        t_scale = 1.0 if target_aperture_mm is None else target_aperture_mm / telescope.aperture_mm
        self.target_otf = torch.stack([polychromatic_ideal_otf(fr, telescope, b, scale=t_scale) for b in self.bands])

        # Pupil, Zernike basis, quadrature weights, phase scaling and intra-band Ciddor ADR offsets
        self.js = list(range(4, j_max + 1))
        # Exact Noll (1976) inverse-variance weights sigma_4^2 / sigma_j^2; _mode_prior_scale = 2304
        # (= 48^2 standard interior pixels) sets sigma_4^-2 = 2304 * lam_modes (D/r_0 ~ 1.46 at
        # default lam_modes = 1e-2), independent of patch size N and detector CFA masks.
        self._mode_l2_weights = torch.tensor(
            [_noll_inverse_variance_weight(j) for j in self.js],
            dtype=torch.float32,
            device=dev,
        )
        self._mode_prior_scale = 2304.0
        lam_ref = float(np.median(self.wavelengths)) if reference_wavelength_nm is None else float(reference_wavelength_nm)
        self.reference_wavelength_nm = lam_ref

        w_np = np.zeros((self.C, self.M), dtype=np.float64)
        ps_np = np.zeros((self.C, self.M), dtype=np.float64)
        dn_np = np.zeros((self.C, self.M), dtype=np.float64)
        px_rad = telescope.pixel_scale_arcsec * ARCSEC
        for c, b in enumerate(self.bands):
            n_vals = ciddor_refractivity(b.wavelengths_nm, pressure_hpa=self.pressure_hpa, temp_c=self.temp_c)
            n_bar = float(np.sum(np.asarray(b.weights, dtype=np.float64) * n_vals))
            for q, (lam_q, w_q) in enumerate(zip(b.wavelengths_nm, b.weights)):
                w_np[c, q] = w_q
                ps_np[c, q] = lam_ref / lam_q
                dn_np[c, q] = (n_vals[q] - n_bar) / px_rad
        self._band_weights_np = w_np
        self._phase_scale_np = ps_np
        self._delta_n_rad_to_px_np = dn_np
        self._dtype_cache = {}

        (self.uy, self.ux, self.fy, self.fx, self.pupil, self.basis,
         self.band_weights, self.phase_scale, self.delta_n_rad_to_px) = self._build_optics_tensors(torch.float32, dev)

        self.modes = torch.zeros(self.K, len(self.js), device=dev)  # radians rms at lam_ref
        self.shifts = torch.zeros(self.K, 2, device=dev)             # px
        self.obj = self.initial_object()

    def _build_optics_tensors(self, rdtype: torch.dtype, dev: torch.device):
        key = (rdtype, dev)
        if key in self._dtype_cache:
            return self._dtype_cache[key]
        N = self.N
        f = torch.fft.fftfreq(N, dtype=rdtype, device=dev)
        fy, fx = f[:, None].expand(N, N), f[None, :].expand(N, N)
        u = f * N
        uy, ux = u[:, None].expand(N, N), u[None, :].expand(N, N)
        eps = self.telescope.obstruction_mm / self.telescope.aperture_mm
        sub = (torch.arange(4, dtype=rdtype, device=dev) + 0.5) / 4 - 0.5
        pupils_c, bases_c = [], []
        for c, b in enumerate(self.bands):
            pupils_q, bases_q = [], []
            for q in range(self.M):
                if q < len(b.wavelengths_nm):
                    lam_q = b.wavelengths_nm[q]
                    rc = 0.5 * self.telescope.cutoff(lam_q) * N
                    cover = torch.zeros(N, N, dtype=rdtype, device=dev)
                    for sy in sub:  # 4x4 sub-pixel sampling gives an anti-aliased pupil edge
                        for sx in sub:
                            r = torch.sqrt((uy + sy) ** 2 + (ux + sx) ** 2) / rc
                            cover += ((r <= 1.0) & (r >= eps)).to(rdtype)
                    pupils_q.append(cover / 16.0)
                    r = torch.sqrt(uy ** 2 + ux ** 2) / rc
                    th = torch.atan2(uy, ux)
                    inside = (cover > 0).to(rdtype)
                    bases_q.append(torch.stack([zernike(j, torch.clamp(r, max=1.0), th) * inside for j in self.js]))
                else:
                    pupils_q.append(torch.zeros(N, N, dtype=rdtype, device=dev))
                    bases_q.append(torch.zeros(len(self.js), N, N, dtype=rdtype, device=dev))
            pupils_c.append(torch.stack(pupils_q))
            bases_c.append(torch.stack(bases_q))
        pupil = torch.stack(pupils_c)  # (C, M, N, N)
        basis = torch.stack(bases_c)   # (C, M, J, N, N)
        w_mat = torch.as_tensor(self._band_weights_np, dtype=rdtype, device=dev)
        p_scale = torch.as_tensor(self._phase_scale_np, dtype=rdtype, device=dev)
        dn_mat = torch.as_tensor(self._delta_n_rad_to_px_np, dtype=rdtype, device=dev)
        res = (uy, ux, fy, fx, pupil, basis, w_mat, p_scale, dn_mat)
        self._dtype_cache[key] = res
        return res

    def initial_object(self):
        """Starting objects (C, N, N): the temporal mean of the frames, with each channel's missing
        pixels filled by normalised convolution with a 3x3 bilinear kernel (plain mean for mono).

        The start matters for the zero-weight border: CG barely moves those weakly constrained
        pixels, so starting them at zero leaves the flux blurred in from outside the patch to be
        explained by a bright rim on the interior edge, which shows as seams between patches.
        """
        mean = self.data.mean(0)
        k = torch.tensor([1.0, 2.0, 1.0], device=self.device)
        k = (k[:, None] * k[None, :])[None, None]

        def smooth(img):  # 1-px reflect padding preserves 2x2 Bayer parity without wrapping limbs across edges
            return torch.nn.functional.conv2d(torch.nn.functional.pad(img[:, None], (1, 1, 1, 1), mode='reflect'),
                                              k)[:, 0]
        filled = smooth(self.masks * mean[None]) / torch.clamp(smooth(self.masks), min=1e-6)
        return self.masks * mean[None] + (1 - self.masks) * filled

    def _estimate_object_power(self, obs: torch.Tensor, mean: torch.Tensor, var0: torch.Tensor) -> torch.Tensor:
        """Empirical per-channel signal power <o_c^2> (shape (C,)) on uninterpolated observed
        interior pixels (`obs = masks * interior`), subtracting the arithmetic mean stack noise
        variance `var0 / K` so Bayer 3x3 gap-fill smoothing and heteroskedastic limb-to-sky variance
        never bias the Wiener prior."""
        n_c = torch.clamp(obs.sum(dim=(-2, -1)), min=1.0)
        raw_ms = (obs * (mean[None] ** 2)).sum(dim=(-2, -1)) / n_c
        noise_var_stack = (obs * var0).sum(dim=(-2, -1)) / (self.K * n_c)
        floor = torch.clamp(1e-2 * noise_var_stack, min=1e-30)
        return torch.maximum(raw_ms - noise_var_stack, floor)

    # ------------------------------------------------------------------ forward model
    def otf(self, modes, shifts):
        """Polychromatic + intra-band ADR OTFs including the shift phase ramp, (k, C, N, N) complex."""
        rdtype = torch.promote_types(modes.dtype, shifts.dtype)
        uy, ux, fy, fx, pupil, basis, w_mat, p_scale, dn_mat = self._build_optics_tensors(rdtype, modes.device)

        psf_poly = None
        for q in range(self.M):
            w_np_q = self._band_weights_np[:, q]
            if w_np_q.max() <= 0.0:
                continue
            w_q = w_mat[:, q]
            phase = torch.einsum('kj,cjxy->kcxy', modes, basis[:, q]) * p_scale[:, q][None, :, None, None]
            if self.adr_vec is not None:
                dn_q = dn_mat[:, q][None, :, None, None]
                phase = phase - (2.0 * math.pi / self.N) * dn_q * (self.adr_vec[0] * uy + self.adr_vec[1] * ux)
            field = pupil[:, q][None] * torch.exp(1j * phase)
            psf_q = torch.fft.ifft2(field).abs() ** 2
            denom = psf_q.sum(dim=(-2, -1), keepdim=True)
            if w_np_q.min() <= 0.0:
                denom = denom.clamp_min(1e-12)
            psf_q = psf_q / denom
            term = psf_q if self.M == 1 else w_q[None, :, None, None] * psf_q
            psf_poly = term if psf_poly is None else psf_poly + term

        ramp = torch.exp(-2j * math.pi * (fy[None] * shifts[:, 0, None, None]
                                          + fx[None] * shifts[:, 1, None, None]))
        return torch.fft.fft2(psf_poly) * ramp[:, None]

    def _chunks(self):
        step = max(1, self.chunk // self.M)
        for lo in range(0, self.K, step):
            yield slice(lo, min(lo + step, self.K))

    def _residual_loss(self, s, modes, shifts, O):
        """0.5 * weighted sum of squared residuals for the frames in slice s."""
        model = torch.fft.ifft2(self.otf(modes, shifts) * O[None]).real  # (k, C, N, N)
        return 0.5 * (self.W[None] * (model - self.data[s, None]) ** 2).sum()

    # ------------------------------------------------------------------ object step
    def solve_object(self, n_iter=25, mu=1e-3, p=4.0, tol=1e-6):
        """Least-squares objects for the current wavefronts and shifts (preconditioned CG)."""
        with torch.no_grad():
            H = [self.otf(self.modes[s], self.shifts[s]) for s in self._chunks()]
            S = sum((h.abs() ** 2).sum(0) for h in H)            # (C, N, N)
            wbar = self.W.sum(dim=(-2, -1)) / self.N ** 2         # mean weight per channel
            diag = wbar[:, None, None] * S
            # By Parseval's theorem, spreading spatial power P_obj,c over the 2-D diffraction disk
            # |f| <= c_c (area pi * c_c^2 cycles^2/px^2) gives mean passband PSD S_bar = P_obj,c / (pi * c_c^2).
            # Calibrating default mu = 1e-3 to cutoff PSD = 0.25 * S_bar (eps_cut = 2.5e-4) yields
            # reg_c = (pi * c_c^2 * (mu / eps_cut) / P_obj,c) * rho_c^p, invariant to ADU gain, K,
            # channel wavelength, and pixel oversampling (Barlow magnification).
            eps_cut = 2.5e-4
            reg = ((mu / eps_cut) * self._cutoff_area / self._obj_power)[:, None, None] * (self.rho ** p)
            pinv = 1.0 / (diag + reg + 1e-12 * float(diag.max()))

            def normal(o):
                # (A^T W A + R) o, with A = convolve with each frame's PSF then mask
                O = torch.fft.fft2(o)
                acc = torch.zeros_like(o)
                for h in H:
                    m = torch.fft.ifft2(h * O[None]).real * self.W[None]
                    acc += torch.fft.ifft2(torch.conj(h) * torch.fft.fft2(m)).real.sum(0)
                return acc + torch.fft.ifft2(reg * O).real

            rhs = torch.zeros_like(self.obj)
            for s, h in zip(self._chunks(), H):
                rhs += torch.fft.ifft2(torch.conj(h) * torch.fft.fft2(self.data[s, None] * self.W[None])).real.sum(0)

            def prec(r):
                return torch.fft.ifft2(torch.fft.fft2(r) * pinv).real

            # Channels are independent systems: CG step sizes are computed per channel
            x = self.obj.clone()
            r = rhs - normal(x)
            z = prec(r)
            d = z.clone()
            rz = (r * z).sum(dim=(-2, -1))
            r0 = float((rhs ** 2).sum()) + 1e-30
            for _ in range(n_iter):
                Ad = normal(d)
                alpha = rz / ((d * Ad).sum(dim=(-2, -1)) + 1e-30)
                x = x + alpha[:, None, None] * d
                r = r - alpha[:, None, None] * Ad
                if float((r ** 2).sum()) / r0 < tol:
                    break
                z = prec(r)
                rz_new = (r * z).sum(dim=(-2, -1))
                d = z + (rz_new / (rz + 1e-30))[:, None, None] * d
                rz = rz_new
            self.obj = x

    # ------------------------------------------------------------------ wavefront step
    def fit_wavefronts(self, n_steps=40, lr_modes=0.05, lr_shift=0.05, lam_modes=1e-2, fit_modes=True):
        """Adam updates of the per-frame Zernike coefficients and shifts for the current objects."""
        modes = self.modes.clone().requires_grad_(fit_modes)
        shifts = self.shifts.clone().requires_grad_(True)
        groups = [{'params': [shifts], 'lr': lr_shift}]
        if fit_modes:
            groups.append({'params': [modes], 'lr': lr_modes})
        opt = torch.optim.Adam(groups)
        O = torch.fft.fft2(self.obj)
        mode_w = self._mode_l2_weights.to(dtype=modes.dtype, device=modes.device)[None, :]
        total = 0.0
        for _ in range(n_steps):
            opt.zero_grad()
            total = 0.0
            for s in self._chunks():
                # Normalised by the number of data points so the learning rates do not depend on K or N
                loss = (self._residual_loss(s, modes[s], shifts[s], O)
                        + 0.5 * lam_modes * self._mode_prior_scale * (mode_w * (modes[s] ** 2)).sum()) / self.n_obs
                loss.backward()
                total += float(loss.detach())
            opt.step()
            with torch.no_grad():
                shifts -= shifts.mean(dim=0, keepdim=True)
        self.modes = modes.detach()
        self.shifts = shifts.detach()
        return total

    def chi2(self):
        """Raw chi^2 / N over the observed interior pixels (N = number of data points)."""
        with torch.no_grad():
            O = torch.fft.fft2(self.obj)
            c = sum(2.0 * float(self._residual_loss(s, self.modes[s], self.shifts[s], O)) for s in self._chunks())
        return c / self.n_obs

    def run(self, n_outer=14, cg_iter=25, adam_steps=40, mu=1e-3, p=4.0, lam_modes=1e-2,
            lr_modes=0.05, lr_shift=0.05, shift_only_outer=3, log=None):
        """Alternate object and wavefront steps; returns the chi^2/N after every object step."""
        history = []
        self.solve_object(n_iter=cg_iter, mu=mu, p=p)
        history.append(self.chi2())
        for it in range(n_outer):
            self.fit_wavefronts(n_steps=adam_steps, lr_modes=lr_modes, lr_shift=lr_shift, lam_modes=lam_modes,
                                fit_modes=it >= shift_only_outer)
            self.solve_object(n_iter=cg_iter, mu=mu, p=p)
            history.append(self.chi2())
            if log:
                log(f'  outer {it + 1}/{n_outer}: chi2/N = {history[-1]:.3f}, '
                    f'wavefront rms = {self.wavefront_rms():.2f} rad, shift rms = {self.shift_rms():.2f} px')
        return history

    # ------------------------------------------------------------------ results
    def wavefront_rms(self):
        """Mean over frames of the rms wavefront phase (radians at the reference wavelength)."""
        return float(self.modes.pow(2).sum(1).sqrt().mean())

    def shift_rms(self):
        """Mean over frames of the fitted image shift magnitude (px)."""
        return float(self.shifts.pow(2).sum(1).sqrt().mean())

    def target_image(self):
        """Objects as imaged by an ideal unobstructed telescope, (C, N, N)."""
        with torch.no_grad():
            return torch.fft.ifft2(torch.fft.fft2(self.obj) * self.target_otf).real

    def model_frame(self, k=0):
        """Forward model of frame k as the camera records it, (N, N): the sum over channels of
        mask * (object convolved with that frame's PSF and shift)."""
        with torch.no_grad():
            h = self.otf(self.modes[k:k + 1], self.shifts[k:k + 1])[0]
            return (self.masks * torch.fft.ifft2(h * torch.fft.fft2(self.obj)).real).sum(0)
