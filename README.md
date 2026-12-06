# unlucky-imaging

`unlucky-imaging` restores planetary images from amateur video captures by **multi-frame blind
deconvolution** (MFBD), as an alternative to the usual lucky-imaging route of selecting the sharpest
frames, stacking them and sharpening the stack with wavelets. 

Lucky imaging throws most of the information away: it aligns and averages the best frames, whose blur is still
different in every frame, and then applies a generic sharpening filter. MFBD instead fits a physical
model to every kept frame: an unknown planet image seen through a telescope whose wavefront is
distorted differently by the atmosphere in each frame. It solves for the planet and for every
frame's wavefront together, then shows the planet as a perfect telescope of the same aperture
would see it. The data are not resampled, demosaiced or sharpened by hand. In other words, the planet's image is learned through different samples of the atmospheric blur in each frame. 

It works with both kinds of planetary camera:

* **color (one-shot color, Bayer) cameras:** the raw, undebayered sensor data are modelled
  directly. Each pixel sees only its own color filter, and the three colors share one
  atmospheric wavefront.
* **monochrome cameras:** the same solver with a single channel.

Input is a raw `.ser` video straight from the capture software. Output is a linear 32-bit TIFF
ready for your usual post-processing (color balance, LRGB, curves).

`unlucky-imaging` is based on the methodology of `torchmfbd` (see [Credits](#credits))

---

## Installation

You need Python ≥ 3.10. The package depends only on NumPy, SciPy, PyTorch, OpenCV, tifffile and
Matplotlib.

```bash
git clone https://github.com/shashankdholakia/unlucky-imaging.git
cd unlucky-imaging
python -m venv .venv && source .venv/bin/activate      # or: conda create -n unlucky python=3.12
pip install -e .                                        # add ".[dev]" for the test suite
unlucky-imaging --help
```

**GPU acceleration.** PyTorch chooses the device automatically: an NVIDIA GPU (CUDA) if present,
else the Apple-silicon GPU (MPS), else the CPU. The CPU works but is several times slower. On
Linux or Windows with an NVIDIA card, install the CUDA build of PyTorch first by following
[pytorch.org](https://pytorch.org/get-started/locally/), then run `pip install -e .`. Apple-silicon
Macs need nothing extra.

Run the tests (one to two minutes on a laptop CPU) with:

```bash
pip install -e ".[dev]"
pytest
```

---

## Quick start: raw `.ser` capture to restored image

Example: a raw color capture of Saturn from a 235 mm Schmidt–Cassegrain (85 mm central
obstruction) at 0.1665 arcsec per pixel. The path is made up; use your own.

```bash
unlucky-imaging run ~/Astro/2026-09-26/Saturn/Sat_221530.ser \
    -o ~/Astro/work/Sat_221530 \
    --aperture 235 --obstruction 85 --pixel-scale 0.1665 \
    --keep 1000 --frc
```

This runs the whole pipeline. It scores every frame, keeps the 1000 sharpest, aligns and crops
them, calibrates the noise, deconvolves, and (with `--frc`) runs a resolution check. The result is
`~/Astro/work/Sat_221530/mfbd_target.tif`.

If you don't know the pixel scale, give the effective focal length (including any Barlow) and the
camera's pixel size instead: `--focal-length 3590 --pixel-size 2.9`.

A monochrome capture works the same way. Give a broadband filter preset (or throughput CSV) with
`--bandpass`, or a single effective wavelength with `--wavelengths`:

```bash
unlucky-imaging run ~/Astro/2026-12-28/Mars/mars_001.ser \
    -o ~/Astro/work/mars_001 \
    --aperture 235 --obstruction 85 --pixel-scale 0.12 \
    --bandpass sloan_r
```

The stages can also be run separately, for example to try different deconvolution settings on
the same prepared frames:

```bash
unlucky-imaging prep ~/Astro/2026-09-26/Saturn/Sat_221530.ser -o ~/Astro/work/Sat_221530 --keep 1000
unlucky-imaging deconvolve ~/Astro/work/Sat_221530 --aperture 235 --obstruction 85 --pixel-scale 0.1665
unlucky-imaging deconvolve ~/Astro/work/Sat_221530 --aperture 235 --obstruction 85 --pixel-scale 0.1665 --half even
unlucky-imaging deconvolve ~/Astro/work/Sat_221530 --aperture 235 --obstruction 85 --pixel-scale 0.1665 --half odd
unlucky-imaging frc ~/Astro/work/Sat_221530
```

For a quick test before a long run, use `--max-frames 2000 --keep 200`: prep then looks only at
the first 2000 frames and the deconvolution uses 200.

### What the capture must look like

* **Raw data.** For color cameras, save the undebayered sensor data (SER "Bayer" color ID).
  Don't debayer in the capture software, and don't pre-process with PIPP or AutoStakkert: the
  pipeline needs the original pixel values and color-filter positions. An RGB `.ser` is rejected.
* **Linear response.** Use a neutral gamma (gamma 50 on ZWO/Player One cameras, or "off"). The
  noise model and the deconvolution assume pixel values proportional to light. Any camera gain
  setting is fine: the noise calibration measures it.
* **8- or 16-bit SER.** Both work. 10/12-bit data stored in 16 bits are handled automatically.
* **The planet must stay in the field.** It may drift, since frames are tracked individually.
* **Short captures.** As in lucky imaging, the planet's rotation during the capture isn't
  modelled; keep captures within the usual derotation-free limits (a few minutes for Jupiter).

### Outputs

All files go to the work directory (`-o`).

| file | contents |
|---|---|
| `mfbd_target.tif` | the restored image, linear float32 (RGB for color cameras, channels aligned to green), scaled so the brightest 0.1 % of the planet is ≈ 1 |
| `mfbd_comparison.png` | sharpest single frame, plain mean and restored image on a common linear scale (one per color, for display only); below them the model of that frame, its z-score residual (data − model)/σ, and the final χ²/N of every patch |
| `mfbd_loss.png` | χ²/N of every patch after every outer iteration, and its fractional decrease per iteration (has the fit converged?) |
| `mfbd.npz` | unscaled restored image (`target`), the restored object before the ideal-telescope filter (`object`), the plain average of the frames (`mean`), the coverage map, frame list, channel shifts, χ²/N history per patch, the sharpest frame with its model and noise σ |
| `mfbd_patches.csv` | per patch: χ²/N before and after fitting, rms wavefront, rms shift, run time |
| `mfbd.json` | all parameters and a run summary |
| `aligned_stack.npy`, `prep.json`, `preview.png` | the prepared frames, their metadata and noise calibration, and a quick-look average |
| `frc.png`, `frc.csv`, `frc.json` | resolution check (with `--frc` or the `frc` command), including Hann-corrected (`ENBW = 2.25`) `noise_3sigma` and van Heel & Schatz (2005) `half_bit` (`f_half_bit`) threshold curves |

`--half even/odd` runs write `mfbd_even*` and `mfbd_odd*`; `--tag NAME` inserts `NAME` after
`mfbd`.

---

## How it works

### 1. Frame preparation (`prep`)

1. **Scoring.** Every frame is scored for sharpness: the variance of the Laplacian (a measure of
   fine-detail contrast) inside a box that follows the planet. Scoring uses a half-resolution
   image with no color structure: the mean of the two green pixels of each 2×2 Bayer cell for
   color cameras, or a 2×2 average for monochrome. Scores are cached, so re-running `prep` with a
   different `--keep` is fast.
2. **Selection.** The `--keep` sharpest frames are kept (default 1000).
3. **Registration.** Each kept frame's offset from a reference is measured to a fraction of a
   pixel. The reference is built from the best frames. A coarse FFT cross-correlation is refined
   with OpenCV's ECC (enhanced correlation coefficient) alignment.
4. **Integer alignment only.** Frames are shifted by whole pixels by cutting a fixed box out of
   each frame; nothing is interpolated. For color cameras the shifts are rounded to *even*
   numbers, so every frame keeps the same color at the same pixel. The remaining sub-pixel
   offsets (up to 1 px, or 2 px for color) are recorded and are fitted later by the deconvolution. Frames
   in which the planet would run off the sensor are dropped. If the crop box would leave any of
   the remaining frames, it is shrunk to the area common to all of them.
5. **Noise calibration.** The variance of each pixel is modelled as
   `gain × (signal − sky) + read variance` (a photon-transfer curve). Gain is in DN (digital
   numbers) per photo-electron, and read variance in DN². Both are measured from the frames
   themselves, separately for each color. The read variance is never allowed below the rounding
   noise of the digitisation (step²/12). The sky level is measured from pixels far from the
   planet and subtracted.

### 2. Patches

Seeing distorts different parts of the planet differently. The image is therefore cut into
overlapping square **patches**: 64 px by default, centres every 32 px, which is 10.7″ at
0.1665″/px. Each patch is assumed small enough that one blur (point-spread function, PSF) per frame
describes all of it. For color cameras every patch starts on an even pixel, so all patches have
the same Bayer layout. Patches that contain no planet (fainter than 10 % of the brightest patch)
are left as the plain average.

### 3. The model fitted in each patch

For frame *k* and color channel *c*:

```
frame_k(x) = Σ_c  M_c(x) · [ object_c ⊛ PSF_k,c ⊛ shift(d_k) ](x)  +  noise
```

* `object_c` is the unknown planet image in channel *c*: R, G, B for color, one channel for mono.
* `M_c` is 1 on the pixels that see channel *c* and 0 elsewhere. It is the Bayer mask for color
  cameras and all ones for monochrome. Missing color pixels are never interpolated. The seeing
  jitter dithers the frames, so the many frames together sample every color at every pixel
  position, a "Bayer drizzle" inside the fit.
* `PSF_k,c` is computed from optics, not fitted pixel by pixel. The telescope pupil is an annulus
  (aperture minus central obstruction) carrying frame *k*'s wavefront error. The wavefront is a sum
  of **Zernike polynomials**, the standard set of optical aberrations: Noll indices 4–15 by default
  (defocus, astigmatism, coma, trefoil, spherical aberration and the next order up). For broadband
  filters (`--bandpass`), each channel's filter × detector × source throughput is compressed via
  Stieltjes–Golub–Welsch quadrature in wavenumber ($\sigma = 1/\lambda$) into $M$ sub-wavelengths
  whose diffraction PSFs (including intra-band Ciddor atmospheric differential refraction) are
  summed incoherently before a single forward FFT, adding zero cost to the object step. Passing
  `--pupil-mode mft` (the default in `huntsman`, or `auto`) decouples pupil sampling from the patch
  size $N$ and wavelength $\lambda_q$ via a separable Matrix Fourier Transform (Soummer et al. 2007)
  on a fixed $N_{\mathrm{pup}} \times N_{\mathrm{pup}}$ unit-disk grid (`--n-pupil 64`). Optional
  primary axial chromatic defocus (`--chromatic-defocus`, `--fit-chromatic-defocus`), folded quadratic
  secondary spectrum (`--secondary-defocus`, `--fit-secondary-defocus`), isotropic detector
  charge-diffusion / finite-exposure MTF (`--diffusion-sigma`), and Green-referenced Bayer dispersion
  co-registration (`--coregister-bayer`) are supported directly in the forward OTF. The wavefront is
  a physical path difference, so all channels and sub-wavelengths share it with phase
  $\propto 1/\lambda$. This coupling lets the well-sampled green channel help constrain red and blue.
* `d_k` is a per-frame sub-pixel image shift (the residual from the integer alignment, plus
  seeing-induced image motion). It replaces the Zernike tip/tilt terms. The average shift over all
  frames is held at zero, so neighbouring patches stay registered to each other.
* `⊛` is convolution, done with FFTs. FFT convolution wraps around the patch edges, so the outer
  8 px of each patch get zero weight in the fit and the wrap-around never touches the data.

The fit minimises χ², the sum over all observed pixels of (data − model)² / variance, using the
calibrated noise model. Pixels are weighted by their expected noise, and χ²/N (N = number of data
points) is ≈ 1 when the model explains the data down to the noise.

### 4. The fitting algorithm

The fit alternates between two steps, 14 times by default (`--outer`):

* **Object step.** With the PSFs fixed, finding the objects is a linear least-squares problem (solved
  with **preconditioned conjugate gradients** in `unconstrained` mode, or Fourier-preconditioned
  non-negative ADMM with open-boundary Neumann Huber total variation in `positive` mode). Each
  iteration needs only a few FFT convolutions. An empirical-signal Bayesian **Tikhonov
  regularization** growing as $(\text{frequency} / \text{cutoff})^4$ stops noise from being amplified
  near and beyond the diffraction limit.
* **Wavefront step.** With the objects fixed, every frame's Zernike coefficients and shift are
  improved by **Adam** gradient steps through the differentiable PSF model (with a tiny deterministic
  symmetry-breaking seed at exact zero phase so even Zernike modes never stall on centrosymmetric
  pupils). Passing `--marginal` (default in `huntsman`) includes a two-pass chunked $B \times B$
  Brillouin-zone alias Gram Szegő marginal log-determinant $\frac{1}{2}\log\det(A^\top W A + R)$
  across sub-pixel and Bayer aliases (Blanco & Mugnier 2011; Asensio Ramos 2026), preventing static
  lens aberrations from collapsing into the object at low $D/r_0$. Passing `--r0-mm auto` (default in
  `huntsman`) updates the 500 nm Fried parameter in-place via Schur-complement debiased dynamic
  Zernike variances.
* The first 3 outer iterations fit only the shifts. Registration comes first; otherwise the blurry
  starting object lets the wavefronts absorb image motion and the fit stalls.
* The object starts from the plain average of the frames (missing color pixels filled in), not
  from zero. The object in the zero-weight border is barely constrained by the data, so it stays
  close to where it started. Started at zero, the flux that seeing blurs into the patch from
  outside had to be explained by a bright rim along the edge of the fitted region, and these rims
  showed up as a grid of seams after wavelet sharpening.

One **outer iteration** is one wavefront step (40 Adam steps on every frame's Zernike coefficients
and shift) followed by one object step (up to 25 conjugate-gradient iterations). `--outer 14`
therefore means 3 shift-only iterations and 11 full ones. `mfbd_loss.png` shows whether χ²/N has
stopped falling.

### 5. The output image

The restored object contains all detail the data support, up to the diffraction cutoff. Shown
as-is it would look harsh and noisy near that limit. The pipeline therefore outputs the object as
seen through an **ideal, unobstructed telescope of the same aperture**: the object multiplied, in
Fourier space, by that telescope's optical transfer function (OTF). The OTF falls smoothly to zero
at the cutoff, so there is no ringing. The image is what a single exposure would show with perfect
optics, no central obstruction and no atmosphere. Your telescope's real obstruction suppresses
mid-frequency contrast, and the output restores it. `--target-aperture` shows the result through a
different ideal aperture; a larger one gives a crisper look but adds no information.

**color channels.** Atmospheric dispersion displaces the red and blue images of the planet
relative to green. Each color has its own object in the fit, so a fixed color shift costs
nothing there, but the output channels are misregistered. After deconvolution the red and blue
channels are therefore moved onto green by a rigid sub-pixel shift. It is measured by
cross-correlation refined by least squares around the planet, and applied as a Fourier shift.
The shifts are printed, stored in `mfbd.json` (`channel_shifts_px`) and in `mfbd.npz`.
`--no-align-channels` keeps the channels as fitted.

The patches are blended with smooth (raised-cosine) weights. At the edge of the deconvolved region
the result fades into the plain average over the patch overlap, so there are no visible seams.

### 6. Resolution check (`--frc`)

Deconvolving the even- and odd-numbered frames separately gives two reconstructions with
independent noise, cropped to a square target box around the joint mean and co-registered only when
their passband-normalized cross-correlation peak exceeds $z \ge 6$. Their **Fourier ring
correlation** (FRC) measures, at each spatial frequency (scale), how well the two agree: near 1 for
real detail, near 0 where noise dominates. Alongside the conventional 1/7 threshold and full-dataset
2·FRC/(1+FRC) curve, `frc.csv`, `frc.json`, and `frc.png` report the 2-D Hann-corrected
(`ENBW = 2.25`) $3\sigma$ white-noise envelope (`noise_3sigma`) and the van Heel & Schatz (2005)
half-bit threshold (`half_bit`, `f_half_bit`), with each channel's diffraction cutoff marked. When
super-resolving past the $1.0\,\mathrm{cycles/px}$ detector boxcar MTF null ($s > 1$, $c(\lambda_{\min}) > 1.05$),
`frc.json` also records `frc_post_null_max` and `f_diagonal_half_bit` across the post-null passband.

---

## Assumptions and design choices

| choice | why |
|---|---|
| **Raw, linear, never-resampled data** | Interpolation (demosaicing, sub-pixel registration, de-rotation) correlates the noise between pixels and smooths detail before the fit sees it. Integer (even, for color) shifts preserve every original pixel value and its color. |
| **No demosaicing; Bayer masks in the model** | At typical planetary image scales, red and blue are sampled on every second row and column only, coarser than the optics resolve. Demosaicing then invents detail and leaves axis-aligned artifacts that deconvolution amplifies. The model compares each pixel only with its own color. |
| **One wavefront shared by all colors** | The atmosphere's path-length error is (nearly) the same for all visible wavelengths. Sharing it gives the poorly sampled red and blue channels the green channel's wavefront information. |
| **Broadband passband quadrature (`bayer_starvis` default for colour)** | Real astronomical and Bayer colour filters span $\Delta\lambda/\lambda \approx 16\text{--}53\%$. Stieltjes quadrature in $\sigma = 1/\lambda$ (`M = 5` per channel by default for Sony Starvis colour sensors, or `--bandpass sloan_r`, `zwo_g`, `luminance`, `ir685`, CSV) eliminates monochromatic Airy-ringing artefacts in the PSF wings while keeping object-step cost unchanged. Pass `--wavelengths` for single-wavelength ($M = 1$) mode. |
| **Deterministic intra-band ADR (`--adr auto`)** | On Bayer captures, inter-channel $(R - G, B - G)$ offsets on the initial stack determine the exact post-ADC Ciddor (1996) dispersion vector on the sensor (gated by a 2-DoF collinearity check so intrinsic colour features never trigger false dispersion). On monochrome captures, `--zenith-angle` and `--dispersion-angle` supply the dispersion geometry. |
| **Zernike modes 4–15** (`--jmax 15`) | An amateur aperture spans only a few Fried lengths (the seeing coherence scale), so low-order aberrations dominate. More modes fit noise and slow the fit. |
| **Explicit per-frame shifts instead of tip/tilt; zero mean** | A shift common to all frames can't be told apart from a shift of the planet. Pinning the mean keeps patches aligned to each other, which avoids seams and warps. |
| **64 px patches, 32 px spacing, 8 px border** | Big enough to constrain the wavefront fit, small enough for seeing to be roughly uniform within. Overlap gives smooth blending. Smaller patches follow varying seeing better but give a noisier wavefront fit. |
| **Noise from photon transfer, per channel** | Weights each pixel correctly (bright planet pixels are noisier than the dark limb), and makes χ²/N an absolute goodness-of-fit measure. |
| **Output through an ideal unobstructed telescope** | A standard, physically meaningful presentation with no ad-hoc sharpening filter. It is linear: brightness ratios between features are preserved. |
| **No color balance, LRGB or sharpening in the pipeline** | Those are matters of taste, done better in your usual post-processing tools. The output TIFF is linear. |
| **Sky patches left undeconvolved** | No signal to fit; this saves time. |

## Choosing parameters

| option | default | guidance |
|---|---|---|
| `--keep` | 1000 | more frames give lower noise at roughly linear cost in time. MFBD models each frame's blur, so it can use poorer frames than lucky imaging would. |
| `--frames` | all kept | deconvolve only the N sharpest prepared frames |
| `--outer` | 14 | outer (wavefront + object) iterations, see [the fitting algorithm](#4-the-fitting-algorithm). 8 is noticeably less sharp. Check in `mfbd_loss.png` that χ²/N has stopped falling. |
| `--jmax` | 15 | must complete a Zernike order: 10, 15, 21, 28 |
| `--patch`, `--stride` | 64, 32 | keep stride ≈ patch / 2. Must be even for color cameras. |
| `--mu` | 1e-3 | larger = smoother, less noise near the resolution limit |
| `--bandpass` | `bayer_starvis` (colour) / off (mono) | broadband filter preset (`bayer_starvis`, `sloan_g`, `sloan_r`, `sloan_i`, `zwo_b`, `zwo_g`, `zwo_r`, `luminance`, `halpha`, `sii`, `ir685`) or two-column throughput CSV |
| `--n-wavelengths` | `auto` | Stieltjes quadrature nodes $M$ per channel (`auto` chooses 1 for narrowband, 5–9 for broadband at zenith, scaling up with $D/r_0 > 13$ and atmospheric dispersion up to 31) |
| `--sed` | `solar` | source photon spectrum (`solar`, `antares`, `achernar`, `vega`, `flat`, or Kelvin temperature) |
| `--adr` | `auto` | intra-band atmospheric dispersion (`auto`, `geometry`, or `off`); logs a chromatic beam-shear warning when $z_{\mathrm{eff}} \ge 45^\circ$ exceeds $r_0$ |
| `--zenith-angle`, `--dispersion-angle` | `0`, `0` | zenith distance $z$ ($0 \le z < 89^\circ$) and detector dispersion angle (deg) for geometric ADR |
| `--pressure`, `--temperature` | `1006`, `20` | ambient dry-air pressure (hPa) and temperature (°C) for Ciddor (1996) refractivity |
| `--wavelengths` | off (colour) / `550` (mono) | explicit monochromatic wavelength(s) in nm (`R,G,B` or single mono value; mutually exclusive with `--bandpass`) |
| `--oversample` | `1` (`auto` in `huntsman`) | sub-pixel super-resolution factor $s$ (`auto` chooses minimal $s \ge 1$ keeping $c(\lambda_{\min}) / s < 0.48$) |
| `--pupil-mode`, `--n-pupil` | `fft`, `64` (`mft` in `huntsman`) | pupil propagation mode (`fft`, `mft` Soummer et al. 2007 separable MFT, or `auto`) and unit-disk grid size ($\ge 16$) |
| `--object-mode` | `unconstrained` (`positive` in `huntsman`) | `unconstrained` PCG, `positive` Fourier-preconditioned ADMM ($z \ge 0$), or `point` ($s^2 F_{\mathrm{init}}$ impulse for stellar PSF, $r_0$, `--fit-adr`, and `--fit-chromatic-defocus` calibration) |
| `--marginal` / `--no-marginal` | off (`--marginal` in `huntsman`) | include Brillouin-folded Szegő marginal log-determinant in the wavefront step (disabled automatically in `point` mode) |
| `--r0-mm` | off (`auto` in `huntsman`) | Fried parameter $r_0$ at 500 nm in mm (`auto`, positive float, or `none`), scaled as $(\lambda_{\mathrm{ref}} / 500\,\mathrm{nm})^{6/5}$, activating Cholesky-whitened Noll (1976) static + dynamic wavefront priors (`--lam-static`, `--lam-temporal`) |
| `--fit-photometry` | off | per-frame throughput $\alpha_k$ ($\langle\alpha\rangle = 1$) and sky offset $b_k$ via centred `float64` WLS |
| `--floor-dn` | off | sky-subtracted floor threshold activating the left-censored Tobit negative log-likelihood |
| `--target-cutoff-max` | off | optional upper spatial-frequency cap (cycles per native pixel) on the ideal target OTF |
| `--pad-target-border` / `--no-pad-target-border` | off (`--pad-target-border` in `huntsman`) | reflect-pad the interior object across `--border` before applying the ideal `target_otf` filter |
| `--tv-weight` | `0` | isotropic open-boundary (Neumann) Huber total-variation weight in `positive` ADMM mode |
| `--chromatic-defocus`, `--fit-chromatic-defocus` | `0`, off | primary axial chromatic defocus $Z_4$ coefficient $c_{\mathrm{chr}}(1 - \lambda_{\mathrm{ref}}/\lambda)$ in radians, and joint point-mode calibration flag |
| `--secondary-defocus`, `--fit-secondary-defocus` | `0`, off | folded quadratic secondary-spectrum $Z_4$ coefficient $c_{\mathrm{sec}}(1 - \lambda_{\mathrm{ref}}/\lambda)^2$ in radians, and joint point-mode calibration flag ($M \ge 3$) |
| `--diffusion-sigma` | `0` | detector charge-diffusion / finite-exposure Gaussian MTF standard deviation in native pixels (scalar or comma-separated per channel) |
| `--coregister-bayer` | off | reference all Bayer R/G/B dispersion shifts to Green $\bar{n}_G$ so channel objects remain co-registered during deconvolution |
| `--block-size` | `1` (`auto` in `huntsman`) | contiguous frame block size (`auto` sizes $\sim 0.10\,\mathrm{s}$ from frame timestamps, clamped to $\le N_{\mathrm{frames}}/2$) for speckle-decorrelated even/odd FRC splits |
| `--preset` | off (`huntsman-200mm` in `huntsman`) | Huntsman Canon telephoto + ASI183MM presets (`huntsman-400mm`, `huntsman-200mm`, `huntsman-70mm`) |
| `--target-aperture` | your aperture | see "The output image" |
| `--no-align-channels` | off | keep the color channels as fitted (no dispersion correction) |
| `--device` | auto | `cuda`, `mps` or `cpu` |

**Pixel scale and super-resolution (`--oversample`).** For each wavelength the program prints the
diffraction cutoff $D/\lambda$ in cycles per native pixel. Above 0.5 cycles/px the native camera
grid is Nyquist-undersampled; passing `--oversample auto` (or an integer $s \ge 2$) evaluates the
pupil, Zernike wavefronts, and latent object on an unaliased $(sN) \times (sN)$ sub-pixel grid and
bins each model frame back to native pixels with an exact $s \times s$ detector boxcar average
($1/s^2$ Parseval-consistent regularization and Euclidean adjoint).

### Huntsman Telescope FITS & `.zip` captures (`unlucky-imaging huntsman`)

Fast $f/2.8$ telephoto lenses (such as Macquarie University's Huntsman Pathfinder Canon 400 mm,
200 mm, and 70 mm $f/2.8$ lenses with ZWO ASI183MM Pro $2.4\,\mu\mathrm{m}$ monochrome sensors,
where $D/\lambda \approx 1.37\,\mathrm{cycles/px}$) can be reduced end-to-end from a FITS cube,
directory of FITS frames, or SharpCap `.zip` archive without unpacking loose files:

```bash
unlucky-imaging huntsman Daytime_Antares_200mm.zip \
    -o work/antares_200mm \
    --preset huntsman-200mm --run-prefix Antares_small_200mm_3ms \
    --crop-size 40 --target-mode star --sed antares \
    --object-mode positive --r0-mm auto --fit-photometry --frc
```

SharpCap `FILTER` headers are mapped automatically via `FILTER_MAP` to broadband Stieltjes passbands
(`sloan_r`, `sloan_g`, `sloan_i`, `zwo_g`, `halpha`, `sii`, `luminance`), saturation masks remain
undilated (`--sat-dilate 0`) for anti-blooming Sony IMX183 sensors, `--pupil-mode mft`,
`--marginal`, `--r0-mm auto`, and `--pad-target-border` are enabled by default, and `--frc` uses
cadence-aware block-interleaved halves (`--block-size auto`, $\sim 0.10\,\mathrm{s}$ per block) to
avoid sub-10 ms atmospheric speckle correlation inflation, reporting spatial frequencies in cycles per
native pixel alongside post-boxcar-null recovery metrics. For pure stellar wavefront, Fried $r_0$,
refractive chromatic defocus, and intra-band atmospheric dispersion calibration, pass
`--object-mode point` (with optional `--fit-adr` and `--fit-chromatic-defocus`).

## Run time

Deconvolution dominates. Its cost is roughly proportional to (number of frames) × (patches
containing the planet) × (outer iterations). The linear conjugate-gradient object step uses a
single precomputed OTF per channel regardless of `--n-wavelengths`, while the 40-step Adam
wavefront pass evaluates $M$ sub-wavelength pupil FFTs per channel, so the $M = 5$
`bayer_starvis` colour default runs roughly 2–3× slower per patch than the single-wavelength
($M = 1$, `--wavelengths 650,530,460`) timings measured on an Apple-silicon laptop GPU (MPS)
with 64 px patches and 14 outer iterations below:

| capture | frames prepared | prep | frames deconvolved | planet patches | deconvolution |
|---|---|---|---|---|---|
| Saturn, color, 1016×912, 20 000 frames | 1000 | 30 s | 100 | 32 | 9 min (≈ 16 s per patch) |
| Mars, mono, 300×300, 11 763 frames | 200 | 4 s | 200 | 6 | 1 min |

Deconvolving 1000 Saturn frames takes about 1.5 hours on the same machine. A recent NVIDIA GPU is
faster, a CPU several times slower. Results are written after every patch, so you can inspect a
partial result while it runs. For a first look, use `--frames 200`.

## Limitations

* **Very poor seeing.** With wavefront errors well above about 1 radian rms per frame, the blind
  fit can stall in a local minimum. The restored image is then still better than the average, but
  well short of what perfect knowledge of the wavefronts would give. Prefer frame counts and
  `--keep` values that exclude the worst frames.
* **Atmospheric dispersion on uncalibrated monochrome captures.** On colour cameras, both inter-band
  shifts and post-ADC intra-band dispersion smear are inferred automatically from the three Bayer
  channels (`--adr auto`). On monochrome `.ser` captures without `--zenith-angle` and
  `--dispersion-angle`, intra-band dispersion defaults to zero; an atmospheric dispersion corrector
  (ADC) or explicit geometry flags remain recommended at low elevation.
* **Anisoplanatism within a patch.** One blur per frame is assumed for each 64 px patch. On real
  data the image motion differs between patch centres 32 px apart by roughly 0.5–1 px rms, so each
  patch's solution is a compromise. Smaller patches follow this better but constrain each
  wavefront less.
* **Planet rotation** during the capture is not modelled.
* **No dark or flat calibration.** Only a constant sky/bias level is subtracted. That is normally
  sufficient for planetary captures with short exposures; fixed-pattern noise or dust shadows
  would persist.
* The FRC 1/7 threshold is a convention, not a rigorous resolution limit.

---

## Other commands

**Centre and crop a video for other software.** This writes every frame with the planet
centred, moving the crop box by whole pixels only (even for color), without resampling. It
replaces PIPP's centre-and-crop step. color data are debayered with OpenCV's edge-aware
interpolation (`--demosaic ea`, or `vng`, `bilinear`), or kept raw with `--demosaic raw`.

```bash
unlucky-imaging export ~/Astro/2026-09-26/Saturn/Sat_221530.ser ~/Astro/work/Sat_221530_centred.ser --size 400x400
```

**Redraw the diagnostic figures** of a finished run (for example after editing the plotting code):
`unlucky-imaging plot ~/Astro/work/Sat_221530` (add `--half even`/`odd` or `--tag` as for the run).
Runs made before the figures existed get the comparison panels that their outputs allow.

**Synthetic test video.** This generates a video of a planet-like object with known truth,
simulated atmospheric seeing, photon and read noise, in raw Bayer or mono format. The true object
and the ideal-telescope target image are saved next to it as `*_truth.npz`.

```bash
unlucky-imaging synthetic ~/Astro/work/synthetic.ser --camera bayer --frames 200 --size 128
```

**Python use.** Every stage is a function:

```python
from unlucky_imaging import Telescope, prepare, deconvolve
tel = Telescope(aperture_mm=235, obstruction_mm=85, pixel_scale_arcsec=0.1665)
prepare('capture.ser', 'work/', keep=1000)
deconvolve('work/', tel)
```

The patch solver itself (`unlucky_imaging.solver.PatchMFBD`) can be used on any stack of frames.

---

## Glossary

| term | meaning |
|---|---|
| **Adam** | a widely used gradient-descent optimiser that adapts its step size per parameter |
| **Apodization** | smoothly tapering an image to zero at its edges before a Fourier transform, to avoid artifacts from the edges |
| **Bayer pattern, CFA** | the color filter array of a color sensor: a repeating 2×2 cell of red, green, green and blue filters. **RGGB**, GRBG, GBRG, BGGR name the colors at the cell's pixels (0,0), (0,1), (1,0), (1,1). |
| **χ² (chi-squared), χ²/N** | sum of squared (data − model) differences, each divided by that pixel's noise variance. Divided by the number of data points N it is ≈ 1 for a model that fits to the noise level; values well above 1 mean the model misses structure. |
| **Conjugate gradients (CG)** | an iterative solver for large symmetric linear systems. A *preconditioner* (here, an approximate inverse in Fourier space) makes it converge in a few tens of iterations. |
| **Cycles per pixel** | unit of spatial frequency: 0.5 cycles/px is the finest pattern a pixel grid can represent, alternating bright and dark pixels (the **Nyquist** frequency) |
| **D/λ, diffraction cutoff** | the highest spatial frequency a telescope of aperture D transmits at wavelength λ. Converted to cycles/px using the pixel scale. |
| **Demosaicing, debayering** | interpolating the two missing colors at every pixel of a Bayer sensor |
| **DN, ADU** | digital number (analogue-to-digital unit): the raw pixel value written by the camera |
| **ECC** | enhanced correlation coefficient: an OpenCV image-alignment method that is robust to brightness changes |
| **FFT** | fast Fourier transform |
| **FRC** | Fourier ring correlation: correlation between two images at each spatial frequency |
| **Fried parameter r₀** | the aperture size over which the atmosphere's wavefront error is about 1 radian. Smaller means worse seeing. |
| **Gain (DN/e⁻)** | how many DN the camera outputs per detected photo-electron (not the camera's "gain" setting itself, though it depends on it) |
| **Isoplanatic patch** | the region of sky over which the atmospheric blur is approximately the same |
| **MFBD** | multi-frame blind deconvolution: recovering an image from many frames blurred in unknown, different ways, by fitting the object and each frame's blur together |
| **MPS, CUDA** | GPU back-ends of PyTorch for Apple-silicon Macs and NVIDIA cards |
| **Noll index** | the standard numbering of Zernike polynomials: 1 piston, 2–3 tip/tilt, 4 defocus, 5–6 astigmatism, 7–8 coma, 9–10 trefoil, 11 spherical, ... |
| **OTF, MTF** | optical transfer function: the Fourier transform of the PSF, i.e. how much contrast the optics pass at each spatial frequency. The MTF is its modulus. |
| **Photon transfer** | measuring a camera's gain and read noise from how the pixel variance grows with signal (photon noise variance ∝ signal) |
| **Pixel scale** | sky angle per pixel, in arcsec: 206265 × pixel size / focal length |
| **PSF** | point-spread function: the image of a point source, i.e. the blur |
| **Read noise / read variance** | noise added by the camera electronics, independent of the signal |
| **SER** | the standard uncompressed video format for planetary capture (FireCapture, SharpCap, ...) |
| **Tikhonov regularisation** | a quadratic penalty that keeps an ill-determined solution from fitting noise |
| **Tip/tilt** | the wavefront slope across the aperture, which shifts the image without blurring it |
| **Zernike polynomials** | a set of shapes over a circular pupil describing optical aberrations (defocus, astigmatism, coma, ...) |

---

## Credits

The approach follows the multi-object multi-frame blind deconvolution method developed for solar
telescopes: van Noort, Rouppe van der Voort & Löfdahl (2005, *Solar Physics* 228, 191), and Löfdahl
(2002, *Proc. SPIE* 4792, 146). It was developed from experiments with
[torchmfbd](https://github.com/aasensio/torchmfbd) [(A. Asensio Ramos 2025)](https://arxiv.org/abs/2505.10639). We originally used `torchmfbd' directly as a dependency but found that taking into account the Bayer matrix fully in the forward model was more suited to a standalone package. Nevertheless, our method and approach is strongly based on their work and we thank them for their efforts in developing such a fully featured package.  
  
Credit for the name `unlucky-imaging` goes to [Aditya Sengupta](https://aditya-sengupta.github.io/)


## License

MIT; see [LICENSE](LICENSE).
