"""Command-line interface: `unlucky-imaging <command> ...` (or `python -m unlucky_imaging`).

Commands
  prep        score, select, align and crop the frames of a raw SER video; calibrate the noise
  deconvolve  multi-frame blind deconvolution of a prepared stack
  run         prep followed by deconvolve (optionally also the FRC resolution check)
  frc         Fourier ring correlation between even- and odd-frame reconstructions
  plot        (re)draw the diagnostic figures of a deconvolution run
  export      write a planet-centred, cropped SER video (for stacking in other software)
  synthetic   generate a synthetic planetary video with known truth (for testing)
"""
import argparse
import math
import pathlib
import sys

from .optics import Telescope


def _log(msg):
    print(msg, flush=True)


def _floats(text):
    return tuple(float(v) for v in text.replace(' ', '').split(',') if v)


def _size(text):
    h, _, w = text.lower().partition('x')
    return int(h), int(w or h)


def _n_wavelengths(text):
    t = text.strip().lower()
    if t == 'auto':
        return 'auto'
    n = int(t)
    if n < 1:
        raise argparse.ArgumentTypeError('--n-wavelengths must be "auto" or an integer >= 1')
    return n


def _sed(text):
    t = text.strip()
    low = t.lower()
    if low in ('solar', 'sun', 'antares', 'achernar', 'vega', 'flat'):
        return low
    try:
        val = float(t)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f'invalid --sed {text!r}: give solar, antares, achernar, vega, flat, or Kelvin temperature'
        ) from exc
    if not math.isfinite(val) or val <= 0:
        raise argparse.ArgumentTypeError('--sed temperature must be finite and > 0 K')
    return val


def _zenith_angle(text):
    try:
        z = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'invalid --zenith-angle {text!r}') from exc
    if not math.isfinite(z) or not (0.0 <= z < 89.0):
        raise argparse.ArgumentTypeError(f'--zenith-angle must satisfy 0 <= z < 89 deg, got {z}')
    return z


def _dispersion_angle(text):
    try:
        ang = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'invalid --dispersion-angle {text!r}') from exc
    if not math.isfinite(ang):
        raise argparse.ArgumentTypeError(f'--dispersion-angle must be finite, got {ang}')
    return ang


def _pressure(text):
    try:
        p = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'invalid --pressure {text!r}') from exc
    if not math.isfinite(p) or p <= 0.0:
        raise argparse.ArgumentTypeError(f'--pressure must be finite and > 0 hPa, got {p}')
    return p


def _temperature(text):
    try:
        t = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'invalid --temperature {text!r}') from exc
    if not math.isfinite(t) or t <= -273.15:
        raise argparse.ArgumentTypeError(f'--temperature must be finite and > -273.15 C, got {t}')
    return t


# ---------------------------------------------------------------------------- argument groups
def _add_prep_args(p):
    g = p.add_argument_group('frame selection and alignment')
    g.add_argument('--keep', type=int, default=1000, help='number of sharpest frames to keep (default 1000)')
    g.add_argument('--max-frames', type=int, help='only consider the first N frames of the video (quick tests)')
    g.add_argument('--camera', choices=['auto', 'mono', 'bayer'], default='auto',
                   help='sensor type; auto reads it from the SER header (default)')
    g.add_argument('--pattern', choices=['RGGB', 'GRBG', 'GBRG', 'BGGR'],
                   help='override the Bayer pattern stored in the SER header')
    g.add_argument('--byte-order', choices=['auto', 'header', 'little', 'big'], default='auto',
                   help='16-bit sample byte order; auto picks the interpretation that gives a smooth image')
    g.add_argument('--margin', type=int, default=24, help='sky margin around the planet in the crop, px (default 24)')


def _add_telescope_args(p):
    g = p.add_argument_group('telescope and camera (required for deconvolution)')
    g.add_argument('--aperture', type=float, required=True, help='clear aperture D in mm')
    g.add_argument('--obstruction', type=float, default=0.0,
                   help='central obstruction diameter in mm (0 for a refractor; default 0)')
    g.add_argument('--pixel-scale', type=float, help='image scale in arcsec per pixel')
    g.add_argument('--focal-length', type=float, help='effective focal length in mm, including any Barlow '
                   '(alternative to --pixel-scale, with --pixel-size)')
    g.add_argument('--pixel-size', type=float, help='camera pixel size in micrometres')


def _add_deconv_args(p):
    g = p.add_argument_group('deconvolution')
    g.add_argument('--wavelengths', type=_floats,
                   help='monochromatic wavelength(s) in nm, comma separated: R,G,B for a color camera, '
                        'one value for monochrome (mutually exclusive with --bandpass)')
    g.add_argument('--bandpass',
                   help='broadband filter preset (bayer_starvis, sloan_r, sloan_g, sloan_i, zwo_g, zwo_r, zwo_b, '
                        'luminance, halpha, sii, ir685) or path to a throughput CSV '
                        '(default: bayer_starvis for color, 550 nm monochromatic for mono)')
    g.add_argument('--n-wavelengths', type=_n_wavelengths, default='auto',
                   help='quadrature wavelengths per band: auto or integer >= 1 (default: auto)')
    g.add_argument('--sed', type=_sed, default='solar',
                   help='source spectrum for broadband weighting: solar, antares, achernar, vega, flat, '
                        'or Kelvin temperature (default: solar)')
    g.add_argument('--adr', choices=['auto', 'geometry', 'off'], default='auto',
                   help='intra-band atmospheric dispersion model: auto (3-channel Ciddor fit on Bayer, '
                        'geometric when --zenith-angle > 0 on mono), geometry, or off (default: auto)')
    g.add_argument('--zenith-angle', type=_zenith_angle, default=0.0,
                   help='zenith angle z in degrees (0 <= z < 89) for atmospheric dispersion (default: 0)')
    g.add_argument('--dispersion-angle', type=_dispersion_angle, default=0.0,
                   help='zenith / dispersion direction angle in degrees on detector (0 = +y, 90 = +x; default: 0)')
    g.add_argument('--pressure', type=_pressure, default=1006.0,
                   help='ambient dry-air pressure in hPa for Ciddor refractivity (default: 1006)')
    g.add_argument('--temperature', type=_temperature, default=20.0,
                   help='ambient air temperature in C for Ciddor refractivity (default: 20)')
    g.add_argument('--frames', type=int, help='use the N sharpest prepared frames (default: all)')
    g.add_argument('--outer', type=int, default=14, help='outer (object/wavefront) iterations (default 14)')
    g.add_argument('--jmax', type=int, default=15, help='highest Zernike (Noll) index fitted (default 15)')
    g.add_argument('--patch', type=int, default=64, help='patch size in px (default 64)')
    g.add_argument('--stride', type=int, default=32, help='patch spacing in px (default 32)')
    g.add_argument('--border', type=int, default=8, help='zero-weight patch border in px (default 8)')
    g.add_argument('--mu', type=float, default=1e-3, help='regularisation strength (default 1e-3)')
    g.add_argument('--target-aperture', type=float,
                   help='aperture in mm of the ideal telescope the output is shown through (default: --aperture)')
    g.add_argument('--threshold', type=float, default=0.1,
                   help='patches fainter than this fraction of the brightest are left undeconvolved (default 0.1)')
    g.add_argument('--no-align-channels', dest='align', action='store_false',
                   help='color cameras: keep the restored channels as fitted (default: align R and B to G '
                        'with a rigid sub-pixel shift, removing atmospheric dispersion)')
    g.add_argument('--device', help='torch device (cuda, mps, cpu); default: the fastest available')
    g.add_argument('--tag', default='', help='suffix for the output file names')


def _telescope(args):
    if args.pixel_scale:
        return Telescope(args.aperture, args.obstruction, args.pixel_scale)
    if args.focal_length and args.pixel_size:
        return Telescope.from_focal_length(args.aperture, args.obstruction, args.focal_length, args.pixel_size)
    sys.exit('error: give --pixel-scale, or both --focal-length and --pixel-size')


def _deconv_kwargs(args):
    if args.wavelengths is not None and args.bandpass is not None:
        sys.exit('error: give either --wavelengths or --bandpass, not both')
    return dict(telescope=_telescope(args), wavelengths_nm=args.wavelengths, bandpass=args.bandpass,
                n_wavelengths=args.n_wavelengths, sed=args.sed, adr=args.adr,
                zenith_deg=args.zenith_angle, dispersion_deg=args.dispersion_angle,
                pressure_hpa=args.pressure, temp_c=args.temperature,
                n_frames=args.frames, tag=args.tag, patch=args.patch, stride=args.stride, border=args.border,
                j_max=args.jmax, n_outer=args.outer, mu=args.mu, target_aperture_mm=args.target_aperture,
                signal_threshold=args.threshold, device=args.device, align=args.align, log=_log)


def _prep_kwargs(args):
    return dict(keep=args.keep, max_frames=args.max_frames, camera=args.camera, pattern=args.pattern,
                byte_order=args.byte_order, margin=args.margin, log=_log)


# ---------------------------------------------------------------------------- commands
def cmd_prep(args):
    from .prep import prepare
    prepare(args.capture, args.workdir, **_prep_kwargs(args))


def cmd_deconvolve(args):
    from .deconvolve import deconvolve
    deconvolve(args.workdir, half=args.half, **_deconv_kwargs(args))


def cmd_run(args):
    from .deconvolve import deconvolve
    from .prep import prepare
    kw = _deconv_kwargs(args)  # validate telescope flags before the long prep stage
    prepare(args.capture, args.workdir, **_prep_kwargs(args))
    deconvolve(args.workdir, half='all', **kw)
    if args.frc:
        _run_frc(args, kw)


def _run_frc(args, kw):
    from .deconvolve import deconvolve
    from .frc import compare_halves
    wd = pathlib.Path(args.workdir)
    for half in ('even', 'odd'):
        _log(f'--- {half} frames ---')
        deconvolve(wd, half=half, **kw)
    compare_halves(wd / f'mfbd{args.tag}_even.npz', wd / f'mfbd{args.tag}_odd.npz', out_dir=wd, log=_log)


def cmd_frc(args):
    from .frc import compare_halves
    wd = pathlib.Path(args.workdir)
    even, odd = wd / f'mfbd{args.tag}_even.npz', wd / f'mfbd{args.tag}_odd.npz'
    if not (even.exists() and odd.exists()):
        sys.exit(f'error: {even.name} and {odd.name} not found in {wd}; run '
                 '`unlucky-imaging deconvolve ... --half even` and `--half odd` first')
    compare_halves(even, odd, out_dir=wd, key=args.key, log=_log)


def cmd_plot(args):
    from .plots import diagnostic_plots
    wd = pathlib.Path(args.workdir)
    stem = f'mfbd{args.tag}' + ('' if args.half == 'all' else f'_{args.half}')
    if not (wd / f'{stem}.npz').exists():
        sys.exit(f'error: {stem}.npz not found in {wd}')
    for p in diagnostic_plots(wd, stem, log=_log):
        _log(f'wrote {p}')


def cmd_export(args):
    from .export import export_centered
    export_centered(args.capture, args.output, size=_size(args.size) if args.size else None,
                    demosaic=args.demosaic, start=args.start, count=args.count, byte_order=args.byte_order, log=_log)


def cmd_synthetic(args):
    import numpy as np
    from .synthetic import make_video, write_ser
    tel = Telescope(args.aperture, args.obstruction, args.pixel_scale)
    video = make_video(camera=args.camera, n_frames=args.frames, size=args.size, telescope=tel,
                       r0_cm=args.r0, seed=args.seed, bands=args.bandpass, sed=args.sed,
                       zenith_deg=args.zenith_angle, dispersion_deg=args.dispersion_angle,
                       pressure_hpa=args.pressure, temp_c=args.temperature)
    out = pathlib.Path(args.output)
    write_ser(out, video)
    truth = out.with_name(out.stem + '_truth.npz')
    adr_arr = (np.asarray(video['adr_vec'], dtype=np.float64)
               if video['adr_vec'] is not None else np.zeros(2, dtype=np.float64))
    np.savez(truth, objects=video['objects'], target=video['target'], shifts=video['shifts'],
             wavelengths_nm=np.asarray(video['wavelengths_nm']),
             adr_vec=adr_arr, adr_active=np.bool_(video['adr_vec'] is not None))
    _log(f'wrote {out} ({args.frames} frames, {args.size}x{args.size}, {args.camera}) and {truth}')


# ---------------------------------------------------------------------------- parser
def build_parser():
    ap = argparse.ArgumentParser(prog='unlucky-imaging',
                                 description='Multi-frame blind deconvolution of planetary videos from amateur '
                                             'monochrome and color (Bayer) cameras. See README.md.')
    sub = ap.add_subparsers(dest='command', required=True, metavar='command')

    p = sub.add_parser('prep', help='select, align and crop frames; calibrate the noise')
    p.add_argument('capture', help='raw SER video (monochrome or undebayered color)')
    p.add_argument('-o', '--workdir', required=True, help='output directory')
    _add_prep_args(p)
    p.set_defaults(func=cmd_prep)

    p = sub.add_parser('deconvolve', help='multi-frame blind deconvolution of a prepared stack')
    p.add_argument('workdir', help='directory written by `prep`')
    p.add_argument('--half', choices=['all', 'even', 'odd'], default='all',
                   help='use all frames, or only the even/odd ones (for the FRC check)')
    _add_telescope_args(p)
    _add_deconv_args(p)
    p.set_defaults(func=cmd_deconvolve)

    p = sub.add_parser('run', help='prep + deconvolve in one go')
    p.add_argument('capture', help='raw SER video (monochrome or undebayered color)')
    p.add_argument('-o', '--workdir', required=True, help='output directory')
    p.add_argument('--frc', action='store_true',
                   help='also deconvolve the even and odd frames separately and run the FRC check (about 2x the time)')
    _add_prep_args(p)
    _add_telescope_args(p)
    _add_deconv_args(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser('frc', help='FRC resolution check between even/odd reconstructions')
    p.add_argument('workdir')
    p.add_argument('--tag', default='')
    p.add_argument('--key', choices=['object', 'target'], default='object')
    p.set_defaults(func=cmd_frc)

    p = sub.add_parser('plot', help='(re)draw the diagnostic figures of a deconvolution run')
    p.add_argument('workdir')
    p.add_argument('--tag', default='')
    p.add_argument('--half', choices=['all', 'even', 'odd'], default='all')
    p.set_defaults(func=cmd_plot)

    p = sub.add_parser('export', help='write a planet-centred, cropped SER video')
    p.add_argument('capture', help='input SER video')
    p.add_argument('output', help='output SER path')
    p.add_argument('--size', help='crop size HxW in px, e.g. 400x400 (default: fitted to the planet)')
    p.add_argument('--demosaic', choices=['ea', 'vng', 'bilinear', 'raw'], default='ea',
                   help='color cameras: OpenCV demosaicing method, or raw to keep the Bayer mosaic (default ea)')
    p.add_argument('--start', type=int, default=0, help='first frame (default 0)')
    p.add_argument('--count', type=int, help='number of frames (default: all)')
    p.add_argument('--byte-order', choices=['auto', 'header', 'little', 'big'], default='auto')
    p.set_defaults(func=cmd_export)

    p = sub.add_parser('synthetic', help='generate a synthetic test video with known truth')
    p.add_argument('output', help='output SER path (the truth is saved next to it as *_truth.npz)')
    p.add_argument('--camera', choices=['bayer', 'mono'], default='bayer')
    p.add_argument('--frames', type=int, default=200)
    p.add_argument('--size', type=int, default=128, help='frame size in px (square)')
    p.add_argument('--r0', type=float, default=10.0, help='Fried parameter at 500 nm in cm (seeing; default 10)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--aperture', type=float, default=235.0, help='mm (default 235)')
    p.add_argument('--obstruction', type=float, default=85.0, help='mm (default 85)')
    p.add_argument('--pixel-scale', type=float, default=0.1665, help='arcsec/px (default 0.1665)')
    p.add_argument('--bandpass', help='optional broadband preset or throughput CSV for polychromatic truth')
    p.add_argument('--sed', type=_sed, default='solar', help='source SED for broadband truth (default: solar)')
    p.add_argument('--zenith-angle', type=_zenith_angle, default=0.0,
                   help='zenith angle z in degrees (0 <= z < 89) for ADR (default: 0)')
    p.add_argument('--dispersion-angle', type=_dispersion_angle, default=0.0,
                   help='dispersion direction angle in degrees on detector (default: 0)')
    p.add_argument('--pressure', type=_pressure, default=1006.0,
                   help='ambient dry-air pressure in hPa for Ciddor refractivity (default: 1006)')
    p.add_argument('--temperature', type=_temperature, default=20.0,
                   help='ambient air temperature in C for Ciddor refractivity (default: 20)')
    p.set_defaults(func=cmd_synthetic)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
