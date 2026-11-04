"""Combined (reprojected, averaged) peppar residual mosaics, for diagnostics.

For one observation and filter, every peppar per-frame ``*_res_FINAL.fits`` (the FINAL iteration;
background-subtracted frame minus PSF model, a bare image in DN/s) is multiplied by its cal frame's
``PHOTMJSR`` to give MJy/sr, resampled onto the pixel grid of the released i2d mosaic, and averaged.
The result sits on the same grid as the released i2d and the jicama ``*_residual_i2d.fits`` mosaics,
so the three can be blinked or differenced directly.

Output, next to the per-detector directories, in ``<field>/peppar/o<obs>/<FILT>/``:

    <i2d basename without _i2d>_peppar_FINAL_residual_mean_i2d.fits
        SCI     mean residual [MJy/sr], float32, NaN where no frame covers the pixel
        CON     number of frames averaged at each pixel, int16
        FRAMES  one row per peppar frame: residual file, WCS file, PHOTMJSR, used / reason skipped

Choices that affect how the product reads:

* WCS: each frame uses the realigned frame of the same exposure (``destreak_o<obs>_crf`` etc. carrying
  ``RAOFFSET``; data_qa ``_s15_aligned_frame``).  The cal frame keeps the guide-star pointing WCS, up to
  0.3" (10678) or 7.9" (cloudc) off the mosaics, which would smear the average, so a frame with no
  realigned WCS is left out and listed in FRAMES with the reason.
* Units: a frame whose cal frame has no ``PHOTMJSR`` is left out (its DN/s cannot be put on the mosaic's
  scale).
* Resampling: ``reproject_interp`` (bilinear) per frame onto the part of the grid the frame covers, so a
  frame costs a few seconds, not a pass over the whole mosaic.  A NaN pixel (DO_NOT_USE) widens by about
  one pixel.
* Average: unweighted mean of the frames that cover a pixel.  No clipping, so cosmic rays and
  bad pixels that peppar did not mask stay in at 1/CON of their strength.

Nothing here modifies peppar or its outputs.  Run under SLURM (``combine_peppar_residuals.sbatch``),
not on a login node.

    python combine_peppar_residuals.py --program 10678 --obs 078 [--filters F212N F480M] [--overwrite]
"""
import argparse
import os
import sys
import time

import numpy as np

_REPO = os.environ.get("DATA_QA_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, _REPO)

from data_qa import diagnostics as D                      # noqa: E402

OUT_SUFFIX = "_peppar_FINAL_residual_mean_i2d.fits"
PAD = 4                                                    # output pixels around a frame's footprint


def output_path(i2d_path, pdir):
    """``<pdir>/<i2d basename without '_i2d.fits'>_peppar_FINAL_residual_mean_i2d.fits``."""
    base = os.path.basename(i2d_path)
    if base.endswith("_i2d.fits"):
        base = base[: -len("_i2d.fits")]
    else:
        base = os.path.splitext(base)[0]
    return os.path.join(pdir, base + OUT_SUFFIX)


_WCS_KEYS = ("WCSAXES", "CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2",
             "CDELT1", "CDELT2", "PC1_1", "PC1_2", "PC2_1", "PC2_2", "CD1_1", "CD1_2", "CD2_1", "CD2_2",
             "RADESYS", "EQUINOX", "LONPOLE", "LATPOLE")


def _wcs_header(hdr):
    """The celestial-WCS cards of the i2d header, copied verbatim (``WCS.to_header`` rounds the values
    to ~1e-13 deg, which makes the product's WCS differ from the i2d's at the last digits)."""
    from astropy.io import fits
    out = fits.Header()
    for k in _WCS_KEYS:
        if k in hdr:
            out[k] = (hdr[k], hdr.comments[k])
    return out


def frame_window(frame_wcs, frame_shape, out_wcs, out_shape, nsamp=64):
    """(y0, y1, x0, x1) of the output pixels the frame's footprint touches, padded, or None."""
    ny, nx = frame_shape
    t = np.linspace(0.0, 1.0, nsamp)
    xs = np.r_[t * (nx - 1), np.full(nsamp, nx - 1.0), (1 - t) * (nx - 1), np.zeros(nsamp)]
    ys = np.r_[np.zeros(nsamp), t * (ny - 1), np.full(nsamp, ny - 1.0), (1 - t) * (ny - 1)]
    ra, de = frame_wcs.all_pix2world(xs, ys, 0)
    ox, oy = out_wcs.all_world2pix(ra, de, 0)
    ok = np.isfinite(ox) & np.isfinite(oy)
    if not ok.any():
        return None
    x0 = max(int(np.floor(ox[ok].min())) - PAD, 0)
    x1 = min(int(np.ceil(ox[ok].max())) + PAD + 1, out_shape[1])
    y0 = max(int(np.floor(oy[ok].min())) - PAD, 0)
    y1 = min(int(np.ceil(oy[ok].max())) + PAD + 1, out_shape[0])
    if x1 <= x0 or y1 <= y0:
        return None
    return y0, y1, x0, x1


def combine(o, filt, overwrite=False, log=print):
    """Build and write the combined residual for one obs+filter; returns the output path or None."""
    from astropy.io import fits
    from astropy.table import Table
    from astropy.wcs import WCS
    from reproject import reproject_interp

    i2d = D._mosaic_path(o, filt)
    if not i2d:
        log(f"{o.obsid} {filt}: no released i2d mosaic, skipped")
        return None
    pdir = D._peppar_dir(o, filt)
    if pdir is None:
        log(f"{o.obsid} {filt}: no peppar directory, skipped")
        return None
    out = output_path(i2d, pdir)
    if os.path.exists(out) and not overwrite:
        log(f"{o.obsid} {filt}: {out} exists, skipped (use --overwrite)")
        return out
    frames = D._s15_peppar(o, filt)
    if isinstance(frames, str):
        log(f"{o.obsid} {filt}: {frames}, skipped")
        return None
    with fits.open(i2d, memmap=True) as h:
        hdr = h["SCI"].header
        out_wcs = WCS(hdr).celestial
        out_shape = h["SCI"].data.shape
        pixar = hdr.get("PIXAR_SR")
    total = np.zeros(out_shape, dtype=np.float32)
    count = np.zeros(out_shape, dtype=np.int16)
    rows = []
    t0 = time.time()
    for prod in frames:
        name = os.path.basename(prod["path"])
        row = dict(residual=name, wcs_file=os.path.basename(prod["wcs_path"]), photmjsr=np.nan,
                   used=False, note="")
        if not prod.get("wcs_aligned"):
            row["note"] = "no realigned frame (cal pointing WCS only)"
            rows.append(row)
            continue
        m = D._S15Map(prod)
        try:
            if m.unit == "DN/s":
                row["note"] = "cal frame has no PHOTMJSR"
                rows.append(row)
                continue
            row["photmjsr"] = m.scale
            win = frame_window(m.wcs, m.data.shape, out_wcs, out_shape)
            if win is None:
                row["note"] = "footprint misses the mosaic grid"
                rows.append(row)
                continue
            y0, y1, x0, x1 = win
            data = np.asarray(m.data, dtype=np.float32) * np.float32(m.scale)
            rs, _ = reproject_interp((data, m.wcs), out_wcs[y0:y1, x0:x1], shape_out=(y1 - y0, x1 - x0),
                                     order="bilinear")
        finally:
            m.close()
        good = np.isfinite(rs)
        tview, cview = total[y0:y1, x0:x1], count[y0:y1, x0:x1]
        tview[good] += rs[good].astype(np.float32)
        cview += good.astype(np.int16)
        row["used"] = True
        rows.append(row)
    n_used = sum(r["used"] for r in rows)
    log(f"{o.obsid} {filt}: {n_used}/{len(rows)} frames combined in {time.time() - t0:.0f} s")
    if n_used == 0:
        log(f"{o.obsid} {filt}: no usable frame, nothing written")
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)
    sci = _wcs_header(hdr)
    sci["BUNIT"] = ("MJy/sr", "residual x PHOTMJSR per frame")
    if pixar:
        sci["PIXAR_SR"] = pixar
    sci["NFRAMES"] = (n_used, "peppar frames averaged")
    sci["NSKIPPED"] = (len(rows) - n_used, "frames left out (see FRAMES)")
    sci["COMBINE"] = ("mean", "unweighted, no clipping")
    sci["RESAMPLE"] = ("bilinear", "reproject_interp, per frame")
    sci["RESIDUAL"] = ("res_FINAL", "peppar bkgsub frame - PSF model")
    sci["GRIDFROM"] = (os.path.basename(i2d), "released i2d defining the grid")
    con = _wcs_header(hdr)
    con["BUNIT"] = ("", "frames averaged per pixel")
    prim = fits.Header()
    prim["OBSID"] = (o.obsid, "observation")
    prim["FILTER"] = (filt, "")
    prim["COMMENT"] = "Diagnostic product; built by data-qa scripts/peppar/combine_peppar_residuals.py"
    prim["COMMENT"] = "from the peppar per-frame *_res_FINAL.fits; see the SCI header and FRAMES table."
    tab = Table(rows=rows)
    hdul = fits.HDUList([fits.PrimaryHDU(header=prim),
                         fits.ImageHDU(mean, header=sci, name="SCI"),
                         fits.ImageHDU(count, header=con, name="CON"),
                         fits.table_to_hdu(tab)])
    hdul[-1].name = "FRAMES"
    tmp = out + ".tmp"
    hdul.writeto(tmp, overwrite=True)
    os.replace(tmp, out)
    v = mean[np.isfinite(mean)]
    log(f"{o.obsid} {filt}: wrote {out}  (median {np.median(v):.3g}, 1.4826*MAD "
        f"{1.4826 * np.median(np.abs(v - np.median(v))):.3g} MJy/sr; max CON {int(count.max())})")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--program", required=True)
    ap.add_argument("--obs", required=True, help="observation number, e.g. 078")
    ap.add_argument("--filters", nargs="*", default=None,
                    help="default: every F* directory under the obs' peppar directory")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    o = D._obs_from_disk(a.program, a.obs)
    filters = a.filters
    if not filters:
        root = f"{D._PEPPAR_ROOTS.get(o.field, D._PEPPAR_DEFAULT_ROOT)}/{o.field}/peppar/o{o.obs}"
        filters = sorted(d for d in os.listdir(root) if d.startswith("F") and os.path.isdir(f"{root}/{d}"))
    for f in filters:
        combine(o, f, overwrite=a.overwrite, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
