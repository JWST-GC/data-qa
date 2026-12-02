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

``--peppar-version`` selects the run: ``sept`` (default), ``v3`` (``<field>/peppar_v3``) or ``nanfix``
(a rerun under ``--peppar-root``); each writes its own file name, next to its own frames.

``--restore-sky`` writes a second product, ``..._peppar_FINAL_skyrestored_residual_mean_i2d.fits``, with
peppar's own subtracted 2-D sky added back to each frame (see ``combine``); the default is unchanged.
"""
import argparse
import contextlib
import glob
import os
import re
import sys
import time

import numpy as np

_REPO = os.environ.get("DATA_QA_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, _REPO)

from data_qa import diagnostics as D                      # noqa: E402

OUT_SUFFIX = "_peppar_FINAL_residual_mean_i2d.fits"
OUT_SUFFIX_SKY = "_peppar_FINAL_skyrestored_residual_mean_i2d.fits"
PAD = 4                                                    # output pixels around a frame's footprint
OUT_SUFFIX_V3 = "_peppar3_FINAL_residual_mean_i2d.fits"
OUT_SUFFIX_SKY_V3 = "_peppar3_FINAL_skyrestored_residual_mean_i2d.fits"
V3_DIRNAME = "peppar_v3"                                   # <field>/peppar_v3/o<obs>/<FILT>/<DET>/extracted_catalogs/
_V3_RES_RE = re.compile(r"^(?P<exp>.+_cal)_o(?P<obs>\d+)_(?P<filt>F\d+[A-Z0-9]*)(?:_box\d+)?_res_FINAL\.fits$")
OUT_SUFFIX_NANFIX = "_pepparnanfix_FINAL_residual_mean_i2d.fits"
OUT_SUFFIX_SKY_NANFIX = "_pepparnanfix_FINAL_skyrestored_residual_mean_i2d.fits"
# --peppar-version -> (plain suffix, sky-restored suffix, PEPPARV card)
_VERSIONS = {"sept": (OUT_SUFFIX, OUT_SUFFIX_SKY, "sept2026"),
             "v3": (OUT_SUFFIX_V3, OUT_SUFFIX_SKY_V3, "v3.0"),
             "nanfix": (OUT_SUFFIX_NANFIX, OUT_SUFFIX_SKY_NANFIX, "nanfix")}


def v3_dir(o, filt):
    """``<field>/peppar_v3/o<obs>/<FILT>`` if it exists, else None.  PEPPAR v3.0 writes each frame's
    products under ``<DET>/extracted_catalogs/`` with the obs and filter in the file name
    (``<exp>_cal_o<obs>_<FILT>_res_FINAL.fits``; o063 F480M, from the box-size pilot, has an extra ``_box50``), unlike the September run's ``<DET>/<exp>_cal_<field>_...``."""
    root = f"{D._PEPPAR_ROOTS.get(o.field, D._PEPPAR_DEFAULT_ROOT)}/{o.field}/{V3_DIRNAME}/o{o.obs}/{filt}"
    return root if os.path.isdir(root) else None


def v3_frames(o, filt):
    """The v3 counterpart of ``D._s15_peppar``: one product dict per ``*_res_FINAL.fits`` (same keys), or a
    reason string.  The cal frame is ``<field>/<FILT>/pipeline/<exp>_cal.fits`` (``D._peppar_cal_for_cat``'s
    own search order, including the split ``<field>_o<obs>`` tree); its realigned sibling supplies the WCS."""
    pdir = v3_dir(o, filt)
    if pdir is None:
        return "no peppar_v3 directory for this filter"
    hits = sorted(glob.glob(f"{pdir}/*/extracted_catalogs/*_res_FINAL.fits"))
    if not hits:
        return "no peppar_v3 per-frame residuals (`*_res_FINAL.fits`)"
    field_dir = f"{D._PEPPAR_ROOTS.get(o.field, D._PEPPAR_DEFAULT_ROOT)}/{o.field}"
    out, orphans = [], 0
    for p in hits:
        m = _V3_RES_RE.match(os.path.basename(p))
        if m is None or m.group("obs") != o.obs or m.group("filt") != filt:
            orphans += 1
            continue
        prod = _frame_product(o, filt, field_dir, p, m.group("exp") + ".fits", "v3")
        if prod is None:
            orphans += 1
            continue
        out.append(prod)
    if orphans:
        print(f"{o.obsid} {filt}: {orphans} v3 residual(s) with no cal frame / unparsable name, left out", flush=True)
    return out or "peppar_v3 residuals found but none maps to a cal frame (no WCS)"


def _frame_product(o, filt, field_dir, res_path, calname, label):
    """The product dict of one per-frame residual (same keys as ``D._s15_peppar``), or None when no cal
    frame named ``calname`` exists in the field tree (``D._peppar_cal_for_cat``'s own search order,
    including the split ``<field>_o<obs>`` tree).  The realigned sibling of the cal frame supplies the WCS."""
    roots = [f"{field_dir}_o{o.obs}", field_dir] if os.path.isdir(f"{field_dir}_o{o.obs}") else [field_dir]
    cal = next((c for r in roots for c in (f"{r}/{filt}/pipeline/{calname}", f"{r}/images-merged/{calname}")
                if os.path.isfile(c)), None)
    if cal is None:
        return None
    aligned = D._s15_aligned_frame(cal, o.obs)
    return dict(tool="peppar", kind="frame", path=res_path, wcs_path=aligned or cal, unit_path=cal,
                wcs_aligned=aligned is not None, iteration="FINAL", tag=f"single frame, FINAL ({label})")


def rooted_dir(o, filt, root):
    """``<root>/o<obs>/<FILT>`` if it exists, else None: the layout of a rerun written outside the field
    tree (``PEPPAR_OUT_ROOT``), with the September file names under ``<DET>/``."""
    pdir = f"{root}/o{o.obs}/{filt}"
    return pdir if os.path.isdir(pdir) else None


def rooted_frames(o, filt, root):
    """``D._s15_peppar`` for a rerun under ``root``: one product dict per
    ``<root>/o<obs>/<FILT>/<DET>/<exp>_cal_<field>_res_FINAL.fits`` of this program and observation, or a
    reason string."""
    pdir = rooted_dir(o, filt, root)
    if pdir is None:
        return f"no o{o.obs}/{filt} directory under {root}"
    hits = sorted(glob.glob(f"{pdir}/*/*_res_FINAL.fits"))
    if not hits:
        return f"no per-frame residuals (`*_res_FINAL.fits`) under {pdir}"
    field_dir = f"{D._PEPPAR_ROOTS.get(o.field, D._PEPPAR_DEFAULT_ROOT)}/{o.field}"
    prefix = f"jw{int(o.program):05d}{o.obs}"
    tail = f"_{o.field}_res_FINAL.fits"
    out, orphans = [], 0
    for p in hits:
        name = os.path.basename(p)
        prod = None
        if name.startswith(prefix) and name.endswith(tail) and name[: -len(tail)].endswith("_cal"):
            prod = _frame_product(o, filt, field_dir, p, name[: -len(tail)] + ".fits", "rerun")
        if prod is None:
            orphans += 1
            continue
        out.append(prod)
    if orphans:
        print(f"{o.obsid} {filt}: {orphans} residual(s) with no cal frame / unexpected name, left out", flush=True)
    return out or f"residuals found under {pdir} but none maps to a cal frame (no WCS)"


def output_path(i2d_path, pdir, restore_sky=False, version="sept"):
    """``<pdir>/<i2d basename without '_i2d.fits'>_peppar_FINAL_residual_mean_i2d.fits`` (or, with
    ``restore_sky``, ``..._peppar_FINAL_skyrestored_residual_mean_i2d.fits``)."""
    base = os.path.basename(i2d_path)
    if base.endswith("_i2d.fits"):
        base = base[: -len("_i2d.fits")]
    else:
        base = os.path.splitext(base)[0]
    plain, sky = _VERSIONS[version][:2]
    return os.path.join(pdir, base + (sky if restore_sky else plain))


def peppar_sky(res_path):
    """The smooth 2-D sky peppar subtracted from the frame before fitting, in the frame's own
    unit (DN/s): extension 1 of the highest-iteration ``*_iter<N>_bkg.fits`` beside ``res_path``.
    ``<orig> - <bkgsub>`` equals it exactly (checked on o105 F480M NRCA5, 2026-11-18); extension 2
    is its rms.  Raises if no such file exists, so a frame never silently falls back to the
    sky-subtracted residual inside a sky-restored product."""
    import glob
    import re
    from astropy.io import fits
    stem = res_path[: -len("res_FINAL.fits")]
    cands = []
    for p in glob.glob(stem + "iter*_bkg.fits"):
        m = re.search(r"_iter(\d+)_bkg\.fits$", p)
        if m:
            cands.append((int(m.group(1)), p))
    if not cands:
        raise FileNotFoundError(f"no {stem}iter*_bkg.fits for {res_path}")
    return np.asarray(fits.getdata(max(cands)[1], 1), dtype=np.float32)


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


@contextlib.contextmanager
def september_run_only():
    """Pin data-qa's own PEPPAR lookup (``D._peppar_dir``, ``D._s15_peppar``) to the September run.

    Where data-qa prefers ``<field>/peppar_v3`` by default (``QA_PEPPAR_VERSION``, JWST-GC/data-qa#388),
    the lookup would hand a ``--peppar-version sept`` build the v3 frames and name the product for the
    September run.  ``QA_PEPPAR_VERSION=sept`` makes it read ``<field>/peppar`` as before; a data-qa
    without that switch ignores the variable.  The previous value is restored on exit.
    """
    key = "QA_PEPPAR_VERSION"
    before = os.environ.get(key)
    os.environ[key] = "sept"
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = before


def combine(o, filt, overwrite=False, log=print, restore_sky=False, version="sept", peppar_root=None):
    """Build and write the combined residual for one obs+filter; returns the output path or None.

    ``restore_sky`` adds peppar's own subtracted 2-D sky (``peppar_sky``) back to every frame before
    resampling, so the product is "frame minus modelled stars" with the sky level kept -- the same
    quantity, on the same zero point, as the jicama ``*_residual_i2d.fits`` mosaics, which are the
    cal data minus the star model and keep the sky.  The default product has the sky removed (it
    reads ~0 in empty sky where the jicama residual reads the sky level), so the two cannot be
    blinked at one stretch without it.  Written under a different name; the default product is
    never touched.

    ``version="nanfix"`` reads the rerun under ``peppar_root`` (``rooted_frames``) and writes there."""
    if (version == "nanfix") != bool(peppar_root):
        raise ValueError("peppar_root goes with version='nanfix' and only with it")
    from astropy.io import fits
    from astropy.table import Table
    from astropy.wcs import WCS
    from reproject import reproject_interp

    i2d = D._mosaic_path(o, filt)
    if not i2d:
        log(f"{o.obsid} {filt}: no released i2d mosaic, skipped")
        return None
    if version == "nanfix":
        pdir = rooted_dir(o, filt, peppar_root)
    else:
        if version == "v3":
            pdir = v3_dir(o, filt)
        else:
            with september_run_only():
                pdir = D._peppar_dir(o, filt)
    if pdir is None:
        log(f"{o.obsid} {filt}: no peppar directory, skipped")
        return None
    out = output_path(i2d, pdir, restore_sky=restore_sky, version=version)
    if os.path.exists(out) and not overwrite:
        log(f"{o.obsid} {filt}: {out} exists, skipped (use --overwrite)")
        return out
    if version == "nanfix":
        frames = rooted_frames(o, filt, peppar_root)
    else:
        if version == "v3":
            frames = v3_frames(o, filt)
        else:
            with september_run_only():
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
            data = np.asarray(m.data, dtype=np.float32)
            if restore_sky:
                sky = peppar_sky(prod["path"])
                if sky.shape != data.shape:
                    raise ValueError(f"{name}: sky {sky.shape} != residual {data.shape}")
                data = data + sky
            data = data * np.float32(m.scale)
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
    if restore_sky:
        sci["RESIDUAL"] = ("res_FINAL+bkg", "peppar bkgsub frame - PSF model + its 2-D sky")
        sci["SKYREST"] = (True, "peppar's own subtracted 2-D sky added back")
    else:
        sci["RESIDUAL"] = ("res_FINAL", "peppar bkgsub frame - PSF model")
    sci["PEPPARV"] = (_VERSIONS[version][2], "PEPPAR run these frames came from")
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
    ap.add_argument("--restore-sky", action="store_true",
                    help="add peppar's own subtracted 2-D sky back (frame minus modelled stars, sky kept: "
                         "the jicama residual's zero point); writes ..._skyrestored_residual_mean_i2d.fits")
    ap.add_argument("--peppar-version", choices=tuple(_VERSIONS), default="sept",
                    help="sept: <field>/peppar (default, unchanged); v3: <field>/peppar_v3 (PEPPAR v3.0, "
                         "<DET>/extracted_catalogs/ layout); nanfix: a rerun under --peppar-root.  v3 writes "
                         "..._peppar3_... and nanfix ..._pepparnanfix_... products")
    ap.add_argument("--peppar-root", default=None,
                    help="nanfix only: directory holding o<obs>/<FILT>/<DET>/ (the rerun's PEPPAR_OUT_ROOT)")
    a = ap.parse_args(argv)
    if (a.peppar_version == "nanfix") != bool(a.peppar_root):
        ap.error("--peppar-root goes with --peppar-version nanfix and only with it")
    o = D._obs_from_disk(a.program, a.obs)
    filters = a.filters
    if not filters:
        if a.peppar_version == "nanfix":
            root = f"{a.peppar_root}/o{o.obs}"
        else:
            root = (f"{D._PEPPAR_ROOTS.get(o.field, D._PEPPAR_DEFAULT_ROOT)}/{o.field}/"
                    f"{V3_DIRNAME if a.peppar_version == 'v3' else 'peppar'}/o{o.obs}")
        filters = sorted(d for d in os.listdir(root) if d.startswith("F") and os.path.isdir(f"{root}/{d}"))
    for f in filters:
        combine(o, f, overwrite=a.overwrite, log=lambda s: print(s, flush=True),
                restore_sky=a.restore_sky, version=a.peppar_version, peppar_root=a.peppar_root)


if __name__ == "__main__":
    main()
