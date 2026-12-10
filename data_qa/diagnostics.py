"""Progressive QA diagnostic figures, posted as replies (comments) to a per-observation
tracking issue.

Six stages, each emitted as the corresponding data product becomes available while the
cataloging pipeline runs.  Each stage returns ``(png_path, metrics)``; the metrics drive
the checkbox state in the issue body (see ``make_issues.render_body``, which reads stages
1-5; stage 6 is display-only), and the PNG is posted as an idempotent comment (one comment
per stage, keyed on a hidden marker).

    Stage 1  first i2d       one SW + one LW grayscale mosaic       "delivered", "mosaics present"
    Stage 2  CMD             LW vs SW-LW colour-magnitude + LF      "catalog vetted", "depth"
    Stage 3  calibration     JWST catalog mag vs VIRAC Ks          "photometry zeropoints"
    Stage 4  offsets         JWST-VIRAC dRA/dDec per spatial cell + NRCA-NRCB offset
    Stage 5  inter-detector  per-detector quiver + A/B overlap + overlap-star cutouts
    Stage 6  astrometry      per-star position sigma vs Vega mag (display-only)

This is a QA of RELEASEABLE PRODUCTS: every stage READS the catalog (the release merged
catalog, else the MAST-delivered per-i2d source catalog) and only bakes the crossmatch --
it does NOT re-detect sources.  Images LIVE IN THE ISSUE (posted to the GitHub CDN as
release assets on a single ``qa-assets`` bucket release, then embedded in the comment) --
NOT committed to the repo source tree.  Crossmatch / frame machinery from ``astrometry_audit``
(xcorr / load_reference).

Usage:
    python -m data_qa.diagnostics --program 5365 --obs 001 --stage 1 2 3 4          # build only
    python -m data_qa.diagnostics --program 5365 --obs 001 --stage 1 --post         # build + post
    python -m data_qa.diagnostics --program 2221 --obs 001 --sw F212N --lw F410M --post
"""
from __future__ import annotations

import argparse
import functools
import contextlib
import fnmatch
import glob
import json
import os
import re
import sys
from dataclasses import replace

import numpy as np

from . import astrometry_audit as aa
from .observations import Observation, registry

# The sanctioned, validated GC offset estimator: offset-histogram stacking with window sweep +
# contrast gate + window-edge-alias rejection (memory: dataqa-astrometry-offset-method).  A light,
# import-clean module of jwst_gc_pipeline (no jwst/crds/stpipe pulled -- verified).  Reused rather
# than re-implemented so data-qa measures offsets the same way the pipeline does.  Graceful None if
# the package is absent so the rest of data-qa still imports; callers fall back to aa.xcorr.
try:
    from jwst_gc_pipeline.photometry.astrometry_offsets import measure_offset as _pipe_measure_offset
except ImportError:
    _pipe_measure_offset = None

BASE = os.environ.get("QA_BASE", "/orange/adamginsburg/jwst")
OUTDIR = os.environ.get("QA_OUTDIR", "/tmp/data_qa_figures")

# Comment idempotency markers (one comment per stage per issue).
DIAG_MARKER = "<!-- data-qa:diag:stage{n} -->"

# Filter selection: prefer the requested filters; else nearest SW / LW.
_SW_PREF = ["F212N", "F210M", "F200W", "F187N", "F182M", "F164N", "F162M", "F150W", "F140M", "F115W"]
_LW_PREF = ["F480M", "F470N", "F466N", "F444W", "F410M", "F405N", "F360M", "F356W", "F335M",
            "F323N", "F300M", "F277W", "F250M"]

# VIRAC2 per-star PM-error floor (mas/yr): used for the offset-significance denominator when a
# field's refcache lacks e_pmRA/e_pmDE (median of the columns where they are present).
PM_ERR_FLOOR = 2.0

# A module with more than this fraction of NaN daophot centroids is an astrometry DEFECT to
# surface, not a few diverged fits to silently drop (real fields sit at ~0.01%).
_NAN_FRAC_FLAG = 0.05


# --------------------------------------------------------------------------- input provenance
# Every stage records the FULL PATH of each file it reads, so the posted comment and the metrics
# JSON both say exactly which data produced the numbers.  A stage that quietly read a stale
# generation, a different observation's catalog, or the wrong module used to be indistinguishable
# from one that read the right thing.
#
# ``_used`` is called at the point of the READ, not where a path is resolved.  Those differ: the
# catalog pickers header-peek every candidate before choosing one, ``_mosaic_path`` is called for
# filters whose panel is then skipped, and several resolvers return a path that a later existence
# check rejects.  Recording at resolve time would list files the analysis never opened, which is
# the failure this exists to prevent.
_INPUTS = []


@contextlib.contextmanager
def _recording_inputs():
    """Collect the files read inside the block, as a list of ``(role, absolute path)`` in read
    order.  Restores the previous collector on exit, so a nested build cannot lose the outer
    stage's record."""
    global _INPUTS
    prev = _INPUTS
    _INPUTS = []
    try:
        yield _INPUTS
    finally:
        _INPUTS = prev


def _used(path, role):
    """Record ``path`` as a file this stage read, and return it unchanged so it can wrap the read:

        with fits.open(_used(p, "SW mosaic")) as hdul:

    Absolutised, de-duplicated, and skipped when the path is falsy or absent from disk.  Recording
    a file that was never opened would be a false provenance claim, which is worse than none."""
    if not path:
        return path
    ap = os.path.abspath(path)
    if os.path.exists(ap) and (role, ap) not in _INPUTS:
        _INPUTS.append((role, ap))
    return path


def _used_many(paths, role):
    """``_used`` over an iterable, returning the list unchanged -- for the ``vstack`` reads that
    pool hundreds of per-exposure catalogs."""
    paths = list(paths)
    for p in paths:
        _used(p, role)
    return paths


def _channel(filt):
    return "SW" if int(filt[1:4]) <= 212 else "LW"


def _has_lw(o: "Observation"):
    """Does this obs actually carry an LW-channel filter?  Distinguishes a genuine
    single-channel obs (legitimately no colour) from a PREF-list gap (an LW mosaic exists but
    wasn't recognised) -- the two must NOT be conflated, or the latter silently PASSes with
    its LW data unexamined."""
    return any(_channel(f) == "LW" for f in getattr(o, "filters", []) if f)


def pick_filters(available, sw=None, lw=None, prefer=None):
    """Choose one SW + one LW representative filter from those available for the obs.

    ``prefer`` (optional) is the subset of filters that have a REDUCED science mosaic on disk.
    Most stages (1 mosaics, 4 frame registration, 5 inter-module, 7 MAST-vs-pipeline, 9
    PSF-vs-aper) key off the representative filter's mosaic, so a filter that has only a catalog /
    raw MAST product but no reduced mosaic must not win the pick just because it ranks higher in the
    preference order.  cloudef jw02092-o005 delivered F162M+F360M reduced but only raw MAST i2d for
    F210M/F480M; F210M/F480M outrank F162M/F360M in the preference lists, so the old pick chose the
    UNREDUCED pair and every mosaic-keyed stage blanked with 'no i2d' (issue #38).  Preferring a
    mosaic-backed filter per channel fixes stages 1/4/5/7/9; it falls back to any available filter
    when the channel has no reduced mosaic at all, preserving the prior behaviour."""
    up = {f.upper() for f in available}
    pref = {f.upper() for f in (prefer or ())} & up      # mosaic-backed AND actually available

    def choose(explicit, order):
        if explicit:
            return explicit.upper()
        # first preference-ranked filter with a reduced mosaic; else first available (unchanged)
        return (next((f for f in order if f in pref), None)
                or next((f for f in order if f in up), None))
    return choose(sw, _SW_PREF), choose(lw, _LW_PREF)


def _filters_with_mosaic(o: Observation):
    """Subset of the obs's filters that have a reduced science mosaic on disk (``_mosaic_path``).
    Feeds ``pick_filters(prefer=...)`` so the representative SW/LW filters are ones the
    mosaic-keyed stages can actually render."""
    return [f for f in o.filters if _mosaic_path(o, f)]


def _available_filters(o: Observation):
    """The obs's filters that actually have a product on disk (mosaic, or a catalog/DAO catalog
    with usable positions) -- as opposed to the program's nominal filter list from the portal.
    Restricting pick_filters to these avoids choosing a filter (e.g. F444W) that was proposed but
    whose data are not present, which would spuriously red-flag the CMD/calibration (issue #39).

    A single unreadable catalog header must not sink the whole obs's QA, so a per-filter FITS error
    is treated as 'no usable catalog for that filter' rather than propagating."""
    out = []
    for f in o.filters:
        try:
            has = bool(_mosaic_path(o, f) or _catalog_with_vega(o, f)[0] or _dao_position_catalog(o, f))
        except (OSError, ValueError):
            has = bool(_mosaic_path(o, f))     # header unreadable -> fall back to mosaic presence
        if has:
            out.append(f)
    return out


# --------------------------------------------------------------------------- product lookup
def _field_roots(o: Observation):
    """Every on-disk root that can hold THIS observation's products, most specific first.

    A QA field is normally one directory, ``<BASE>/<field>/``.  When a field's observations are
    split into per-observation REDUCTION trees the split is partial on disk, and an observation's
    products then live in BOTH: gc2211 (keflavich/jwst-gc-pipeline#469, five pointings 8-13' apart
    at five epochs) has its frames and per-observation catalogues under ``gc2211_o023`` ...
    ``gc2211_o050`` while the mosaics, the peppar catalogues and the offsets tables stayed under
    ``gc2211``.  Resolving only the base field finds the mosaics and misses the frames; resolving
    only the split tree does the reverse (JWST-GC/data-qa#119).

    So search both, split tree first.  A field with no split tree gets exactly the old behaviour --
    one root, the same glob -- so this is inert everywhere else."""
    roots = []
    split = f"{BASE}/{o.field}_o{o.obs}"
    if os.path.isdir(split):
        roots.append(split)
    roots.append(f"{BASE}/{o.field}")
    # The registry may name EITHER end of the split: `gc2211` (the base, where the
    # mosaics and offsets stayed) or `gc2211_o023` (the split tree, where the frames
    # went).  Resolving only forwards finds the frames from a base-named field and
    # misses the mosaics from a split-named one, which is the same half-answer this
    # helper exists to stop -- so the base field is a root too whenever the field is
    # itself a split name.
    base = f"{BASE}/{_base_field(o.field)}"
    if base not in roots:
        roots.append(base)
    return roots


def _field_dirs(o: Observation, *rels):
    """``rels`` expanded against every field root, PATTERN-major: each relative directory is tried
    under the split tree and then the base field before moving to the next one, so a caller's
    existing directory PRIORITY (e.g. ``<filt>/pipeline`` before ``images-merged``) is preserved."""
    return [f"{root}/{rel}" for rel in rels for root in _field_roots(o)]


def _fglob(o: Observation, relpat, **kw):
    """``glob`` one relative pattern under every field root, split tree first, deduped."""
    out, seen = [], set()
    for root in _field_roots(o):
        for hit in sorted(glob.glob(f"{root}/{relpat}", **kw)):
            if hit not in seen:
                seen.add(hit); out.append(hit)
    return out


# Where the monitor stages what it downloads.  ``mast_monitor.DEFAULT_DOWNLOAD_DIR`` is
# ``<BASE>/ops/downloads`` and astroquery then builds ``<download_dir>/mastDownload/JWST/
# <product>/`` beneath it -- one level below a field tree, so the single-level
# ``{BASE}/*/mastDownload`` wildcard every MAST glob uses cannot reach it and a tile the
# monitor fetched is invisible to every MAST-side stage (JWST-GC/data-qa#163).  A function,
# not a constant, so it follows a monkeypatched BASE.
_DEFAULT_BASE = "/orange/adamginsburg/jwst"      # the QA_BASE default, above


def _download_root():
    """The monitor's own download tree, which holds a ``mastDownload/`` of its own.

    READ OFF ``mast_monitor.DEFAULT_DOWNLOAD_DIR`` rather than restated here, so the two
    declarations cannot drift and silently reintroduce #163; it is only re-rooted onto the
    current ``BASE`` (which a test or ``QA_BASE`` can move) when it sits inside the default
    base.  ``QA_DOWNLOAD_DIR`` overrides both, for a monitor run given ``--download-dir``.
    Pinned by ``test_download_root_follows_the_monitor_declaration``."""
    env = os.environ.get("QA_DOWNLOAD_DIR")
    if env:
        return env
    from .mast_monitor import DEFAULT_DOWNLOAD_DIR as mon
    if mon.startswith(_DEFAULT_BASE + os.sep):
        return os.path.join(BASE, os.path.relpath(mon, _DEFAULT_BASE))
    return mon                                   # the monitor downloads outside the QA base


def _mast_roots(o: Observation, cross_field=True):
    """Every directory that can hold a ``mastDownload`` tree for THIS observation, most specific
    first: the field roots, then (unless ``cross_field=False``) a sibling-field wildcard, then the
    monitor's own download tree.

    The download tree is field-less -- it holds whatever the monitor fetched, for every program --
    so it is searched LAST and only ever by patterns that pin this observation's obsid or its
    ``jw<prog><obs>`` exposure prefix.  It cannot widen a match to another observation."""
    roots = list(_field_roots(o))
    if cross_field:
        roots.append(f"{BASE}/*")
    roots.append(_download_root())
    return roots


def _mosaic_path(o: Observation, filt):
    """Released science mosaic for this obs+filter, or None.  Prefers the all-detector 'merged'
    drizzle.  A genuinely single-module observation (e.g. sickle jw03958-o007, NRCB-only) names its
    mosaic '-nrcb', never '-merged', so a merged-only glob would wrongly report 'no mosaic' and
    blank stage 1 / the stage-7 pipeline panel (issue #13).

    But a single-module mosaic is accepted ONLY when the OTHER module has no mosaic for this
    obs+filter: a two-module observation that simply has not been merged yet (e.g. cloudc o002
    F212N, which has both -nrca and -nrcb over DIFFERENT sky) must NOT silently return one half as
    'the mosaic' -- that flips 'delivered' green and hides that NRCA/the merge is missing.  In that
    case return None so the deliverable reads incomplete (#13 review)."""
    if not filt:                     # obs with no filter for this channel (e.g. a single-band obs)
        return None
    # not-yet-released fields (e.g. gc2211) land mosaics in images-merged; a split field
    # (<field>_o<obs>) keeps its frames in its own tree and its mosaics in the base one.
    dir_pats = _field_dirs(o, f"{filt}/pipeline", "*/pipeline", "images-merged")

    def find(tag):
        stem = f"{o.obsid}_t001_nircam_clear-{filt.lower()}-{tag}_i2d.fits"
        for d in dir_pats:
            hits = sorted(glob.glob(f"{d}/{stem}"))
            if hits:
                return hits[-1]
        return None

    merged = find("merged")
    if merged:
        return merged
    nrcb, nrca = find("nrcb"), find("nrca")
    present = [p for p in (nrcb, nrca) if p]
    if len(present) == 1:                     # only one module has a mosaic for THIS filter
        # OBSERVATION-level completeness: a lone nrcX is a genuine single-module deliverable only if
        # the OBSERVATION is single-module.  If a SIBLING filter of the same obsid has a merged
        # mosaic or both modules, the obs has two modules and this filter is a half-delivered filter
        # (e.g. cloudef jw02092-o002 F360M has only NRCA while F162M/F210M/F480M have both + merged)
        # -- return None so it reads incomplete rather than flipping 'delivered' green (#13 review).
        if _obs_is_two_module(o, dir_pats):
            return None
        return present[0]
    return None                               # both modules but no merged -> incomplete, not half


def _obs_is_two_module(o: Observation, dir_pats):
    """True if ANY filter of this obsid has a merged mosaic or BOTH NRCA and NRCB mosaics on disk --
    evidence the observation is two-module, so a lone single-module mosaic for some other filter is
    an incomplete half, not a single-module deliverable."""
    a_filts, b_filts = set(), set()
    for d in dir_pats:
        for p in glob.glob(f"{d}/{o.obsid}_t001_nircam_clear-*_i2d.fits"):
            m = re.search(r"clear-(f\d{3}[wnm])-(merged|nrca|nrcb)_i2d\.fits$", os.path.basename(p).lower())
            if not m:
                continue
            filt, tag = m.group(1), m.group(2)
            if tag == "merged":
                return True
            (a_filts if tag == "nrca" else b_filts).add(filt)
    return bool(a_filts & b_filts)            # some filter has BOTH modules


def _mosaic_module(path):
    """'NRCA' / 'NRCB' if ``path`` is a single-module mosaic, else '' (merged / all-detector).  Used
    to tag the stage-1 title + metrics so a single-module panel is never mistaken for the full obs."""
    low = os.path.basename(path or "").lower()
    if "-nrca_i2d" in low:
        return "NRCA"
    if "-nrcb_i2d" in low:
        return "NRCB"
    return ""


_MLEVEL_RE = re.compile(r"_m([1-8])(?:_|\b)", re.I)


def _catalog_priority(basename):
    """Rising-priority rank of a catalog by pipeline stage (higher = preferred):
    MAST-shipped defaults (lowest) < m1 < m2 < ... < m8.  Returns (tier, kind_label)."""
    low = basename.lower()
    if "m8_dedup" in low:
        return 8, "m8_dedup"
    m = _MLEVEL_RE.search(low)
    if m:
        return int(m.group(1)), f"m{m.group(1)}"
    # raw MAST products (pipeline source catalogs) sit below every m-stage merge
    if low.endswith("_cat.fits") or "source_catalog" in low or "_segm" in low:
        return 0, "mast"
    return 0, "merged"       # un-tagged field merge: lowest tier, size breaks the tie


_OBS_TOK_RE = re.compile(r"_o(\d{3})\b")
_DATED_RE = re.compile(r"_(20\d{6})\b")          # _YYYYMMDD snapshot stamp


def _catalog_candidates(o: Observation):
    """Catalogs for THIS OBSERVATION, each tagged (path, kind, tier, mtime).  A field dir holds
    catalogs for every obs in the field, so we must NOT hand another observation's catalog to
    this obs's QA (that posts byte-identical, wrongly-green figures on multi-obs fields like
    gc2211 / cloudef).  Rules:
      * if any catalog is tokened for THIS obs (``_o<obs>``) -> use only those;
      * else drop catalogs tokened for a DIFFERENT obs (keep only field-level / untokened);
      * always drop ``_YYYYMMDD`` dated snapshots when a non-dated catalog remains (a later
        dedup pass makes the live catalog SMALLER, so size-based tie-breaks would otherwise
        prefer a stale pre-dedup snapshot -- a provenance violation).
    A catalogue sitting in this observation's SPLIT tree (``<field>_o<obs>/catalogs/``) is this
    observation's by location, whether or not its filename carries the token, so it counts as
    tokened here.  That matters: gc2211's per-observation merged catalogues moved into the split
    trees and the pooled five-pointing catalogue stayed behind, so without this every one of the
    five observations reads the pooled catalogue and they all report the same stage 2/3/4 numbers
    (JWST-GC/data-qa#94, #119).

    Skips residual/model/region sidecars."""
    cand = []
    for p in _fglob(o, "catalogs/*.fits"):
        low = os.path.basename(p).lower()
        if any(s in low for s in ("_residual", "_model", "_reproject", "region")):
            continue
        try:
            mtime = os.path.getmtime(p)
        except OSError:
            mtime = 0.0
        tier, kind = _catalog_priority(low)
        insplit = os.path.dirname(os.path.dirname(p)).endswith(f"_o{o.obs}")
        cand.append((p, kind, tier, mtime, low, insplit))
    this = [c for c in cand
            if c[5] or ((m := _OBS_TOK_RE.search(c[4])) and m.group(1) == o.obs)]
    if this:
        cand = this
    else:
        cand = [c for c in cand if not _OBS_TOK_RE.search(c[4])]     # drop other-obs catalogs
    nondated = [c for c in cand if not _DATED_RE.search(c[4])]
    if nondated:
        cand = nondated
    return [(p, kind, tier, mtime) for (p, kind, tier, mtime, _low, _sp) in cand]


def _catalog_for(o: Observation, sw, lw):
    """Catalog that contains VEGA mags for both requested filters, chosen by RISING pipeline
    priority (MAST default < m1 < ... < m8), size breaking ties within a tier.  A cheap
    FITS-header probe (TTYPE/NAXIS2) avoids reading catalog data.
    Returns (path, kind, sw_col, lw_col) or (None,...)."""
    from astropy.io import fits
    best = (None, None, None, None, (-1.0, -1.0))
    for p, kind, tier, mtime in _catalog_candidates(o):
        try:
            hdr = fits.getheader(p, ext=1)             # header only -- cheap, no data read
        except (OSError, IndexError):
            continue
        ncol = hdr.get("TFIELDS", 0)
        low = {str(hdr.get(f"TTYPE{i}", "")).lower(): hdr[f"TTYPE{i}"]
               for i in range(1, ncol + 1) if hdr.get(f"TTYPE{i}")}
        csw = next((low[k] for k in (f"mag_vega_{sw.lower()}", f"mag_{sw.lower()}",
                                     f"mag_ab_{sw.lower()}") if k in low), None)
        clw = None if lw is None else next(
            (low[k] for k in (f"mag_vega_{lw.lower()}", f"mag_{lw.lower()}",
                              f"mag_ab_{lw.lower()}") if k in low), None)
        # single-filter obs (lw is None) needs only the SW column
        if not csw or (lw is not None and not clw):
            continue
        rank = (tier, mtime)                       # highest tier, then NEWEST (not largest: dedup shrinks)
        if rank > best[-1]:
            best = (p, kind, csw, clw, rank)
    return best[:4]


def _catalog_with_vega(o: Observation, filt):
    """Highest-priority catalog carrying ``mag_vega_<filt>`` (+ its skycoord col), or
    (None, None, None).  Used to Vega-calibrate the per-exposure instrumental mags."""
    from astropy.io import fits
    want_mag = f"mag_vega_{filt.lower()}"
    want_sc = f"skycoord_{filt.lower()}"
    best = (None, None, None, (-1.0, -1.0))
    for p, kind, tier, mtime in _catalog_candidates(o):
        try:
            hdr = fits.getheader(p, ext=1)
        except (OSError, IndexError):
            continue
        ncol = hdr.get("TFIELDS", 0)
        low = {str(hdr.get(f"TTYPE{i}", "")).lower() for i in range(1, ncol + 1)}
        # skycoord mixin serializes as "<name>.ra"/".dec" in TTYPE
        rank = (tier, mtime)                       # highest tier, then newest (skip stale snapshots)
        if want_mag in low and f"{want_sc}.ra" in low and rank > best[-1]:
            best = (p, want_mag, want_sc, rank)
    return best[:3]


def _vega_zeropoint(o: Observation, filt, sc, instr):
    """Robust instrumental->Vega zeropoint ZP (vega = instr + ZP) for one filter, from matching
    the pooled per-exposure detections to the merged catalog's ``mag_vega_<filt>``.  Uses the
    bright 40% (where the instrumental mag is well-measured) for the median.  Returns ZP or
    None when there is no Vega catalog / too few matches."""
    import astropy.units as u
    from astropy.table import Table
    cat, magcol, sccol = _catalog_with_vega(o, filt)
    if not cat:
        return None
    m = Table.read(_used(cat, f"Vega zeropoint catalogue ({filt})"))
    if sccol not in m.colnames or magcol not in m.colnames:
        return None
    vg = np.asarray(m[magcol], float)
    # DROP catalogue rows with a NaN sky position before matching: match_to_catalog_sky builds a
    # kd-tree of the catalogue and raises "Catalog coordinates cannot contain NaN entries" on any
    # NaN (quintuplet o003, sickle o007 carry NaN skycoord_<filt> rows).  Filter coords AND the
    # vega mag together so the indices stay aligned.
    csc = m[sccol]
    cfin = np.isfinite(csc.ra.deg) & np.isfinite(csc.dec.deg) & np.isfinite(vg)
    if int(cfin.sum()) < 50:
        return None
    csc, vg = csc[cfin], vg[cfin]
    idx, sep, _ = sc.match_to_catalog_sky(csc)
    good = (sep < 0.05 * u.arcsec) & np.isfinite(instr) & np.isfinite(vg[idx])
    if good.sum() < 50:
        return None
    ii = instr[good]
    zz = vg[idx][good] - ii
    bright = ii <= np.percentile(ii, 40)     # bright end: cleanest instrumental mags
    return float(np.median(zz[bright])) if bright.sum() >= 20 else float(np.median(zz))


def _apply_vega_zp(instr_mag, zp):
    """Add the instrumental->Vega zeropoint to an instrumental magnitude array (``vega = instr + ZP``,
    per ``_vega_zeropoint``); return it unchanged when ``zp`` is None (no Vega catalogue).  Factored
    out so the stage-7 depth-histogram calibration is unit-testable -- without it the histogram would
    silently fall back to raw instrumental mags (tens of mag negative) under a 'Vega' axis label."""
    return instr_mag + zp if zp is not None else instr_mag


def _mast_source_catalog(o: Observation, filt):
    """MAST-delivered L3 source catalog for one filter (single-band), or None.  Two homes, in
    priority order:
      1. next to a locally-reduced i2d: ``<obsid>_t001_nircam_*<filt>*_cat.fits`` under the field's
         ``<filt>/pipeline`` / ``images-merged`` dirs;
      2. the STScI archive delivery under ``mastDownload/JWST/<product-dir>/..._cat.ecsv`` (or
         ``.fits``, or ``MAST_FITS/``).  This is where the pupil-filter deliveries live -- F162M
         ships as ``f150w2-f162m`` -- and it is the ONLY catalog for a field whose merged/DAO
         products are absent (e.g. cloud E/F o002), so it must be searched or stage 4 red-flags an
         obs that IS catalogued.  Any tile token (t001/t002); per-detector / segmentation files
         excluded."""
    fl = filt.lower()
    _bad = ("nrca", "nrcb", "destreak", "segm")
    for d in _field_dirs(o, f"{filt}/pipeline", "*/pipeline", "images-merged"):
        hits = [p for p in glob.glob(f"{d}/{o.obsid}_t*_nircam_*{fl}*_cat.fits")
                if not any(t in os.path.basename(p).lower() for t in _bad)]
        if hits:
            return sorted(hits)[-1]
    # MAST archive delivery.  TARGETED patterns (one product-dir deep -- NOT a recursive ``**`` walk
    # of the enormous mastDownload tree, which made stage 4 hang).  Prefer .ecsv (the L3 default).
    for ext in ("ecsv", "fits"):
        for pat in [q for root in _mast_roots(o, cross_field=False)
                    for q in (f"{root}/mastDownload/JWST/{o.obsid}_t*_nircam_*{fl}*/"
                              f"{o.obsid}_t*_nircam_*{fl}*_cat.{ext}",
                              f"{root}/MAST_FITS/{o.obsid}_t*_nircam_*{fl}*_cat.{ext}")]:
            hits = [p for p in glob.glob(pat)
                    if not any(t in os.path.basename(p).lower() for t in _bad)]
            if hits:
                return sorted(hits)[-1]
    # Nothing local: DOWNLOAD it rather than let the caller red-flag a catalogued obs (guarded;
    # no-ops for every current field, whose catalogues are already on disk above).
    return _download_mast_l3_catalog(o, filt)


def _jwst_sources(o: Observation, filt, position_valid=False):
    """JWST source positions + magnitude for one filter, READ FROM THE CATALOG -- never
    re-detected.  This is a QA of releaseable products: show what the catalog contains, don't
    bake our own detection.  Priority: the RELEASE merged catalog (mag_vega_<filt> +
    skycoord_<filt>); else the MAST-delivered per-i2d source catalog (sky_centroid +
    aper abmag).  Returns (SkyCoord, mag, source_label) or (None, None, None) -> caller red-flags.
    The only thing baked downstream is the crossmatch (to VIRAC / across filters).

    ``position_valid`` additionally drops rows whose ``skycoord_<filt>`` is not that row's own
    measured position (see ``_position_valid``).  Callers that need POSITIONS pass True; the
    photometric stages leave it False, because a row's flux is its own even when the cross-filter
    position match was loose."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    # 1) release merged catalog
    cat, magcol, sccol = _catalog_with_vega(o, filt)
    if cat:
        m = Table.read(_used(cat, f"JWST catalogue, release merged ({filt})"))
        if sccol in m.colnames and magcol in m.colnames:
            sc = m[sccol]
            mag = np.asarray(m[magcol], float)
            g = np.isfinite(sc.ra.deg) & np.isfinite(sc.dec.deg) & np.isfinite(mag)
            note = None
            if position_valid:
                g, note = _position_valid(m, filt, g)
            if g.sum() >= 30:
                lbl = f"release:{os.path.basename(cat)}"
                return sc[g], mag[g], (f"{lbl} [{note}]" if note else lbl)
    # 2) MAST-delivered per-i2d source catalog
    mp = _mast_source_catalog(o, filt)
    if mp:
        m = Table.read(_used(mp, f"JWST catalogue, MAST per-i2d ({filt})"))
        magc = next((c for c in ("aper_total_abmag", "aper50_abmag", "aper70_abmag",
                                 "aper30_abmag") if c in m.colnames), None)
        if "sky_centroid" in m.colnames and magc:
            sc = m["sky_centroid"]
            mag = np.asarray(m[magc], float)
            g = np.isfinite(sc.ra.deg) & np.isfinite(sc.dec.deg) & np.isfinite(mag)
            if g.sum() >= 30:
                return sc[g], mag[g], f"MAST:{os.path.basename(mp)}"
        else:
            # sky_centroid stored as split float columns rather than a mixin; find the actual
            # (case-preserving) column names, and require a magnitude -- an all-NaN mag would
            # blank the CMD / fail stage 3 instead of cleanly red-flagging.
            low = {c.lower(): c for c in m.colnames}
            if "sky_centroid.ra" in low and "sky_centroid.dec" in low and magc:
                ra = np.asarray(m[low["sky_centroid.ra"]], float)
                dec = np.asarray(m[low["sky_centroid.dec"]], float)
                mag = np.asarray(m[magc], float)
                g = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(mag)
                if g.sum() >= 30:
                    return SkyCoord(ra[g] * u.deg, dec[g] * u.deg), mag[g], f"MAST:{os.path.basename(mp)}"
    return None, None, None


def _dao_position_catalog(o: Observation, filt):
    """Per-filter RELEASE DAO catalog (positions only, no calibrated magnitude), obs-scoped, as a
    LAST-RESORT position source for the stage-4 offset.  A field that has been DETECTED but not
    yet merged/calibrated (gc2211 o046: per-filter ``f200w_..._dao_basic_o046_vetted.fits`` exist,
    but no merged photometry table and no MAST ``_cat.fits``) still has real positions, so the
    offset the reader cares about stays measurable and the obs need not be red-flagged.  Prefers the
    vetted science catalog at the highest pipeline stage; excludes carta/seed helper files."""
    pats = [p for p in _fglob(o, f"catalogs/{filt.lower()}_*dao_basic*_o{o.obs}_vetted.fits")
            if "carta" not in p and "seed" not in p]
    if not pats:
        return None

    def _mtime(p):
        try:
            return os.path.getmtime(p)
        except OSError:                       # racing deletion / stale glob entry -> deprioritise
            return 0.0
    return max(pats, key=lambda p: (_catalog_priority(os.path.basename(p))[0], _mtime(p)))


# Treasury per-filter DAO merges (jicama), written BEFORE the cross-band merge / photometric
# calibration: ``<filt>_merged_o<obs>_indivexp_merged_m<N>_dao_basic.fits``.  They carry a generic
# ``skycoord`` + instrumental ``flux`` (no ``skycoord_<filt>`` / ``mag_vega_<filt>`` column), so the
# merged-catalogue resolvers (_catalog_for / _catalog_with_vega / _interfilter_residuals) skip them.
# Stage 8 needs POSITIONS only, and two such per-filter catalogues of the same obs share the frames,
# offsets table, DVA correction and VIRAC registration -- exactly the inter-filter distortion
# reference -- so cross-matching them measures the residual without waiting on the cross-band merge.
_JICAMA_PERFILTER_RE = re.compile(r"^(f\d{3}[wnm])_merged_", re.I)
# The shared _OBS_TOK_RE ("_o(\d{3})\b") does NOT match the treasury token "_o041_indivexp": \b
# needs a word/non-word transition, and both "1" and "_" are word characters, so it fires only when
# the token precedes a "." or "-".  Use an explicit non-digit lookahead here so the per-filter merges
# are obs-scoped correctly.  (The shared regex has the same blind spot for treasury names; scoping it
# there today falls back to the split-tree location test, so this is a local fix, not that one's.)
_OBS_TOK_JICAMA_RE = re.compile(r"_o(\d{3})(?!\d)")


def _jicama_obs_scoped(low, p, o):
    """True when catalogue ``p`` (basename ``low``) belongs to THIS observation: located in the obs
    split tree, or carrying this obs's ``_o<obs>`` token."""
    if os.path.dirname(os.path.dirname(p)).endswith(f"_o{o.obs}"):
        return True
    m = _OBS_TOK_JICAMA_RE.search(low)
    return bool(m and m.group(1) == o.obs)


def _jicama_perfilter_catalog(o: Observation, filt):
    """Highest-priority per-filter jicama DAO merge for ``filt`` of THIS obs (positions + instrumental
    flux, no calibrated magnitude), or None.  Prefers the both-module ``merged`` product at the highest
    m-stage, newest within a tier; excludes per-module (nrca/nrcb) and the ``_vetted`` / ``_i2dseed`` /
    ``_consensus`` sidecars."""
    fl = filt.lower()
    cand = []
    for p in _fglob(o, f"catalogs/{fl}_merged_*indivexp_merged_m*_dao_basic.fits"):
        low = os.path.basename(p).lower()
        if any(s in low for s in ("_vetted", "_i2dseed", "_consensus", "nrca", "nrcb")):
            continue
        if not _jicama_obs_scoped(low, p, o):
            continue                              # a different obs's catalogue -> never use it here
        try:
            mtime = os.path.getmtime(p)
        except OSError:
            mtime = 0.0
        cand.append((p, _catalog_priority(low)[0], mtime))
    if not cand:
        return None
    return max(cand, key=lambda c: (c[1], c[2]))[0]


def _jicama_perfilter_filters(o: Observation):
    """Filters (upper-case) of THIS obs that have a per-filter jicama DAO merge on disk."""
    out = set()
    for p in _fglob(o, "catalogs/f*_merged_*indivexp_merged_m*_dao_basic.fits"):
        low = os.path.basename(p).lower()
        if any(s in low for s in ("_vetted", "_i2dseed", "_consensus", "nrca", "nrcb")):
            continue
        if not _jicama_obs_scoped(low, p, o):
            continue
        fm = _JICAMA_PERFILTER_RE.match(low)
        if fm:
            out.add(fm.group(1).upper())
    return sorted(out)


def _jicama_positions(o: Observation, filt):
    """(SkyCoord, S/N) from the per-filter jicama DAO merge for one filter -- finite positions only,
    S/N = ``flux`` / ``flux_err`` where both columns exist (else None).  Returns (None, None) when the
    catalogue is absent or under 200 usable rows."""
    from astropy.table import Table
    p = _jicama_perfilter_catalog(o, filt)
    if not p:
        return None, None
    t = Table.read(_used(p, f"per-filter jicama catalogue ({filt})"))
    if "skycoord" not in t.colnames:
        return None, None
    sc = t["skycoord"]
    g = np.isfinite(sc.ra.deg) & np.isfinite(sc.dec.deg)
    if int(g.sum()) < 200:
        return None, None
    sn = None
    if "flux" in t.colnames and "flux_err" in t.colnames:
        with np.errstate(invalid="ignore", divide="ignore"):
            sn = np.asarray(t["flux"], float) / np.asarray(t["flux_err"], float)
        sn = sn[g]
    return sc[g], sn


# A merged catalog's ``skycoord_<filt>`` is only that ROW's own position when the cross-filter
# match was tight.  jicama's merge accepts anything inside max_offset=0.10", which at GC density
# (JWST NN spacing ~0.1-0.2") also admits the NEIGHBOUR of an undetected star, so the row carries
# a position ~one neighbour-spacing away.  Measured on brick 2221-o001 F212N: rows with
# sep_f212n in 0.05-0.10" are 43% of the second lobe in the JWST-VIRAC offset cloud and only 2%
# of its core, at the SAME magnitude and the SAME saturated fraction, which makes it a match-quality
# effect.  Cutting at 0.05" (~1.6 SW pix) leaves an offset that is flat with magnitude (-0.6 to
# +0.2 mas from Vega 8 to 18.5) and moves the cloud's median from -11.2 to -0.9 mas.  Astrometry
# therefore uses a TIGHTER radius than the merge's photometric tolerance.
# See JWST-GC/data-qa#1.
POSITION_VALID_SEP_ARCSEC = 0.05


def _position_valid(tbl, filt, finite):
    """Rows of ``tbl`` whose ``skycoord_<filt>`` is that row's own measured position.

    Requires ``sep_<filt>`` within POSITION_VALID_SEP_ARCSEC.  Returns ``finite`` unchanged when
    the catalog has no ``sep_<filt>`` column (a MAST or per-filter DAO catalog, where the position
    is the detection's own by construction), so this never silently empties a valid source."""
    import astropy.units as u
    col = f"sep_{filt.lower()}"
    if col not in tbl.colnames:
        return finite, None
    sep = tbl[col]
    # merge_catalogs writes sep_<filt> as a Quantity/Column in DEGREES.  A bare Column still has
    # a .to() method, so dispatch on the UNIT, not on hasattr, and assume degrees when absent.
    unit = getattr(sep, "unit", None)
    sep = (u.Quantity(np.asarray(sep, float), unit).to(u.arcsec).value if unit is not None
           else np.asarray(sep, float) * 3600.0)
    ok = finite & np.isfinite(sep) & (sep <= POSITION_VALID_SEP_ARCSEC)
    # never turn a measurable field into a red flag: if the cut leaves too little, keep the
    # uncut selection and say so, rather than reporting "offset unmeasurable".
    if ok.sum() < 30:
        return finite, "sep-cut-skipped(too-few)"
    return ok, f"sep<={POSITION_VALID_SEP_ARCSEC}\""


def _jwst_positions(o: Observation, filt):
    """Positions (+source label) for the stage-4 offset ONLY (stage 4 needs no magnitude).
    Prefers a catalog WITH photometry (``_jwst_sources``: release merged -> MAST); falls back to a
    per-filter release DAO catalog (positions only) so a detected-but-not-yet-merged obs still gets
    a real offset measurement.  Applies the positional-validity cut above: stage 4 measures where
    the frame sits, and a row holding a neighbour's position carries no evidence about that.
    Returns (SkyCoord, label) or (None, None)."""
    from astropy.table import Table
    sc, _mag, src = _jwst_sources(o, filt, position_valid=True)
    if sc is not None:
        return sc, src
    dp = _dao_position_catalog(o, filt)
    if dp:
        m = Table.read(_used(dp, f"JWST positions, per-filter DAO ({filt})"))
        if "skycoord" in m.colnames:
            sc = _finite_sc(m["skycoord"])
            if len(sc) >= 30:
                return sc, f"release-dao(positions):{os.path.basename(dp)}"
    return None, None


def _stage4_jicama_positions(o: Observation, sw):
    """Positions for the jicama version of the stage-4 figure: (SkyCoord, label, None), or
    (None, None, reason) when there is none for THIS observation.

    The figure posts per-observation numbers, so the catalogue must be this observation's own.
    ``_catalog_candidates`` falls back to the untokened field-level catalogue when no catalogue
    carries this obs's ``_o<obs>`` token, and on a multi-obs field that file is shared by every
    observation (cloudef o002/o005 both resolve to one ``..._resbgsub_m8.fits``).  Such a
    catalogue is refused before it is read.  Only a RELEASE source qualifies: ``_jwst_positions``
    falls back to the MAST catalogue when no release catalogue exists, which would only duplicate
    the primary figure.  The per-filter DAO fallback (``release-dao(positions):``) is globbed on
    this obs's token, so it is obs-scoped by construction."""
    cat = _catalog_with_vega(o, sw)[0]
    if cat and not _jicama_obs_scoped(os.path.basename(cat).lower(), cat, o):
        return None, None, (f"the jicama release catalogue ({os.path.basename(cat)}) is the "
                            f"field-level one, shared by every observation of the field")
    sc, src = _jwst_positions(o, sw)
    if sc is None or not str(src).startswith("release"):
        return None, None, None
    return sc, src, None


def _crossmatch_cmd_arrays(o: Observation, sw, lw):
    """Build CMD (color, mag) by crossmatching the two SINGLE-BAND source catalogs -- MAST
    per-i2d, or per-filter RELEASE catalogs -- when no single MERGED catalog carries both bands.
    The color is the only baking allowed.  Uses a MUTUAL nearest match at a tight radius (so no
    LW source is reused by many SW sources -> the CMD width is the catalog's, not the crossmatch's)
    and REFUSES to mix magnitude systems (release=Vega, MAST=AB).  Returns
    (color, mag, n, label, magsys) or None."""
    import astropy.units as u
    if not lw:
        return None
    sc_sw, m_sw, lab_sw = _jwst_sources(o, sw)
    sc_lw, m_lw, lab_lw = _jwst_sources(o, lw)
    if sc_sw is None or sc_lw is None:
        return None
    sys_sw = "Vega" if str(lab_sw).startswith("release") else "AB"
    sys_lw = "Vega" if str(lab_lw).startswith("release") else "AB"
    if sys_sw != sys_lw:
        return None                      # never plot a Vega-minus-AB colour
    i_swlw, sep1, _ = sc_sw.match_to_catalog_sky(sc_lw)
    i_lwsw, _, _ = sc_lw.match_to_catalog_sky(sc_sw)
    mutual = (sep1 < 0.05 * u.arcsec) & (i_lwsw[i_swlw] == np.arange(len(sc_sw)))
    if mutual.sum() < 100:
        return None
    color = m_sw[mutual] - m_lw[i_swlw[mutual]]
    mag = m_lw[i_swlw[mutual]]
    kind = "MAST" if sys_sw == "AB" else "release"
    return color, mag, int(mutual.sum()), f"{kind} positional crossmatch", sys_sw


def _refcat_path(o: Observation):
    """VIRAC2-Gaia refcat for the absolute-frame (position-only) check, OBS-SCOPED.  A field can
    carry both an untokened full-field refcat (``..._epoch2023.71.fits``) and per-obs subsets
    (``..._epoch2023.71_o028.fits``) that cover only ONE observation's footprint.  A plain
    ``sorted(...)[-1]`` picks the lexically-last file, which for gc2211-o023 handed back o028's
    refcat -- a DISJOINT patch of sky (measured min separation 281") -> 0 JWST-VIRAC matches -> a
    false "frame grossly offset" red flag (issues #7/#8/#28).  Prefer this obs's own tokened refcat;
    else the untokened full-field refcat; NEVER a different obs's tokened refcat (wrong footprint).

    NOTE (epoch-blindness): when several EPOCHS coexist this still takes the lexically-newest, not
    the one nearest the observation.  Only ngc6334 has multiple epochs today so nothing moves, but
    the rule is epoch-blind and should be revisited if per-epoch refcats proliferate.  Related:
    the untokened gc2211 refcat carries no pmRA/pmDE, so aa.load_reference does no PM propagation
    and _obs_epoch has no effect on the reference here (the ~128 mas offset is flat in dt anyway)."""
    # Roots in order (split tree first): a refcat inside <field>_o<obs>/catalogs/ belongs to THIS
    # observation by location even when its filename carries no token, so it wins outright.
    for root in _field_roots(o):
        hits = sorted(glob.glob(f"{root}/catalogs/gaia_virac2_refcat_epoch*.fits"))
        if not hits:
            continue
        tok = [h for h in hits
               if (m := _OBS_TOK_RE.search(os.path.basename(h))) and m.group(1) == o.obs]
        if tok:
            return sorted(tok)[-1]
        unt = [h for h in hits if not _OBS_TOK_RE.search(os.path.basename(h))]
        if unt:
            return sorted(unt)[-1]
    return None                                  # only other-obs tokened refcats exist -> refuse


def _obs_epoch(o: Observation, mosaic_path):
    """Observation epoch (jyear) for PM-propagating the VIRAC reference.  Prefer the mosaic
    DATE-OBS, but fall back to the epoch baked into the refcat filename
    (gaia_virac2_refcat_epoch<YYYY.dd>.fits) so the catalog-based stages don't hard-depend on a
    mosaic being on disk."""
    if mosaic_path:
        ep = aa.epoch_of(mosaic_path)
        if ep:
            return ep
    rp = _refcat_path(o)
    if rp:
        m = re.search(r"epoch(\d{4}\.\d+)", os.path.basename(rp))
        if m:
            return float(m.group(1))
    return None


_FIELD_OBS_SUFFIX = re.compile(r"_o\d+$")


def _base_field(field):
    """The region field for a per-observation split key: ``gc2211_o023`` -> ``gc2211``.  When the
    pipeline splits a region into per-obs reduction fields (pipeline #469), shared obs-independent
    reference products stay under the base field; returns ``field`` unchanged when there is no
    ``_o<obs>`` suffix."""
    return _FIELD_OBS_SUFFIX.sub("", field)


def _viraccache_path(o: Observation):
    """Raw VIRAC2 cache (has a real Ksmag column) for the photometric-calibration check.
    The gaia_virac2 refcat carries only a blended 'refmag', unusable for a Ks zeropoint.  VIRAC Ks
    is a dense, obs-independent reference, so a per-obs split field (gc2211_o023) may fall back to
    its base field's cache (gc2211) -- unlike the position refcat, whose footprint IS obs-specific."""
    hits = _fglob(o, "astrometry_diag/refcache/virac2.fits")
    return hits[0] if hits else None


_DAO_OBS_RE = re.compile(r"_o(\d{3})_")     # per-exposure token is underscore-bounded: _o023_visit


def _daophot_glob(o: Observation, filt, det="*", rollcorr=False):
    """Obs-scoped per-exposure daophot cats for filt (+ detector).  Fields name these either
    untokened (brick: ``f212n_nrca1_visit*``) or per-obs (gc2211: ``f200w_nrca1_o023_visit*``,
    with an older untokened generation possibly alongside).  Never hand one observation's
    per-exposure cats to another's QA (stage 5 / 6 / significance):
      * prefer THIS obs's tokened files;
      * if a per-obs generation exists but not for this obs -> return [] (don't fall back to a
        different obs or a stale untokened generation);
      * else use the untokened files (single-obs-per-field layout)."""
    if rollcorr:
        corr = _rollcorr_set(o, filt)
        if corr is not None:
            return [c for c in corr if fnmatch.fnmatch(os.path.basename(c), f"{filt.lower()}_{det}_*")]
    return _daophot_glob_in(o, f"{filt}/{filt.lower()}_{det}")


# Per-program default roll-correction set (JWST-GC/data-qa#346), so scheduled refreshes and
# manual runs measure stage 5 on the same catalogues.  Programs not listed stay uncorrected.
_ROLLCORR_DEFAULT_TAG = {10678: "v1_dataqa346_perframe"}


def _rollcorr_tag(o: Observation = None):
    """The ``<field>/catalogs_rollcorr/<tag>/`` set of per-exposure cats carrying the per-visit
    roll correction (JWST-GC/data-qa#346), or None for uncorrected cats.  ``QA_ROLLCORR_TAG``
    overrides the per-program default; ``QA_ROLLCORR_TAG=none`` forces uncorrected cats."""
    env = os.environ.get("QA_ROLLCORR_TAG")
    if env:
        return None if env.lower() == "none" else env
    if o is None:
        return None
    try:
        prog = int(o.program)
    except (TypeError, ValueError):
        return None
    return _ROLLCORR_DEFAULT_TAG.get(prog)


def _rollcorr_set(o: Observation, filt):
    """The roll-corrected per-exposure cats for (obs, filt), or None.  Roll-corrected COPIES are
    written by jwst-gc-pipeline ``catalog_roll_correction --include-perframe`` flat under
    ``<field>/catalogs_rollcorr/<tag>/``.  Decided once for the whole (obs, filt): the corrected
    set is used only when it holds every primary exposure on every detector, so a partial set
    never puts rotated NRCA positions against unrotated NRCB ones.

    When every primary catalogue was measured on a frame that already carries the roll
    (``_frames_carry_roll``), the primary set itself is returned, for any program and whether
    or not ``QA_ROLLCORR_TAG`` / the per-program default tag is set."""
    prim = _daophot_glob_in(o, f"{filt}/{filt.lower()}_*")
    if prim and _frames_carry_roll(prim):
        return prim
    tag = _rollcorr_tag(o)
    if not tag:
        return None
    corr = _daophot_glob_in(o, f"catalogs_rollcorr/{tag}/{filt.lower()}_*")
    have = {os.path.basename(c) for c in corr}
    if prim and all(os.path.basename(p) in have for p in prim):
        return [c for c in corr if os.path.basename(c) in {os.path.basename(p) for p in prim}]
    return None


def _is_rollcorr(paths):
    return bool(paths) and (all("/catalogs_rollcorr/" in p for p in paths)
                            or _frames_carry_roll(paths))


# roll_tag recorded when the per-exposure cats were measured on frames that already carry the roll
_FRAME_ROLL = "frame WCS (ROLLARC)"


def _frames_carry_roll(paths):
    """True when every per-exposure catalogue was measured on a frame whose WCS already carries
    the per-visit roll: jwst-gc-pipeline (image_roll_wcs / ensure_roll_correction, #1169)
    stamps ``ROLLCORR = T`` and ``ROLLARC`` into the frame, and the cataloguer copies them into
    the catalogue header.  Such catalogues (e.g. the 10678 ``_hybpsf`` generation, 2026-10-12)
    must not be rolled again by a ``catalogs_rollcorr`` copy."""
    return bool(paths) and all(_header_rollcorr(p) for p in paths)


@functools.lru_cache(maxsize=None)        # one bool per (path, mtime); a refresh reads each header once
def _header_rollcorr_cached(path, mtime):
    from astropy.io import fits
    try:
        hdr = fits.getheader(path, 1)
    except (OSError, IndexError) as e:
        print(f"  roll header unreadable: {path} ({e})", flush=True)
        return False
    return bool(hdr.get("ROLLCORR", False)) and hdr.get("ROLLARC") is not None


def _header_rollcorr(path):
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return False
    return _header_rollcorr_cached(path, mtime)


def _daophot_glob_any(o: Observation, base):
    tok = _fglob(o, f"{base}_o{o.obs}_visit*_*_m3_daophot_basic.fits")
    if tok:
        return tok
    if _fglob(o, f"{base}_o[0-9][0-9][0-9]_visit*_*_m3_daophot_basic.fits"):
        return []
    return [c for c in _fglob(o, f"{base}_visit*_*_m3_daophot_basic.fits")
            if not _DAO_OBS_RE.search(os.path.basename(c))]


def _daophot_glob_in(o: Observation, base):
    """Per-exposure m3 cats under ``base`` in ONE PSF generation (``data_qa.psf_generation``):
    the hybrid-PSF ``_hybpsf`` cats when they cover every exposure of the filter on every
    detector, else the plain ones.  Decided on the filter-wide set so a re-catalogue part-way
    through never serves hybrid NRCA1 against plain NRCB1."""
    from . import psf_generation
    found = _daophot_glob_any(o, base)
    if not found:
        return found
    d, b = os.path.split(base)
    wide = _daophot_glob_any(o, os.path.join(d, b.split("_")[0] + "_*"))
    return psf_generation.select(found, hybrid=psf_generation.use_hybrid(wide))


def _virac_with_errors(o: Observation, epoch):
    """VIRAC2 cache PM-propagated to ``epoch`` WITH per-star position sigma at that epoch:
    sigma = hypot(base position error, |baseline| * PM error).  The gaia_virac2 refcat used
    elsewhere carries no per-star error, so offset SIGNIFICANCE needs the raw cache
    (e_RAJ2000/e_pmRA...).  Returns (SkyCoord, sig_ra_mas, sig_de_mas) or None.  At an ~8.7 yr
    baseline the PM-error term (~2 mas/yr) dominates -- so it is the right denominator for
    'is the measured offset significant?', not the JWST single-exposure sigma alone.

    Prefer ``virac2_full.fits`` (carries per-star e_pmRA/e_pmDE) over ``virac2.fits`` -- several
    fields' virac2.fits lacks the PM-error columns, and using the real per-star PM errors beats
    a constant floor (which collapses the significance to a fixed unit conversion)."""
    full = _fglob(o, "astrometry_diag/refcache/virac2_full.fits")
    p = full[0] if full else _viraccache_path(o)
    if not p:
        return None
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    t = Table.read(_used(p, "VIRAC2 refcache (per-star errors)"))
    need = {"RAJ2000", "DEJ2000", "e_RAJ2000", "e_DEJ2000", "pmRA", "pmDE"}
    if not need.issubset(set(t.colnames)):
        return None
    ra = np.asarray(t["RAJ2000"], float); dec = np.asarray(t["DEJ2000"], float)
    pmra = np.nan_to_num(np.asarray(t["pmRA"], float))
    pmdec = np.nan_to_num(np.asarray(t["pmDE"], float))
    dt = epoch - 2014.0                                 # VIRAC2 base epoch
    ra = ra + (pmra * dt / 3.6e6) / np.cos(np.radians(dec))
    dec = dec + pmdec * dt / 3.6e6
    # Some field caches carry position errors but not per-star PM errors; the PM-error term
    # dominates at an 8.7 yr baseline, so fall back to VIRAC2's ~2 mas/yr median rather than
    # dropping it (which would spuriously inflate the offset significance).
    e_pmra = np.asarray(t["e_pmRA"], float) if "e_pmRA" in t.colnames else np.full(len(t), PM_ERR_FLOOR)
    e_pmde = np.asarray(t["e_pmDE"], float) if "e_pmDE" in t.colnames else np.full(len(t), PM_ERR_FLOOR)
    e_pmra = np.where(np.isfinite(e_pmra), e_pmra, PM_ERR_FLOOR)
    e_pmde = np.where(np.isfinite(e_pmde), e_pmde, PM_ERR_FLOOR)
    sra = np.hypot(np.asarray(t["e_RAJ2000"], float), abs(dt) * e_pmra)
    sde = np.hypot(np.asarray(t["e_DEJ2000"], float), abs(dt) * e_pmde)
    g = (np.isfinite(ra) & np.isfinite(dec) & np.isfinite(sra) & np.isfinite(sde) &
         (sra > 0) & (sde > 0))
    if g.sum() < 30:
        return None
    return SkyCoord(ra[g] * u.deg, dec[g] * u.deg), sra[g], sde[g]


# --------------------------------------------------------------------------- figure helpers
def _fig(nrows=1, ncols=1, w=5.0, h=5.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)


def _grayscale(ax, path, title, role="mosaic (displayed)"):
    from astropy.io import fits
    from astropy.visualization import ZScaleInterval, ImageNormalize, AsinhStretch
    from astropy.wcs import WCS
    with fits.open(_used(path, role)) as hdul:
        sci = hdul["SCI"] if "SCI" in hdul else hdul[1]
        data = sci.data.astype("float32")
    norm = ImageNormalize(data, interval=ZScaleInterval(), stretch=AsinhStretch())
    ax.imshow(data, origin="lower", cmap="gray", norm=norm)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    frac = float(np.isfinite(data).mean())
    return frac


def _annotate_sources(fig):
    """Footer naming the distinct data source(s) the figure was built from, mapped from the files
    the stage recorded via ``_used`` -- so every plot says whether it is MAST, jicama-mN, peppar,
    JWST1PASS, MIRI, or the VIRAC/Gaia reference.  A stage that has already written its own, more
    specific 'Data source' footer keeps it (this fills in the rest)."""
    if any("Data source" in t.get_text() for t in fig.texts):
        return
    labels = []
    for _role, path in _INPUTS:
        lab = _source_label_from_path(path)
        if lab not in labels:
            labels.append(lab)
    if labels:
        fig.text(0.5, 0.002, "Data source: " + ", ".join(labels),
                 ha="center", fontsize=7.5, color="0.4")


def _save(fig, name):
    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, name)
    _annotate_sources(fig)               # name the data source(s) on every stage figure
    fig.savefig(out, dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return out


def plt_circle(r, color):
    """Dashed origin-centred circle patch (used to mark n-sigma contours)."""
    from matplotlib.patches import Circle
    return Circle((0, 0), r, fill=False, ec=color, lw=1.0, ls="--")


def _red_flag_figure(o, stage_name, title, reason):
    """A literal RED FLAG.  When a stage plot would be EMPTY (no data to show), an empty
    scatter reads as 'fine, nothing wrong' -- the opposite of the truth.  Draw an
    unmistakable red panel instead so the missing measurement stands out at a glance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(7.6, 3.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, color="#b30000"))
    ax.text(0.5, 0.72, "⚑ RED FLAG", color="white", fontsize=30, fontweight="bold",
            ha="center", va="center")
    ax.text(0.5, 0.45, title, color="white", fontsize=15, fontweight="bold",
            ha="center", va="center")
    ax.text(0.5, 0.22, reason, color="#ffe0e0", fontsize=10, ha="center", va="center",
            wrap=True)
    ax.text(0.5, 0.05, f"{o.target} {o.obsid}", color="#ffd0d0", fontsize=8,
            ha="center", va="center")
    return _save(fig, f"{o.obsid}_{stage_name}.png")


def _note_figure(o, stage_name, title, reason):
    """A NEUTRAL (grey) note panel for an ungraded, not-a-defect state -- the counterpart to
    ``_red_flag_figure``.  A red panel would read as 'something is wrong'; use this when the stage
    simply cannot be graded yet (e.g. no pipeline catalogue), so it does not alarm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(7.6, 3.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, color="#404040"))
    ax.text(0.5, 0.70, "ⓘ NOT YET GRADED", color="white", fontsize=24, fontweight="bold",
            ha="center", va="center")
    ax.text(0.5, 0.44, title, color="white", fontsize=14, fontweight="bold",
            ha="center", va="center")
    ax.text(0.5, 0.21, reason, color="#dddddd", fontsize=10, ha="center", va="center", wrap=True)
    ax.text(0.5, 0.05, f"{o.target} {o.obsid}", color="#cccccc", fontsize=8,
            ha="center", va="center")
    return _save(fig, f"{o.obsid}_{stage_name}.png")


# --------------------------------------------------------------------------- STAGE 1
def stage1_mosaics(o: Observation, sw, lw):
    """One full-width grayscale panel PER FILTER, stacked vertically.  NIRCam mosaics are
    wide-aspect strips; a side-by-side SW/LW layout squishes them and leaves huge whitespace,
    so each filter gets its own row sized to the image's native aspect."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.io import fits

    # A panel image is our reduced science mosaic when present, else the MAST-delivered STScI L3
    # i2d.  MAST ALWAYS ships an i2d for a delivered filter, so a filter with data is NEVER blank;
    # only a nominal filter with nothing on disk (dropped) has no image.  (The "passed" gate below
    # still keys on the REDUCED mosaic, so a MAST-only filter reads not-yet-complete, not delivered.)
    def _panel_image(filt):
        p = _mosaic_path(o, filt)
        if p:
            return p, "reduced"
        m = _mast_i2d(o, filt)
        return (m, "mast") if m else (None, None)

    psw, plw = _mosaic_path(o, sw), _mosaic_path(o, lw)      # reduced-only, for the passed gate
    panels = []                                   # (filt, path, source, aspect = ny/nx)
    for filt in (sw, lw):
        if not filt:
            continue                              # single-filter obs: no LW row at all
        p, src = _panel_image(filt)
        asp = 0.45
        if p:
            kind = "reduced mosaic" if src == "reduced" else "MAST i2d"
            with fits.open(_used(p, f"{filt} {kind}")) as h:
                s = h["SCI"] if "SCI" in h else h[1]
                ny, nx = s.data.shape
                asp = ny / nx if nx else 0.45
        panels.append((filt, p, src, asp))

    W = 11.0
    # per-row height from native aspect (clamp so a near-square or a razor-thin strip stays
    # legible); a truly imageless filter (no MAST i2d either) gets a short placeholder row.
    heights = [(0.25 if p is None else max(0.18, min(1.0, asp))) * W for _, p, _s, asp in panels]
    fig = plt.figure(figsize=(W, sum(heights) + 0.35 * len(panels)))
    gs = fig.add_gridspec(len(panels), 1, height_ratios=heights, hspace=0.18)
    fracs = {}
    modules = {}                                   # filt -> 'NRCA'/'NRCB' when a single-module mosaic
    mast_shown = []                                # filters rendered from the MAST i2d (not reduced)
    for i, (filt, p, src, _asp) in enumerate(panels):
        a = fig.add_subplot(gs[i, 0])
        if p and src == "reduced":
            mod = _mosaic_module(p)
            if mod:
                modules[filt] = mod
            title = f"{o.obsid}  {filt}" + (f"  [{mod} only]" if mod else "")
            fracs[filt] = _grayscale(a, p, title, role=f"{filt} reduced mosaic")
        elif p:                                    # MAST-delivered i2d fallback (not yet reduced)
            mast_shown.append(filt)
            fracs[filt] = _grayscale(a, p, f"{o.obsid}  {filt}  [MAST i2d — not yet pipeline-reduced]",
                                     role=f"{filt} MAST i2d")
        else:
            a.text(0.5, 0.5, f"{filt}\n(no i2d on disk)", ha="center", va="center")
            a.set_xticks([]); a.set_yticks([])
    # Record which NOMINAL (portal) filters have NO product on disk: pick_filters selects only
    # from filters that are present, so a filter that WAS observed but is not yet reduced would
    # otherwise vanish from QA with no trace (issue: F444W/F322W2 on Sgr A*).  Leaving the list
    # here keeps that visible.
    avail = _available_filters(o)
    dropped = [f for f in o.filters if f not in avail]
    # Filters with a product on disk (catalog or raw MAST i2d) but NO reduced science mosaic yet:
    # 'awaiting reduction', distinct from 'dropped' (nothing on disk at all).  A filter here reads
    # 'no i2d' in its panel while its raw MAST product still exists -- surface it so that is not
    # mistaken for missing data (issue #38: cloudef o005 F210M/F480M reduced later than F162M/F360M).
    with_mosaic = _filters_with_mosaic(o)
    awaiting_reduction = [f for f in avail if f not in with_mosaic]
    png = _save(fig, f"{o.obsid}_stage1.png")
    metrics = dict(stage=1, sw=sw, lw=lw,
                   sw_present=bool(psw), lw_present=bool(plw),
                   finite_fraction=fracs, single_module_filters=modules,
                   nominal_filters=list(o.filters), available_filters=avail,
                   mosaic_filters=with_mosaic, awaiting_reduction=awaiting_reduction,
                   mast_fallback_filters=mast_shown, dropped_filters=dropped,
                   # pass on SW alone ONLY when the obs genuinely has no LW-channel filter.  A
                   # channel whose reduced mosaic is not on disk yet is "not done yet" (None, a
                   # neutral state), never a failure: red flags are for badly behaved data.
                   passed=True if (psw and (plw or not _has_lw(o))) else None)
    return png, metrics


# --------------------------------------------------------------------------- STAGE 2
def _mag_cols(t, sw, lw):
    """Locate SW/LW magnitude columns in a merged catalog (several naming schemes).
    ALWAYS prefer VEGA magnitudes over AB (survey convention)."""
    cols = {c.lower(): c for c in t.colnames}
    def find(filt):
        f = filt.lower()
        for pat in (f"mag_vega_{f}", f"mag_{f}", f"{f}_mag", f"mag_ab_{f}", f"{f}"):
            if pat in cols:
                return cols[pat]
        return None
    return find(sw), find(lw)


def stage2_cmd(o: Observation, sw, lw):
    """Colour-magnitude diagram (LW vs SW-LW) with the luminosity function as a RIGHT-SIDE
    marginal whose y-axis (magnitude) is locked to the CMD -- the LF reads straight across
    from the CMD instead of an inset floating on top of the data."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.table import Table
    cat, kind, csw, clw = _catalog_for(o, sw, lw)
    metrics = dict(stage=2, sw=sw, lw=lw, catalog=os.path.basename(cat) if cat else None, kind=kind)
    want = f"{sw}+{lw}" if lw else f"{sw}"
    if not cat:
        # No single merged catalog with both bands -> build the CMD by crossmatching the two
        # single-band catalogs (release or MAST; the only baking allowed).  Absent too -> red flag.
        mc = _crossmatch_cmd_arrays(o, sw, lw)
        if mc is not None:
            color, mag, nkeep, mlabel, magsys = mc
            fig, ax = _fig(1, 1, 6.2, 6.0)
            a = ax[0][0]
            hb = a.hexbin(color, mag, gridsize=100, bins="log", cmap="viridis", mincnt=1)
            fig.colorbar(hb, ax=a, label="log N stars")
            a.set_xlim(np.nanpercentile(color, [1, 99]))
            ylo, yhi = np.nanpercentile(mag, [0.5, 99.5]); a.set_ylim(yhi, ylo)
            a.set_xlabel(f"{sw} - {lw} [{magsys}]"); a.set_ylabel(f"{lw} [{magsys}]")
            a.set_title(f"{o.target} {o.obsid} — CMD ({mlabel}, n={nkeep})\n"
                        f"width is positional-crossmatch limited, not the catalog's colour precision",
                        fontsize=8)
            metrics.update(n_stars=nkeep, kind="crossmatch", mag_system=magsys, passed=nkeep > 500)
            return _save(fig, f"{o.obsid}_stage2.png"), metrics
        # Distinguish "not catalogued at all" from "detected but not yet calibrated": a CMD needs
        # magnitudes, and the per-filter DAO catalogs carry positions only.  Say which it is.
        dao_only = bool(_dao_position_catalog(o, sw) and (not lw or _dao_position_catalog(o, lw)))
        reason = (f"per-filter DAO catalogues exist for {want} but carry positions only (no "
                  f"calibrated photometry) — a CMD needs magnitudes; the merged/MAST catalogue is "
                  f"not built yet" if dao_only else
                  f"no release catalogue and no MAST source catalogue for {want} yet")
        png = _note_figure(o, "stage2", "NO CATALOG FOR CMD",
                               f"The CMD is empty: {reason}.")
        metrics.update(available=False, na_reason=reason, passed=None)
        return png, metrics
    t = Table.read(_used(cat, f"CMD catalogue ({kind})"))

    # LF-only fallback ONLY for a genuine single-channel obs (no LW filter at all).  If lw is
    # None but the obs DOES carry an LW-channel filter, that is a PREF-gap / missing-mosaic
    # problem, not a single-band obs -- fall through so it fails visibly instead of quietly
    # degrading to a single-band LF with the LW data unexamined.
    if lw is None and csw and not _has_lw(o):
        fig, ax = _fig(1, 1, 6.5, 5.0)
        a = ax[0][0]
        m = np.asarray(t[csw], float); g = np.isfinite(m)
        hh, edges = np.histogram(m[g], bins=60)
        ctr = 0.5 * (edges[1:] + edges[:-1])
        a.step(ctr, hh, where="mid", color="k", lw=1.0)
        peak = ctr[int(np.argmax(hh))]
        a.axvline(peak, color="r", lw=0.8, label=f"turnover≈{peak:.1f}")
        a.set_xlabel(sw); a.set_ylabel("N stars"); a.legend(fontsize=8)
        a.set_title(f"{o.target} {o.obsid} — {sw} luminosity function "
                    f"(single filter — no colour)", fontsize=10)
        metrics.update(n_stars=int(g.sum()), lf_turnover=float(peak),
                       sw_col=csw, lw_col=None, single_filter=True,
                       passed=int(g.sum()) > 500)
        return _save(fig, f"{o.obsid}_stage2.png"), metrics

    if not (csw and clw):
        fig, ax = _fig(1, 1, 5.5, 6.0)
        ax[0][0].text(0.5, 0.5, f"no {sw}/{lw} mag cols\nin {os.path.basename(cat)}",
                      ha="center", va="center", fontsize=8)
        metrics["passed"] = False
        return _save(fig, f"{o.obsid}_stage2.png"), metrics

    # CMD + shared-y marginal LF.  TWO versions: all stars, and (when per-band flux errors exist)
    # one limited to S/N > 10 in BOTH bands -- the cleaner locus.
    msw = np.asarray(t[csw], float); mlw = np.asarray(t[clw], float)
    g = np.isfinite(msw) & np.isfinite(mlw)

    def _sn(band):
        fc, ec = f"flux_{band.lower()}", f"flux_err_{band.lower()}"
        if fc in t.colnames and ec in t.colnames:
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.asarray(t[fc], float) / np.asarray(t[ec], float)
        return None
    snsw, snlw = _sn(sw), _sn(lw)
    have_sn = snsw is not None and snlw is not None
    hi = (g & np.isfinite(snsw) & np.isfinite(snlw) & (snsw > 10) & (snlw > 10)) if have_sn else None

    def _draw_cmd(gs, r, sel, tag, ymag=None, yband=None):
        ymag = mlw if ymag is None else ymag; yband = yband or lw
        a = fig.add_subplot(gs[r, 0]); amarg = fig.add_subplot(gs[r, 1], sharey=a)
        cax = fig.add_subplot(gs[r, 2])
        col = msw[sel] - mlw[sel]; mg = ymag[sel]
        xlo, xhi = np.nanpercentile(col, [1, 99])
        ylo, yhi = np.nanpercentile(mg, [0.5, 99.5])
        a.set_xlim(xlo, xhi)
        a.set_ylim(yhi, ylo)   # brighter up

        fig.canvas.draw()
        bbox = a.get_window_extent()
        nx = 100
        ny = max(1, int(round(nx * bbox.height / (bbox.width * np.sqrt(3)))))
        hb = a.hexbin(col, mg, gridsize=(nx, ny), extent=(xlo, xhi, ylo, yhi), bins="log", cmap="viridis", mincnt=1)
        a.set_xlabel(f"{sw} - {lw}"); a.set_ylabel(yband)

        fig.colorbar(hb, cax=cax, label="log N")
        hh, edges = np.histogram(mg, bins=50); ctr = 0.5 * (edges[1:] + edges[:-1])
        amarg.step(hh, ctr, where="mid", color="k", lw=0.9)
        pk = ctr[int(np.argmax(hh))]
        amarg.axhline(pk, color="r", lw=0.8)
        amarg.set_xlabel(f"N\nturnover≈{pk:.1f}", fontsize=8)
        amarg.tick_params(labelleft=False, labelsize=7); amarg.margins(y=0)
        a.set_title(f"{tag} (n={int(np.sum(sel))})", fontsize=9)
        return float(pk)

    # only draw the S/N>10 row when it has enough stars -- an empty selection would make
    # nanpercentile return NaN and crash set_xlim.
    have_hi = bool(have_sn and int(np.sum(hi)) >= 50)
    nrows = 2 if have_hi else 1
    fig = plt.figure(figsize=(8.2, 5.6 * nrows))
    gs = fig.add_gridspec(nrows, 3, width_ratios=[4.0, 1.15, 0.16], wspace=0.05, hspace=0.32)
    peak = _draw_cmd(gs, 0, g, "all stars")
    metrics.update(n_stars=int(g.sum()), lf_turnover=peak, sw_col=csw, lw_col=clw,
                   passed=int(g.sum()) > 500)
    if have_hi:
        peak_hi = _draw_cmd(gs, 1, hi, "S/N > 10 in both bands")
        metrics.update(n_stars_hi_sn=int(np.sum(hi)), lf_turnover_hi_sn=peak_hi)
    fig.suptitle(f"{o.target} {o.obsid} — CMD ({kind.replace('_dedup', '')})", fontsize=11)
    png = _save(fig, f"{o.obsid}_stage2.png")

    # Same diagram with the SW band on the y axis (SW saturates differently from LW; data-qa#177).
    fig = plt.figure(figsize=(8.2, 5.6 * nrows))
    gs = fig.add_gridspec(nrows, 3, width_ratios=[4.0, 1.15, 0.16], wspace=0.05, hspace=0.32)
    _draw_cmd(gs, 0, g, "all stars", msw, sw)
    if have_hi:
        _draw_cmd(gs, 1, hi, "S/N > 10 in both bands", msw, sw)
    fig.suptitle(f"{o.target} {o.obsid} — CMD, {sw} on y ({kind.replace('_dedup', '')})",
                 fontsize=11)
    metrics["extra_figures"] = [(f"CMD with {sw} on the y axis",
                                 _save(fig, f"{o.obsid}_stage2_{sw.lower()}y.png"))]
    return png, metrics


# --------------------------------------------------------------------------- STAGE 3
LOCUS_CLIP_KEEP_ITERATING = 30   # survivors below this: adopt the clip, stop iterating
LOCUS_CLIP_MIN_FIT = 10          # survivors below this: refuse the clip, the fit loses its support


def _clipped_locus_fit(x, y, k=3.0, maxiter=5):
    """Sigma-clipped linear fit ``y = slope*x + zp`` to the stellar locus, and what the clip did.

    The deep release catalogue matched to VIRAC carries a red/mismatch cloud above the locus
    (Ks-bright, narrowband-faint stars), so the reported slope/scatter must describe the CLIPPED
    locus -- the calibration -- rather than the astrophysical spread plus the cloud.

    The clip is iterated to convergence, with the sample floor placed on CONTINUING rather than on
    ADOPTING (JWST-GC/data-qa#97).  The floor used to break out of the loop before ``xf, yf`` were
    reassigned, so a field sparse enough to hit it reported the slope, scatter and ``n_locus`` of
    the UNCLIPPED match set -- and ``n_locus == n_matched``, which reads exactly like a locus so
    clean that the first pass rejected nothing.  The upstream gate admits a field at 30 matches, so
    any field between 30 and ~40 matches took that exit as soon as the clip rejected more than a
    few stars (simulated 34 matches + a 4-star cloud: slope 1.064, 31 of 34 stars kept, against
    slope 1.015 on the 27 the clip actually leaves).

    So: adopt the clip, then stop iterating once the survivors fall under
    ``LOCUS_CLIP_KEEP_ITERATING``; refuse a clip that would leave fewer than
    ``LOCUS_CLIP_MIN_FIT`` stars (the fit would have no support) and report the unclipped set,
    flagged as such.  Returns ``(slope, zp, scatter, n_locus, n_unclipped, clip_exit)`` where
    ``clip_exit`` is one of ``converged`` (nothing left to reject -- the fit is the converged one),
    ``floor`` (clipped fit adopted, iteration stopped on the sample floor), ``floor-unclipped``
    (the clip was refused; slope/scatter/n_locus describe the UNCLIPPED set) or ``maxiter``."""
    xf, yf = np.asarray(x, float), np.asarray(y, float)
    n_unclipped = int(len(xf))
    slope, zp = np.polyfit(xf, yf, 1)
    clip_exit = "maxiter"
    for _ in range(maxiter):
        resid = yf - (slope * xf + zp)
        loc = np.abs(resid) < k * aa.mad_std(resid)
        if loc.all():
            clip_exit = "converged"
            break
        if int(loc.sum()) < LOCUS_CLIP_MIN_FIT:
            clip_exit = "floor-unclipped"       # reported numbers describe the UNCLIPPED set
            break
        xf, yf = xf[loc], yf[loc]
        slope, zp = np.polyfit(xf, yf, 1)
        if int(len(xf)) < LOCUS_CLIP_KEEP_ITERATING:
            clip_exit = "floor"                 # clipped fit adopted; too few left to clip again
            break
    scat = float(aa.mad_std(yf - (slope * xf + zp)))
    return float(slope), float(zp), scat, int(len(xf)), n_unclipped, clip_exit


# The JWST-vs-VIRAC photometric locus is linear only over a clean magnitude range: brighter than
# this the JWST NIRCam narrow band SATURATES (measured too faint -> the locus flattens), fainter than
# this the VIRAC reference photometry is noisy and the JWST catalogue is crowding-incomplete.  In GC
# Ks, saturation sets in ~13 and VIRAC stays reliable to ~17.  Fitting the whole range instead drags
# a well-calibrated tile's slope down to ~0.5 (measured on jw10678 o129/o132/o135).  The zeropoint
# offset is still read from the full matched set (it is robust); only the SLOPE/SCATTER fit is windowed.
_STAGE3_FIT_MAG_MIN = 13.0
_STAGE3_FIT_MAG_MAX = 17.0


# A pipeline catalogue whose bulk offset from VIRAC exceeds this is mis-registered: the pipeline
# ties to VIRAC2/Gaia at the ~25 mas level, so a larger offset is a registration defect of our
# product (e.g. Sgr B2 jw05365-o001, ~135 mas).  Stage 3 removes the offset before matching, so the
# photometric check still runs, and flags the registration.
_STAGE3_REGISTRATION_FLAG_MAS = 50.0


def _stage3_ks_cache_path(o: Observation):
    """Where the stage-3 VIRAC2 Ks cache for ``o`` lives: next to its position refcat, one file per
    refcat (per-obs for gc-treasury), or None when the obs has no refcat to define the footprint."""
    ref = _refcat_path(o)
    if not ref:
        return None
    stem = os.path.splitext(os.path.basename(ref))[0]
    return os.path.join(os.path.dirname(ref), "virac2_ks_cache", f"virac2_ks_{stem}.fits")


def _fetch_virac2_ks(o: Observation):
    """Raw VIRAC2 (II/387, RAJ2000/DEJ2000 at 2014.0 + pmRA/pmDE + J/H/Ks) over the footprint of
    ``o``'s position refcat, cached on disk.  Returns the cache path or None.

    The Step-0 ``gaia_virac2_refcat`` stores VIRAC2 **J** in ``refmag`` (build_gaia_virac2_refcat
    writes ``rows_v['refmag'] = vJ``), so it cannot serve a Ks zeropoint: J-Ks in the GC is several
    magnitudes and extinction-dependent (o132 graded against it gave a -3 mag offset with 1.8 mag
    scatter).  ``QA_VIRAC_DOWNLOAD=0`` disables the query (cache reads still work)."""
    cache = _stage3_ks_cache_path(o)
    if not cache:
        return None
    if os.path.exists(cache):
        return cache
    if os.environ.get("QA_VIRAC_DOWNLOAD", "1") == "0":
        return None
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    ref = Table.read(_used(_refcat_path(o), "position refcat (footprint for the VIRAC2 Ks query)"))
    cols = {c.lower(): c for c in ref.colnames}
    ra = np.asarray(ref[cols["ra"]], float); dec = np.asarray(ref[cols["dec"]], float)
    g = np.isfinite(ra) & np.isfinite(dec)
    if g.sum() == 0:
        return None
    cen = SkyCoord(np.median(ra[g]) * u.deg, np.median(dec[g]) * u.deg)
    radius = cen.separation(SkyCoord(ra[g] * u.deg, dec[g] * u.deg)).max() + 5 * u.arcsec
    from astroquery.vizier import Vizier
    viz = Vizier(columns=["RAJ2000", "DEJ2000", "pmRA", "pmDE", "Jmag", "Hmag", "Ksmag"],
                 row_limit=-1, timeout=300)
    try:
        res = viz.query_region(cen, radius=radius, catalog="II/387/virac2")
    except (OSError, ValueError) as exc:           # network / VizieR service errors
        print(f"  stage 3: VIRAC2 Ks query failed for {o.obsid}: {exc}")
        return None
    if not res or len(res[0]) == 0:
        return None
    t = res[0]
    t.meta["NOTE"] = (f"VIRAC2 II/387 over the {os.path.basename(_refcat_path(o))} footprint, "
                      f"for the data-qa stage-3 Ks zeropoint; RAJ2000/DEJ2000 at epoch 2014.0")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tmp = f"{cache}.{os.getpid()}.tmp.fits"      # per-process: obs sharing a refcat run in parallel
    t.write(tmp, overwrite=True)
    os.replace(tmp, cache)
    return cache


def _stage3_reference(o: Observation, ep):
    """(SkyCoord, Ks) for the stage-3 photometric reference, PM-propagated to ``ep``, or
    (None, None).  Uses a raw VIRAC2 cache with a real ``Ksmag`` column: the field's
    ``astrometry_diag`` cache when present, else a VizieR VIRAC2 query over the obs footprint
    (``_fetch_virac2_ks``).  The gaia_virac2 refcat's ``refmag`` is never used here: its VIRAC2 rows
    carry J, not Ks."""
    if not ep:
        return None, None
    ref = _viraccache_path(o) or _fetch_virac2_ks(o)
    if not ref:
        return None, None
    from astropy.table import Table
    t = Table.read(_used(ref, "VIRAC2 Ks reference (stage 3)"))
    if "ksmag" not in {c.lower() for c in t.colnames}:
        return None, None
    return aa.load_reference(ref, ep)


def _one_to_one_match(ref_sc, jsc, radius_arcsec=0.1):
    """Mutual nearest-neighbour pairs within ``radius_arcsec``: (ref_index, jwst_index) arrays.
    Each VIRAC star and each JWST star appears at most once, the same rule the astrometric
    registration uses, so a JWST star can never stand in for several VIRAC stars (or vice versa)."""
    import astropy.units as u
    idx, sep, _ = ref_sc.match_to_catalog_sky(jsc)
    back, _, _ = jsc.match_to_catalog_sky(ref_sc)
    ok = (sep < radius_arcsec * u.arcsec) & (back[idx] == np.arange(len(ref_sc)))
    return np.nonzero(ok)[0], idx[ok]


def _stage3_align(jsc, ref_sc):
    """Shift ``jsc`` onto VIRAC by the xcorr bulk offset so a 0.1-arcsec match pairs the right
    stars.  Returns (shifted SkyCoord, dra_mas, ddec_mas) with d = VIRAC - JWST, or (jsc, None, None) when the xcorr peak
    is ambiguous (then no shift is applied)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    xc = aa.xcorr(jsc, ref_sc, maxsep=1.5 * u.arcsec)
    if not (xc and xc.get("peak_ratio", 0) >= aa.MIN_PEAK_RATIO and xc.get("npairs", 0) >= 100):
        return jsc, None, None
    cosd = float(np.cos(np.radians(np.median(jsc.dec.deg))))
    # xcorr(a=JWST, b=VIRAC) reports VIRAC - JWST, the shift that moves JWST onto VIRAC (as in
    # _bulk_offset)
    shifted = SkyCoord((jsc.ra.deg + xc["dra"] / 3.6e6 / cosd) * u.deg,
                       (jsc.dec.deg + xc["ddec"] / 3.6e6) * u.deg)
    return shifted, float(xc["dra"]), float(xc["ddec"])


def _mast_calibration_sources(o: Observation, sw):
    """(SkyCoord, mag, magnitude system) from the MAST-delivered per-i2d source catalogue for the
    calibration check, or (None, None, None).  MAST is the always-shown baseline; its aperture photometry is crowding-limited
    in the GC, so stage 3 grades on OUR catalogue, not this one."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    mp = _mast_source_catalog(o, sw)
    if not mp:
        return None, None, None
    m = Table.read(_used(mp, f"JWST catalogue, MAST per-i2d ({sw})"))
    # Vega first (the system stage 3 plots in); AB only when the catalogue carries no Vega column
    magc = next((c for c in ("aper_total_vegamag", "aper50_vegamag", "aper70_vegamag",
                             "aper30_vegamag", "aper_total_abmag", "aper50_abmag", "aper70_abmag",
                             "aper30_abmag") if c in m.colnames), None)
    if not magc:
        return None, None, None
    system = "Vega" if "vegamag" in magc else "AB"
    if "sky_centroid" in m.colnames:
        sc = m["sky_centroid"]; ra = np.asarray(sc.ra.deg, float); dec = np.asarray(sc.dec.deg, float)
    else:
        low = {c.lower(): c for c in m.colnames}
        if "sky_centroid.ra" not in low or "sky_centroid.dec" not in low:
            return None, None, None
        ra = np.asarray(m[low["sky_centroid.ra"]], float)
        dec = np.asarray(m[low["sky_centroid.dec"]], float)
    mag = np.asarray(m[magc], float)
    g = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(mag)
    if g.sum() < 30:
        return None, None, None
    return SkyCoord(ra[g] * u.deg, dec[g] * u.deg), mag[g], system


# Vega zero points (Jy) of JWST/NIRCam.<filter> from the SVO Filter Profile Service ('ZeroPoint',
# Pogson), the same table jwst-gc-pipeline merge_catalogs reads through SvoFps to write mag_vega_<f>.
# Tabulated here (fetched 2026-09-25) so stage 3 does not need network access on a compute node.
_NIRCAM_VEGA_ZP_JY = {
    "F070W": 2768.40, "F090W": 2244.95, "F115W": 1746.12, "F140M": 1288.65, "F150W": 1172.06,
    "F150W2": 1149.94, "F162M": 1023.04, "F164N": 985.58, "F182M": 844.94, "F187N": 794.85,
    "F200W": 757.65, "F210M": 688.03, "F212N": 674.83, "F250M": 504.65, "F277W": 430.14,
    "F300M": 369.65, "F322W2": 343.30, "F323N": 320.94, "F335M": 298.91, "F356W": 271.39,
    "F360M": 260.31, "F405N": 206.97, "F410M": 208.75, "F430M": 190.70, "F444W": 184.10,
    "F460M": 164.11, "F466N": 157.77, "F470N": 159.50, "F480M": 153.22,
}
# A GC star's Vega (or AB) JWST magnitude lies within a few mag of its VIRAC Ks: NIR colours of GC
# stars and the AB-Vega offset are each below ~2 mag.  An instrumental -2.5 log10(flux) sits ~20-30
# mag away (jw10678-o086 F212N: -26 mag).  A locus offset beyond this bound means the magnitudes are
# not in the system they claim.
_STAGE3_MAG_SYSTEM_MAX_OFFSET = 5.0


def _perfilter_vega_mag(tbl, filt, flux):
    """Vega magnitude of a per-filter jicama PSF catalogue's ``flux`` -> (mag, None), or the
    instrumental ``-2.5 log10(flux)`` and the reason Vega could not be determined -> (mag, reason).

    Same conversion as jwst-gc-pipeline merge_catalogs: ``flux`` is the fitted sum of pixels in the
    cal/crf image unit MJy/sr, so F[Jy] = flux * 1e6 * (pixel solid angle in sr), and
    Vega mag = -2.5 log10(F / ZP_Vega) with the SVO zero point."""
    import astropy.units as u
    with np.errstate(invalid="ignore", divide="ignore"):
        instr = -2.5 * np.log10(flux)
    zp = _NIRCAM_VEGA_ZP_JY.get(str(filt).upper())
    if zp is None:
        return instr, f"no SVO Vega zero point is tabulated for {filt}"
    low = {c.lower(): c for c in tbl.colnames}
    unit = getattr(tbl[low["flux"]], "unit", None) if "flux" in low else None
    if unit is not None and unit != u.dimensionless_unscaled and unit != u.MJy / u.sr:
        return instr, (f"the catalogue flux unit is {unit}, not the MJy/sr pixel sum the Vega "
                       f"conversion assumes")
    pix = tbl.meta.get("PIXSCALE") or tbl.meta.get("pixscale")
    try:
        pix = float(pix)
    except (TypeError, ValueError):
        pix = None
    if not pix or not np.isfinite(pix) or pix <= 0:
        return instr, ("the catalogue header carries no PIXSCALE, so the pixel solid angle needed "
                       "to turn the summed MJy/sr flux into Jy is unknown")
    pixar_sr = ((pix * u.arcsec) ** 2).to(u.sr).value
    with np.errstate(invalid="ignore", divide="ignore"):
        return -2.5 * np.log10(flux * 1e6 * pixar_sr / zp), None


def _perfilter_psf_photometry(o: Observation, filt):
    """Highest-m-level per-filter jicama PSF catalogue carrying FLUX (not yet Vega-calibrated), or
    None.  These ``f<filt>_<module>_o<obs>_indivexp_merged_m<N>_dao_basic.fits`` tables exist long
    before the cross-band merged release catalogue (many treasury tiles have per-filter PSF
    photometry while only a few have the merged catalogue), so stage 3 can grade OUR photometry from
    them via an instrumental-mag slope check (the zeropoint is absorbed in the locus fit).  The
    ``_vetted`` sibling is positions-only, so it is excluded here."""
    pats = [p for p in _fglob(o, f"catalogs/{filt.lower()}_*_o{o.obs}_*dao_basic*.fits")
            if all(t not in os.path.basename(p).lower() for t in ("carta", "seed", "vetted"))]
    if not pats:
        return None

    def rank(p):
        m = re.search(r"_m(\d+)_", os.path.basename(p))
        try:
            mt = os.path.getmtime(p)
        except OSError:
            mt = 0.0
        return (int(m.group(1)) if m else 0, mt)
    return max(pats, key=rank)


def _stage3_our_catalog(o: Observation, sw):
    """(SkyCoord, mag, source_label, mag_system, why_not_vega) for OUR pipeline catalogue used to
    GRADE the calibration, or five Nones.  Prefers the cross-band merged release catalogue
    (``mag_vega_<sw>``); falls back to the per-filter PSF catalogue's flux, converted to Vega with
    the pipeline's own conversion (``_perfilter_vega_mag``), or left instrumental with the reason
    when Vega cannot be determined, so tiles that have reached only per-filter photometry still grade.  This is the 'jicama when available' half of the
    MAST-always / ours-when-available pattern."""
    from astropy.table import Table
    # 1) cross-band merged release catalogue with a Vega magnitude
    cat, magcol, sccol = _catalog_with_vega(o, sw)
    if cat:
        m = Table.read(_used(cat, f"JWST catalogue, pipeline merged Vega ({sw})"))
        if sccol in m.colnames and magcol in m.colnames:
            sc = m[sccol]; mag = np.asarray(m[magcol], float)
            g = np.isfinite(sc.ra.deg) & np.isfinite(sc.dec.deg) & np.isfinite(mag)
            if g.sum() >= 30:
                return sc[g], mag[g], _source_label_from_path(cat), "Vega", None
    # 2) per-filter PSF catalogue: flux -> Vega (instrumental, with the reason, if that fails)
    p = _perfilter_psf_photometry(o, sw)
    if p:
        m = Table.read(_used(p, f"JWST catalogue, pipeline per-filter PSF ({sw})"))
        low = {c.lower(): c for c in m.colnames}
        if "skycoord" in m.colnames and "flux" in low:
            sc = m["skycoord"]; flux = np.asarray(m[low["flux"]], float)
            pos = (np.isfinite(sc.ra.deg) & np.isfinite(sc.dec.deg)
                   & np.isfinite(flux) & (flux > 0))
            if pos.sum() >= 30:
                mag, why = _perfilter_vega_mag(m, sw, flux[pos])
                return (sc[pos], mag, _source_label_from_path(p),
                        "instrumental" if why else "Vega", why)
    return None, None, None, None, None


def _calibration_figure(o: Observation, sw, jsc, jmag, src_label, ref_sc, ref_mag, out_name,
                        mag_system="Vega"):
    """VIRAC reference mag vs one JWST catalogue's mag: hexbin locus + 1:1 line + sigma-clipped fit.
    Returns (png, submetrics); submetrics carries slope/scatter/passed, or (None, {na_reason}) when
    too few stars match to fit a locus.  The cyan 1:1 line is the ideal unit-slope relation; the
    free slope and locus scatter gate the zeropoint."""
    # Remove the catalogue's bulk offset from VIRAC first (a 0.1" match on a frame ~100 mas off
    # pairs neighbours, not the same star: Sgr B2 jw05365-o001 jicama went from slope 0.33 /
    # scatter 1.33 to 0.99 / 0.09 once shifted), then keep one-to-one mutual pairs only.
    jal, off_ra, off_de = _stage3_align(jsc, ref_sc)
    ir, ij = _one_to_one_match(ref_sc, jal)
    if ir.size < 30:
        return None, dict(source=src_label, na_reason=f"only {int(ir.size)} matched stars")
    x = ref_mag[ir]; y = jmag[ij]
    g = np.isfinite(x) & np.isfinite(y)
    x, y = x[g], y[g]
    # Fit the SLOPE/SCATTER only over the clean magnitude window (saturation + faint-noise cut);
    # the offset (locus zeropoint) is read from the whole matched set, which is robust.
    win = (x >= _STAGE3_FIT_MAG_MIN) & (x <= _STAGE3_FIT_MAG_MAX)
    windowed = bool(win.sum() >= 30)
    xf, yf = (x[win], y[win]) if windowed else (x, y)
    slope, zp, scat, n_locus, n_unclipped, clip_exit = _clipped_locus_fit(xf, yf)
    fig, ax = _fig(1, 1, 5.5, 5.5); a = ax[0][0]
    hb = a.hexbin(x, y, gridsize=80, bins="log", cmap="magma", mincnt=1)
    fig.colorbar(hb, ax=a, label="log N stars", shrink=0.85)
    dy = y - x
    hcnt, hedge = np.histogram(dy, bins=60)
    zp1 = float(0.5 * (hedge[int(np.argmax(hcnt))] + hedge[int(np.argmax(hcnt)) + 1]))   # locus offset
    xs = np.array([np.nanmin(x), np.nanmax(x)])
    # Verify the claimed system: a calibrated (Vega/AB) locus sits within a few mag of Ks; one that
    # does not is not in the system its column claims (e.g. an instrumental -2.5 log10 flux).
    calibrated = mag_system in ("Vega", "AB")
    system_ok = (not calibrated) or abs(zp1) <= _STAGE3_MAG_SYSTEM_MAX_OFFSET
    if calibrated:
        a.plot(xs, xs, "c-", lw=1.4, label="1:1 reference line")
    else:                   # no zero point: a unit-slope line through the locus, not the 1:1 line
        a.plot(xs, xs + zp1, "c-", lw=1.4, label=f"unit slope through locus (offset {zp1:.1f})")
    a.plot(xs, slope * xs + zp, "g--", lw=1.4, label="fitted locus")
    if windowed:                                   # mark the magnitude range the fit used
        a.axvspan(_STAGE3_FIT_MAG_MIN, _STAGE3_FIT_MAG_MAX, color="0.7", alpha=0.15, zorder=0)
    a.set_xlabel("VIRAC2 Ks [Vega mag] (VVV/VISTA Ks)")
    a.set_ylabel(f"JWST {sw} [{mag_system} mag] ({src_label})")
    if not system_ok:
        a.text(0.02, 0.80, f"offset {zp1:+.1f} mag from Ks:\nNOT a {mag_system} magnitude",
               transform=a.transAxes, ha="left", va="top", fontsize=9, color="#c33", weight="bold")
    elif not calibrated:
        a.text(0.02, 0.80, "instrumental: -2.5 log10(flux),\nno zero point applied",
               transform=a.transAxes, ha="left", va="top", fontsize=8.5, color="#c80")
    a.legend(fontsize=8, loc="upper left")
    # Say which exit the clip took: n_locus == n_fit reads the same whether the clip converged with
    # nothing to reject or was refused for want of survivors, and those are different numbers.
    locus_note = " unclipped" if clip_exit == "floor-unclipped" else ""
    win_note = (f"  fit {_STAGE3_FIT_MAG_MIN:.0f}-{_STAGE3_FIT_MAG_MAX:.0f}" if windowed
                else "  fit full")
    a.set_title(f"{o.obsid} {src_label}  n={int(g.sum())} (locus {n_locus}{locus_note}{win_note})  "
                f"slope={slope:.2f}  scatter={scat:.2f}  offset={zp1:.2f}", fontsize=8.5)
    fig.text(0.5, 0.005, f"Data source: {src_label} vs VIRAC/Gaia reference", ha="center",
             fontsize=7.5, color="0.4")
    # Split gate: keep the SLOPE window tight (a zeropoint check must falsify on slope), widen only
    # the SCATTER for the real narrow-vs-broad colour/extinction spread.
    off = None if off_ra is None else float(np.hypot(off_ra, off_de))
    if off is not None:
        a.text(0.98, 0.02, f"matched after removing bulk offset {off:.0f} mas", transform=a.transAxes,
               ha="right", va="bottom", fontsize=7.5,
               color="#c33" if off > _STAGE3_REGISTRATION_FLAG_MAS else "0.3")
    else:
        a.text(0.98, 0.02, "bulk offset undetermined (ambiguous cross-correlation); matched unshifted",
               transform=a.transAxes, ha="right", va="bottom", fontsize=7.5, color="#c80")
    sub = dict(source=src_label, n_matched=int(g.sum()), n_fit=int(xf.size), fit_windowed=windowed,
               match="one-to-one mutual NN, 0.1 arcsec, after bulk-offset removal",
               offset_to_virac_mas=off, offset_dra_mas=off_ra, offset_ddec_mas=off_de,
               n_locus=n_locus, n_locus_unclipped=n_unclipped, clip_exit=clip_exit,
               slope=float(slope), zeropoint_fit=float(zp), scatter=scat, locus_offset=float(zp1),
               mag_system=mag_system, mag_system_verified=bool(calibrated and system_ok),
               passed=bool(0.8 < slope < 1.2 and scat < 0.8))
    return _save(fig, out_name), sub


def stage3_calibration(o: Observation, sw):
    """Photometric zeropoint check: JWST catalogue mag vs VIRAC reference mag for matched stars.
    OUR pipeline catalogue (merged release, else per-filter PSF), when available, is the primary
    panel and carries the stage verdict; the MAST-delivered catalogue is always computed as the
    archive baseline and goes in the collapsed "other figures" dropdown.  With no pipeline catalogue
    yet, MAST is the primary panel, shown for information, and the stage stays ungraded rather than
    red-flagging the archive's crowding-limited aperture photometry."""
    metrics = dict(stage=3, sw=sw)
    path = _mosaic_path(o, sw)
    ep = _obs_epoch(o, path)
    ref_sc, ref_mag = _stage3_reference(o, ep)     # VIRAC2 Ks (clean NIR band), PM-propagated

    mast_sc, mast_mag, mast_sys = _mast_calibration_sources(o, sw)
    our_sc, our_mag, our_lbl, our_sys, our_why = _stage3_our_catalog(o, sw)
    if our_why:
        metrics["our_not_vega_reason"] = our_why

    if mast_sc is None and our_sc is None:
        # Nothing to calibrate: no MAST and no pipeline source catalogue yet -> the stage has not
        # run.  Excluded (available=False), not red-flagged.
        dao_only = bool(_dao_position_catalog(o, sw))
        reason = (f"per-filter DAO catalogue exists for {sw} but carries positions only (no "
                  f"calibrated photometry) — calibration needs magnitudes; see stage 4 for the "
                  f"frame offset" if dao_only else
                  f"no MAST or pipeline source catalogue for {sw} yet")
        png = _note_figure(o, "stage3", "NO PHOTOMETRY TO CALIBRATE", reason + ".")
        metrics.update(available=False, na_reason=reason, passed=None)
        return png, metrics

    if ref_sc is None or ref_mag is None:
        # A source catalogue exists but no VIRAC/Gaia reference WITH magnitudes resolved.  Every
        # field carries a Step-0 refcat, so this is unexpected; stay ungraded rather than red-flag.
        png = _note_figure(o, "stage3", "NO VIRAC REFERENCE MAGNITUDES",
                           "found a source catalogue but no VIRAC2 Ks reference (no raw VIRAC2 "
                           "cache and the VizieR VIRAC2 query returned nothing).")
        metrics.update(available=True, passed=None,
                       na_reason="no VIRAC2 Ks reference resolved")
        return png, metrics

    # Ours first -> the primary image and the graded panel; MAST (always computed) then lands in the
    # dropdown.  With no pipeline catalogue, MAST is the primary.
    primary_png = None
    extra = []

    def _emit(jsc, jmag, lbl, kind, is_our, system):
        nonlocal primary_png
        out = f"{o.obsid}_stage3.png" if primary_png is None else f"{o.obsid}_stage3_{kind}.png"
        png, sub = _calibration_figure(o, sw, jsc, jmag, lbl, ref_sc, ref_mag, out, system)
        if png is None:                            # too few matched stars for this catalogue -> skip
            return
        for k, v in sub.items():
            metrics[f"{kind}_{k}"] = v
        if primary_png is None:
            primary_png = png
            metrics["primary_source"] = lbl
        else:
            extra.append((f"{lbl} vs VIRAC (calibration)", png))
        if is_our:
            metrics.update(passed=sub["passed"], source=lbl, slope=sub["slope"],
                           scatter=sub["scatter"], n_matched=sub["n_matched"],
                           locus_offset=sub["locus_offset"], zeropoint_fit=sub["zeropoint_fit"],
                           offset_to_virac_mas=sub.get("offset_to_virac_mas"),
                           photometry_passed=sub["passed"], registration_flag=False,
                           mag_system=system, mag_system_verified=sub["mag_system_verified"])
            if system in ("Vega", "AB") and not sub["mag_system_verified"]:
                # the catalogue's own calibrated column is tens of mag off Ks: wrong units in the
                # pipeline product, a data defect
                metrics.update(passed=False, photometry_passed=False, red_flag=True,
                               mag_system_flag=True, red_flag_reason=(
                                   f"{lbl} {sw} magnitudes labelled {system} sit "
                                   f"{sub['locus_offset']:+.1f} mag from VIRAC Ks -- not {system} "
                                   f"magnitudes (wrong units in the catalogue)"))
            off = sub.get("offset_to_virac_mas")
            if off is not None and off > _STAGE3_REGISTRATION_FLAG_MAS:
                # our catalogue sits far off VIRAC: a registration defect of the pipeline product.
                # photometry_passed keeps the zeropoint verdict on its own.
                why = (f"pipeline catalogue {lbl} is {off:.0f} mas off VIRAC (bulk offset; the "
                       f"pipeline ties to VIRAC2/Gaia at ~25 mas) -- re-tie the astrometry")
                prev = metrics.get("red_flag_reason")
                metrics.update(passed=False, red_flag=True, registration_flag=True,
                               red_flag_reason=f"{prev}; {why}" if prev else why)

    if our_sc is not None:
        _emit(our_sc, our_mag, our_lbl, "our", is_our=True, system=our_sys)
    if mast_sc is not None:
        _emit(mast_sc, mast_mag, "MAST catalogue", "mast", is_our=False, system=mast_sys)

    if primary_png is None:
        # Every catalogue present but too few stars matched the reference to fit a locus.
        png = _note_figure(o, "stage3", "TOO FEW MATCHED STARS",
                           "source catalogue(s) present but too few stars matched the VIRAC "
                           "reference to fit a photometric locus.")
        metrics.update(available=True, passed=None, na_reason="too few matched stars")
        return png, metrics

    if our_sc is None:
        # Only MAST was shown -> informational, ungraded (do NOT red-flag archive photometry).
        metrics.update(available=True, passed=None, source=metrics.get("primary_source"),
                       na_reason="MAST catalogue shown for information; pipeline catalogue not yet "
                                 "available for a graded calibration")
    if extra:
        metrics["extra_figures"] = extra
    return primary_png, metrics


# --------------------------------------------------------------------------- STAGE 4
def _pooled_daophot(o: Observation, filt, max_files=64, exclude=None):
    """Pool the per-exposure DAOPHOT cats for one filter into (position, per-star astrometric
    sigma, instrumental mag, flux).  Unlike the merged science catalog, the per-exposure cats
    carry the formal PSF-fit position uncertainty: ``dra``/``ddec`` are the RA/Dec 1-sigma
    errors in arcsec (== x_err/y_err * pixel scale, so no pixel-scale assumption is needed).
    ``exclude`` is a set of peppar exposure tokens (``jw…_<vgroup>_<exp>``) whose cats are dropped
    -- used by the stage-6 clean recompute to leave out bad-PSF exposures.
    Returns (SkyCoord, sig_ra_mas, sig_de_mas, instr_mag, flux) or None."""
    import astropy.units as u
    from astropy.table import vstack, Table
    cats = _daophot_glob(o, filt)          # obs-scoped
    if exclude:                            # drop the flagged exposures (vgroup<VG>_exp<EE> in name)
        keys = {_daophot_key_for_token(t) for t in exclude}
        cats = [c for c in cats if not any(k in os.path.basename(c) for k in keys)]
    if not cats:
        return None
    if len(cats) > max_files:
        # Cap the pool, but sample ROUND-ROBIN across detectors: a plain alphabetical head takes
        # nrca1..nrca3 and drops nrca4 + all of NRCB, so the stage-6 curve would describe module A
        # only -- one of the two modules stage 5 sets out to compare.
        by_det = {}
        for c in cats:
            m = re.search(r"_(nrc[ab](?:[1-4]|long))_", os.path.basename(c))
            by_det.setdefault(m.group(1) if m else "z", []).append(c)
        dets, picked = sorted(by_det), []
        while len(picked) < max_files and any(by_det.values()):
            for d in dets:
                if by_det[d]:
                    picked.append(by_det[d].pop(0))
                    if len(picked) >= max_files:
                        break
        cats = picked
    need = {"skycoord_centroid", "dra", "ddec", "flux_fit"}
    tabs = []
    for c in cats:
        try:
            t = Table.read(_used(c, f"per-exposure daophot ({filt})"))
        except (OSError, ValueError):
            continue
        if need.issubset(set(t.colnames)):
            tabs.append(t["skycoord_centroid", "dra", "ddec", "flux_fit"])
    if not tabs:
        return None
    T = vstack(tabs, metadata_conflicts="silent")
    sc = T["skycoord_centroid"]
    sig_ra = np.asarray(T["dra"], float) * 1000.0     # arcsec -> mas
    sig_de = np.asarray(T["ddec"], float) * 1000.0
    flux = np.asarray(T["flux_fit"], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mag = -2.5 * np.log10(flux)
    good = (np.isfinite(sc.ra.deg) & np.isfinite(sc.dec.deg) & np.isfinite(sig_ra) &
            np.isfinite(sig_de) & (sig_ra > 0) & (sig_de > 0) & np.isfinite(mag) & (flux > 0))
    if good.sum() < 50:
        return None
    return sc[good], sig_ra[good], sig_de[good], mag[good], flux[good]


def _binned_stat(x, y, width=0.5, minn=15):
    """Median + 16/84 percentile band of ``y`` in fixed-width bins of ``x``.  Bins with fewer
    than ``minn`` points are dropped.  Returns (med, p16, p84, centre) arrays or (None,)*4."""
    g = np.isfinite(x) & np.isfinite(y) & (y > 0)
    x, y = x[g], y[g]
    if x.size < minn:
        return None, None, None, None
    edges = np.arange(np.floor(x.min() / width) * width,
                      np.ceil(x.max() / width) * width + width, width)
    idx = np.digitize(x, edges)
    ctr, med, p16, p84 = [], [], [], []
    for b in range(1, len(edges)):
        m = idx == b
        if m.sum() < minn:
            continue
        ctr.append(0.5 * (edges[b - 1] + edges[b]))
        med.append(np.median(y[m]))
        p16.append(np.percentile(y[m], 16)); p84.append(np.percentile(y[m], 84))
    if len(ctr) < 3:
        return None, None, None, None
    return np.array(med), np.array(p16), np.array(p84), np.array(ctr)


def _binned_rms(x, r, width=0.5, minn=15):
    """RMS of ``r`` (per-star residual magnitude, mas) in fixed-width bins of ``x``.
    Returns (rms, centre) arrays or (None, None)."""
    g = np.isfinite(x) & np.isfinite(r)
    x, r = x[g], r[g]
    if x.size < minn:
        return None, None
    edges = np.arange(np.floor(x.min() / width) * width,
                      np.ceil(x.max() / width) * width + width, width)
    idx = np.digitize(x, edges)
    ctr, rms = [], []
    for b in range(1, len(edges)):
        m = idx == b
        if m.sum() < minn:
            continue
        ctr.append(0.5 * (edges[b - 1] + edges[b]))
        rms.append(float(np.sqrt(np.mean(r[m] ** 2))))
    if len(ctr) < 3:
        return None, None
    return np.array(rms), np.array(ctr)


def _offset_failure_reason(o: Observation, filt, jsc, ref_sc, bulk):
    """Explain WHY the JWST<->VIRAC offset is unmeasurable, as specifically as the data allow --
    the user's ask: not a bare "FAILURE" but the actual cause (issue #7).  Order: no catalog, no
    reference, disjoint footprints, then (both overlap, still no peak) report what IS known and say
    the cause is undetermined.  It does NOT assert a magnitude-range mismatch it never measured."""
    if jsc is None:
        # _jwst_positions already tried release-merged -> MAST -> per-filter DAO, so nothing usable
        # exists on disk for this obs+filter.
        return (f"no release, MAST, or per-filter DAO catalog with usable positions for {filt} "
                f"yet — this observation is not catalogued")
    if ref_sc is None:
        return "no VIRAC reference catalogue for this field/epoch"
    # Both catalogues exist but produced no matches: is it a footprint or a content problem?  The
    # footprint boxes below assume no RA wrap; every GC/registry field is far from RA=0, but a
    # wrap-straddling field would give a bogus box -- guard it rather than emit a wrong verdict.
    jra = jsc.ra.deg; rra = ref_sc.ra.deg
    ra_wrap = (float(np.nanmax(jra)) - float(np.nanmin(jra)) > 180.0 or
               float(np.nanmax(rra)) - float(np.nanmin(rra)) > 180.0)
    jd = (float(np.nanmin(jsc.dec.deg)), float(np.nanmax(jsc.dec.deg)))
    rd = (float(np.nanmin(ref_sc.dec.deg)), float(np.nanmax(ref_sc.dec.deg)))
    if not ra_wrap:
        jr = (float(np.nanmin(jra)), float(np.nanmax(jra)))
        rr = (float(np.nanmin(rra)), float(np.nanmax(rra)))
        if (min(jd[1], rd[1]) - max(jd[0], rd[0]) <= 0) or (min(jr[1], rr[1]) - max(jr[0], rr[0]) <= 0):
            return (f"the JWST footprint (RA {jr[0]:.3f}–{jr[1]:.3f}, Dec {jd[0]:.3f}–{jd[1]:.3f}) and the "
                    f"VIRAC reference (RA {rr[0]:.3f}–{rr[1]:.3f}, Dec {rd[0]:.3f}–{rd[1]:.3f}) do not "
                    f"overlap on the sky — the reference covers a different region")
    pr = (bulk or {}).get("peak_ratio", 0.0)
    npairs = (bulk or {}).get("npairs")
    # Report the MEASURED counts (JWST sources, VIRAC reference stars, matched pairs) rather than
    # naming one of several possible causes -- the failure could be too few reference stars, too few
    # JWST sources, or a genuine no-peak, and this function did not distinguish them.
    counts = (f"{len(jsc)} JWST sources vs {len(ref_sc)} VIRAC reference stars in the footprint"
              + (f", {npairs} pairs within the {aa.XMAXSEP.to('arcsec').value:.1f}\" search radius"
                 if npairs is not None else "")
              + (f" of which {(bulk or {}).get('npeak')} land in the peak bin"
                 if (bulk or {}).get("npeak") is not None else ""))
    # Report the JWST magnitude range if we have it; do NOT claim a VIRAC comparison that was not run.
    jmag = _jwst_sources(o, filt)[1]
    mag_note = ""
    if jmag is not None and np.isfinite(jmag).any():
        mag_note = (f"  (JWST {filt} spans {np.nanpercentile(jmag, 1):.1f}–{np.nanpercentile(jmag, 99):.1f} "
                    f"mag; no VIRAC magnitude comparison was made.)")
    if pr >= aa.MIN_PEAK_RATIO:
        # A confident whole-field peak exists while the per-cell fallback found none.  Report that;
        # printing "peak_ratio {>=4} < 4" here would contradict itself.
        return (f"a whole-field cross-correlation peak exists (peak_ratio {pr:.2f} ≥ "
                f"{aa.MIN_PEAK_RATIO}) but no cell yielded a peak of its own ({counts}).{mag_note}")
    return (f"footprints overlap but no common-star histogram peak (peak_ratio {pr:.2f} < "
            f"{aa.MIN_PEAK_RATIO}); {counts}. The cause was not determined here.{mag_note}")


# A cell whose offset differs from the field value by more than this (mas) is "deviating".  Set at
# the 15-30 mas release tolerance, well below the 75 mas absolute gate: a field whose offset varies
# by more than this across the mosaic falls outside survey noise however small its field value.
_CELL_SPREAD_MAX = 30.0
# A coherent (adjacency-confirmed) deviating region holding more than this FRACTION of the measured
# sources fails the consistency gate.  Small, because a real ~100 mas sub-region offset ruins the
# proper motions of the stars in it even at a few percent of the catalog.
_CELL_BAD_FRAC = 0.02
# Require at least this fraction of the field's sources to sit in cells with a measurable peak,
# else the field is too sparsely sampled to pass.
_CELL_MIN_COVERAGE = 0.5
# How many measured cells the per-cell map needs before its spatial verdict is CONCLUSIVE, i.e.
# before a PASS may be read as "the spatial-consistency check ran and found nothing".  This is a
# statement about the map's resolving power, and it is deliberately NOT part of the consistency
# verdict itself (issue #66): making `consistent` False for want of cells inverted the gate, since
# a 2x2 grid with 3 of 4 cells measured hard-failed while a field too sparse for any 2x2 cell fell
# back to 1x1, bypassed the per-cell test entirely and passed.  Better sampling then scored worse.
# The adjacency test still runs and can still FAIL an under-sampled grid on real evidence; what an
# under-sampled grid may not do is manufacture a failure out of its own thinness.
_CELL_MIN_CONCLUSIVE = 4
# Low peak floor: a cell qualifies once it has SOME peak above chance.  aa.MIN_PEAK_RATIO (4.0)
# anti-correlates with source count -- the background it divides by, median(H[H>0]), grows with the
# chance-pair count -- so a 4.0 cut keeps the SPARSE cells and drops the dense ones, which makes the
# verdict depend on which side of a defect happens to be sparse (o046 vs o049; PR #54 review).  This
# floor accepts any real peak; the cells are then weighted by SOURCE COUNT and judged for
# consistency by adjacency (below), neither of which depends on the density-biased ratio.
_CELL_PR_FLOOR = 1.5
# A cell offset farther than this from the source-weighted field consensus is not a believable tie
# (a real tie, even with distortion or a sub-region discontinuity, does not jump ~arcsec between
# cells).  Used ONLY together with the weight floor below to drop spurious low-occupancy xcorr peaks;
# a genuine, well-populated discontinuity is kept and judged by the adjacency test.  4x the 75 mas gate.
_CELL_SPURIOUS_MAX = 300.0
# ...and only when the far cell holds less than this fraction of the measured sources, so a real,
# well-populated deviating region is flagged (adjacency test), never silently discarded.
# Separate constant from the pass-gate tolerance (_CELL_BAD_FRAC): this is the pre-statistics
# discard threshold for a low-occupancy spurious cell, a different decision that happens to share a
# value today (PR #101 review -- do not re-collapse them onto one name).
_CELL_SPURIOUS_WT = 0.02
# When the SURVIVING cells (after spurious rejection) still scatter by more than this, the per-cell
# histogram-peak method has broken down wholesale -- not a real spatial discontinuity (which spans a
# few cells at ~tens of mas) but noise, ~arcsec of it (cloudef o005: 16 cells scatter 1783 mas while
# clean isolated stars tie the field to 12 mas).  A field that scatters this far between cells is not
# measuring a tie; defer to the clean isolated-star bulk instead of reporting the garbage and failing
# on a phantom discontinuity.  Well above any real mis-registration + distortion (gc2211 o050's real
# discontinuity is ~58 mas), well below the breakdown regime.
_CELL_SPREAD_ABSURD = 300.0
# Trust the isolated-star bulk as the override only when it rests on a solid clean sample.
_ISO_OVERRIDE_MIN_N = 50
# --- the PAIR floors, chosen on pair counts and independent of the star floors above (issue #65) ---
# Total pairs within the xcorr search radius.  A sanity floor only: it scales with the product of
# the two densities and the search area, so at GC crowding it is never the binding gate (measured
# 2026-08-25: sickle 2x2 cells 39k-46k pairs, brick 4x4 cells 13k-48k).  Held at the most permissive
# of the values the rungs used to inherit from ``min_src`` (300/150/100), so no rung tightens.
_CELL_MIN_PAIRS = 100
# Pairs in the PEAK BIN: how many common stars actually support the offset the cell reports.  THIS
# is the floor that means something -- a cell can hold 40 000 chance pairs and a peak built on five
# stars.  Real cells measure 37-55 (sickle 2x2), 44-114 (brick 4x4), 156 (sickle whole field), so 10
# sits ~4x below the thinnest measured real cell while rejecting a peak no star population supports.
_CELL_MIN_PEAK_PAIRS = 10


def _cell_grid(jsc, ref_sc, ncell, min_src, pr_floor=_CELL_PR_FLOOR, min_pairs=_CELL_MIN_PAIRS,
               min_peak_pairs=_CELL_MIN_PEAK_PAIRS):
    """One ``ncell`` x ``ncell`` pass of the per-cell xcorr offset (see ``_cell_offsets``).

    FOUR DISTINCT thresholds, each on its own quantity, each chosen for that quantity.  Collapsing
    them into one constant is what produced the _ab_overlap 9.6x inflation, by counting stars where
    pairs were meant:
      * ``min_src`` -- minimum STAR occupancy required of BOTH the JWST cell and the (2"-margin)
        reference crop before xcorr is attempted.  At GC density the VIRAC *reference* crop is the
        binding one, since VIRAC is far sparser than JWST: a cell can hold 1000+ JWST sources and
        still fall short of ``min_src`` reference stars, in which case xcorr is never called.  That
        is why sickle's 4x4 cells drop with peak_ratio=None -- the REFERENCE stars ran out.
      * ``pr_floor`` -- minimum xcorr peak_ratio (peak height / chance background) to trust a peak.
      * ``min_pairs`` -- minimum TOTAL pairs inside the xcorr search radius (``aa.xcorr``'s
        ``npairs``).  A star count and a pair count are different quantities: this one used to
        default to ``min_src``, which made one number gate three things and left the pair threshold
        an accident of the star threshold.  It is now an explicit constant the caller passes.
      * ``min_peak_pairs`` -- minimum pairs in the PEAK BIN (``aa.xcorr``'s ``npeak``), i.e. the
        common stars supporting the reported offset.  This is the pair floor with teeth; the total
        count above is dominated by chance pairs at GC density.

    Returns (cells, dropped)."""
    ra = jsc.ra.deg; dec = jsc.dec.deg
    rra = ref_sc.ra.deg; rde = ref_sc.dec.deg
    # RA-wrap guard: a footprint straddling RA=0 would give bogus linear bins (no GC field does).
    if float(np.nanmax(ra) - np.nanmin(ra)) > 180.0:
        ncell = 1
    re_ = np.linspace(ra.min(), ra.max(), ncell + 1)
    de_ = np.linspace(dec.min(), dec.max(), ncell + 1)
    mrg = 2.0 / 3600.0
    cells, dropped = [], []
    for i in range(ncell):
        for j in range(ncell):
            m = (ra >= re_[i]) & (ra <= re_[i + 1]) & (dec >= de_[j]) & (dec <= de_[j + 1])
            n = int(m.sum())
            if n < min_src:                          # too few JWST sources in the cell
                continue
            cra, cdec = 0.5 * (re_[i] + re_[i + 1]), 0.5 * (de_[j] + de_[j + 1])
            rm = ((rra >= re_[i] - mrg) & (rra <= re_[i + 1] + mrg) &
                  (rde >= de_[j] - mrg) & (rde <= de_[j + 1] + mrg))
            n_ref = int(rm.sum())
            xc = aa.xcorr(jsc[m], ref_sc[rm]) if n_ref >= min_src else None
            npeak = int(xc.get("npeak", 0)) if xc else 0
            if (xc and xc.get("peak_ratio", 0) >= pr_floor
                    and xc.get("npairs", 0) >= min_pairs and npeak >= min_peak_pairs):
                cells.append(dict(i=i, j=j, ra=cra, dec=cdec, dra=float(xc["dra"]),
                                  dde=float(xc["ddec"]), off=float(xc["off"]),
                                  peak_ratio=float(xc["peak_ratio"]), n=n, n_ref=n_ref,
                                  npairs=int(xc["npairs"]), npeak=npeak))
            else:
                # record WHY it dropped: no reference stars to correlate against, a peak no star
                # population supports, or a real no-peak.  Naming the pair floors separately keeps
                # "the reference ran out" distinguishable from "the peak rests on five stars".
                if n_ref < min_src:
                    reason = "too few reference stars"
                elif xc and xc.get("npairs", 0) < min_pairs:
                    reason = "too few pairs in the search radius"
                elif xc and npeak < min_peak_pairs:
                    reason = "too few pairs supporting the peak"
                else:
                    reason = "no clear peak"
                dropped.append(dict(i=i, j=j, ra=cra, dec=cdec, n=n, n_ref=n_ref, reason=reason))
    return cells, dropped


def _cell_offsets(jsc, ref_sc, ncell=4, min_per_cell=300):
    """Measure the JWST-minus-VIRAC offset in an ``ncell`` x ``ncell`` spatial grid over the JWST
    footprint, each cell by the xcorr HISTOGRAM PEAK against the local reference (cropped to the
    cell + a 2" margin).  A field-wide nearest-neighbour median reads SMALLER the further the frame
    is displaced (~1.8 mas at a 2" shift; PR #54 review), so it is unusable here.

    ADAPTIVE: a small or sparse field (e.g. sickle jw03958-o007, a sub640 subarray) can have a
    clean WHOLE-FIELD peak and still hold too few *reference* stars per 4x4 cell to attempt xcorr.
    Gating on the fine grid alone then red-flags a perfectly measurable field (issue #13; sickle's
    4x4 cells hold 1000+ JWST sources but only ~200 VIRAC reference stars, below the 300 crop
    floor).  So when the requested grid yields no cell, fall back to progressively coarser grids,
    each cell spanning more reference stars, down to a single whole-field cell measured under the
    confident-peak gate (``aa.MIN_PEAK_RATIO``).  A handful of common stars measures a field
    offset; the fine grid adds the spatial information on top of it.

    Only the STAR floor and the peak-ratio floor step down across the rungs: a coarser cell spans
    more sky, so what it takes to call a cell occupied changes with the rung.  The PAIR floors do
    not -- how many common stars it takes to believe a histogram peak is a property of the peak,
    not of the grid -- so both are passed as the same explicit constants at every rung (issue #65).

    Returns (cells, dropped, grid_used).  ``grid_used`` is the ncell of the grid that produced the
    measurement (1 = whole-field fallback, carrying no per-cell spatial information), so the caller
    can set the coverage/consistency gates from it directly."""
    attempts = [(ncell, min_per_cell, _CELL_PR_FLOOR)]
    if ncell > 2:
        attempts.append((2, 150, _CELL_PR_FLOOR))
    attempts.append((1, 100, aa.MIN_PEAK_RATIO))     # whole-field offset, confident peak required
    last_dropped = []
    for nc, mpc, prf in attempts:
        cells, dropped = _cell_grid(jsc, ref_sc, nc, mpc, prf,
                                    min_pairs=_CELL_MIN_PAIRS,
                                    min_peak_pairs=_CELL_MIN_PEAK_PAIRS)
        last_dropped = dropped
        if cells:
            return cells, dropped, nc
    return [], last_dropped, 0


def _cell_consistency(cells, dropped):
    """Combine the per-cell JWST-minus-reference offsets into one field offset plus a
    spatial-consistency verdict.

    * ``off_dra``/``off_dde`` are each a WEIGHTED MEDIAN over cells, weighted by the cell's source
      count: sort the cells by that component and take the value at which the cumulative source
      count crosses half the total.  Weighting by source count makes a cell holding a tenth of the
      catalog count for a tenth of the catalog.  The two components are taken SEPARATELY and then
      combined as ``off_med = hypot``, so ``off_med`` is the length of the component-wise median
      vector.  Four cells at (+50, 0), (-50, 0), (0, +50), (0, -50) mas therefore give
      ``off_med = 0`` while every cell sits 50 mas from the field value; the adjacency test below
      is what catches that arrangement.
    * a cell is DEVIATING when its offset differs from the field value by more than
      ``_CELL_SPREAD_MAX``, and CONFIRMED only when an orthogonally-adjacent cell also deviates: a
      real sub-region discontinuity spans several cells, while a lone mis-peaked cell (one 544 mas
      cell amid 9 mas neighbours) is a measurement failure in that cell and leaves the frame usable.
    * consistent = the confirmed-deviating cells hold < ``_CELL_BAD_FRAC`` of the measured sources
      AND enough of the field was measurable (coverage >= ``_CELL_MIN_COVERAGE``).

    Returns a dict of the numbers plus per-cell ``deviating``/``confirmed`` flags for plotting."""
    if not cells:
        return dict(n_cells=0, consistent=False, spatial_conclusive=False)
    def _wmed(v, w):
        o = np.argsort(v); vs, ws = v[o], w[o]; cw = np.cumsum(ws)
        return float(vs[np.searchsorted(cw, 0.5 * cw[-1])])

    # Reject SPURIOUS cells before any stat.  A frame tie -- even with distortion or a real
    # sub-region discontinuity -- does not jump hundreds of mas between cells; per-cell dRA/dDec that
    # differ that much are not a tie.  A cell far from the SOURCE-WEIGHTED consensus while holding
    # only a tiny fraction of the sources is a spurious per-cell xcorr peak (few JWST sources against
    # a dense reference -> an accidental histogram bump that clears the low pr floor), not a
    # measurement.  Drop it into ``dropped`` so it neither pollutes the map nor inflates the spread;
    # the consensus is source-weighted, so the dense trustworthy cells define it and the spurious
    # low-occupancy cells cannot move it.  A real, high-weight discontinuity is NOT rejected (weight
    # floor) -- it stays and is judged by the adjacency test.  (issue #37: cloudef o002 had 4 edge
    # cells at 0.6-2.3" amid 3 dense cells consistent at ~150 mas.)
    cells, dropped = list(cells), list(dropped)
    dra0 = np.array([c["dra"] for c in cells]); dde0 = np.array([c["dde"] for c in cells])
    ns0 = np.array([c["n"] for c in cells], float)
    cdra, cdde = _wmed(dra0, ns0), _wmed(dde0, ns0)
    resid0 = np.hypot(dra0 - cdra, dde0 - cdde)
    spurious = (resid0 > _CELL_SPURIOUS_MAX) & (ns0 / ns0.sum() < _CELL_SPURIOUS_WT)
    n_spurious = int(spurious.sum())
    if n_spurious and not spurious.all():         # never empty the whole set (pathological)
        for k in np.where(spurious)[0]:
            c = cells[k]
            dropped.append(dict(i=c["i"], j=c["j"], ra=c["ra"], dec=c["dec"], n=c["n"],
                                n_ref=c.get("n_ref"),
                                reason="spurious peak (offset inconsistent with field consensus)"))
        cells = [c for k, c in enumerate(cells) if not spurious[k]]
    else:
        n_spurious = 0

    dra = np.array([c["dra"] for c in cells]); dde = np.array([c["dde"] for c in cells])
    ns = np.array([c["n"] for c in cells], float)
    mdra, mdde = _wmed(dra, ns), _wmed(dde, ns)
    off_med = float(np.hypot(mdra, mdde))
    dev = np.hypot(dra - mdra, dde - mdde)
    deviating = dev > _CELL_SPREAD_MAX
    ij = {(c["i"], c["j"]): k for k, c in enumerate(cells)}
    confirmed = np.zeros(len(cells), bool)
    for k, c in enumerate(cells):
        if not deviating[k]:
            continue
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = ij.get((c["i"] + di, c["j"] + dj))
            if nb is not None and deviating[nb]:
                confirmed[k] = True
                break
    meas_n = float(ns.sum())
    drop_n = float(sum(d["n"] for d in dropped))
    coverage = meas_n / (meas_n + drop_n) if (meas_n + drop_n) else 0.0
    bad_frac = float(ns[confirmed].sum() / meas_n) if meas_n else 0.0
    # How much the cells disagree with each other.  This is a SPREAD and is reported as one.  The
    # consistency verdict comes from the minority-sensitive adjacency test above, since a robust
    # spread is by construction blind to a small number of deviating cells.
    #
    # It stays a spread.  ``off_med / (spread / sqrt(n_cells))`` was reported here as "Nsigma from
    # zero"; that ratio sits at ~1.1 (n>=9) or ~1.5 (n=4) whenever the true offset is zero, whatever
    # the scale of the scatter, because ``off_med`` is a positive-definite length built from the
    # same two medians whose sampling error is the denominator.  It therefore reported "1 sigma"
    # for a 780 mas offset -- a number that carried no information about the offset.  It also
    # shrinks as sqrt(n_cells) while the error that dominates here (the several-mas pull of the
    # dense reference on every cell's histogram peak) is common to all cells and holds steady as
    # cells are added.  Stage 8 measures its significance against
    # a shuffled-position null for the same reason.
    spread = float(np.hypot(aa.mad_std(dra), aa.mad_std(dde))) if len(cells) >= 2 else None
    # The consistency verdict is the ADJACENCY evidence plus coverage, at whatever cell count the
    # grid yielded.  Whether that verdict is conclusive is reported separately as
    # ``spatial_conclusive`` (issue #66); the caller ticks the checklist off that flag and gates the
    # PASS off this one, so a thin grid stays un-ticked without being failed.
    consistent = bool(bad_frac < _CELL_BAD_FRAC and coverage >= _CELL_MIN_COVERAGE)
    spatial_conclusive = bool(len(cells) >= _CELL_MIN_CONCLUSIVE)
    return dict(off_med=off_med, off_dra=mdra, off_dde=mdde, spread=spread,
                n_cells=len(cells), n_dropped=len(dropped), n_deviating=int(deviating.sum()),
                n_confirmed=int(confirmed.sum()), n_spurious=n_spurious, bad_src_frac=bad_frac,
                coverage=coverage, consistent=consistent,
                spatial_conclusive=spatial_conclusive, deviating=deviating, confirmed=confirmed,
                cells=cells, dropped=dropped)     # spurious-filtered; caller plots THESE


def _dataset_label(metrics):
    """Short label naming WHICH catalogue a stage-4/5 plot is built from (jicama mN / DAO / MAST),
    so the reader is never left guessing the data source."""
    s = str(metrics.get("source", ""))
    if "dao" in s.lower():
        return "per-filter DAO positions"
    if s.startswith("release"):
        m = _MLEVEL_RE.search(s)
        return f"jicama m{m.group(1)}" if m else ("jicama m8" if "m8" in s.lower() else "jicama")
    if "mast" in s.lower():
        return "MAST catalogue"
    return "jicama catalogue"


def _source_label_from_path(path):
    """Short data-source token for a product PATH, so every stage figure can name what it was built
    from: MAST products, our jicama catalogue (with its pipeline m-level), peppar / JWST1PASS /
    MIRI.  Returns e.g. 'MAST L3', 'jicama-m3', 'peppar', 'JWST1PASS', 'MIRI i2d', or 'pipeline'."""
    b = os.path.basename(str(path or "")).lower()
    if not b:
        return "unknown"
    if "matchup" in b or "jwst1pass" in b:
        return "JWST1PASS"
    if "peppar" in b:
        return "peppar"
    if "mastdownload" in str(path).lower() or "mast_fits" in str(path).lower():
        return "MAST i2d" if b.endswith("_i2d.fits") else "MAST L3"
    if "virac" in b or "refcat" in b or "gaia" in b:
        return "VIRAC/Gaia ref"
    # a MIRI i2d carries no catalogue m-level; a MIRI CATALOGUE is one of our jicama products, so
    # it keeps the m-level (checked below) with a MIRI tag rather than collapsing to a bare "MIRI"
    # that could not be told from a MAST or unknown-origin MIRI catalogue.
    if "miri" in b and b.endswith("_i2d.fits"):
        return "MIRI i2d"
    m = re.search(r"_m(\d+)_", b)
    if m:
        level = f"jicama-m{m.group(1)}"
    elif "mergedcat" in b or "-merged_cat" in b:
        level = "jicama-m3"
    elif "-merged" in b:
        level = "jicama-merged"
    elif "miri" in b:
        level = "jicama"                       # a MIRI catalogue with no m-level token
    else:
        return "pipeline"
    return f"{level} MIRI" if "miri" in b else level


def _offset_summary_figure(o: Observation, sw, jsc, ref_sc, src_label, out_name):
    """A compact per-cell offset of a JWST catalogue against VIRAC, shared by stage 7's jicama view
    (stage 4 runs the fuller version for MAST).  Reuses the same offset primitives -- ``_cell_offsets``
    / ``_cell_consistency`` / ``aa.same_star_tie`` / ``_offset_cloud`` -- so the two stay in step.
    Returns ``(png_path, submetrics)`` or ``(None, {})`` when it cannot be measured (no red flag)."""
    from matplotlib.patches import Circle
    import matplotlib as mpl
    if jsc is None or ref_sc is None:
        return None, {}
    cells, dropped, grid_used = _cell_offsets(jsc, ref_sc)
    if not cells:
        return None, {}
    cc = _cell_consistency(cells, dropped)
    cells = cc["cells"]
    # Field offset from the xcorr peak refined by a same-star tie on the RESIDUAL (_bulk_offset).
    # A bare same_star_tie here collapses toward 0 for a DEEP catalogue whose real offset is a
    # sizeable fraction of its 0.05" radius (jw10678 o132 jicama: bare tie 13.5 mas, true ~66) and
    # would understate a real mis-registration; _bulk_offset does not.
    cloud = _bulk_offset(jsc, ref_sc)
    # No confident whole-field xcorr peak -> the field offset is UNMEASURABLE from this selection.
    # The per-cell weighted median is NOT a substitute: cells pass a looser peak floor
    # (_CELL_PR_FLOOR), and with no real peak each cell locks onto its own noise spike.  jw10678
    # o112 (rebuilt m8): cells at 600-2200 mas in random directions gave a 464 mas "field offset"
    # that overwrote stage 7's measured 6.4 mas and was published as a real mis-registration.
    off_med = float(cloud[2]) if cloud is not None else None
    sub = dict(offset_med_mas=off_med, offset_scatter_mas=cc["spread"], n_cells=cc["n_cells"],
               cell_coverage=cc["coverage"], source=src_label,
               offset_unmeasurable=cloud is None)
    fig, ax = _fig(1, 2, 6.4, 5.4)
    fig.subplots_adjust(wspace=0.5, top=0.84, bottom=0.14)
    a0 = ax[0][0]
    NCELL = grid_used or 4
    ra_all = jsc.ra.deg
    dec_all = jsc.dec.deg
    if float(np.nanmax(ra_all) - np.nanmin(ra_all)) > 180.0:      # RA-wrap guard
        NCELL = 1
    re_ = np.linspace(np.nanmin(ra_all), np.nanmax(ra_all), NCELL + 1)
    de_ = np.linspace(np.nanmin(dec_all), np.nanmax(dec_all), NCELL + 1)
    grid = np.full((NCELL, NCELL), np.nan)
    for c in cells:
        grid[c["i"], c["j"]] = c["off"]
    cmap = mpl.colormaps["inferno"].copy()
    cmap.set_bad("white")
    gmax = float(np.nanmax(grid)) if np.isfinite(grid).any() else 0.0
    vmax = min(3.0 * aa.THRESH["absolute"], max(10.0, 1.1 * gmax))
    im0 = a0.imshow(grid.T, origin="lower", extent=[re_[0], re_[-1], de_[0], de_[-1]],
                    aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
    fig.colorbar(im0, ax=a0, label="offset in cell [mas]", shrink=0.85)
    a0.set_xlabel("RA [deg]")
    a0.set_ylabel("Dec [deg]")
    a0.invert_xaxis()
    a0.set_title(f"per-cell offset: {cc['n_cells']} cells, field {cc['off_med']:.0f} mas", fontsize=8)
    a1 = ax[0][1]
    if cloud is not None:
        dra, dde, _bulk = cloud
        a1.scatter(dra, dde, s=4, alpha=0.3, color="#4477aa")
        a1.plot(float(np.median(dra)), float(np.median(dde)), "k+", ms=14, mew=2)
    if aa.THRESH["absolute"] > 0:
        a1.add_patch(Circle((0, 0), aa.THRESH["absolute"], fill=False, ec="r", ls=":", lw=0.9))
    a1.axhline(0, color="k", lw=0.4)
    a1.axvline(0, color="k", lw=0.4)
    a1.set_aspect("equal")
    a1.set_xlabel("ΔRA [mas]")
    a1.set_ylabel("ΔDec [mas]")
    a1.set_title(f"offset from VIRAC {off_med:.1f} mas (xcorr + same-star residual)" if off_med is not None
                 else "offset from VIRAC UNMEASURABLE (no confident whole-field xcorr peak)", fontsize=8)
    fig.suptitle(f"{o.target} {o.obsid} — {sw} jicama − VIRAC offset", fontsize=11)
    fig.text(0.5, 0.005, f"Data source: {_dataset_label(sub)}", ha="center", fontsize=8, color="0.4")
    return _save(fig, out_name), sub


def _add_marginals(ax, x, y, color="#4477aa", bins=40, weights=None):
    """Attach top (x) and right (y) marginal histograms to ``ax`` as inset axes locked to its
    data limits, so the 1-D ΔRA / ΔDec distributions are shown alongside the 2-D scatter/hexbin
    on the positional-offset panels.  The insets sit just outside the axes; the caller must leave
    top/right room (wspace/hspace) so they do not collide with a neighbour or the panel title."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    w = np.asarray(weights, float) if weights is not None else None
    gx = np.isfinite(x); gy = np.isfinite(y)
    axt = ax.inset_axes([0.0, 1.02, 1.0, 0.16])
    axr = ax.inset_axes([1.02, 0.0, 0.16, 1.0])
    if gx.any():
        axt.hist(x[gx], bins=bins, color=color, weights=(w[gx] if w is not None else None))
    axt.set_xlim(ax.get_xlim()); axt.axis("off")
    if gy.any():
        axr.hist(y[gy], bins=bins, orientation="horizontal", color=color,
                 weights=(w[gy] if w is not None else None))
    axr.set_ylim(ax.get_ylim()); axr.axis("off")
    return axt, axr


# A confident histogram-peak field offset that sits farther than this from the clean isolated-star
# offset is not the true bulk: at GC density against a SPARSE reference the pairwise-offset histogram
# grows spurious lobes, and the peak can land on one (cloudef o002: peak 153 mas at (-142,+57) while
# unambiguous isolated matches sit at (+68,-39), ~78 mas -- opposite direction).  Flagged low-confidence.
_BULK_DISAGREE_MAX = 50.0


def _mast_catalog_positions(o: Observation, filt):
    """(SkyCoord, flux) from the MAST-delivered STScI L3 source catalogue (``*_<filt>_cat.ecsv`` or
    ``.fits``), the pipeline-independent reference.  Handles the pupil-filter naming (F162M ships as
    ``f150w2-f162m``) and any tile token (t001/t002).  None if not on disk (download separately)."""
    import astropy.units as u
    from astropy.table import Table
    from astropy.coordinates import SkyCoord
    if not filt:
        return None
    fl = filt.lower()
    hits = []
    for ext in ("ecsv", "fits"):
        # TARGETED patterns (NOT a recursive ``**`` walk of the whole mastDownload tree, which is
        # enormous and made stage 4 hang): the MAST L3 catalogue sits one product-dir deep.
        pats = [q for root in _mast_roots(o, cross_field=False)
                for q in (f"{root}/mastDownload/JWST/{o.obsid}_t*_nircam_*{fl}*/"
                          f"{o.obsid}_t*_nircam_*{fl}*_cat.{ext}",
                          f"{root}/MAST_FITS/{o.obsid}_t*_nircam_*{fl}*_cat.{ext}")]
        for pat in pats:
            hits += [p for p in glob.glob(pat)
                     if not any(s in os.path.basename(p).lower()
                                for s in ("nrca", "nrcb", "destreak", "segm"))]
        if hits:
            break
    # Nothing local: DOWNLOAD it (guarded) rather than return None -> a missing MAST catalogue is
    # fetched, not treated as absent.  No-ops for every current field (catalogues already on disk).
    best = sorted(hits)[-1] if hits else _download_mast_l3_catalog(o, filt)
    if not best:
        return None
    try:
        t = Table.read(best)
    except (OSError, ValueError):
        return None
    if "sky_centroid" in t.colnames:
        sc = SkyCoord(t["sky_centroid"])
    elif "sky_centroid.ra" in t.colnames:
        sc = SkyCoord(np.asarray(t["sky_centroid.ra"], float) * u.deg,
                      np.asarray(t["sky_centroid.dec"], float) * u.deg)
    else:
        return None
    fcol = next((c for c in ("aper_total_flux", "aper70_flux", "aper50_flux", "aper30_flux")
                 if c in t.colnames), None)
    flux = np.asarray(t[fcol], float) if fcol else np.ones(len(sc))
    g = np.isfinite(sc.ra.deg) & np.isfinite(sc.dec.deg)
    return (sc[g], flux[g]) if int(g.sum()) >= 50 else None


def _crossmatch_offset(jsc, ref_sc, restrict_footprint=False):
    """Bulk JWST−VIRAC offset via the pipeline's validated histogram-stacking `measure_offset`
    (sweep + contrast + edge-alias rejection).  Falls back to `aa.xcorr` when the pipeline is not
    installed.  When ``restrict_footprint``, VIRAC is cropped to the JWST footprint first (a small
    single-tile MAST catalogue against the full VIRAC tile otherwise aliases on the footprint-slide
    ridge).  Returns dict(off, dra, dde, contrast, ok, edge, n, source) or None.  Sign convention:
    (JWST − VIRAC), matching stage 4's per-cell offsets."""
    if jsc is None or ref_sc is None or len(jsc) < 50:
        return None
    ref = ref_sc
    if restrict_footprint:
        mrg = 2.0 / 3600.0
        ra, dec = jsc.ra.deg, jsc.dec.deg
        box = ((ref_sc.ra.deg >= ra.min() - mrg) & (ref_sc.ra.deg <= ra.max() + mrg) &
               (ref_sc.dec.deg >= dec.min() - mrg) & (ref_sc.dec.deg <= dec.max() + mrg))
        ref = ref_sc[box]
        if len(ref) < 50:
            return None
    if _pipe_measure_offset is not None:
        import astropy.units as u
        r = _pipe_measure_offset(jsc, ref, confirm_windows=True)   # (JWST − VIRAC) at the peak
        if r is None:
            return None
        edge = float(r.get("window_edge_fraction", 0.0))
        # a peak riding the search-window edge is a footprint-slide alias, not a tie (issue #158);
        # treat it as not-ok even if measure_offset's own gate passed it.
        ok = bool(r["ok"]) and edge < 0.5
        return dict(off=float(r["off"]), dra=float(r["dra"]), dde=float(r["ddec"]),
                    contrast=float(r["contrast"]), ok=ok, edge=edge,
                    window=float(r["window_arcsec"]), n=int(r["npairs"]), source="measure_offset")
    xc = aa.xcorr(jsc, ref)                                        # fallback: single-window histogram
    if xc is None:
        return None
    return dict(off=float(xc["off"]), dra=float(xc["dra"]), dde=float(xc["ddec"]),
                contrast=float(xc["peak_ratio"]), ok=bool(xc["peak_ratio"] >= aa.MIN_PEAK_RATIO),
                edge=0.0, window=float(aa.XMAXSEP.to("arcsec").value), n=int(xc["npairs"]),
                source="xcorr")


def _cell_map_broke_down(spread, iso_off, iso_n):
    """True when the per-cell offset map has broken down wholesale (surviving cells scatter by more
    than ``_CELL_SPREAD_ABSURD``) AND a solid clean isolated-star bulk exists to fall back on.  In
    that state the per-cell histogram peaks are noise, not a tie, and the isolated bulk is the
    trustworthy field offset (cloudef o005: 1783 mas cell scatter vs a 12 mas isolated tie)."""
    return bool(spread is not None and spread > _CELL_SPREAD_ABSURD
                and iso_off is not None and iso_n >= _ISO_OVERRIDE_MIN_N)


def _isolated_bulk(jsc, ref_sc, iso_arcsec=0.5, match_arcsec=0.15, ambig_arcsec=0.4):
    """Bulk JWST−VIRAC offset from CLEAN matches only, as an independent check on the histogram peak:
    isolated JWST stars (nearest other JWST > ``iso_arcsec``) with an unambiguous VIRAC match (nearest
    < ``match_arcsec``, second-nearest > ``ambig_arcsec``).  These do not suffer the nearest-neighbour
    collapse (they are isolated) nor the spurious-peak failure (they are matched one-to-one), so their
    median offset is the true bulk where enough of them exist.  Returns (median_dRA, median_dDec, n) in
    mas, or None if too few clean matches (the frame offset exceeds the match window, so few true
    pairs survive)."""
    import astropy.units as u
    if jsc is None or ref_sc is None or len(jsc) < 100 or len(ref_sc) < 50:
        return None
    _i, ss, _d = jsc.match_to_catalog_sky(jsc, nthneighbor=2)
    j = jsc[ss > iso_arcsec * u.arcsec]
    if len(j) < 20:
        return None
    i1, s1, _ = j.match_to_catalog_sky(ref_sc, nthneighbor=1)
    _i2, s2, _ = j.match_to_catalog_sky(ref_sc, nthneighbor=2)
    keep = (s1 < match_arcsec * u.arcsec) & (s2 > ambig_arcsec * u.arcsec)
    n = int(keep.sum())
    if n < 15:
        return None
    jm, rm = j[keep], ref_sc[i1[keep]]
    cosd = float(np.cos(np.radians(float(np.median(jm.dec.deg)))))
    dra = (jm.ra - rm.ra).to(u.mas).value * cosd
    dde = (jm.dec - rm.dec).to(u.mas).value
    return float(np.median(dra)), float(np.median(dde)), n


def _catalog_vs_alignment_age(o: Observation, src):
    """(catalog_date, alignment_date, catalog_name) ISO strings for the staleness check, or Nones.

    Stage 4 reads a merged/release catalog whose ``skycoord_ref`` bakes in whatever frame tie was
    current WHEN THE MERGE RAN.  If that catalog is older than the field's current alignment (the
    VIRAC2-locked offsets table the reduction now uses), the merge predates the re-tie, so the
    absolute offset it shows is the OLD tie -- not the data on disk (cloudef: the read merged catalog
    is 2026-07-01, the offsets table 2026-08; the per-filter August products are ~16 mas off VIRAC
    while this stale merge reads ~150).  Reduction fix: re-run the cross-band merge."""
    import datetime
    if not src or "release:" not in src:
        return None, None, None
    name = src.split("release:", 1)[1].split(" [", 1)[0].strip()
    cp = _fglob(o, f"catalogs/{glob.escape(name)}")
    cpath = cp[0] if cp else os.path.join(BASE, o.field, "catalogs", name)
    # Compare against the OPERATIVE alignment table only -- not the newest of every CSV in the dir,
    # since an older per-filter/VVV table would otherwise set the bar (PR #101 review).
    #
    # Which table is operative depends on the field.  `alignment_config` dispatches each field to
    # either a VIRAC2-locked table (TABLE_LOCKED) or a checkpoint-written consensus table
    # (TABLE_CONSENSUS).  Globbing only for VIRAC2locked made this check a no-op for every
    # consensus-source field -- arches and w51 have no locked table at all, so `offs` was empty and
    # the function returned "not stale" for anything.
    #
    # arches is what this cost: its release catalogue is 2026-06-30 and its consensus table
    # 2026-08-16, so stage 4 reported a 14.8 mas offset and stage 7 an `astrom_improved: False`
    # against a catalogue built seven weeks before the field had any alignment at all.
    #
    # Preference, not union: where a locked table exists it is the operative one and a stale
    # consensus table beside it must not set the bar, which is the PR #101 finding.  The consensus
    # table is consulted only when no locked table exists.
    offs = _fglob(o, "offsets/Offsets_*VIRAC2locked.csv")
    if not offs:
        offs = _fglob(o, "offsets/Offsets_*_consensus.csv")
    if not (os.path.exists(cpath) and offs):
        return None, None, None
    cm = os.path.getmtime(cpath)
    am = max(os.path.getmtime(p) for p in offs)
    if cm >= am - 86400.0:                        # within a day -> not meaningfully stale
        return None, None, None
    iso = lambda t: datetime.datetime.fromtimestamp(t).strftime("%Y-%m-%d")
    return iso(cm), iso(am), name


def _offset_panel_title(off_med, bulk_source, ss, cell_off_med, cc, spread, gate_note):
    """Title for the offset-cloud panel.  Leads with the same-star tie (the unbiased estimator,
    carried in ``off_med``/``bulk_source``) and demotes the per-cell histogram median to a second
    line: the histogram peak against a dense reference is biased several mas (its RA term can flip
    sign per filter), so it belongs on the map, not in the headline.  Extracted so the choice of
    authoritative estimator is pinned by a unit test -- a later simplification back to the histogram
    would misstate the measurement while the metrics stayed correct."""
    sp = f", cells scatter by {spread:.0f} mas" if spread is not None else ""
    hist = f"per-cell histogram median {cell_off_med:.0f} mas over {cc['n_cells']} cells{sp}"
    lead = (f"offset from VIRAC {off_med:.1f} mas [{bulk_source}]"
            + (f" ({ss['npairs']} same-star pairs)" if ss else ""))
    return (f"{lead}\n{hist}\n(colour = sky quadrant; point size ∝ sources; dashed circle = "
            f"cell-to-cell spread; {gate_note}; marginals = per-cell histogram)")


def stage4_offsets(o: Observation, sw):
    """How far the JWST catalog positions sit from the same stars' VIRAC positions, measured
    separately in each of up to 16 spatial cells by the ``xcorr`` histogram peak, plus the
    NRCA-minus-NRCB offset measured without any external catalog.

    Reported as the field offset (the component-wise source-weighted median over cells) with the
    cell-to-cell spread.  A PASS needs a small field offset AND cells that agree with each other:
    one scalar cannot describe a frame whose two halves are registered differently, which is the
    failure this stage exists to catch (PR #54).

    Two versions of the same figure are built.  The PRIMARY one (and the verdict) measures the
    MAST-delivered L3 catalogue, the pipeline-independent tie.  The second measures this
    observation's jicama release catalogue, which carries every jicama astrometric correction,
    through the identical analysis; it goes to the dropdown, with its numbers under
    ``metrics["jicama"]`` (or the reason it was skipped: a field-level catalogue shared by every
    obs, or a read error).  When no MAST catalogue is on disk yet the jicama figure is shown on its
    own and the stage stays ungraded."""
    import astropy.units as u
    metrics = dict(stage=4, sw=sw, offset_med_mas=None)
    path = _mosaic_path(o, sw)
    ref = _refcat_path(o)
    ep = _obs_epoch(o, path)
    ref_sc, _ = (aa.load_reference(_used(ref, "VIRAC2/Gaia reference catalogue"), ep)
                 if (ref and ep) else (None, None))
    # Stage 4 grades the MAST-delivered L3 catalogue against VIRAC -- the pipeline-independent tie.
    # A missing MAST catalogue is a not-yet-delivered state, not a defect, so it is never red-flagged.
    mp = _mast_catalog_positions(o, sw)
    jsc = mp[0] if mp else None
    src = "MAST L3 catalogue"
    metrics["source"] = src
    # The jicama release catalogue, for the second version of the figure.  It is supplementary:
    # a read error on it (a truncated or half-written release FITS) skips the jicama figure and
    # leaves the MAST figure and verdict as they are.
    jpos, jsrc, jic_why = None, None, None
    if ref_sc is not None:
        try:
            jpos, jsrc, jic_why = _stage4_jicama_positions(o, sw)
        except (OSError, ValueError, KeyError) as exc:
            jic_why = f"the jicama release catalogue could not be read ({type(exc).__name__}: {exc})"
    jic_ok = jpos is not None
    if ref_sc is None or (jsc is None and not jic_ok):
        why = ("no MAST L3 catalogue on disk for this filter" if jsc is None
               else "no VIRAC2/Gaia reference catalogue on disk")
        png = _note_figure(o, "stage4", "MAST↔VIRAC OFFSET UNAVAILABLE",
                               f"The positional-offset plot is empty: {why}.")
        metrics.update(available=False, na_reason=why, passed=None, n_cells=0)
        return png, metrics

    # NRCA-minus-NRCB offset, from the per-detector daophot catalogs (module-split).  Measured by
    # the xcorr histogram peak, which recovers offsets out to the 1.5" search radius.  A 0.1"
    # nearest-match would run out of real pairs once the two modules sit more than ~100 mas apart,
    # and its median would collapse toward zero exactly when this gate needs to fire.  Omitted when
    # the per-detector catalogs for both modules are absent.  It is independent of which catalogue
    # is measured against VIRAC, so both versions of the figure share it.
    a_sc, b_sc, _minfo = _module_positions(o, sw)
    im = None
    if a_sc is not None and b_sc is not None and len(a_sc) >= 50 and len(b_sc) >= 50:
        xc = aa.xcorr(a_sc, b_sc, maxsep=1.5 * u.arcsec)
        if xc and xc.get("peak_ratio", 0) >= aa.MIN_PEAK_RATIO and xc.get("npairs", 0) >= 100:
            im = dict(dra=xc["dra"], ddec=xc["ddec"], off=xc["off"])

    mast_x = None
    if jsc is not None:
        png, metrics, mast_x = _stage4_offset_figure(o, sw, jsc, ref_sc, src, im, "mast")
        if png is None:
            png = _red_flag_figure(o, "stage4", "JWST↔VIRAC OFFSET UNMEASURABLE",
                                   f"The positional-offset plot is empty: "
                                   f"{metrics['red_flag_reason']}.")
    else:
        png = None
        metrics.update(passed=None, n_cells=0, mast_missing=True,
                       na_reason="no MAST L3 catalogue on disk for this filter")
        if im:
            metrics.update(intermodule_off=float(im["off"]), intermodule_filt=sw)
    if jic_why:
        metrics["jicama"] = dict(available=False, na_reason=jic_why)
    if jic_ok:
        try:
            jpng, jm, _ = _stage4_offset_figure(o, sw, jpos, ref_sc, jsrc, im, "jicama",
                                                other_x=mast_x)
        except (OSError, ValueError, KeyError) as exc:
            jpng, jm = None, dict(available=False,
                                  na_reason=f"the jicama figure failed ({type(exc).__name__}: {exc})")
        jm.pop("stage", None)
        metrics["jicama"] = jm
        if jpng is not None and png is None:
            # no MAST catalogue yet: show the jicama version on its own, ungraded
            png = jpng
            metrics["primary_figure"] = "jicama"
        elif jpng is not None:
            metrics.setdefault("extra_figures", []).append(
                (f"jicama catalogue − VIRAC (same analysis; {_dataset_label(jm)}, all jicama "
                 f"corrections)", jpng))
    if png is None:
        # MAST absent and the jicama catalogue had no measurable cell: nothing real to show
        why = "no MAST L3 catalogue on disk for this filter"
        png = _note_figure(o, "stage4", "MAST↔VIRAC OFFSET UNAVAILABLE",
                           f"The positional-offset plot is empty: {why}.")
        metrics.update(available=False, na_reason=why, passed=None, n_cells=0)
    return png, metrics


# Per-catalogue styling of the stage-4 figure: suptitle wording, output name, the whole-field
# crossmatch marker, and the metrics prefix that marker's numbers are stored under.
_STAGE4_KIND = {
    "mast": dict(title="MAST catalogue − VIRAC", suffix="", prefix="mast_xoff",
                 marker="*", colour="#ee7733", ms=15, mew=1.4, xlabel="raw MAST xmatch"),
    "jicama": dict(title="jicama catalogue − VIRAC", suffix="_jicama", prefix="jic_xoff",
                   marker="o", colour="#3366cc", ms=10, mew=1.6, xlabel="jicama xmatch"),
}


def _stage4_offset_figure(o: Observation, sw, jsc, ref_sc, src, im, kind, other_x=None):
    """Measure one JWST catalogue against VIRAC and draw the stage-4 figure for it.

    ``kind`` is "mast" (the graded primary, written to ``<obsid>_stage4.png``) or "jicama" (the
    same analysis on the jicama release catalogue, ``<obsid>_stage4_jicama.png``).  ``other_x`` is
    the MAST whole-field crossmatch, drawn on the jicama version for comparison.  Returns
    (png, metrics, whole-field crossmatch); png is None when no spatial cell is measurable, with
    the reason in ``metrics["red_flag_reason"]`` so the caller decides how to show it."""
    K = _STAGE4_KIND[kind]
    metrics = dict(stage=4, sw=sw, offset_med_mas=None, source=src)
    if im:
        metrics.update(intermodule_off=float(im["off"]), intermodule_filt=sw)

    # Measure the offset PER SPATIAL CELL (robust at density) before building the figure, so an
    # unmeasurable result becomes a red flag rather than an empty panel.
    cells, dropped, grid_used = _cell_offsets(jsc, ref_sc)

    if not cells:
        bulk = aa.xcorr(jsc, ref_sc)
        reason = _offset_failure_reason(o, sw, jsc, ref_sc, bulk)
        metrics.update(red_flag=True, red_flag_reason=reason, n_cells=0, passed=False)
        return None, metrics, None

    cc = _cell_consistency(cells, dropped)
    cells, dropped = cc["cells"], cc["dropped"]      # spurious cells moved to `dropped`; plot the rest
    cell_off_med, spread = cc["off_med"], cc["spread"]
    io = metrics.get("intermodule_off")
    # Each cell's value is a histogram peak against a DENSE reference, which carries a several-mas
    # bias: two catalogs tracing the same clustered field make a correlated wrong-pair background
    # that pulls the peak (brick 2221-o001 reads 9-17 mas by histogram where the same stars,
    # matched one to one, are 0.4-1.6 mas apart).  So once the cells have established that the
    # field offset is small, re-measure the reported value from the SAME STARS.  The per-cell map
    # goes on doing the job it exists for, which is finding a spatial discontinuity.
    # Clean isolated-star bulk (independent of the per-cell peaks) and the pipeline's swept,
    # contrast-gated, edge-alias-rejecting WHOLE-FIELD offset -- both needed to decide what to do
    # when the per-cell map breaks down.
    ib = _isolated_bulk(jsc, ref_sc)
    iso_off = float(np.hypot(ib[0], ib[1])) if ib is not None else None
    iso_n = int(ib[2]) if ib is not None else 0
    wf = _crossmatch_offset(jsc, ref_sc, restrict_footprint=True)     # swept measure_offset
    wf_ok = bool(wf is not None and wf.get("ok"))
    # Cell-method breakdown: the surviving cells scatter by ~arcsec, so the per-cell peaks are noise,
    # not a tie or a real discontinuity (cloudef o005: 1783 mas).  In that state DO NOT trust the
    # per-cell map -- and DO NOT trust the isolated-star median either, which collapses toward 0 when
    # the true offset approaches its 0.15" match window (Solved-Problem rule).  Use the swept
    # whole-field offset when it is CONFIDENT; otherwise the offset is genuinely unmeasurable here
    # (offset beyond the search window, no contrast) and must be reported as indicative, not a tie.
    cell_map_unreliable = _cell_map_broke_down(spread, iso_off, iso_n)
    offset_unmeasurable = bool(cell_map_unreliable and not wf_ok)

    ss = aa.same_star_tie(jsc, ref_sc)
    if cell_map_unreliable and wf_ok:
        off_med = float(wf["off"])
        bulk_source = "whole-field xcorr (cell map unreliable)"
    elif cell_map_unreliable:
        off_med = iso_off                        # indicative only; flagged unmeasurable below
        bulk_source = "isolated (indicative; offset unmeasurable)"
    else:
        off_med = ss["off"] if ss else cell_off_med
        bulk_source = "same-star" if ss else "histogram"
    # The magnitude gate tests the per-cell histogram median (``cell_off_med``), which tracks a real
    # mis-registration out to XMAXSEP.  The same-star value is a refinement reported once a small
    # offset is confirmed: every same-star pair is matched inside 0.05", so that median is always
    # < 50 mas < THRESH["absolute"] and can never fail -- gating on it would pass a real 90 mas
    # offset (cell_off_med ~= 87, same-star ~= 13).  Gate on the LARGER of the two so a genuine
    # mis-registration the histogram sees survives the refinement.  When the cell map is unreliable,
    # gate on the confident whole-field offset; when even that is absent the offset is unmeasurable.
    if cell_map_unreliable:
        gate_off = off_med if wf_ok else None
    else:
        gate_off = max(cell_off_med, off_med)
    # PASS needs a small offset, enough COVERAGE, spatially CONSISTENT cells (no adjacency-confirmed
    # sub-region off by >30 mas holding >2% of sources; catches a minority a robust spread cannot),
    # and a small inter-module offset.  The adjacency test needs a real grid, so the WHOLE-FIELD
    # fallback (grid_used == 1) is the one case that skips it.  A low cell count still faces it: a
    # large field with 3/16 measurable cells is 21% coverage and must fail (issue #13 review).
    # Coverage is enforced in EVERY branch.
    #
    # MONOTONIC IN SAMPLING (issue #66): a grid that measured too few cells to be conclusive is
    # reported as NOT ASSESSED, exactly like the whole-field fallback, instead of being failed for
    # thinness.  Adding a cell to a field can now only leave the verdict alone or reveal a real
    # discontinuity through the adjacency test -- it can no longer turn a PASS into a FAIL with no
    # evidence behind it.  The checklist tick still requires ``spatial_assessed``, so nothing
    # under-sampled is auto-ticked; coverage still fails the sparse large field.
    whole_field = (grid_used == 1)
    spatial_assessed = bool(not whole_field and not cell_map_unreliable
                            and cc.get("spatial_conclusive", False))
    coverage_ok = cc["coverage"] >= _CELL_MIN_COVERAGE
    # A garbage cell map cannot pronounce a spatial discontinuity: its adjacency-confirmed "deviating"
    # cells are noise agreeing with noise, so do not fail the field on them.
    spatial_ok = True if (whole_field or cell_map_unreliable) else cc["consistent"]
    # An unmeasurable offset cannot PASS: we could not confirm the frame is tied, so leave it for a
    # human rather than green-tick it on a collapse-biased number.
    passed = bool(gate_off is not None and gate_off < aa.THRESH["absolute"] and spatial_ok
                  and coverage_ok and (io is None or io < aa.THRESH["intermodule"]))
    metrics.update(offset_med_mas=off_med, offset_scatter_mas=spread,
                   bulk_off=off_med,                        # reported offset (same-star when available)
                   gate_off_mas=gate_off,                   # value the magnitude gate tests (cell histogram)
                   spatial_assessed=spatial_assessed,       # False -> whole-field fallback or a grid too thin to conclude
                   grid_used=grid_used, cell_map_unreliable=cell_map_unreliable,
                   offset_unmeasurable=offset_unmeasurable,
                   bulk_source=bulk_source, cell_off_med=cell_off_med,
                   same_star_off=(ss["off"] if ss else None),
                   same_star_npairs=(ss["npairs"] if ss else None),
                   same_star_scatter_mas=(ss["scatter"] if ss else None),
                   n_cells=cc["n_cells"], n_cells_dropped=cc["n_dropped"],
                   n_cells_spurious=cc.get("n_spurious", 0),
                   n_cells_deviating=cc["n_deviating"], n_cells_confirmed=cc["n_confirmed"],
                   bad_src_frac=cc["bad_src_frac"], cell_coverage=cc["coverage"],
                   cells_consistent=cc["consistent"],
                   cells_spatial_conclusive=cc.get("spatial_conclusive", False), passed=passed)

    # Guard A -- cross-check the histogram-peak bulk against the CLEAN isolated matches (computed
    # above), which suffer neither the nearest-neighbour collapse nor the spurious-peak failure.  A
    # large disagreement means the reported peak is not the true bulk (offset beyond the window / spurious
    # lobe), so the number is low-confidence even when its peak_ratio looks strong.  When the cell map
    # is already declared unreliable the isolated bulk IS the reported value, so no disagreement.
    if ib is not None:
        mdra, mdde, nclean = ib
        disagree = 0.0 if cell_map_unreliable else float(np.hypot(cc["off_dra"] + mdra, cc["off_dde"] + mdde))
        metrics.update(isolated_bulk_off_mas=float(np.hypot(mdra, mdde)),
                       isolated_bulk_n=nclean, bulk_vs_isolated_disagree_mas=disagree,
                       bulk_low_confidence=bool(not cell_map_unreliable and disagree > _BULK_DISAGREE_MAX))
    # Guard B -- did we measure a catalog OLDER than the field's current alignment?  Then its
    # absolute offset is the pre-re-tie frame, not the reduction on disk.
    cdate, adate, cname = _catalog_vs_alignment_age(o, src)
    if cdate:
        metrics.update(catalog_stale=True, catalog_date=cdate,
                       alignment_date=adate, stale_catalog_name=cname)

    # Whole-field crossmatch offset via the pipeline's validated histogram-stacking (sweep +
    # contrast + edge-alias rejection) -- the swept measurement made above for this catalogue.
    # The MAST version draws only its own marker; the jicama version also draws the MAST one, so
    # a jicama-reduction offset the raw MAST data do not share stands out.
    own_x = wf
    if own_x is not None:
        p = K["prefix"]
        metrics.update({f"{p}_mas": own_x["off"], f"{p}_dra": own_x["dra"],
                        f"{p}_dde": own_x["dde"], f"{p}_contrast": own_x["contrast"],
                        f"{p}_ok": own_x["ok"], f"{p}_n": own_x["n"]})
    ref_x = other_x if kind != "mast" else None

    from matplotlib.patches import Circle
    cdra = np.array([c["dra"] for c in cells]); cdde = np.array([c["dde"] for c in cells])
    cra = np.array([c["ra"] for c in cells]); cdec = np.array([c["dec"] for c in cells])
    coff = np.array([c["off"] for c in cells])
    confirmed = cc["confirmed"]; deviating = cc["deviating"]
    ncols = 2 + (1 if im else 0)
    fig, ax = _fig(1, ncols, 6.2, 6.1)
    # extra column gap + top room so the middle panel's marginal histograms (which hang above the
    # axes) AND their multi-line title clear the suptitle: the top marginal reaches ~1.18x the axes
    # height and carries a 4-line title above that, so top must sit well below the suptitle at 0.99
    # (top=0.80 was too high -- the title collided with the suptitle, issue #35).  Taller figure
    # keeps the panels from shrinking.
    fig.subplots_adjust(wspace=0.62, top=0.70, bottom=0.10)
    col = 0
    # panel 1: contiguous 4x4 map of the per-cell offset (colour = offset).  Confirmed-deviating
    # cells get a RED outline; DROPPED cells (sources present, no clear peak) render grey, so a
    # discontinuity or missing coverage is visible on the map itself.
    a0 = ax[0][col]; col += 1
    # Scale the colour to the DATA.  A floor of 2*THRESH (=150 mas) drew a well-registered field
    # whose cells span 0-20 mas against a 0-140 ramp: every cell rendered near-black and the real
    # structure was invisible.  Stretch to the largest measured cell (+10% headroom), floored so an
    # essentially-perfect field still gets a usable ramp and capped so one wild cell cannot flatten
    # the rest; the 75 mas gate is drawn ON the colourbar, where it is legible for free.
    # CONTIGUOUS grid (imshow), so the cells tile with no whitespace and a coherent patch is
    # obvious.  Use the TRUE grid edges (the same linspace as _cell_offsets): edges reconstructed
    # from the surviving cell centres would mis-size the extent when an interior cell is skipped.
    from matplotlib.patches import Rectangle
    # Draw on the grid that ACTUALLY measured the offsets (4x4 / 2x2 / 1x1 whole-field).  A
    # hardcoded 4x4 paints a 2x2-fallback field (sickle) into one quarter with 12/16 cells grey
    # "never measured", and shows a 1x1 field as 94% unmeasured when 100% was measured (#13).
    NCELL = grid_used or 4
    ra_all = jsc.ra.deg; dec_all = jsc.dec.deg
    if float(np.nanmax(ra_all) - np.nanmin(ra_all)) > 180.0:        # RA-wrap guard (matches source)
        NCELL = 1
    re_ = np.linspace(np.nanmin(ra_all), np.nanmax(ra_all), NCELL + 1)
    de_ = np.linspace(np.nanmin(dec_all), np.nanmax(dec_all), NCELL + 1)
    grid = np.full((NCELL, NCELL), np.nan)
    for c in cells:
        grid[c["i"], c["j"]] = c["off"]
    ext = [re_[0], re_[-1], de_[0], de_[-1]]
    import matplotlib as mpl
    # Two DIFFERENT empty states, drawn differently so the map is not a sea of grey:
    #  * a cell with no JWST sources (outside the mosaic footprint -- most of a diagonal strip's
    #    bounding box) is NOT a measurement failure and stays WHITE;
    #  * a cell that HAD sources but produced no usable peak (in `dropped`, incl. spurious-rejected)
    #    is a genuine "unmeasured" square and is drawn GREY below.  These are rare when they occur.
    cmap = mpl.colormaps["inferno"].copy(); cmap.set_bad("white")
    gmax = float(np.nanmax(grid)) if np.isfinite(grid).any() else 0.0
    # Scale the colour ramp to the DATA (+10% headroom), so a uniform field near 150 mas is not
    # clipped flat against a fixed cap and pegged to the top of the bar; keep a high sanity ceiling.
    vmax = min(3.0 * aa.THRESH["absolute"], max(10.0, 1.1 * gmax))
    im0 = a0.imshow(grid.T, origin="lower", extent=ext, aspect="auto", cmap=cmap,
                    vmin=0, vmax=vmax)
    for d in dropped:                               # grey ONLY the had-sources-but-no-peak cells
        di, dj = d["i"], d["j"]
        if not (0 <= di < NCELL and 0 <= dj < NCELL):
            continue                                # a coarser-grid drop cannot be placed on this grid
        a0.add_patch(Rectangle((re_[di], de_[dj]), re_[di + 1] - re_[di], de_[dj + 1] - de_[dj],
                               facecolor="0.7", edgecolor="none", zorder=1))
    cb0 = fig.colorbar(im0, ax=a0, label="JWST−VIRAC offset in cell [mas]", shrink=0.85)
    if aa.THRESH["absolute"] <= vmax:
        cb0.ax.axhline(aa.THRESH["absolute"], color="#39ff14", lw=1.6)
        cb0.ax.text(1.6, aa.THRESH["absolute"], " 75 mas gate", color="#2a7d0f", fontsize=6,
                    va="center", transform=cb0.ax.get_yaxis_transform())
    else:
        cb0.ax.set_title(f"gate 75\n({aa.THRESH['absolute'] / max(vmax, 1e-9):.0f}× top)",
                         fontsize=5.5, color="0.35", pad=3)
    # RED outline on confirmed-deviating cells (deviating = bad), on the true grid edges
    for k, c in enumerate(cells):
        if confirmed[k]:
            a0.add_patch(Rectangle((re_[c["i"]], de_[c["j"]]),
                                   re_[c["i"] + 1] - re_[c["i"]], de_[c["j"] + 1] - de_[c["j"]],
                                   fill=False, ec="#e41a1c", lw=2.0, zorder=3))
    # Annotate each measured cell with the source count it used (Matt, #177): a thin cell can
    # read well-registered on n=8 and be noise, so the per-cell weight belongs on the map itself.
    import matplotlib.patheffects as _pe
    for c in cells:
        xc = 0.5 * (re_[c["i"]] + re_[c["i"] + 1]); yc = 0.5 * (de_[c["j"]] + de_[c["j"] + 1])
        a0.text(xc, yc, f"{int(c['n'])}", ha="center", va="center", fontsize=6.5,
                color="white", zorder=4,
                path_effects=[_pe.withStroke(linewidth=1.4, foreground="black")])
    a0.set_xlabel("RA [deg]"); a0.set_ylabel("Dec [deg]"); a0.invert_xaxis()
    _nsp = cc.get("n_spurious", 0)
    _dropnote = f"{cc['n_dropped']} unmeasured" + (f" ({_nsp} spurious)" if _nsp else "")
    a0.set_title(f"JWST−VIRAC offset per cell ({_dataset_label(metrics)}): {cc['n_cells']} measured, "
                 f"{_dropnote}\nfield {cell_off_med:.0f} mas; {cc['n_confirmed']} cells "
                 f"({100 * cc['bad_src_frac']:.0f}% of sources) deviate", fontsize=8)
    # panel 2: the same per-cell offsets as (dRA, dDec) points sized by source count (big = more
    # sources = more weight in the median), the field value, and the 75 mas gate.
    a1 = ax[0][col]; col += 1
    # sized by source count; HOLLOW circles so overlapping cells at similar (ΔRA,ΔDec) are both
    # visible instead of one hiding the other.
    sz = 30 + 130 * np.array([c["n"] for c in cells]) / max(c["n"] for c in cells)
    # Colour each point by WHERE ON THE SKY its cell sits, so a coherent sub-region reads as a
    # colour clump here instead of being an anonymous dot: the question this panel has to answer
    # is "is the spread random, or is one part of the mosaic pulled?".  Quadrant of the 4x4 grid,
    # named on sky (RA above the field centre = East, Dec above = North) and oriented to match
    # panel 1, which has RA inverted.
    QCOL = {"NE": "#4477aa", "NW": "#228833", "SE": "#ccbb44", "SW": "#aa3377"}
    ci = np.array([c["i"] for c in cells]); cj = np.array([c["j"] for c in cells])
    quad = np.array([("N" if j >= NCELL / 2 else "S") + ("E" if i >= NCELL / 2 else "W")
                     for i, j in zip(ci, cj)])
    for q in ["NE", "NW", "SE", "SW"]:
        m = (quad == q) & ~deviating
        if m.any():
            a1.scatter(cdra[m], cdde[m], s=sz[m], facecolors="none", edgecolors=QCOL[q],
                       linewidths=1.3, label=q)
    if deviating.any():
        # deviating keeps the red ring (deviating = bad) but stays quadrant-filled, so it is
        # still readable which part of the sky is the one that deviates.
        for q in ["NE", "NW", "SE", "SW"]:
            m = (quad == q) & deviating
            if m.any():
                a1.scatter(cdra[m], cdde[m], s=sz[m], facecolors=QCOL[q], alpha=0.55,
                           edgecolors="#e41a1c", linewidths=1.8,
                           label=f"{q} (deviating)")
    a1.plot(cc["off_dra"], cc["off_dde"], "k+", ms=15, mew=2, label="per-cell field offset")
    a1.axhline(0, color="k", lw=0.4); a1.axvline(0, color="k", lw=0.4); a1.set_aspect("equal")
    # Frame the DATA.  A limit floored at 1.2*THRESH (=90 mas) drew a field whose cells all sit
    # inside 20 mas as a few dots lost inside a 75 mas gate circle that dominated the panel.  Zoom
    # to the cells; draw the gate ring when it is near them, and otherwise say how far outside
    # the view it falls.
    dmax = float(np.max(np.hypot(cdra, cdde))) if len(cells) else 0.0
    # include this catalogue's crossmatch marker so it is in view, but cap it at 400 mas so an
    # edge-alias (drawn hollow) cannot blow the panel scale.  The MAST comparison marker on the
    # jicama version does NOT set the scale: a MAST L3 catalogue ~200 mas off VIRAC (10678 o066)
    # would otherwise squash the jicama cells into a dot.
    if own_x is not None:
        dmax = max(dmax, min(400.0, float(np.hypot(own_x["dra"], own_x["dde"]))))
    lim = max(5.0, 1.5 * dmax)
    # Whole-field crossmatch offsets (validated histogram-stacking): this catalogue's own and, on
    # the jicama version, the raw MAST L3 catalogue's.  A hollow marker = low confidence
    # (contrast/edge failed).  When both land near each other the field is well-registered; a
    # jicama marker far from the MAST one is a jicama-reduction offset the raw data do not share.
    # A marker outside the view is pinned to the panel edge along its true direction.
    for _x, _k in ((own_x, K), (ref_x, _STAGE4_KIND["mast"])):
        if _x is None:
            continue
        px, py = _x["dra"], _x["dde"]
        r = float(np.hypot(px, py)); edge = 0.9 * lim
        off_view = r > edge
        if off_view:
            px, py = px * edge / r, py * edge / r
        a1.plot(px, py, _k["marker"], mfc=(_k["colour"] if _x["ok"] else "none"),
                mec=_k["colour"], ms=_k["ms"], mew=_k["mew"],
                label=(f"{_k['xlabel']} {_x['off']:.0f} mas (C={_x['contrast']:.0f})"
                       + (", off view: drawn at edge" if off_view else "")))
    if aa.THRESH["absolute"] <= 1.05 * lim:
        a1.add_patch(Circle((0, 0), aa.THRESH["absolute"], fill=False, ec="r", ls=":", lw=0.9))
        gate_note = "dotted = 75 mas gate"
    else:
        gate_note = f"75 mas gate is {aa.THRESH['absolute'] / max(lim, 1e-9):.0f}× outside this view"
    # a circle at the cell-to-cell spread IS at the data's scale, so it gives the eye something
    # to judge the scatter against now that the gate ring is usually off-view.
    if spread is not None and spread > 0 and spread <= lim:
        a1.add_patch(Circle((cc["off_dra"], cc["off_dde"]), spread, fill=False, ec="0.45",
                            ls="--", lw=0.8))
    a1.set_xlim(-lim, lim); a1.set_ylim(-lim, lim)
    a1.set_xlabel("ΔRA [mas]"); a1.set_ylabel("ΔDec [mas]")
    a1.legend(fontsize=6, loc="upper right", ncols=2, handletextpad=0.3, columnspacing=0.6)
    # marginal ΔRA / ΔDec histograms of the per-cell offsets, each cell weighted by its source
    # count so the marginals show the same distribution the field median is taken from.  Title
    # goes on the top marginal so it clears the inset histograms.
    a1t, _a1r = _add_marginals(a1, cdra, cdde, color="#4477aa", bins=12,
                               weights=np.array([c["n"] for c in cells], float))
    a1t.set_title(_offset_panel_title(off_med, bulk_source, ss, cell_off_med, cc, spread, gate_note),
                  fontsize=7)
    if im:
        # The inter-module offset is two numbers; print them.
        a2 = ax[0][col]; col += 1
        a2.axis("off")
        ok = im["off"] < aa.THRESH["intermodule"]
        a2.text(0.5, 0.62,
                f"NRCA − NRCB\ninter-module offset\n({metrics['intermodule_filt']})",
                ha="center", va="center", fontsize=10, transform=a2.transAxes)
        a2.text(0.5, 0.36,
                f"ΔRA = {im['dra']:+.1f} mas\nΔDec = {im['ddec']:+.1f} mas\n"
                f"|offset| = {im['off']:.1f} mas",
                ha="center", va="center", fontsize=12, transform=a2.transAxes,
                family="monospace")
        a2.text(0.5, 0.14, f"({'≤' if ok else '>'} {aa.THRESH['intermodule']:.0f} mas gate)",
                ha="center", va="center", fontsize=9,
                color=("#2a7" if ok else "#c33"), transform=a2.transAxes)
    fig.suptitle(f"{o.target} {o.obsid} — positional offsets ({K['title']})",
                 fontsize=11, y=0.99)
    fig.text(0.5, 0.005, f"Data source: {_dataset_label(metrics)}"
             + (f" ({src})" if kind != "mast" else ""),
             ha="center", fontsize=8, color="0.4")
    return _save(fig, f"{o.obsid}_stage4{K['suffix']}.png"), metrics, own_x


def _stage4_jicama_note(jm):
    """Caption sentence for the jicama version of the stage-4 figure (the dropdown), or "" when no
    jicama release catalogue was measured.  The verdict stays the MAST one; the jicama numbers are
    quoted so the two ties can be compared without opening the figure."""
    if not jm:
        return ""
    if jm.get("available") is False:
        return f" No jicama version of the figure is shown: {jm.get('na_reason')}."
    lab = _dataset_label(jm)
    if not jm.get("n_cells") or jm.get("offset_med_mas") is None:
        return (f" The jicama release catalogue ({lab}) gave no measurable cell against VIRAC, so "
                f"no jicama version of the figure is shown.")
    gate = jm.get("gate_off_mas")
    gate_s = (f"; the gates test {gate:.1f} mas and would {'pass' if jm.get('passed') else 'fail'} "
              f"it" if gate is not None else "")
    return (f" The dropdown below shows the same analysis on the jicama release catalogue ({lab}), "
            f"which carries every jicama astrometric correction: field offset "
            f"{jm['offset_med_mas']:.1f} mas [{jm.get('bulk_source')}] over {jm['n_cells']} cells"
            f"{gate_s}. The verdict above is the MAST one.")


# --------------------------------------------------------------------------- STAGE 5
_SW_DETS = ["nrca1", "nrca2", "nrca3", "nrca4", "nrcb1", "nrcb2", "nrcb3", "nrcb4"]


def _per_detector_offsets(o, filt, ref_sc, rollcorr=False):
    """Per-detector median residual vs a common frame, from the per-exposure daophot cats
    (pooled), for the 8 SW detectors.  Returns {det: dict(ra,dec,dra,dde,mad,n)} in mas.
    Uses the catalogs' skycoord_centroid (same WCS generation as the current mosaic)."""
    import astropy.units as u
    from astropy.table import vstack
    from astropy.coordinates import search_around_sky
    from astropy.table import Table
    out = {}
    for d in _SW_DETS:
        cats = _daophot_glob(o, filt, d, rollcorr=rollcorr)          # obs-scoped
        if not cats:
            continue
        try:
            T = vstack([Table.read(c) for c in
                        _used_many(cats, f"per-detector daophot, {d} ({filt})")],
                       metadata_conflicts='silent')
        except (OSError, ValueError):
            continue
        if "skycoord_centroid" not in T.colnames:
            continue
        sc = T["skycoord_centroid"]
        sc = sc[np.isfinite(sc.ra.deg) & np.isfinite(sc.dec.deg)]      # NaN centroids crash the match
        if not len(sc):
            continue
        ia, ib, sep, _ = search_around_sky(sc, ref_sc, 0.15 * u.arcsec)
        if len(ia) < 50:
            continue
        dra = (ref_sc[ib].ra - sc[ia].ra).to(u.mas).value * np.cos(np.radians(sc[ia].dec.deg))
        dde = (ref_sc[ib].dec - sc[ia].dec).to(u.mas).value
        out[d] = dict(ra=float(np.median(sc[ia].ra.deg)), dec=float(np.median(sc[ia].dec.deg)),
                      dra=float(np.median(dra)), dde=float(np.median(dde)),
                      mad=float(np.hypot(aa.mad_std(dra), aa.mad_std(dde))), n=int(len(ia)))
    return out


def _cutout_mosaic(o, filt):
    """Best full drizzled mosaic for the overlap-zone cutout gallery.  Prefer the all-detector
    'merged'; else a single-module mosaic ('nrcb'/'nrca' -- sickle is NRCB-only and names its
    mosaic 'nrcb', not 'merged')."""
    if not filt:
        return None
    dirs = _field_dirs(o, f"{filt}/pipeline", "images-merged")
    def pick(tag):
        for d in dirs:
            hits = [p for p in glob.glob(f"{d}/{o.obsid}_t001_nircam_clear-{filt.lower()}-{tag}_i2d.fits")
                    if not any(s in p.lower() for s in ("residual", "model", "resbgsub", "bg_i2d"))]
            if hits:
                return hits[0]
        return None
    return pick("merged") or pick("nrcb") or pick("nrca") or _mosaic_path(o, filt)


def _mosaic_covering(o, filt, ra, dec):
    """From the cutout-mosaic candidates (merged / per-module tiles), the path whose footprint
    contains the MOST of the given sky positions, plus that count.  A fixed 'prefer merged' pick can
    land on a tile the overlap stars are not on: cloudef o005's -merged tile covers RA 266.44-266.49
    while the module catalogs (and the A-B overlap zone) sit at 266.65-266.69, so every cutout fell
    off the mosaic and the gallery was empty (issue #38).  Returns (path, n_covered) or (None, 0)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    if not filt or ra is None or len(ra) == 0:
        return None, 0
    cands = []
    for tag in ("merged", "nrcb", "nrca"):
        for d in _field_dirs(o, f"{filt}/pipeline", "images-merged"):
            cands += [p for p in glob.glob(f"{d}/{o.obsid}_t001_nircam_clear-{filt.lower()}-{tag}_i2d.fits")
                      if not any(s in p.lower() for s in ("residual", "model", "resbgsub", "bg_i2d"))]
    seen = set(); cands = [c for c in cands if not (c in seen or seen.add(c))]
    sc = SkyCoord(np.asarray(ra) * u.deg, np.asarray(dec) * u.deg)
    best, best_n = None, 0
    for p in cands:
        try:
            with fits.open(p) as h:
                sci = h["SCI"] if "SCI" in h else h[1]
                wc = WCS(sci.header); H, W = int(sci.header["NAXIS2"]), int(sci.header["NAXIS1"])
        except (OSError, ValueError, KeyError):
            continue
        x, y = wc.world_to_pixel(sc)
        inb = int(np.sum(np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < W) & (y >= 0) & (y < H)))
        if inb > best_n:
            best, best_n = p, inb
    return best, best_n


def _finite_sc(sc):
    """SkyCoord subset with finite RA/Dec.  NaN centroids crash astropy's KDTree matchers
    (xcorr / search_around_sky / match_to_catalog_sky reject ANY NaN), so every per-detector
    daophot position list must pass through this before a match."""
    return sc[np.isfinite(sc.ra.deg) & np.isfinite(sc.dec.deg)]


def _module_positions(o, filt, rollcorr=False):
    """(NRCA, NRCB) finite SkyCoords for the A-vs-B comparison, pooled from the per-detector
    daophot cats, plus per-module ``meta``.  The per-detector cats are the PRIMARY source.  A module
    comes back None for one of two reasons -- it is genuinely ABSENT (a single-module obs, e.g.
    sickle = NRCB only), or its centroids are unusable -- and the caller MUST tell them apart: an
    all-NaN module is an astrometry FAILURE to red-flag, and it would otherwise pass as a
    single-module observation.

    Returns ``(a_sc, b_sc, meta)`` where meta[module] = dict(present, n_raw, n_nan, nan_frac,
    dead): ``present`` = cats exist on disk; ``dead`` = cats exist but hold too few finite centroids
    to measure with (astrometry failed); ``nan_frac`` = dropped fraction (flagged when high even
    where the module is still usable)."""
    from astropy.table import vstack, Table

    def pool(dets):
        cats = []
        for d in dets:
            cats += _daophot_glob(o, filt, d, rollcorr=rollcorr)          # obs-scoped
        if not cats:
            return None, dict(present=False, n_raw=0, n_nan=0, nan_frac=0.0, dead=False)
        try:
            T = vstack([Table.read(c) for c in
                        _used_many(cats, f"per-detector daophot, module positions ({filt})")],
                       metadata_conflicts="silent")
        except (OSError, ValueError):
            return None, dict(present=True, n_raw=0, n_nan=0, nan_frac=0.0, dead=True)
        if "skycoord_centroid" not in T.colnames:
            return None, dict(present=True, n_raw=0, n_nan=0, nan_frac=0.0, dead=True)
        sc = T["skycoord_centroid"]
        scf = _finite_sc(sc)
        n_raw, n_kept = len(sc), len(scf)
        n_nan = n_raw - n_kept
        info = dict(present=True, n_raw=n_raw, n_nan=n_nan,
                    nan_frac=(n_nan / n_raw if n_raw else 0.0), dead=(n_kept < 50))
        return (scf if n_kept else None), info

    a_sc, a_info = pool(["nrca1", "nrca2", "nrca3", "nrca4"])
    b_sc, b_info = pool(["nrcb1", "nrcb2", "nrcb3", "nrcb4"])
    return a_sc, b_sc, dict(a=a_info, b=b_info)


AB_SAME_STAR_MINPAIRS = 30      # below this, keep the raw peak (matches aa.same_star_tie's floor)


def _ab_overlap(a_sc, b_sc):
    """How far a star seen in NRCA sits from the same star seen in NRCB, from two module position
    lists and no external catalogue.

    ``off`` is the bulk A->B shift.  It is measured in two steps: the ``aa.xcorr`` histogram PEAK
    detects it (a search_around_sky median would fabricate pairs at this density), and the SAME
    STARS the peak then pairs one-to-one refine it.  Written out with the residual's sense
    explicit, so the verb does not depend on a convention the reader supplies:

        a_aligned = a + peak
        off       = peak - median(a_aligned - b_matched)

    ``aa.xcorr(a, b)`` returns ``median(b - a)``, the shift that MOVES A ONTO B, so A is aligned by
    ADDING the peak and a peak too large by ``d`` leaves ``+d`` in ``a_aligned - b_matched``.  The
    refinement therefore SUBTRACTS that median; adding it would double the peak's error instead of
    removing it.  (Measured: inject a peak biased +6.0/-4.0 mas off a truth of 12.0/-7.0 and the
    median residual comes back exactly +6.0/-4.0, ``peak - median`` lands on truth and
    ``peak + median`` at twice the error.  Both the value and the residual's sign are pinned by
    ``test_ab_overlap_refines_a_biased_histogram_peak_onto_the_same_stars``.)  ``peak_off`` reports
    what the histogram alone said, so the size of the correction is visible per field.

    The refinement is the same correction stage 4 applies (``aa.same_star_tie``), for the same
    reason (JWST-GC/data-qa#95): two catalogues tracing one clustered field make a correlated,
    non-uniform wrong-pair background that pulls the histogram peak by several mas.  Stage 5's case
    is denser on BOTH sides than stage 4's -- ~400,000 chance pairs within 0.3" against ~32,000 for
    JWST-VIRAC -- and the gate is 15 mas, so a several-mas bias spends a third of it.  The pairs and
    their residuals are computed here anyway, so the refinement costs nothing.  It is guarded the
    way ``same_star_tie`` guards it: the peak must be unambiguous (already required above) and
    enough one-to-one pairs must survive, so the nearest pair is the RIGHT star rather than a dense
    nearest-neighbour median.

    ``rms`` is the scatter left in the SAME stars after A is aligned onto B by that peak: ``hypot``
    of the two axes' ``mad_std``.  A shift does not change it, so it describes the peak-aligned and
    the refined solution alike.

    Two factors separate that from a stage-6 curve, and both have to be applied to compare them:
    ``hypot`` COMBINES the axes where stage 6 divides by sqrt(2) to stay per-axis, and each
    residual is a DIFFERENCE A - B of two independent measurements of one star, so its per-axis
    scatter is already sqrt(2) above a single module's.  All three stage-6 curves are per-axis
    single-measurement quantities, so this number runs 2x above each of them for isotropic scatter
    (measured: a 10.00 mas per-axis single-module error gives 20.00 mas here and 10.00 mas there).
    Aligning A onto B removes two numbers over ~1000 stars, which does not touch that.

    ``rms(offset)`` sits higher than ``sig_pos`` on a real field for a reason that is NOT a
    convention: it is measured against VIRAC and carries VIRAC's ~20 mas per-star error.  Its
    estimator is ``sqrt(mean(r**2))`` (``_binned_rms``) over a residual stage 6 has already divided
    by sqrt(2), which reads 1.00x a per-axis sigma, the same as ``sig_pos``.

    Returns a dict with the offset/scatter/count, the per-star residual arrays (for the
    hexbin + marginals), and a list of overlap-star positions (for the cutout gallery), or None
    when it cannot be measured."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    if a_sc is None or b_sc is None or len(a_sc) < 50 or len(b_sc) < 50:
        return None
    xc = aa.xcorr(a_sc, b_sc, maxsep=1.5 * u.arcsec)
    if not (xc and xc["peak_ratio"] >= aa.MIN_PEAK_RATIO and xc["npairs"] >= 100):
        return None
    cosd = float(np.cos(np.radians(np.median(a_sc.dec.deg))))
    a_al = SkyCoord((a_sc.ra.deg + xc["dra"] / 1000.0 / 3600.0 / cosd) * u.deg,
                    (a_sc.dec.deg + xc["ddec"] / 1000.0 / 3600.0) * u.deg)
    # One-to-one match.  In a crowded GC field an 80-mas ball match is many-to-many -- one bright
    # B star pairs with every nearby A star -- so search_around_sky counts PAIRS where the reader
    # expects distinct overlap stars, which is where the ~34k count came from.  Take the nearest B
    # for each A, keep those within 80 mas, then drop duplicate B (keeping the closest A), so every
    # physical star is counted once and fabricated pairs stay out of the scatter.
    idx, sep2d, _ = a_al.match_to_catalog_sky(b_sc)
    keep = sep2d < 0.08 * u.arcsec
    ia = np.where(keep)[0]
    ib = np.asarray(idx)[keep]
    if len(ia) < 20:
        return None
    order = np.argsort(sep2d[ia].arcsec)                 # smallest separation first
    ia, ib = ia[order], ib[order]
    _, first = np.unique(ib, return_index=True)          # one A per B: the closest
    ia, ib = ia[first], ib[first]
    if len(ia) < 20:
        return None
    dra = (a_al[ia].ra - b_sc[ib].ra).to(u.mas).value * cosd
    dde = (a_al[ia].dec - b_sc[ib].dec).to(u.mas).value
    # SAME-STAR refinement of the peak.  These residuals ARE the peak's error, measured on stars
    # already matched one to one, so the A->B offset is the peak MINUS their median: ``dra`` is
    # a_al - b, and a_al is A already moved BY the peak, so a peak too large by d leaves +d here and
    # has to be reduced by d.  (Adding it -- the sketch in #95 -- doubles the error instead of
    # removing it; verified against an injected peak bias.)  Refuse below AB_SAME_STAR_MINPAIRS
    # pairs (aa.same_star_tie's floor) and keep the raw peak.
    same_star = len(ia) >= AB_SAME_STAR_MINPAIRS
    mdra = float(np.median(dra)) if same_star else 0.0
    mdde = float(np.median(dde)) if same_star else 0.0
    off_dra, off_dde = float(xc["dra"]) - mdra, float(xc["ddec"]) - mdde
    return dict(dra=off_dra, dde=off_dde, off=float(np.hypot(off_dra, off_dde)),
                peak_dra=float(xc["dra"]), peak_ddec=float(xc["ddec"]),
                peak_off=float(xc["off"]),
                same_star_dra=mdra, same_star_ddec=mdde, same_star_n=int(len(ia)),
                bulk_source="same-star" if same_star else "histogram",
                rms=float(np.hypot(aa.mad_std(dra), aa.mad_std(dde))),
                n=int(len(ia)), peak_ratio=float(xc["peak_ratio"]),
                dra_arr=dra, dde_arr=dde,
                # per-star matched positions (for the spatial overlap-footprint map)
                ra_arr=b_sc[ib].ra.deg, dec_arr=b_sc[ib].dec.deg,
                pos=[(b_sc[i].ra.deg, b_sc[i].dec.deg) for i in ib[:200]])


def _draw_ab_panel(ax, ovd, title):
    """Draw one A↔B residual panel: a 2-D hexbin of the per-star ΔRA/ΔDec residuals (the same
    stars, aligned by the histogram peak) with ΔRA/ΔDec marginal histograms.  The numeric summary
    goes on the TOP marginal's title, clear of the marginals themselves."""
    dra_a = np.asarray(ovd["dra_arr"], float); dde_a = np.asarray(ovd["dde_arr"], float)
    ax.hexbin(dra_a, dde_a, gridsize=40, bins="log", cmap="cividis", mincnt=1)
    ax.axhline(0, color="w", lw=0.5); ax.axvline(0, color="w", lw=0.5)
    ax.set_xlabel("NRCA−NRCB residual ΔRA [mas]"); ax.set_ylabel("residual ΔDec [mas]")
    lim = max(50.0, 4.0 * ovd["rms"])
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    axt, _axr = _add_marginals(ax, dra_a, dde_a, color="#5566aa", bins=40)
    # The residuals are drawn about the histogram PEAK, so their displacement from (0,0) IS the
    # peak's error -- what the same-star refinement in ``off`` takes back out.  Name both numbers,
    # otherwise a visibly off-centre cloud reads as a plotting bug rather than as the correction.
    peak = ovd.get("peak_off")
    peak_note = f"   (histogram peak alone = {peak:.1f})" if peak is not None else ""
    axt.set_title(f"{title}  ({ovd['n']} stars)\n"
                  f"offset = {ovd['off']:.1f} mas{peak_note}   scatter = {ovd['rms']:.1f} mas "
                  f"(ΔRA,ΔDec combined)", fontsize=8)


def _draw_ab_footprint(ax, ovd, label):
    """Sky scatter of the A↔B overlap stars, coloured by per-star |A−B| offset.  Shows WHERE the
    genuinely-shared stars are -- they trace the thin NRCA∩NRCB dither-overlap strip -- and whether
    the two modules agree less well in some part of it."""
    import matplotlib.pyplot as plt
    ra = np.asarray(ovd["ra_arr"], float); dec = np.asarray(ovd["dec_arr"], float)
    diff = np.hypot(np.asarray(ovd["dra_arr"], float), np.asarray(ovd["dde_arr"], float))
    vmax = float(np.nanpercentile(diff, 95)) if len(diff) else 1.0
    sc = ax.scatter(ra, dec, c=diff, s=6, cmap="viridis", vmin=0, vmax=max(vmax, 1.0),
                    linewidths=0)
    # Data-driven aspect: the overlap is a thin, long strip, and a full-width row with 'auto'
    # aspect fills the panel so the per-star colour is readable ('equal' rendered it as a sliver).
    ax.invert_xaxis(); ax.set_aspect("auto"); ax.margins(0.02)
    ax.set_xlabel("RA [deg]"); ax.set_ylabel("Dec [deg]")
    plt.colorbar(sc, ax=ax, label="per-star residual |A−B| [mas]", shrink=0.85)
    ax.set_title(f"A↔B overlap footprint — {label} ({len(ra)} stars)\n"
                 f"colour = per-star |A−B|; these stars trace the module-overlap strip",
                 fontsize=8)


def _module_hi_sn(o, filt, snmin=10.0, rollcorr=False):
    """(NRCA, NRCB) finite SkyCoords restricted to flux S/N > ``snmin`` (S/N = flux_fit/flux_err
    from the per-exposure PSF fit), pooled from the per-detector daophot cats.  Used for the
    stage-5 high-S/N overlap panel, where the residual scatter measures how well the two modules
    agree rather than how well a faint star's centroid is known.  Either module is None if its cats
    lack flux errors or hold too few high-S/N stars."""
    from astropy.table import vstack, Table

    def pool(dets):
        cats = []
        for d in dets:
            cats += _daophot_glob(o, filt, d, rollcorr=rollcorr)          # obs-scoped
        tabs = []
        for c in cats:
            try:
                t = Table.read(_used(c, f"per-detector daophot, S/N cut ({filt})"))
            except (OSError, ValueError):
                continue
            if {"skycoord_centroid", "flux_fit", "flux_err"}.issubset(set(t.colnames)):
                tabs.append(t["skycoord_centroid", "flux_fit", "flux_err"])
        if not tabs:
            return None
        T = vstack(tabs, metadata_conflicts="silent")
        sc = T["skycoord_centroid"]
        f = np.asarray(T["flux_fit"], float); e = np.asarray(T["flux_err"], float)
        with np.errstate(invalid="ignore", divide="ignore"):
            sn = f / e
        good = (np.isfinite(sc.ra.deg) & np.isfinite(sc.dec.deg) & np.isfinite(sn) & (sn > snmin))
        return sc[good] if int(good.sum()) >= 50 else None

    return pool(["nrca1", "nrca2", "nrca3", "nrca4"]), pool(["nrcb1", "nrcb2", "nrcb3", "nrcb4"])


def stage5_intermodule(o: Observation, sw):
    """How well the detectors and the two modules agree on where a star is:
    (1) per-detector residual quiver vs VIRAC, field offset removed, so the arrows are relative;
    (2) NRCA vs NRCB in their overlap, using no external catalog: offset + scatter of the SAME
        stars;
    (3) cutout gallery on the module-overlap zone, where disagreement shows as a split PSF."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.nddata import Cutout2D
    filt = sw
    metrics = dict(stage=5, filt=filt)
    ref = _viraccache_path(o) or _refcat_path(o)
    mpath = _cutout_mosaic(o, filt)                       # full mosaic for the cutout gallery
    ep = aa.epoch_of(_used(mpath, f"{filt} mosaic (cutout gallery)")) if mpath else None
    ref_sc, _ = (aa.load_reference(_used(ref, "VIRAC2/Gaia reference catalogue"), ep)
                 if (ref and ep) else (None, None))

    # (2) A vs B overlap from the per-detector cats (primary source), using no external catalog.
    # The bulk A-B offset is the peak of the pair-separation histogram (aa.xcorr).  A direct
    # search_around_sky+median fabricates pairs at this density -- 400k chance coincidences within
    # 0.3", which blows the scatter up to ~100 mas.  The scatter reported is what is left in the
    # SAME stars: align A onto B by the peak, keep the tight matches, measure their spread.
    ov = None
    single_module = None
    a_sc, b_sc, minfo = _module_positions(o, filt, rollcorr=True)
    metrics["nan_frac"] = round(max(minfo["a"]["nan_frac"], minfo["b"]["nan_frac"]), 4)
    # A module whose cats exist on disk but hold too few finite centroids is an astrometry
    # FAILURE (dead).  Surface it loudly; left alone it reads as a single-module obs and passes.
    dead_module = next((mod for mod, sc, k in (("NRCA", a_sc, "a"), ("NRCB", b_sc, "b"))
                        if sc is None and minfo[k]["present"] and minfo[k]["dead"]), None)
    if dead_module:
        k = "a" if dead_module == "NRCA" else "b"
        png = _red_flag_figure(o, "stage5", f"{dead_module} ASTROMETRY FAILED",
                               f"{dead_module} has per-exposure catalogs but "
                               f"{minfo[k]['nan_frac'] * 100:.0f}% NaN centroids (<50 usable), so "
                               f"NRCA cannot be compared with NRCB. This is an astrometry "
                               f"failure in {dead_module}.")
        metrics.update(red_flag=True, red_flag_reason=f"{dead_module} centroids unusable (NaN)",
                       dead_module=dead_module, passed=False)
        return png, metrics
    if (a_sc is None) ^ (b_sc is None):
        single_module = "NRCA" if a_sc is not None else "NRCB"
    roll_set = _rollcorr_set(o, filt)
    if _rollcorr_tag(o) or roll_set is not None:
        # record which generation was measured: a requested tag without a COMPLETE corrected set
        # for this (obs, filt) falls back to the uncorrected cats, and the caption must say so
        metrics.update(roll_tag=(_FRAME_ROLL if roll_set and _frames_carry_roll(roll_set)
                                 else _rollcorr_tag(o)),
                       roll_corrected=roll_set is not None)
    ov = _ab_overlap(a_sc, b_sc)
    if ov:
        metrics.update(intermodule_off=ov["off"], intermodule_rms=ov["rms"], n_overlap=ov["n"],
                       # what the histogram peak alone said, so the size of its bias is on record
                       intermodule_peak_off=ov["peak_off"],
                       intermodule_bulk_source=ov["bulk_source"])
    # The same comparison restricted to flux S/N > 10 (the best-measured stars), where the
    # residual scatter measures how well the two modules agree rather than how well a faint star's
    # centroid is known.  This adds a panel; the all-stars panel above stays.
    ov_hi = None
    if ov:
        a_hi, b_hi = _module_hi_sn(o, filt, snmin=10.0, rollcorr=True)
        ov_hi = _ab_overlap(a_hi, b_hi)
        if ov_hi:
            metrics.update(intermodule_off_hi=ov_hi["off"], intermodule_rms_hi=ov_hi["rms"],
                           n_overlap_hi=ov_hi["n"], sn_cut=10.0,
                           intermodule_peak_off_hi=ov_hi["peak_off"],
                           intermodule_bulk_source_hi=ov_hi["bulk_source"])

    # (1) per-detector residuals vs VIRAC, bulk-subtracted
    det = (_per_detector_offsets(o, filt, ref_sc, rollcorr=True)
           if ref_sc is not None else {})
    if det:
        gdra = np.median([v["dra"] for v in det.values()])
        gdde = np.median([v["dde"] for v in det.values()])
        for v in det.values():
            v["rdra"], v["rdde"] = v["dra"] - gdra, v["dde"] - gdde
        mA = np.array([[det[d]["rdra"], det[d]["rdde"]] for d in det if d.startswith("nrca")])
        mB = np.array([[det[d]["rdra"], det[d]["rdde"]] for d in det if d.startswith("nrcb")])
        if len(mA) and len(mB):
            metrics["intermodule_diff"] = float(np.hypot(*(mA.mean(0) - mB.mean(0))))
            metrics["worst_detector"] = max(det, key=lambda d: np.hypot(det[d]["rdra"], det[d]["rdde"]))

    # ---- figure layout depends on whether there is an A/B overlap to show.  With NO overlap
    # (single module, or unmeasurable) the A/B half + cutout gallery are OMITTED and the figure is
    # the per-detector quiver alone; an empty panel would only add noise.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _draw_quiver(axq):
        if det:
            xs = np.array([v["ra"] for v in det.values()], float)
            ys = np.array([v["dec"] for v in det.values()], float)
            us = np.array([v["rdra"] for v in det.values()], float)
            vs = np.array([v["rdde"] for v in det.values()], float)
            cols = ["#4477aa" if d.startswith("nrca") else "#ee6677" for d in det]
            # ADAPTIVE scale (mas per data-degree): size the largest arrow to ~25% of the field
            # span, instead of a fixed scale=2000 tuned for a full-mosaic FOV.  On a small subarray
            # field (sickle sub640 ~0.008 deg) that fixed scale drew ~9" arrows from the corner
            # detectors that ran clean off the axes (issue #13, "all vectors out of frame").
            mag = np.hypot(us, vs); maxmag = float(np.nanmax(mag)) if mag.size else 1.0
            spanx = float(np.ptp(xs)) or 1e-3; spany = float(np.ptp(ys)) or 1e-3
            span = max(spanx, spany)
            # Scale (mas per data-degree).  A PURELY adaptive scale (largest arrow = 25% of the span)
            # would render a 0.5 mas and a 500 mas residual identically, so floor the scale at a
            # FIXED 15 mas (= THRESH['intermodule']) reference: residuals below the gate stay
            # visibly small, and only larger ones grow (and are then capped to 25% of the span so
            # they cannot run off the axes, the sub640 failure in #13).
            ref = float(aa.THRESH["intermodule"]) / (0.25 * span)     # 15 mas -> ~25% of the span
            scale = max(maxmag / (0.25 * span), ref, 1e-6)
            q = axq.quiver(xs, ys, us, vs, color=cols, angles="xy", scale_units="xy",
                           scale=scale, width=0.007)
            # key is the fixed 15 mas ruler, so arrow length is comparable across observations
            axq.quiverkey(q, 0.5, 0.06, float(aa.THRESH["intermodule"]),
                          f"{aa.THRESH['intermodule']:g} mas (gate)", labelpos="E",
                          coordinates="axes", fontproperties={"size": 8})
            for d, v in det.items():
                # annotate each arrow with the number of VIRAC-matched stars behind it
                axq.annotate(f"{d} (n={v['n']})", (v["ra"], v["dec"]), fontsize=5.8,
                             ha="center", va="bottom")
            # EXPAND the axes to contain the arrow TIPS (+ margin) so no vector leaves the frame.
            tipx = xs + us / scale; tipy = ys + vs / scale
            allx = np.concatenate([xs, tipx]); ally = np.concatenate([ys, tipy])
            mx = 0.18 * max(float(np.ptp(allx)), 1e-3); my = 0.18 * max(float(np.ptp(ally)), 1e-3)
            axq.set_xlim(allx.min() - mx, allx.max() + mx)
            axq.set_ylim(ally.min() - my, ally.max() + my)
            axq.invert_xaxis(); axq.set_ylabel("Dec"); axq.set_xlabel("RA")
            # 'A−B diff' only means something with BOTH modules; a single-module field has no NRCA
            # to difference, so drop the 'A−B diff = nan' clause there.
            two_module = (any(d.startswith("nrca") for d in det) and
                          any(d.startswith("nrcb") for d in det))
            abdiff = (f"A−B diff = {metrics['intermodule_diff']:.1f} mas  ·  "
                      if two_module and metrics.get("intermodule_diff") is not None else "")
            axq.set_title(f"per-detector residual vs VIRAC (bulk-removed) — {filt}\n"
                          f"{abdiff}one arrow/detector (n = VIRAC matches)", fontsize=9, pad=12)
        else:
            axq.text(0.5, 0.5, "per-detector cats unavailable", ha="center", va="center", fontsize=8)

    if ov:
        # Top row: per-detector quiver | A↔B overlap (all stars) | A↔B (S/N>10, if measurable) |
        # A↔B overlap FOOTPRINT (sky map coloured by |A−B|, high-S/N).  Bottom row: cutout gallery
        # spanning the width.
        # Row 0: per-detector quiver | A↔B overlap (all stars) | A↔B (S/N>10, if measurable).
        # Row 1: the A↔B overlap FOOTPRINT spanning the full width (the overlap is a thin, long
        # strip, so a full-width row with data-driven aspect makes the per-star colour readable).
        # Row 2: cutout gallery spanning the full width.
        ncols = 3 if ov_hi else 2
        fig = plt.figure(figsize=(5.0 * ncols + 1.0, 11.5))
        gs = fig.add_gridspec(3, ncols, height_ratios=[1.25, 0.55, 0.75], hspace=0.7, wspace=0.62)
        fig.subplots_adjust(top=0.88, bottom=0.05, left=0.06, right=0.97)
        axq = fig.add_subplot(gs[0, 0]); _draw_quiver(axq)
        axo = fig.add_subplot(gs[0, 1]); _draw_ab_panel(axo, ov, "A↔B overlap — all stars")
        if ov_hi:
            axh = fig.add_subplot(gs[0, 2])
            _draw_ab_panel(axh, ov_hi, "A↔B overlap — flux S/N > 10")
        # footprint map (full-width row): prefer the high-S/N set (cleaner), else all stars
        axfp = fig.add_subplot(gs[1, :])
        fp_ov = ov_hi if ov_hi else ov
        _draw_ab_footprint(axfp, fp_ov, "S/N > 10" if ov_hi else "all stars")
        metrics["n_overlap_footprint"] = int(len(fp_ov["ra_arr"]))

        # (3) doubled-star cutout gallery.  Pick the mosaic that actually COVERS the overlap-star
        # positions (a -merged tile can cover a different sub-region than the module catalogues), not
        # a fixed 'prefer merged' that may leave every cutout off-frame (issue #38 cloudef o005).
        ncut = 6
        _ovpos = np.asarray(ov["pos"]) if ov.get("pos") is not None and len(ov["pos"]) else None
        cut_path, _ncov = (_mosaic_covering(o, filt, _ovpos[:, 0], _ovpos[:, 1])
                           if _ovpos is not None else (None, 0))
        cut_path = cut_path or mpath                       # fall back to the default pick
        if cut_path and os.path.exists(cut_path):
            mpath = cut_path
            with fits.open(_used(mpath, f"{filt} mosaic (cutout gallery)")) as hdul:
                sci = hdul["SCI"] if "SCI" in hdul else hdul[1]
                data = sci.data.astype("float32"); w = WCS(sci.header)
            from astropy.coordinates import SkyCoord
            from astropy.visualization import ZScaleInterval, ImageNormalize, AsinhStretch
            # Space the gallery out: pos is already one entry per distinct overlap star, but greedily
            # keep only stars >0.5" apart so the 6 cutouts sample different parts of the strip rather
            # than clustering on one bright clump.
            picks = []
            for ra, dec in ov["pos"][:2000]:
                if picks:
                    prev = SkyCoord([p[0] for p in picks] * u.deg, [p[1] for p in picks] * u.deg)
                    if SkyCoord(ra * u.deg, dec * u.deg).separation(prev).arcsec.min() < 0.5:
                        continue
                picks.append((ra, dec))
                if len(picks) >= ncut * 3:      # gather extras; some cutouts fail the finite check
                    break
            # Collect the VALID cutouts FIRST, then lay out exactly as many axes as we can draw.
            # (Pre-creating ncut inset axes and filling only some left blank white boxes on any
            # field with fewer than ncut usable cutouts -- a real bug seen on issue #38.)
            cuts = []
            for ra, dec in picks:
                if len(cuts) >= ncut:
                    break
                try:
                    x, y = w.world_to_pixel(SkyCoord(ra * u.deg, dec * u.deg))
                    cut = Cutout2D(data, (float(x), float(y)), 25, wcs=w)
                except (ValueError, IndexError):
                    continue
                if not np.isfinite(cut.data).any() or np.nanmax(cut.data) <= 0:
                    continue
                cuts.append(cut.data)
            shown = len(cuts)
            strip = fig.add_subplot(gs[2, :]); strip.axis("off")
            if shown:
                n = shown
                for i, cdata in enumerate(cuts):
                    a = strip.inset_axes([i / n + 0.01, 0.05, 0.92 / n, 0.85])
                    norm = ImageNormalize(cdata, interval=ZScaleInterval(), stretch=AsinhStretch())
                    a.imshow(cdata, origin="lower", cmap="gray", norm=norm)
                    a.set_xticks([]); a.set_yticks([]); a.set_title(f"{i + 1}", fontsize=7)
            else:
                # Distinguish "no drizzled mosaic covers the overlap zone" (a footprint mismatch --
                # the module catalogues and the mosaics are on disjoint sky, a real reduction problem)
                # from a generic empty result, so the message is a diagnostic, not a shrug.
                msg = ("the drizzled mosaic does not cover the module-overlap zone — the catalogue "
                       "and the mosaic are on disjoint footprints (reduction mismatch)"
                       if _ncov == 0 else "no usable overlap-star cutouts on the mosaic")
                strip.text(0.5, 0.5, msg, ha="center", va="center", fontsize=9, style="italic")
                metrics["cutout_footprint_mismatch"] = bool(_ncov == 0)
            from astropy.wcs.utils import proj_plane_pixel_scales
            pscale = float(np.mean(proj_plane_pixel_scales(w))) * 3600.0     # arcsec/pix from WCS
            fig.text(0.5, 0.02,
                     f"{shown} star{'s' if shown != 1 else ''} from the NRCA∩NRCB overlap of the "
                     f"{filt} merged mosaic (each detected in BOTH modules; 25 px ≈ "
                     f"{25 * pscale:.1f}\").",
                     ha="center", fontsize=8)
        title_extra = ""
        suptitle_y = 0.98
    else:
        # no A/B overlap -> quiver only, at a compact size (no empty right half / cutout row).
        # Reserve top room so the suptitle clears the axes title + quiverkey (all top-anchored).
        fig = plt.figure(figsize=(6.4, 5.9))
        _draw_quiver(fig.add_subplot(1, 1, 1))
        fig.subplots_adjust(top=0.80)
        suptitle_y = 0.995
        title_extra = (f"  ·  single module ({single_module})" if single_module
                       else "  ·  (no overlap)")

    # a single-module obs (sickle = NRCB only) has no A/B comparison to fail -> N/A passes.
    if single_module:
        metrics["single_module"] = single_module
    nan_frac = metrics.get("nan_frac", 0.0)
    high_nan = nan_frac > _NAN_FRAC_FLAG        # usable but degraded -> surface + don't pass
    if high_nan:
        title_extra += f"  ·  ⚠ {nan_frac * 100:.0f}% NaN centroids"
    metrics["passed"] = bool((single_module or (ov and ov["off"] < aa.THRESH["intermodule"]))
                             and not high_nan)
    if metrics.get("roll_corrected"):
        title_extra += "  ·  roll-corrected"
    elif metrics.get("roll_tag"):
        title_extra += "  ·  ⚠ roll correction unavailable (uncorrected cats)"
    fig.suptitle(f"{o.target} {o.obsid} — module overlap measurement ({filt}){title_extra}",
                 fontsize=11, y=suptitle_y)
    return _save(fig, f"{o.obsid}_stage5.png"), metrics


# --------------------------------------------------------------------------- STAGE 9 (PSF vs aper)
def _psf_flux_positions(o, filt):
    """(SkyCoord, PSF flux_fit, catalog basename) from the highest-tier jicama catalog carrying
    ``flux_<filt>`` + ``skycoord_<filt>``, or (None, None, None)."""
    from astropy.io import fits
    from astropy.table import Table
    fcol = f"flux_{filt.lower()}"; sccol = f"skycoord_{filt.lower()}"
    best_path = None; best_rank = (-1.0, -1.0)
    for p, kind, tier, mtime in _catalog_candidates(o):
        if (tier, mtime) <= best_rank:
            continue
        # cheap TTYPE header probe before the (large) full read -- match _catalog_for's pattern
        try:
            hdr = fits.getheader(p, ext=1)
        except (OSError, IndexError):
            continue
        low = {str(hdr.get(f"TTYPE{i}", "")).lower() for i in range(1, hdr.get("TFIELDS", 0) + 1)}
        if fcol in low and f"{sccol}.ra" in low:      # skycoord mixin serializes as "<name>.ra"
            best_path = p; best_rank = (tier, mtime)
    if best_path is None:
        return None, None, None
    try:
        t = Table.read(_used(best_path, f"PSF-flux catalogue ({filt})"))
    except (OSError, ValueError):
        return None, None, None
    sc = t[sccol]; flux = np.asarray(t[fcol], float); name = os.path.basename(best_path)
    g = np.isfinite(sc.ra.deg) & np.isfinite(sc.dec.deg) & np.isfinite(flux) & (flux > 0)
    return (sc[g], flux[g], name) if int(g.sum()) >= 50 else (None, None, None)


# Minimum aperture SNR for a star to enter the PSF-vs-aperture comparison.  Set high: the point is
# a CLEAN locus of well-measured stars, not completeness, and in a crowded field a low-SNR aperture
# is background-dominated and scatters by magnitudes.
_APER_SNR_MIN = 30.0


def _recentroid_com(data, x, y, box=11):
    """Snap each (x, y) to the local intensity centroid within a ``box``x``box`` stamp (background
    removed as the stamp minimum).  The catalog positions can sit several pixels off the star on the
    mosaic when the catalog and the mosaic are on DIFFERENT frames (a stale catalogue vs a re-tied
    mosaic: cloudef's ~150 mas ~= 5 px), which would place a small aperture on blank sky.  Recentring
    within a box larger than the plausible shift but smaller than the isolation radius puts the
    aperture back on the star.  Returns (x_new, y_new, moved_px) with the per-star shift; stars whose
    stamp runs off the image or has no positive flux keep their original position (moved = 0)."""
    half = box // 2
    x = np.asarray(x, float); y = np.asarray(y, float)
    xn, yn = x.copy(), y.copy()
    ny, nx = data.shape
    xi = np.round(x).astype(int); yi = np.round(y).astype(int)
    ok = (xi - half >= 0) & (xi + half < nx) & (yi - half >= 0) & (yi + half < ny)
    if ok.any():
        oy, ox = np.mgrid[-half:half + 1, -half:half + 1]
        stamps = data[yi[ok, None, None] + oy[None], xi[ok, None, None] + ox[None]]
        stamps = np.where(np.isfinite(stamps), stamps, 0.0).astype(float)
        stamps = stamps - stamps.min(axis=(1, 2), keepdims=True)
        w = stamps.sum(axis=(1, 2))
        wpos = w > 0
        cx = np.zeros(int(ok.sum())); cy = np.zeros(int(ok.sum()))
        cx[wpos] = (stamps * ox[None]).sum(axis=(1, 2))[wpos] / w[wpos]
        cy[wpos] = (stamps * oy[None]).sum(axis=(1, 2))[wpos] / w[wpos]
        xn[ok] = np.where(wpos, xi[ok] + cx, x[ok])
        yn[ok] = np.where(wpos, yi[ok] + cy, y[ok])
    moved = np.hypot(xn - x, yn - y)
    return xn, yn, moved


def stage9_psf_vs_aper(o: Observation, sw, r_ap=3.0, r_in=6.0, r_out=9.0, iso_px=12.0, maxn=20000):
    """PSF vs aperture photometry check.  The jicama catalog reports PSF-fit fluxes; here we
    RE-MEASURE simple aperture photometry (local-annulus background) on the mosaic at the catalog
    positions and compare.  Restricted to ISOLATED stars (nearest catalog neighbour > ``iso_px``
    px) so a neighbour's light doesn't contaminate the aperture -- a cheap stand-in until the
    pipeline emits aperture catalogs.  A tight (aper−psf) locus at a constant offset (the aperture
    correction) means the two photometries agree; curvature/scatter flags PSF-model or
    crowding problems."""
    import matplotlib
    matplotlib.use("Agg")
    from astropy.io import fits
    from astropy.wcs import WCS
    from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry, ApertureStats
    metrics = dict(stage=9, sw=sw, r_ap_px=r_ap, iso_px=iso_px)
    sc, psf_flux, src = _psf_flux_positions(o, sw)
    mpath = _mosaic_path(o, sw)
    if sc is None or not mpath:
        reason = ("no jicama catalog with a PSF flux column for this filter" if sc is None
                  else "no mosaic on disk to measure aperture photometry on")
        png = _note_figure(o, "stage9", "PSF-vs-APER UNMEASURABLE",
                               f"Cannot compare PSF vs aperture photometry: {reason}.")
        metrics.update(available=False, na_reason=reason, passed=None)
        return png, metrics
    metrics["catalog"] = src
    try:
        with fits.open(_used(mpath, f"{sw} mosaic (aperture photometry)")) as h:
            sci = h["SCI"] if "SCI" in h else h[1]
            data = sci.data.astype("float32"); w = WCS(sci.header)
    except (OSError, ValueError, KeyError):
        png = _red_flag_figure(o, "stage9", "MOSAIC UNREADABLE", f"Could not read {mpath}.")
        metrics.update(red_flag=True, red_flag_reason="mosaic unreadable", passed=False)
        return png, metrics
    x, y = w.world_to_pixel(sc)
    ny, nx = data.shape
    inb = (x > r_out + 1) & (x < nx - r_out - 1) & (y > r_out + 1) & (y < ny - r_out - 1)
    # ISOLATED: nearest catalog neighbour farther than iso_px (exclude blended stars)
    from scipy.spatial import cKDTree
    xy = np.c_[x, y]
    nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
    keep = inb & (nn > iso_px)
    if int(keep.sum()) < 50:
        png = _red_flag_figure(o, "stage9", "TOO FEW ISOLATED STARS",
                               f"Only {int(keep.sum())} isolated (>{iso_px:.0f} px) in-bounds stars "
                               f"— not enough for a PSF-vs-aperture comparison.")
        metrics.update(red_flag=True, red_flag_reason="too few isolated stars", passed=False)
        return png, metrics
    idx = np.where(keep)[0]
    if idx.size > maxn:                         # cap cost: brightest maxn isolated stars
        idx = idx[np.argsort(psf_flux[idx])[::-1][:maxn]]
    # Snap to the star on the MOSAIC before measuring: the catalog can be on a different frame than
    # the mosaic (stale catalogue vs re-tied mosaic), which would otherwise put the aperture on blank
    # sky and manufacture a huge, scattered aperture-minus-PSF "offset" (cloudef o005).  The box
    # (11 px) exceeds a plausible frame shift and stays inside the isolation radius, so no CATALOGUED
    # neighbour sits in it -- but uncatalogued flux can still pull the centroid several px in a
    # crowded field, which the ``moved < 3`` quality gate below keeps out of the comparison.
    xr, yr, moved = _recentroid_com(data, x[idx], y[idx], box=11)
    # med_shift is measured over ALL isolated stars (including the far-moved ones the gate will drop),
    # so a genuine whole-frame shift still shows; in a crowded field the uncatalogued-flux drag makes
    # it an UPPER BOUND on the true catalog-vs-mosaic registration offset, not an exact value.
    med_shift = float(np.median(moved)) if len(moved) else 0.0
    metrics["recentroid_shift_px_med"] = med_shift
    metrics["catalog_mosaic_mismatch"] = bool(med_shift > 2.0)   # ~half the F162M PSF FWHM
    pos = np.c_[xr, yr]
    ap = CircularAperture(pos, r=r_ap)
    ann = CircularAnnulus(pos, r_in=r_in, r_out=r_out)
    # ApertureStats is NaN-aware -- feed it the RAW data so a coverage-gap NaN in the annulus is
    # ignored (nan_to_num(0) would bias the median low).  The aperture SUM needs finite pixels, so
    # zero-fill only there; the `good` mask below drops any star whose aperture still went bad.
    apstats = ApertureStats(data, ann)                       # NaN-aware annulus stats
    bkg = apstats.median                                     # local background per pixel
    bkg_std = np.asarray(apstats.std, float)                 # its scatter (inflated by any neighbour)
    raw = aperture_photometry(np.nan_to_num(data, nan=0.0), ap)["aperture_sum"]
    aper_flux = np.asarray(raw, float) - np.asarray(bkg, float) * ap.area
    # DROP apertures that contain a NaN pixel (usually a saturated core or coverage gap): zero-fill
    # would read them too faint by ~0.15 mag with no flag.  Better excluded than silently biased.
    nanmask = (~np.isfinite(data)).astype("float32")
    nan_in_ap = np.asarray(aperture_photometry(nanmask, ap)["aperture_sum"], float) > 0.5
    metrics["n_aper_with_nan"] = int(nan_in_ap.sum())
    pf = psf_flux[idx]
    # STAR-QUALITY GATE.  A simple aperture is only meaningful on a star that dominates its aperture:
    # in a crowded field the annulus fills with neighbour light (large bkg_std), the background
    # subtraction goes wrong, and aper-minus-PSF scatters by magnitudes even for nominally "isolated"
    # stars (cloudef o005: 2 mag).  Keep only stars whose aperture flux is well above the local
    # background noise (SNR) and whose recentroid landed confidently (a large move = blended/ambiguous).
    aper_noise = bkg_std * np.sqrt(float(ap.area))
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = aper_flux / aper_noise
    metrics["aper_snr_min"] = float(_APER_SNR_MIN)
    good = (np.isfinite(aper_flux) & (aper_flux > 0) & np.isfinite(pf) & (pf > 0) & (~nan_in_ap)
            & np.isfinite(snr) & (snr > _APER_SNR_MIN) & (moved < 3.0))
    metrics["n_after_quality_gate"] = int(good.sum())
    if int(good.sum()) < 50:                                 # gate removed too many -> not measurable
        png = _red_flag_figure(o, "stage9", "TOO FEW CLEAN STARS",
                               f"Only {int(good.sum())} isolated stars pass the aperture SNR/"
                               f"recentroid quality gate (crowding or a catalog-mosaic frame "
                               f"mismatch) — not enough for a PSF-vs-aperture comparison.")
        metrics.update(red_flag=True, red_flag_reason="too few clean stars after quality gate",
                       passed=False)
        return png, metrics
    m_psf = -2.5 * np.log10(pf[good]); m_aper = -2.5 * np.log10(aper_flux[good])
    dmag = m_aper - m_psf
    apcorr = float(np.median(dmag)); scat = float(aa.mad_std(dmag))
    # tail fraction: the disagreement population mad_std is blind to.  Gate on BOTH the core
    # scatter and this tail so a PSF-model failure in a minority can't read green.
    tail_frac = float(np.mean(np.abs(dmag - apcorr) > 0.3)) if len(dmag) else 1.0
    metrics.update(n_isolated=int(good.sum()), aper_corr_med=apcorr, aper_psf_scatter=scat,
                   frac_gt_0p3mag=tail_frac, n_capped=bool(idx.size >= maxn),
                   passed=bool(scat < 0.15 and tail_frac < 0.05))
    import matplotlib.pyplot as plt
    fig, ax = _fig(1, 2, 5.6, 5.0)
    fig.subplots_adjust(wspace=0.32, top=0.86, bottom=0.12)
    a0 = ax[0][0]
    hb = a0.hexbin(m_psf, m_aper, gridsize=60, bins="log", cmap="viridis", mincnt=1)
    fig.colorbar(hb, ax=a0, label="log N", shrink=0.85)
    lo, hi = np.nanpercentile(np.r_[m_psf, m_aper], [1, 99])
    a0.plot([lo, hi], [lo + apcorr, hi + apcorr], "r-", lw=1.2,
            label=f"1:1 + aper.corr ({apcorr:+.2f})")
    a0.set_xlim(lo, hi); a0.set_ylim(lo, hi); a0.set_aspect("equal")
    a0.set_xlabel("PSF instrumental mag"); a0.set_ylabel("aperture instrumental mag")
    a0.legend(fontsize=8, loc="upper left")
    a0.set_title(f"PSF vs aperture ({_dataset_label({'source': 'release:' + src})})", fontsize=9)
    a1 = ax[0][1]
    hb2 = a1.hexbin(m_psf, dmag, gridsize=60, bins="log", cmap="magma", mincnt=1)
    fig.colorbar(hb2, ax=a1, label="log N", shrink=0.85)
    a1.axhline(apcorr, color="c", lw=1.2, label=f"median {apcorr:+.2f}")
    # show the FULL residual range (don't crop the disagreement tail out of the plot that exists to
    # surface it); pad the data range a little.
    dlo, dhi = np.nanpercentile(dmag, [0.2, 99.8])
    a1.set_ylim(min(dlo, apcorr - 0.3), max(dhi, apcorr + 0.3))
    a1.set_xlabel("PSF instrumental mag"); a1.set_ylabel("aperture − PSF [mag]")
    a1.legend(fontsize=8, loc="upper right")
    a1.set_title(f"{int(good.sum())} isolated stars (>{iso_px:.0f} px)  "
                 f"scatter {scat:.3f} mag\n{100 * tail_frac:.1f}% beyond ±0.3 mag "
                 f"(r_ap={r_ap:.0f}px)", fontsize=9)
    fig.suptitle(f"{o.target} {o.obsid} — PSF vs aperture photometry ({sw})", fontsize=11, y=0.98)
    return _save(fig, f"{o.obsid}_stage9.png"), metrics


# --------------------------------------------------------------------------- STAGE 10
# Jay Anderson's JWST1PASS across-exposure consistency product.  jwst1pass fits every _cal frame
# with an empirical library PSF (STDPSF) + geometric-distortion correction (STDGDC), the per-chip
# .xympqsuvw catalogues are combined into a per-exposure META frame, matched across exposures
# (xym2mat) and collated (xym2bar) into MATCHUP.XYMEEE: one row per star carrying the mean position
# and instrumental magnitude in the reference frame and the RMS of each across the exposures it was
# found in.  Those RMS columns are the "is everything in family?" photometric+astrometric check --
# reproduced here as the four panels of Jay's show_matchup.sm (XRMS / YRMS / MAG-RMS / QFIT vs mag).
# Jay's META reference grid is 32 mas/pixel for the F182M (SW) products in hand -- it is the grid
# the map2avg transforms resample every chip onto, the SW native scale.  An LW MATCHUP would be
# built on a coarser grid, so this SW constant would make its position RMS ~2x too small; the stage
# flags that case (meta_scale_assumed_sw) rather than silently converting, since no LW product
# exists yet to read the true scale from.
_META_PIX_MAS = 32.0
# Products live under the per-field reduction tree; brick and cloudc are on /blue, the rest on
# /orange (the same split the peppar products use).
_JWST1PASS_ROOTS = {"brick": "/blue/adamginsburg/adamginsburg/jwst",
                    "cloudc": "/blue/adamginsburg/adamginsburg/jwst"}
_JWST1PASS_DEFAULT_ROOT = "/orange/adamginsburg/jwst"
# MATCHUP.XYMEEE columns (1-indexed in the header): xbar ybar mbar xsig ysig msig qbar Nf Ng Nm ...
_XYMEEE_COLS = dict(x=0, y=1, m=2, ex=3, ey=4, em=5, q=6, Nf=7, Ng=8, Nm=9)
# jwst1pass "no valid measurement" sentinels: 9.0 on the position/mag RMS columns and 9.999 on
# qfit (a different value -- they must be filtered separately), and mbar == 0 marks an unmeasured
# star.  All pile up as a false floor/ceiling if kept: on the real F182M file 197 rows carry
# q == 9.999, which without the qfit cut draw a hard line at the top of the QFIT panel three orders
# of magnitude from the data (its 99.9th percentile is 0.35).
_XYMEEE_SENTINEL = 9.0
_XYMEEE_QFIT_SENTINEL = 9.999


def _read_matchup_xymeee(path):
    """Parse a JWST1PASS ``MATCHUP.XYMEEE`` into a column dict (numpy arrays), keeping only rows a
    star was actually measured in: found in >= 2 exposures (``Ng``), a real instrumental magnitude
    (``mbar`` < 0), and no RMS/qfit sentinel.  Returns None if the file has no usable rows."""
    cols = tuple(_XYMEEE_COLS[k] for k in ("x", "y", "m", "ex", "ey", "em", "q", "Nf", "Ng", "Nm"))
    arr = np.loadtxt(_used(path, "JWST1PASS MATCHUP.XYMEEE"), usecols=cols, comments="#", ndmin=2)
    if arr.size == 0:
        return None
    x, y, m, ex, ey, em, q, Nf, Ng, Nm = arr.T
    good = (np.isfinite(m) & (m < 0) & (Ng >= 2)
            & (ex < _XYMEEE_SENTINEL) & (ey < _XYMEEE_SENTINEL) & (em < _XYMEEE_SENTINEL)
            & (q < _XYMEEE_QFIT_SENTINEL))
    if int(good.sum()) < 50:
        return None
    keys = ("x", "y", "m", "ex", "ey", "em", "q", "Nf", "Ng", "Nm")
    return {k: v[good] for k, v in zip(keys, (x, y, m, ex, ey, em, q, Nf, Ng, Nm))}


def _jwst1pass_matchup(o: Observation, filt):
    """Path to the ``MATCHUP.XYMEEE`` for this obs's field+filter, or None if jwst1pass has not been
    run for it.  The products are laid out per observation as
    ``{root}/{field}/jwst1pass/{FILT}/o{obs}/match/MATCHUP.XYMEEE``; the flat ``{FILT}/MATCHUP.XYMEEE``
    and ``{FILT}/03.MATCHUP/`` conventions are also accepted (shallow globs only -- no recursive
    ``**`` over the products tree).  The lookup is OBS-SCOPED: a filter dir can hold several
    observations (brick F182M/o001 vs F200W/o004), so an unscoped glob would pick another obs's
    product.  ``QA_JWST1PASS_DIR`` overrides the lookup wholesale (a one-off product directory)."""
    if not filt:
        return None
    override = os.environ.get("QA_JWST1PASS_DIR")
    obs = f"o{o.obs}"
    if override:
        for cand in (f"{override}/MATCHUP.XYMEEE", f"{override}/03.MATCHUP/MATCHUP.XYMEEE"):
            if os.path.isfile(cand):
                return cand
        hits = sorted(glob.glob(f"{override}/*/MATCHUP.XYMEEE"))
        return hits[0] if hits else None
    base = f"{_JWST1PASS_ROOTS.get(o.field, _JWST1PASS_DEFAULT_ROOT)}/{o.field}/jwst1pass/{filt}"
    # obs-scoped per-observation layout first, then the legacy flat conventions
    for cand in (f"{base}/{obs}/match/MATCHUP.XYMEEE",
                 f"{base}/{obs}/03.MATCHUP/MATCHUP.XYMEEE",
                 f"{base}/{obs}/MATCHUP.XYMEEE",
                 f"{base}/MATCHUP.XYMEEE",
                 f"{base}/03.MATCHUP/MATCHUP.XYMEEE"):
        if os.path.isfile(cand):
            return cand
    # obs-scoped shallow globs (one and two levels below the obs dir)
    for pat in (f"{base}/{obs}/*/MATCHUP.XYMEEE", f"{base}/{obs}/*/*/MATCHUP.XYMEEE"):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    return None


_PSFPERTS_VLIM = 0.1                     # jwst1pass clips the montage to +/-0.1; match it
_PSFPERTS_CLIP = 0.0999                  # frame lines + unused cells sit at +/-0.1; exclude for rms


def _jwst1pass_psfperts(o: Observation, filt):
    """Per-detector ``LOG.psfperts.fits`` (Jay's perturbation-PSF residual images) for this
    obs/filter, as a list of ``(detector, path)`` sorted by detector.  Same obs-scoped layout as the
    MATCHUP product: ``{root}/{field}/jwst1pass/{FILT}/o{obs}/{DET}/LOG.psfperts.fits``.  Empty list
    if jwst1pass was run without PERT, or no products on disk."""
    if not filt:
        return []
    base = (f"{_JWST1PASS_ROOTS.get(o.field, _JWST1PASS_DEFAULT_ROOT)}/{o.field}/jwst1pass/"
            f"{filt}/o{o.obs}")
    out = []
    for p in sorted(glob.glob(f"{base}/*/LOG.psfperts.fits")):
        out.append((os.path.basename(os.path.dirname(p)), p))
    return out


def _psfperts_vlim(pp):
    """Shared diverging half-range (frac. flux) for the perturbation-PSF rows, scaled to the DATA.

    Jay's montage clips to ±0.1, but the real perturbation is often ~0.002–0.02, which renders as a
    flat near-white panel on a fixed ±0.1 scale (the reported "shows nothing").  Use a robust
    percentile of the interior |flux| pooled across ALL detectors, so the rows share one scale, then
    floor it so an essentially-flat chip still gets a usable ramp and cap it at Jay's 0.1 so the
    display never exceeds the montage range.  Returns _PSFPERTS_VLIM if nothing is readable."""
    from astropy.io import fits
    vals = []
    for det, path in pp:
        try:
            img = np.asarray(fits.getdata(path), float)
        except (OSError, ValueError, KeyError):
            continue
        c = np.abs(img) < _PSFPERTS_CLIP
        if c.any():
            vals.append(np.abs(img[c]))
    if not vals:
        return _PSFPERTS_VLIM
    return _psfperts_scale(np.concatenate(vals))


def _psfperts_scale(absvals):
    """Data-scaled diverging half-range from interior |flux|: the 99th percentile, floored at 0.01
    and capped at Jay's ±0.1.  Factored out for testing.  The floor keeps an essentially-flat chip
    on a usable ramp; the cap keeps the display within Jay's montage range; the percentile is what
    makes a ~0.002 perturbation visible instead of flat-white on a fixed ±0.1 scale."""
    a = np.asarray(absvals, float)
    if a.size == 0 or not np.isfinite(a).any():
        return _PSFPERTS_VLIM
    return float(min(_PSFPERTS_VLIM, max(0.01, float(np.nanpercentile(a, 99)))))


def _draw_psfperts_row(a, path, det, filt, vlim=_PSFPERTS_VLIM):
    """Draw one detector's perturbation-PSF residual image (``LOG.psfperts.fits``) into axis ``a`` as
    a full-width panel, on the diverging +/-0.1 scale jwst1pass clips to.  Returns (mappable, rms) --
    rms over the UNCLIPPED interior (|v| < 0.0999), since the montage's frame lines and unused cells
    sit at +/-0.1 and would otherwise dominate.  (None, None) if the file cannot be read."""
    import matplotlib.pyplot as plt
    from astropy.io import fits
    try:
        img = np.asarray(fits.getdata(_used(path, f"{filt} {det} psfperts")), float)
    except (OSError, ValueError, KeyError):
        a.axis("off"); return None, None
    content = np.abs(img) < _PSFPERTS_CLIP
    # crop to the content bounding box (drops pure-margin rows/cols) ...
    rows = np.where(content.any(1))[0]; cols = np.where(content.any(0))[0]
    if rows.size and cols.size:
        sl = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
        img = img[sl]; content = content[sl]
    rms = float(np.sqrt(np.nanmean(img[content] ** 2))) if content.any() else float("nan")
    # ... and blank the +/-0.1 fill + frame lines to white, so the panel shows only the actual
    # perturbation stamps rather than a large dark fill block (the fill is Jay's unused montage cells).
    disp = np.where(content, img, np.nan)
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("white")
    im = a.imshow(disp, origin="lower", cmap=cmap, vmin=-vlim, vmax=vlim, aspect="auto")
    a.set_title(f"perturbation-PSF residual — {det}   interior rms = {rms:.3f}", fontsize=8.5)
    a.set_xticks([]); a.set_yticks([])
    return im, rms


def _saturation_turnover(m, sig, floor):
    """Brightest magnitude at which the binned RMS has climbed to 2x the faint-side floor -- the
    onset of the saturation/bright-star degradation Jay notes.  None if it never does."""
    med, _, _, ctr = _binned_stat(m, sig)
    if med is None:
        return None
    over = ctr[(med > 2.0 * floor) & (ctr < np.median(ctr))]     # bright half only
    return float(over.min()) if over.size else None


def stage10_photometric_consistency(o: Observation, sw, lw):
    """JWST1PASS across-exposure consistency (Jay Anderson's ``MATCHUP.XYMEEE``): for every star the
    RMS of its position (X, Y) and instrumental magnitude across the exposures it was found in, plus
    the mean quality-of-fit, all versus instrumental magnitude.  The four panels reproduce Jay's
    ``show_matchup.sm``.  A tight, flat bright-end floor that rises only at the faint (S/N) and
    saturated (bright) ends is "in family"; a raised or structured floor flags a photometric or
    distortion problem in that filter's frames."""
    import matplotlib
    matplotlib.use("Agg")
    metrics = dict(stage=10, sw=sw, lw=lw)
    # jwst1pass is run per filter; prefer the SW channel (Jay's F182M example), fall back to LW.
    filt = next((f for f in (sw, lw) if f and _jwst1pass_matchup(o, f)), None)
    if filt is None:
        reason = "no JWST1PASS MATCHUP.XYMEEE product on disk for this obs/filter"
        png = _note_figure(o, "stage10", "JWST1PASS CONSISTENCY UNAVAILABLE",
                               f"Cannot build the across-exposure consistency panels: {reason}.")
        metrics.update(available=False, na_reason=reason, passed=None)
        return png, metrics
    metrics["filter"] = filt
    d = _read_matchup_xymeee(_jwst1pass_matchup(o, filt))
    if d is None:
        reason = "MATCHUP.XYMEEE has too few multiply-measured stars (Ng>=2) to assess consistency"
        png = _red_flag_figure(o, "stage10", "JWST1PASS CONSISTENCY UNAVAILABLE", reason + ".")
        metrics.update(red_flag=True, red_flag_reason=reason, passed=False)
        return png, metrics

    m = d["m"]
    exm = d["ex"] * _META_PIX_MAS         # position RMS: META pixels -> mas (SW grid, see constant)
    eym = d["ey"] * _META_PIX_MAS
    metrics["n_stars"] = int(m.size)
    metrics["n_exposures"] = int(np.nanmax(d["Nf"]))
    metrics["meta_pix_mas"] = _META_PIX_MAS
    # _META_PIX_MAS is the SW grid scale; an LW MATCHUP would sit on a coarser grid, so flag the
    # position-RMS-in-mas as unconfirmed rather than converting it silently 2x too small.
    if filt.upper() in _LW_PREF:
        metrics["meta_scale_assumed_sw"] = True

    import matplotlib.pyplot as plt
    # One integrated figure: the 2x2 across-exposure consistency panels on top, then -- when
    # jwst1pass ran with PERT -- one FULL-WIDTH per-detector perturbation-PSF residual row per chip
    # below (LOG.psfperts.fits).  Both belong to the same stage-10 check, so they share one comment.
    pp = _jwst1pass_psfperts(o, filt)
    ndet = len(pp)
    W = 11.0
    hr = [4.0, 4.0] + [3.0] * ndet                       # 2 consistency rows + 1 per psfperts chip
    fig = plt.figure(figsize=(W, sum(hr) + 1.0))
    gs = fig.add_gridspec(2 + ndet, 2, height_ratios=hr, hspace=0.6, wspace=0.24)
    axc = [[fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
           [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]]
    panels = [
        (axc[0][0], exm, "X RMS (mas)", "x_rms_floor_mas", 3.0 * _META_PIX_MAS),
        (axc[0][1], eym, "Y RMS (mas)", "y_rms_floor_mas", 3.0 * _META_PIX_MAS),
        (axc[1][0], d["em"], "magnitude RMS (mag)", "mag_rms_floor", 0.25),
        (axc[1][1], d["q"], "quality of fit", "qfit_floor", 0.25),
    ]
    for a, y, ylab, mkey, ytop in panels:
        a.plot(m, y, ".", ms=1.4, color="#666666", alpha=0.35, rasterized=True)
        med, lo, hi, ctr = _binned_stat(m, y)
        if med is not None:
            a.plot(ctr, med, "-", color="#cc3311", lw=1.8)
            a.fill_between(ctr, lo, hi, color="#cc3311", alpha=0.20)
            metrics[mkey] = float(np.nanmin(med))            # faint/bright-safe bright-end floor
        a.set_xlim(-16, -3)
        a.set_ylim(0, ytop)
        a.set_xlabel("instrumental magnitude")
        a.set_ylabel(ylab)
        a.grid(alpha=0.25)
    # onset of the bright-star (saturation) degradation Jay flags, from the mag-RMS curve
    if metrics.get("mag_rms_floor") is not None:
        turn = _saturation_turnover(m, d["em"], metrics["mag_rms_floor"])
        if turn is not None:
            metrics["saturation_turnover_mag"] = turn
            axc[1][0].axvline(turn, color="#3366cc", ls="--", lw=1.0)
    # full-width perturbation-PSF residual rows (jwst1pass PERT=1: the perturbation fit from the
    # bright-star residuals + added to the library STDPSF; a strong/structured one flags a PSF-model
    # mismatch for that chip).
    if pp:
        rms_by_det = {}
        # One shared, data-scaled colour range across the detector rows (the fixed ±0.1 clip renders
        # a ~0.002 perturbation as a flat white panel); recorded so the caption can state it.
        pvlim = _psfperts_vlim(pp)
        metrics["psfperts_vlim"] = pvlim
        for k, (det, path) in enumerate(pp):
            a = fig.add_subplot(gs[2 + k, :])
            im, rms = _draw_psfperts_row(a, path, det, filt, vlim=pvlim)
            if im is not None:
                fig.colorbar(im, ax=a, fraction=0.012, pad=0.01, label="frac. flux")
                rms_by_det[det] = rms
        metrics["psfperts_dets"] = [det for det, _ in pp]
        metrics["psfperts_rms"] = rms_by_det
    fig.suptitle(f"{o.target} {o.obsid} — JWST1PASS across-exposure consistency ({filt}, "
                 f"n={metrics['n_stars']}, {metrics['n_exposures']} exp)", fontsize=11, y=0.995)
    metrics["passed"] = True
    primary_png = _save(fig, f"{o.obsid}_stage10.png")

    # Log-y companion of the four consistency panels (Matt, #177): the linear panels above compress
    # the informative bright-end floor into the bottom sliver; a log-y copy makes the X/Y/mag RMS
    # values legible.  Same data, same x-window; posted as an extra image alongside the linear one.
    fig2 = plt.figure(figsize=(W, 8.4))
    gs2 = fig2.add_gridspec(2, 2, hspace=0.32, wspace=0.24)
    lpanels = [
        (fig2.add_subplot(gs2[0, 0]), exm, "X RMS (mas)"),
        (fig2.add_subplot(gs2[0, 1]), eym, "Y RMS (mas)"),
        (fig2.add_subplot(gs2[1, 0]), d["em"], "magnitude RMS (mag)"),
        (fig2.add_subplot(gs2[1, 1]), d["q"], "quality of fit"),
    ]
    for a, y, ylab in lpanels:
        yp = np.asarray(y, float)
        a.plot(m, yp, ".", ms=1.4, color="#666666", alpha=0.35, rasterized=True)
        med, lo, hi, ctr = _binned_stat(m, yp)
        if med is not None:
            a.plot(ctr, med, "-", color="#cc3311", lw=1.8)
            a.fill_between(ctr, np.clip(lo, 1e-6, None), hi, color="#cc3311", alpha=0.20)
        a.set_yscale("log")
        a.set_xlim(-16, -3)
        a.set_xlabel("instrumental magnitude")
        a.set_ylabel(ylab)
        a.grid(alpha=0.25, which="both")
    if metrics.get("saturation_turnover_mag") is not None:
        lpanels[2][0].axvline(metrics["saturation_turnover_mag"], color="#3366cc", ls="--", lw=1.0)
    fig2.suptitle(f"{o.target} {o.obsid} — JWST1PASS across-exposure consistency, LOG y-scale "
                  f"({filt})", fontsize=11, y=0.995)
    metrics.setdefault("extra_figures", []).append(
        ("stage 10 — across-exposure consistency (log y-scale)",
         _save(fig2, f"{o.obsid}_stage10_logy.png")))
    return primary_png, metrics


STAGES = {1: stage1_mosaics, 2: stage2_cmd, 3: stage3_calibration, 4: stage4_offsets,
          5: stage5_intermodule}


def _build_stage5(o, sw, lw):
    return stage5_intermodule(o, sw)


# --------------------------------------------------------------------------- STAGE 7
def _mast_i2d(o, filt):
    """The MAST-delivered STScI level-3 mosaic (``mastDownload/…_<filt>_i2d.fits``), the "raw"
    product the pipeline improves on.  None if not downloaded for this obs/filter."""
    if not filt:
        return None
    fl = filt.lower()

    def _raw(p):
        # keep only the MAST-delivered raw i2d: drop per-detector products and any of our own
        # reprocessed mosaics (merged/residual/destreak/reproject/segm) the recursive+cross-field
        # globs can otherwise reach under a mastDownload tree.
        b = os.path.basename(p).lower()
        return not any(s in b for s in ("nrca", "nrcb", "segm", "merged", "residual",
                                        "destreak", "reproject", "_data_"))
    # t* wildcard (the target index is not always t001) and, as a fallback, a cross-field search:
    # a (program,obs) filed under one field's registry can have its MAST i2d staged in a sibling
    # field's tree (e.g. jw02221-o002 belongs to cloudc but its i2d sits in brick/mastDownload).
    for pat in [f"{root}/mastDownload/**/{o.obsid}_t*_nircam_{tail}_i2d.fits"
                for root in _mast_roots(o) for tail in (f"clear-{fl}", f"*{fl}*")]:
        hits = [p for p in glob.glob(pat, recursive=True) if _raw(p)]
        if hits:
            return sorted(hits)[0]
    return None


def _detect_on_mosaic(path, crop=5000, fwhm_pix=2.5, nsigma=5.0, maxn=500000):
    """Detect point sources on a mosaic's central ``crop`` x ``crop`` window and return
    (SkyCoord, instrumental_mag, wcs, cutout_data).  This APPROXIMATES a MAST L3 source list by
    running DAOStarFinder at ``nsigma``σ over a photutils Background2D -- MAST does not archive the
    merged catalogue locally, only the i2d.  It is an approximation of, not a match to, the STScI
    ``SourceCatalogStep`` (which uses image segmentation with deblending), so the two source lists
    differ; the count is a depth indicator, not a reproduction of the STScI catalogue.  Central crop
    bounds the cost and gives a common sky region for the MAST-vs-pipeline comparison.  Returns None
    on failure."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.nddata import Cutout2D
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from photutils.background import Background2D, MMMBackground, MADStdBackgroundRMS
    from photutils.detection import DAOStarFinder
    from astropy.stats import SigmaClip
    try:
        with fits.open(_used(path, "MAST i2d (DAOStarFinder fallback detection)")) as hdul:
            sci = hdul["SCI"] if "SCI" in hdul else hdul[1]
            data = sci.data.astype("float32"); w = WCS(sci.header)
    except (OSError, ValueError, KeyError):
        return None
    ny, nx = data.shape
    cy, cx = ny // 2, nx // 2
    size = (min(crop, ny), min(crop, nx))
    try:
        cut = Cutout2D(data, (cx, cy), size, wcs=w)
    except (ValueError, IndexError):
        return None
    img = np.nan_to_num(cut.data, nan=np.nanmedian(cut.data))
    try:
        bkg = Background2D(img, box_size=128, filter_size=3,
                           sigma_clip=SigmaClip(sigma=3, maxiters=5),
                           bkgrms_estimator=MADStdBackgroundRMS(), bkg_estimator=MMMBackground(),
                           exclude_percentile=90)
        sub = img - bkg.background
        rms = float(np.median(bkg.background_rms))
        found = DAOStarFinder(threshold=nsigma * rms, fwhm=fwhm_pix, peakmax=None)(sub)
    except (ValueError, RuntimeError):
        return None
    if found is None or not len(found):
        return None
    if len(found) > maxn:                                  # brightest maxn (bound the crossmatch)
        found = found[np.argsort(np.asarray(found["flux"]))[::-1][:maxn]]
    x = np.asarray(found["xcentroid"], float); y = np.asarray(found["ycentroid"], float)
    flux = np.asarray(found["flux"], float)
    sc = cut.wcs.pixel_to_world(x, y)
    sc = SkyCoord(sc.ra, sc.dec)                           # ensure plain ICRS SkyCoord
    with np.errstate(invalid="ignore", divide="ignore"):
        mag = -2.5 * np.log10(flux)
    good = np.isfinite(sc.ra.deg) & np.isfinite(sc.dec.deg) & np.isfinite(mag)
    return sc[good], mag[good], cut.wcs, cut.data


# The STScI L3 source catalogue is delivered as ``_cat.ecsv`` (the default) or ``_cat.fits``; the
# per-detector, destreak and segmentation products share the ``_cat`` stem and must be excluded.
# ``merged`` excludes OUR OWN pipeline product: the MAST catalogue search reaches ``<FILT>/pipeline``
# and ``images-merged`` (where our reduction writes ``..._t001_...-merged_cat.ecsv``), and a MAST L3
# NIRCam catalogue is per-i2d (``_tNNN_..._cat``) and never carries ``-merged``.  Without this our
# merged catalogue is picked as "MAST", which swaps the stage-7 MAST/pipeline series and inverts its
# conclusion (JWST-GC/data-qa#192).
_MAST_CAT_EXCLUDE = ("nrca", "nrcb", "destreak", "segm", "merged")


def _download_mast_l3_catalog(o, filt):
    """Download this obs+filter's MAST L3 source catalogue (``_cat.ecsv`` or ``_cat.fits``) into the
    scratch OUTDIR and return the local path, or None.  Best-effort and guarded: missing astroquery,
    no network, a hang, or no such product on MAST all fall back to None.  The download NEVER writes
    into the read-only product tree.  Callers reach this only when no local copy was found."""
    # A network HANG is not an exception (the prior "Pipeline MAST hang" was exactly this), so cap
    # every socket with a default timeout and SCOPE the query to this obsid so get_product_list
    # cannot pull the whole programme.  QA_MAST_DOWNLOAD=0 disables the network reach entirely.
    if os.environ.get("QA_MAST_DOWNLOAD", "1") == "0":
        return None
    excs = [ImportError, OSError, ValueError, KeyError, TimeoutError, ConnectionError]
    try:
        from astroquery.exceptions import RemoteServiceError
        excs.append(RemoteServiceError)
    except ImportError:
        pass
    try:
        import requests
        excs.append(requests.exceptions.RequestException)
    except ImportError:
        pass
    import socket
    prev_to = socket.getdefaulttimeout()
    socket.setdefaulttimeout(float(os.environ.get("QA_MAST_TIMEOUT", "60")))
    try:
        from astroquery.mast import Observations
        obs_t = Observations.query_criteria(
            obs_collection="JWST", instrument_name="NIRCAM*",
            obs_id=f"jw{int(o.program):05d}-o{o.obs}*", filters=filt.upper())
        if obs_t is None or not len(obs_t):
            return None
        prod = Observations.get_product_list(obs_t)
        want = np.array([(("_cat.ecsv" in str(fn).lower() or "_cat.fits" in str(fn).lower())
                          and o.obsid in str(fn) and filt.lower() in str(fn).lower()
                          and not any(s in str(fn).lower() for s in _MAST_CAT_EXCLUDE))
                         for fn in prod["productFilename"]])
        if not want.any():
            return None
        dl = Observations.download_products(
            prod[want],
            download_dir=os.path.join(OUTDIR, "mastDownload"))   # scratch, never the product tree
        good = sorted(p for p in (dl["Local Path"] if dl is not None and len(dl) else [])
                      if p and os.path.exists(p))
        # prefer .ecsv (the L3 default) if both landed
        return next((p for p in good if p.lower().endswith(".ecsv")), good[0] if good else None)
    except tuple(excs):
        return None
    finally:
        socket.setdefaulttimeout(prev_to)


def _mast_l3_catalog(o, filt, allow_download=None):
    """The MAST-delivered STScI level-3 source catalogue (``_cat.ecsv``/``_cat.fits``) for this obs.
    Prefer a local copy; if absent, download it from MAST when it exists there (guarded).  When
    still None, the caller reconstructs the list by detecting on the i2d.  Returns a path or None."""
    for ext in ("ecsv", "fits"):
        for d in (_field_dirs(o, "mastDownload", "mastDownload/**", "MAST_FITS",
                              f"{filt}/pipeline", "images-merged")
                  + [f"{_download_root()}/mastDownload",
                     f"{_download_root()}/mastDownload/**"]):
            hits = [p for p in glob.glob(f"{d}/{o.obsid}_t*_nircam_*{filt.lower()}*_cat.{ext}",
                                         recursive=True)
                    if not any(s in os.path.basename(p).lower() for s in _MAST_CAT_EXCLUDE)]
            if hits:
                return sorted(hits)[-1]
    # allow_download kept for the explicit callers/tests; default now attempts (guarded) so a
    # genuinely-missing product is DOWNLOADED rather than red-flagged.
    if allow_download is False:
        return None
    return _download_mast_l3_catalog(o, filt)


def _load_mast_catalog(path):
    """(SkyCoord, abmag) from a MAST-delivered L3 source catalogue, or (None, None)."""
    from astropy.table import Table
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    try:
        t = Table.read(_used(path, "MAST L3 source catalogue"))
    except (OSError, ValueError):
        return None, None
    if "sky_centroid" in t.colnames:
        sc = t["sky_centroid"]
    elif {"ra", "dec"}.issubset(set(t.colnames)):
        sc = SkyCoord(np.asarray(t["ra"], float) * u.deg, np.asarray(t["dec"], float) * u.deg)
    else:
        return None, None
    magc = next((c for c in ("aper_total_abmag", "aper50_abmag", "aper70_abmag", "aper30_abmag",
                             "abmag") if c in t.colnames), None)
    mag = np.asarray(t[magc], float) if magc else np.full(len(sc), np.nan)
    good = np.isfinite(sc.ra.deg) & np.isfinite(sc.dec.deg)
    if int(good.sum()) < 20:
        return None, None
    return sc[good], mag[good]


def _offset_cloud(jsc, ref_sc):
    """The per-star (JWST − VIRAC) offset VECTORS for genuinely-matched stars.

    VIRAC is far sparser than JWST (its medNN is ~1.2" at GC density, vs ~0.5" for JWST), so the
    distance from a random JWST source to its nearest VIRAC neighbour is about the reference's own
    ~1.2" spacing for ANY frame, and it swamps the offset being looked for.  So: coarse-align by the
    ``aa.xcorr`` histogram peak, which finds
    the bulk shift out to 1.5", keep the pairs that then fall within 0.1" (the real matches), and
    return their (ΔRA, ΔDec) in mas.  The centre of that cloud is the field offset from VIRAC.
    Returns (dra_arr, dde_arr, bulk_off_mas) or None."""
    import astropy.units as u
    from astropy.coordinates import search_around_sky, SkyCoord
    if jsc is None or ref_sc is None or len(jsc) < 50:
        return None
    xc = aa.xcorr(jsc, ref_sc, maxsep=1.5 * u.arcsec)
    if not (xc and xc.get("peak_ratio", 0) >= aa.MIN_PEAK_RATIO and xc.get("npairs", 0) >= 100):
        return None
    cosd = float(np.cos(np.radians(np.median(jsc.dec.deg))))
    j_al = SkyCoord((jsc.ra.deg + xc["dra"] / 1000.0 / 3600.0 / cosd) * u.deg,
                    (jsc.dec.deg + xc["ddec"] / 1000.0 / 3600.0) * u.deg)
    ia, ib, sep, _ = search_around_sky(j_al, ref_sc, 0.1 * u.arcsec)
    if len(ia) < 20:
        return None
    dra = (jsc[ia].ra - ref_sc[ib].ra).to(u.mas).value * cosd
    dde = (jsc[ia].dec - ref_sc[ib].dec).to(u.mas).value
    return dra, dde, float(np.hypot(np.median(dra), np.median(dde)))


def _bulk_offset(sc, ref_sc, metrics=None, key=None):
    """(ΔRA_pairs, ΔDec_pairs, bulk_mas) of catalogue ``sc`` from VIRAC (JWST − VIRAC), or None.

    Coarse-align by the ``xcorr`` histogram peak (finds the bulk out to 1.5″, so a gross offset is
    not missed), THEN refine with a same-star tie on the RESIDUAL — the mutual-nearest pairs of the
    SHIFTED catalogue, where the tie is unbiased because the two frames are already ~aligned.  Report
    ``xcorr + residual``.

    A bare ``same_star_tie`` on the UNSHIFTED catalogue is wrong here: at a fixed 0.05″ mutual radius
    it truncation-collapses toward 0 for any real offset that is a sizeable fraction of the radius,
    and it bites hardest on a DEEP catalogue (more spurious near-neighbours).  Measured on jw10678
    o132 jicama vs VIRAC: bare tie reads 13.5 mas at r=0.05″ but climbs to 60 mas as the radius opens
    and agrees with the xcorr peak (66 mas); shifting by the xcorr vector then leaves only 0.7 mas of
    residual — so 66 mas is the true offset and 13.5 was the collapse.  ``_offset_cloud`` (xcorr peak
    + 0.1″ cloud median) already gets this right (62 mas); this is the same idea with a tighter
    residual tie."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord, search_around_sky
    if sc is None or ref_sc is None or len(sc) < 50:
        return None
    xc = aa.xcorr(sc, ref_sc, maxsep=1.5 * u.arcsec)
    if not (xc and xc.get("peak_ratio", 0) >= aa.MIN_PEAK_RATIO and xc.get("npairs", 0) >= 100):
        return None
    cosd = float(np.cos(np.radians(np.median(sc.dec.deg))))
    # shift sc onto VIRAC by the coarse peak, then keep pairs that fall within 0.1″ (the real matches)
    j_al = SkyCoord((sc.ra.deg + xc["dra"] / 3.6e6 / cosd) * u.deg,
                    (sc.dec.deg + xc["ddec"] / 3.6e6) * u.deg)
    ia, ib, sep, _ = search_around_sky(j_al, ref_sc, 0.1 * u.arcsec)
    if len(ia) < 20:
        return None
    # per-pair residual of the ALIGNED catalogue (aligned JWST − VIRAC); the total offset from VIRAC
    # is the coarse peak plus that residual, per pair (so the plotted cloud sits at the true offset).
    rdra = (j_al[ia].ra - ref_sc[ib].ra).to(u.mas).value * cosd
    rdde = (j_al[ia].dec - ref_sc[ib].dec).to(u.mas).value
    dra = xc["dra"] + rdra
    dde = xc["ddec"] + rdde
    if metrics is not None and key:
        metrics[f"{key}_offset_method"] = "xcorr+residual"
        metrics[f"{key}_offset_npairs"] = int(len(ia))
        metrics[f"{key}_offset_residual_mas"] = float(np.hypot(np.median(rdra), np.median(rdde)))
    return dra, dde, float(np.hypot(np.median(dra), np.median(dde)))


# How much farther from VIRAC jicama must sit than raw MAST before the caption calls it a real
# mis-registration (rather than the neutral "about as close").  The per-star tie noise floor is a
# few mas (o132: MAST same-star residual 0.09, jicama 4.67, from the #260 estimator work), so 25 mas
# is comfortably above the floor while well below the ~50-80 mas #871 refused-tie cluster it flags.
_STAGE7_MISREG_MARGIN_MAS = 25.0


def _stage7_astrom_title(mast_off, jic_off):
    """Astrometry sub-panel title, worded from the SIGN of (jicama offset − MAST offset).  It calls
    the pipeline 'tighter' only when both offsets are measured AND jicama is STRICTLY smaller; in
    every other case it reports the number(s) it has and claims no improvement.  ``mast_off``/
    ``jic_off`` are ``_offset_cloud`` results (…, bulk_mas) or None.

    This is a STRICTER rule than the pass gate: ``_stage7_verdict`` counts a field as improved at
    ``jic <= mast + 5``, so a frame where jicama is up to 5 mas worse passes while this title
    claims nothing.  The two are meant to differ -- the verdict tolerates measurement noise, the
    title asserts an improvement -- and a caption that says nothing next to a green tick is that
    5 mas band, not a contradiction."""
    both = mast_off is not None and jic_off is not None
    if both:
        head = (f"offset from VIRAC — jicama {jic_off[2]:.0f} mas vs MAST "
                f"{mast_off[2]:.0f} mas")
        return head + (" (pipeline tighter)" if jic_off[2] < mast_off[2] else "")
    if jic_off is not None:
        return f"offset from VIRAC — jicama {jic_off[2]:.0f} mas (MAST offset not measured)"
    if mast_off is not None:
        return f"offset from VIRAC — MAST {mast_off[2]:.0f} mas (pipeline offset not measured)"
    return "astrometry vs VIRAC (bulk offset)"


def _stage7_verdict(our_path, mast_off, jic_off, jic_unmeas):
    """PASS / red-flag decision for stage 7, factored out so it can be pinned by tests.

    Failing to measure our OWN (jicama) offset while VIRAC is present is our product failing, so it
    fails AND red-flags.  A missing VIRAC reference, or only the MAST offset being unmeasurable,
    leaves the comparison 'not measured' / 'unavailable' and says so.

    ``improved`` carries a 5 mas tolerance (``jic <= mast + 5``) that the panel title does not:
    ``_stage7_astrom_title`` says 'tighter' only on a strict ``jic < mast``.  So a field sitting in
    that 5 mas band passes here while the title claims no improvement.

    Returns (passed: bool, red_flag: bool, red_flag_reason: str|None)."""
    improved = (jic_off is not None and mast_off is not None and jic_off[2] <= mast_off[2] + 5)
    passed = bool(our_path and not jic_unmeas
                  and (improved or mast_off is None or jic_off is None))
    if jic_unmeas:
        return False, True, ("the pipeline (jicama) offset from VIRAC is unmeasurable — no xcorr "
                             "peak within 1.5″, which can mean our product is grossly "
                             "mis-registered")
    return passed, False, None


def _mast_depth_zp(jmag_matched, mast_mag_matched):
    """Median (jicama − MAST) magnitude offset that puts MAST on jicama's scale, or None.

    nanmedian + a finite check, factored out so it is unit-testable: a single NaN among the matched
    jicama mags makes a plain median NaN, and because NaN is truthy the caller's ``mast_zp or 0.0``
    would KEEP it and add NaN to every MAST mag -- which silently dropped the entire MAST series from
    the depth histogram (the reported "missing MAST data").  Returns None (caller falls back to
    MAST's own scale) when the offset is not finite or there are too few pairs."""
    d = np.asarray(jmag_matched, float) - np.asarray(mast_mag_matched, float)
    if d.size < 30:
        return None
    z = float(np.nanmedian(d))
    return z if np.isfinite(z) else None


def _depth_hist(ax, mags, label, color):
    """Draw one step magnitude-histogram of the FINITE entries of ``mags`` and return that count.
    Guards the two ways ``np.histogram`` raises "autodetected range of [nan, nan] is not finite":
    an EMPTY selection (no sources in the common window) and an all-NaN column (MAST abmag carries
    NaN rows).  A count of 0 draws nothing -- the panel simply omits that series."""
    m = np.asarray(mags, float)
    m = m[np.isfinite(m)]
    n = int(m.size)
    if n:
        ax.hist(m, bins=50, histtype="step", color=color, lw=1.4, label=f"{label} (n={n})")
    return n


def stage7_mast_vs_pipeline(o: Observation, sw):
    """Compare the pipeline against the raw MAST-delivered products:
    (top) the MAST L3 i2d mosaic beside our pipeline mosaic over the SAME sky region;
    (bottom-left) source-count / brightness histogram, MAST-i2d detections vs the jicama catalogue;
    (bottom-right, MAIN) each catalogue's per-star offset from VIRAC, which is where the pipeline's
    astrometric gain shows up."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.nddata import Cutout2D
    from astropy.visualization import ZScaleInterval, ImageNormalize, AsinhStretch
    metrics = dict(stage=7, sw=sw)
    mast_path = _mast_i2d(o, sw)
    our_path = _mosaic_path(o, sw)
    if not mast_path:
        png = _note_figure(o, "stage7", "NO MAST i2d ON DISK",
                               f"No MAST-delivered {sw} i2d in mastDownload/ for this obs, so the "
                               f"before/after comparison can't be made. (Not a data defect — the "
                               f"raw MAST product just isn't staged locally.)")
        metrics.update(available=False, na_reason=f"no MAST {sw} i2d on disk", passed=None)
        return png, metrics

    # MAST source list: prefer the MAST-delivered L3 catalogue (download if it exists on MAST),
    # else RECONSTRUCT it by detecting on the MAST i2d (what the STScI L3 step does).
    mast_sc = mast_mag = None
    mast_kind = None
    mcat = _mast_l3_catalog(o, sw)
    if mcat:
        mast_sc, mast_mag = _load_mast_catalog(mcat)
        if mast_sc is not None:
            mast_kind = "MAST L3 catalogue"
    if mast_sc is None:
        det = _detect_on_mosaic(mast_path)
        if det is not None:
            mast_sc, mast_mag, _cutwcs, _cutdata = det
            mast_kind = "MAST i2d (re-detected)"
    if mast_sc is not None:
        metrics["n_mast"] = int(len(mast_sc)); metrics["mast_kind"] = mast_kind

    # jicama catalogue positions + mag (the pipeline product).  _jwst_sources falls back to the
    # MAST per-i2d _cat.fits when no release/merged catalogue exists yet -- in that case the
    # "pipeline" side is NOT actually the jicama product, so label it as such (else the panel
    # silently becomes MAST-vs-MAST).
    # Use the INSTRUMENTAL magnitude from flux_<filt>, which is populated for the FULL catalogue, so
    # the depth histogram reaches the catalogue's real faint limit.  mag_vega_<filt> (what
    # _jwst_sources returns) is filled only for the bright stars that cross-matched to VIRAC for the
    # zeropoint (~1700 for cloudef), which truncated this histogram at ~16.5 mag instead of ~24 and
    # made the pipeline product look orders of magnitude shallower than it is (issue #38).  Fall back
    # to _jwst_sources only when no flux catalogue exists (then it is the MAST per-i2d cat, labelled).
    jsc, jflux, jname = _psf_flux_positions(o, sw)
    jic_mag_calibrated = False
    if jsc is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            jmag = -2.5 * np.log10(jflux)
        fin = np.isfinite(jmag)
        jsc, jmag = jsc[fin], jmag[fin]
        # jmag here is INSTRUMENTAL (-2.5 log10 flux, flux uncalibrated) -> tens of mag negative,
        # which put the depth histogram on a nonsense axis (jw10678 o132: -21..-3 vs MAST's ~14-24).
        # Add the instrumental->Vega zeropoint from the merged catalogue so the depth reads real
        # magnitudes and is comparable to MAST; fall back to instrumental (labelled) if no Vega cat.
        jzp = _vega_zeropoint(o, sw, jsc, jmag)
        jmag = _apply_vega_zp(jmag, jzp)
        if jzp is not None:
            jic_mag_calibrated = True
            metrics["jicama_instr_to_vega_zp"] = float(jzp)
            metrics["jicama_mag_median"] = float(np.nanmedian(jmag))
        jsrc = f"release:{jname}"; jic_is_release = True
    else:
        jsc, jmag, jsrc = _jwst_sources(o, sw)
        jic_is_release = str(jsrc).startswith("release")
        jic_mag_calibrated = True                      # _jwst_sources returns calibrated mags
    metrics["jicama_source"] = jsrc
    metrics["jicama_is_release"] = bool(jic_is_release)
    jic_label = "jicama catalogue" if jic_is_release else "pipeline (no merged catalogue yet)"
    if jsc is not None:
        metrics["n_jicama"] = int(len(jsc))

    # display + count window: central crop of the MAST i2d (so both image panels show the SAME sky,
    # and the source-count comparison is over one common region, not full-field vs a crop).
    try:
        with fits.open(_used(mast_path, f"{sw} MAST i2d (before panel)")) as h:
            mh = (h["SCI"] if "SCI" in h else h[1]).header
        mwcs = WCS(mh); mny, mnx = int(mh["NAXIS2"]), int(mh["NAXIS1"])
    except (OSError, ValueError, KeyError):
        mwcs = None; mny = mnx = 0
    crop = min(5000, mny, mnx) if mwcs is not None else 0
    cx, cy = (mnx / 2.0, mny / 2.0)
    # Center the common window where the PIPELINE catalogue actually has sources, not on the
    # geometric centre of the MAST single-visit i2d.  The MAST i2d is one visit's wide strip; its
    # centre can fall in a shallow-coverage edge of the deep merged mosaic, so a centred crop shows
    # the pipeline as nearly empty while MAST re-detects thousands there (cloudef o005: 0 vs ~1e5).
    # Use the jicama median position, clipped so the crop stays inside the MAST frame.
    if mwcs is not None and jsc is not None and crop > 0:
        try:
            jx, jy = mwcs.world_to_pixel(jsc)
            infoot = np.isfinite(jx) & np.isfinite(jy) & (jx > 0) & (jx < mnx) & (jy > 0) & (jy < mny)
            if int(infoot.sum()) >= 100:
                cx = float(np.clip(np.median(jx[infoot]), crop / 2, mnx - crop / 2))
                cy = float(np.clip(np.median(jy[infoot]), crop / 2, mny - crop / 2))
        except (ValueError, IndexError):
            pass
    cen = mwcs.pixel_to_world(cx, cy) if mwcs is not None else None
    if mwcs is not None:
        cw = mwcs.pixel_to_world([cx - crop / 2, cx + crop / 2], [cy - crop / 2, cy + crop / 2])
        ra_lo, ra_hi = sorted(cw.ra.deg); de_lo, de_hi = sorted(cw.dec.deg)

        def _inbox(sc):
            return ((sc.ra.deg >= ra_lo) & (sc.ra.deg <= ra_hi) &
                    (sc.dec.deg >= de_lo) & (sc.dec.deg <= de_hi))
    else:
        def _inbox(sc):
            return np.ones(len(sc), bool)

    # VIRAC reference (PM-propagated) for the crowding-robust bulk-offset comparison
    ref = _viraccache_path(o) or _refcat_path(o)
    ep = aa.epoch_of(mast_path) if mast_path else None
    ref_sc, _ = (aa.load_reference(_used(ref, "VIRAC2/Gaia reference catalogue"), ep)
                 if (ref and ep) else (None, None))
    # Offset from VIRAC via the same-star tie (unbiased); the xcorr-histogram cloud is biased high
    # for a deep catalogue and made jicama read WORSE than MAST -- see _bulk_offset.
    mast_off = _bulk_offset(mast_sc, ref_sc, metrics, "mast")
    jic_off = _bulk_offset(jsc, ref_sc, metrics, "jicama")
    if mast_off is not None:
        metrics["mast_offset_med_mas"] = mast_off[2]
    if jic_off is not None:
        metrics["jicama_offset_med_mas"] = jic_off[2]

    # ---- figure: two image panels on top, two comparison panels below
    fig = plt.figure(figsize=(12.5, 10.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 0.95], hspace=0.3, wspace=0.28)

    def _show(ax, path, title, role="mosaic (displayed)"):
        try:
            with fits.open(_used(path, role)) as hdul:
                sci = hdul["SCI"] if "SCI" in hdul else hdul[1]
                d = sci.data.astype("float32"); wv = WCS(sci.header)
        except (OSError, ValueError, KeyError):
            ax.text(0.5, 0.5, "mosaic unreadable", ha="center", va="center"); ax.axis("off"); return
        try:
            if cen is not None:
                px, py = wv.world_to_pixel(cen)
                d = Cutout2D(d, (float(px), float(py)), min(5000, *d.shape), wcs=wv).data
        except (ValueError, IndexError):
            pass
        norm = ImageNormalize(d, interval=ZScaleInterval(), stretch=AsinhStretch())
        ax.imshow(d, origin="lower", cmap="gray", norm=norm)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10)

    ax_m = fig.add_subplot(gs[0, 0])
    _show(ax_m, mast_path, f"MAST L3 i2d — {sw} (before)", role=f"{sw} MAST i2d (before panel)")
    ax_o = fig.add_subplot(gs[0, 1])
    if our_path:
        _show(ax_o, our_path, f"pipeline i2d — {sw} (after)", role=f"{sw} pipeline mosaic (after panel)")
    else:
        ax_o.text(0.5, 0.5, "no pipeline mosaic yet", ha="center", va="center"); ax_o.axis("off")

    # bottom-left: source counts / brightness histogram in the common window (brief -- jicama is
    # deeper by construction; the point is the count + depth, not the zeropoint).
    axh = fig.add_subplot(gs[1, 0])
    n_mast_win = n_jic_win = None
    # put the two catalogues on the SAME zeropoint (jicama's) so the depth is directly comparable:
    # shift the MAST mags by the median (jicama − MAST) of cross-matched stars.
    mast_zp = None
    if (mast_sc is not None and mast_mag is not None and jsc is not None and jmag is not None):
        import astropy.units as u
        idx, sep, _ = mast_sc.match_to_catalog_sky(jsc)
        mm2 = sep < 0.2 * u.arcsec
        if int(mm2.sum()) >= 30:
            z = _mast_depth_zp(jmag[idx[mm2]], mast_mag[mm2])
            if z is not None:
                mast_zp = z
                metrics["mast_to_jicama_zp"] = mast_zp
    if mast_sc is not None and mast_mag is not None:
        mm = mast_mag[_inbox(mast_sc)] + (mast_zp if mast_zp is not None else 0.0)  # jicama ZP when calibrated
        zlab = "" if mast_zp is not None else " (own ZP)"
        n_mast_win = _depth_hist(axh, mm, f"{mast_kind}{zlab}", "#ee6677")
    if jsc is not None and jmag is not None:
        n_jic_win = _depth_hist(axh, jmag[_inbox(jsc)], jic_label, "#4477aa")
    if n_mast_win is not None:
        metrics["n_mast_window"] = n_mast_win
    if n_jic_win is not None:
        metrics["n_jicama_window"] = n_jic_win
    axh.set_yscale("log")
    if jic_mag_calibrated:
        axh.set_xlabel("magnitude (jicama Vega"
                       + ("; MAST shifted to match)" if mast_zp is not None else ")"))
    else:
        axh.set_xlabel("instrumental magnitude (no zeropoint available)")
    axh.set_ylabel("N sources"); axh.legend(fontsize=7.5, loc="upper left")
    axh.set_title("source counts in the common window — MAST vs pipeline", fontsize=9)

    # bottom-right (MAIN): each catalogue's offset from VIRAC, as a 2-D (ΔRA, ΔDec) cloud with
    # marginals.  The offset is the xcorr histogram peak refined by a same-star tie on the residual
    # (see _bulk_offset); the cloud CENTRE is the field offset.  A deep pipeline catalogue CAN sit
    # genuinely farther from VIRAC than shallow MAST here -- that is a real mis-registration to fix,
    # not an estimator artefact.
    axo = fig.add_subplot(gs[1, 1])
    # Wording is DERIVED from the sign of (jicama offset − MAST offset): claim the pipeline
    # "tightens" only when BOTH are measured AND jicama is the smaller.  When jicama is wider or
    # equal, or one side is unmeasurable, report the numbers and assert no improvement.
    both_measured = mast_off is not None and jic_off is not None
    jic_tighter = bool(both_measured and jic_off[2] < mast_off[2])
    metrics["astrom_improved"] = jic_tighter
    lim = 60.0
    for cloud, col, lab in ((mast_off, "#ee6677", mast_kind or "MAST"),
                            (jic_off, "#4477aa", jic_label)):
        if cloud is not None:
            dra, dde, bulk = cloud
            axo.scatter(dra, dde, s=3, alpha=0.25, color=col,
                        label=f"{lab}  (bulk {bulk:.0f} mas)")
            lim = max(lim, 1.3 * float(np.nanpercentile(np.hypot(dra, dde), 95)))
    if mast_off is not None or jic_off is not None:
        axo.axhline(0, color="k", lw=0.4); axo.axvline(0, color="k", lw=0.4)
        axo.plot(0, 0, "k+", ms=12, mew=2, label="VIRAC (target)")
        axo.set_xlim(-lim, lim); axo.set_ylim(-lim, lim); axo.set_aspect("equal")
        axo.set_xlabel("ΔRA to VIRAC [mas]"); axo.set_ylabel("ΔDec to VIRAC [mas]")
        axo.legend(fontsize=7.5, loc="upper right")
        # combined marginals (both catalogues in ONE pair of inset axes, so they don't overplot);
        # the panel title goes on the TOP marginal so it can't collide with the histograms.
        axt = axo.inset_axes([0.0, 1.02, 1.0, 0.16]); axr = axo.inset_axes([1.02, 0.0, 0.16, 1.0])
        for cloud, col in ((mast_off, "#ee6677"), (jic_off, "#4477aa")):
            if cloud is not None:
                axt.hist(cloud[0], bins=40, range=(-lim, lim), histtype="step", color=col, lw=1.1)
                axr.hist(cloud[1], bins=40, range=(-lim, lim), orientation="horizontal",
                         histtype="step", color=col, lw=1.1)
        axt.set_xlim(-lim, lim); axt.axis("off"); axr.set_ylim(-lim, lim); axr.axis("off")
        axt.set_title(_stage7_astrom_title(mast_off, jic_off), fontsize=8)
    # UNMEASURABLE (data + VIRAC present but no xcorr peak within 1.5") must be distinguishable
    # from measured-and-fine: left undistinguished, a grossly mis-registered product (the ~20"
    # jw01182-v001 class) renders as a clean one-cloud pass.
    mast_unmeas = mast_sc is not None and ref_sc is not None and mast_off is None
    jic_unmeas = jsc is not None and ref_sc is not None and jic_off is None
    metrics.update(mast_offset_unmeasurable=bool(mast_unmeas), jicama_offset_unmeasurable=bool(jic_unmeas))
    if mast_off is None and jic_off is None:
        axo.axis("off")
        if ref_sc is None:
            axo.text(0.5, 0.5, "no VIRAC reference for the offset comparison",
                     ha="center", va="center", fontsize=9)
        else:
            axo.text(0.5, 0.5, "NEITHER offset measurable: no xcorr peak within 1.5″\n"
                     "→ likely gross mis-registration; investigate",
                     ha="center", va="center", fontsize=9, color="#c33", weight="bold")
    elif jic_unmeas:
        # OUR product cannot be placed against VIRAC -> a defect on our side (passed/red_flag).
        axo.text(0.5, -0.16, "⚠ pipeline (jicama) offset unmeasurable (>1.5″ or no xcorr peak) — "
                 "possible gross mis-registration of our product; not a clean pass",
                 transform=axo.transAxes, ha="center", va="top", fontsize=8, color="#c33")
    elif mast_unmeas:
        # Only the MAST offset is unmeasurable, so the COMPARISON is what is unavailable.  That
        # says nothing about our product, so the wording stays neutral and the stage does not fail
        # on it alone (below).
        axo.text(0.5, -0.16, "⚠ MAST comparison unavailable (MAST offset >1.5″ or no xcorr peak) — "
                 "possible MAST mis-registration; the pipeline offset is measured",
                 transform=axo.transAxes, ha="center", va="top", fontsize=8, color="#c33")

    # PASS / red-flag decision (factored into _stage7_verdict so tests can pin it): our offset must
    # be measurable, a mosaic must exist, and where MAST is also measurable our offset must be no
    # worse.  A missing VIRAC ref, or only the MAST offset being unmeasurable, leaves the comparison
    # "not measured" / "unavailable"; failing to measure our OWN offset fails AND red-flags.
    passed, red_flag, red_flag_reason = _stage7_verdict(our_path, mast_off, jic_off, jic_unmeas)
    metrics["passed"] = passed
    if red_flag:
        metrics["red_flag"] = True
        metrics["red_flag_reason"] = red_flag_reason
    fig.suptitle(f"{o.target} {o.obsid} — MAST vs pipeline ({sw})", fontsize=12, y=0.98)
    fig.text(0.5, 0.005, f"Data source: MAST i2d + pipeline i2d; offsets from "
             f"{mast_kind or 'MAST L3'} and {jic_label}", ha="center", fontsize=8, color="0.4")
    main_png = _save(fig, f"{o.obsid}_stage7.png")

    # Second figure: the jicama-vs-VIRAC per-cell offset -- the stage-4 analysis run on OUR
    # catalogue (stage 4 itself measures the MAST catalogue).  When it is built from a real jicama
    # (release) catalogue it becomes the PRIMARY image and the MAST-vs-pipeline comparison moves to
    # the dropdown; if _jwst_positions fell back to MAST, the comparison stays primary and this
    # figure is added to the dropdown.  Omitted, not red-flagged, when no catalogue is on disk.
    jpos, jsrc = _jwst_positions(o, sw)
    if jpos is not None and ref_sc is not None:
        jp, jsub = _offset_summary_figure(o, sw, jpos, ref_sc, jsrc,
                                          f"{o.obsid}_stage7_jicama_offset.png")
        if jp is not None:
            _stage7_merge_cell_offset(metrics, jsub)
            return _stage7_pick_primary(main_png, jp, jsrc, metrics)
    return main_png, metrics


def _stage7_merge_cell_offset(metrics, jsub):
    """Fold the per-cell figure's offset into the stage-7 metrics.  The per-cell figure uses the
    position-valid selection (_jwst_positions); the headline jicama offset uses the full flux
    catalogue.  Keep the headline when it was measured (o112: the cell selection has no xcorr peak
    while the full catalogue sits 6 mas from VIRAC), and record the figure's value under its own
    key."""
    metrics["jicama_cell_offset_med_mas"] = jsub.get("offset_med_mas")
    metrics["jicama_cell_offset_unmeasurable"] = bool(jsub.get("offset_unmeasurable"))
    if metrics.get("jicama_offset_med_mas") is None:
        metrics["jicama_offset_med_mas"] = jsub.get("offset_med_mas")
    return metrics


def _stage7_pick_primary(main_png, jicama_png, jicama_src, metrics):
    """Choose stage 7's shown image.  A per-cell offset figure built from a release (jicama)
    catalogue is the primary and the MAST-vs-pipeline comparison goes to the dropdown; when the
    positions fell back to the MAST catalogue, the comparison stays primary and the offset figure
    goes to the dropdown.  Returns (primary_png, metrics)."""
    extra = metrics.setdefault("extra_figures", [])
    if str(jicama_src).startswith("release"):
        metrics["primary_figure"] = "jicama_offset"
        extra.append(("MAST vs pipeline (mosaics, depth, offsets)", main_png))
        return jicama_png, metrics
    extra.append(("jicama vs VIRAC (per-cell offset)", jicama_png))
    return main_png, metrics


# --------------------------------------------------------------------------- STAGE 8 (distortion)
_SKYCOORD_COL_RE = re.compile(r"^skycoord_(f\d{3}[wnm])\.ra$")
# Fixed absolute amplitude (mas) above which the inter-filter residual is flagged as a GROSS
# per-filter WCS break rather than the expected ~1 mas distortion term.  Fixed on purpose -- it is
# NOT scaled by the per-star scatter being tested, so injected noise cannot loosen it.
_STAGE8_GROSS_OFFSET_MAS = 15.0


def _perfilter_interfilter_residuals(o, f1):
    """Inter-filter position residual for a not-yet-cross-band-merged obs, from two SEPARATE per-filter
    jicama DAO merges (``_jicama_positions``).  Cross-matches ``f1`` against the nearest-in-wavelength
    partner filter that also has a per-filter catalogue, mutual-NN at 0.1", keeps S/N > 10 in both
    bands, bulk-removes, and returns the same tuple as ``_interfilter_residuals`` (ra, dec, dra_mas,
    dde_mas, f2, catname) or None.

    The pairing is a FRESH cross-match (the merged-catalogue path reuses upstream pairing at ~100 mas),
    so the nearest-neighbour-ambiguous tail is larger here; stage 8's shuffled-position null carries
    that tail, so the significance floor accounts for it.  Two filters of one obs share the frames, the
    offsets table, the DVA correction and the VIRAC registration, so the differenced position is a
    per-filter WCS (distortion) term with no external catalogue in it (see #247)."""
    import astropy.units as u
    if not _jicama_perfilter_catalog(o, f1):
        return None

    def _wl(name):
        m = re.search(r"f(\d{3})", name.lower()); return int(m.group(1)) if m else 9999
    partners = [f for f in _jicama_perfilter_filters(o) if f.lower() != f1.lower()]
    if not partners:
        return None
    f2 = min(partners, key=lambda c: abs(_wl(c) - _wl(f1)))
    sc1, sn1 = _jicama_positions(o, f1)
    sc2, sn2 = _jicama_positions(o, f2)
    if sc1 is None or sc2 is None:
        return None
    i12, sep, _ = sc1.match_to_catalog_sky(sc2)
    i21, _, _ = sc2.match_to_catalog_sky(sc1)
    mutual = (sep < 0.1 * u.arcsec) & (i21[i12] == np.arange(len(sc1)))
    j = i12[mutual]
    keep = np.ones(int(mutual.sum()), bool)
    if sn1 is not None:
        keep &= np.isfinite(sn1[mutual]) & (sn1[mutual] > 10)
    if sn2 is not None:
        keep &= np.isfinite(sn2[j]) & (sn2[j] > 10)
    if int(keep.sum()) < 200:
        return None
    a1 = sc1[mutual][keep]; a2 = sc2[j][keep]
    cosd = float(np.cos(np.radians(np.median(a1.dec.deg))))
    dra = (a1.ra - a2.ra).to(u.mas).value * cosd
    dde = (a1.dec - a2.dec).to(u.mas).value
    dra -= np.median(dra); dde -= np.median(dde)           # bulk-removed -> residual = distortion
    c1 = os.path.basename(_jicama_perfilter_catalog(o, f1))
    c2 = os.path.basename(_jicama_perfilter_catalog(o, f2))
    return a1.ra.deg, a1.dec.deg, dra, dde, f2.upper(), f"{c1} + {c2}"


def _interfilter_residuals(o, f1):
    """Per-star (RA, Dec, ΔRA, ΔDec) position difference between filter ``f1`` and a second JWST
    filter of the SAME field, from the merged catalogue's per-band positions of the SAME source
    rows -- bulk-removed.

    This is the distortion reference the way #60's review asks for: two filters share the frames,
    the offsets table, the DVA correction and the registration onto VIRAC, which leaves a per-filter
    WCS term as the ONLY thing that differs -- the position-dependent distortion residual this is
    for, with no external catalogue in the measurement (VIRAC's ~20 mas per-star PM error would
    swamp a few-mas residual).
    The rows were paired across bands upstream, by a mutual-nearest-neighbour match at ~100 mas per
    band in ``merge_catalogs.py`` (visible as a hard truncation of the kept separations near
    100 mas), so a blind spot survives at ~100 mas.  That is ~100x the ~1 mas signal, well above
    where the VIRAC-referenced version would cut.  It is still a cut, and it leaves a tail of
    nearest-neighbour-ambiguous rows (see ``frac_gt_20mas`` in the stage metrics) that inflates the
    per-cell sampling noise.

    The partner filter is the nearest in wavelength that has a ``skycoord_<f>`` column in the same
    catalogue.  Returns (ra, dec, dra_mas, dde_mas, f2, catname) or None."""
    from astropy.io import fits
    from astropy.table import Table
    import astropy.units as u
    sc1col = f"skycoord_{f1.lower()}"
    best = None; rank = (-1.0, -1.0)
    for p, kind, tier, mtime in _catalog_candidates(o):
        if (tier, mtime) <= rank:
            continue
        try:
            hdr = fits.getheader(p, ext=1)
        except (OSError, IndexError):
            continue
        ttypes = [str(hdr.get(f"TTYPE{i}", "")).lower() for i in range(1, hdr.get("TFIELDS", 0) + 1)]
        if f"{sc1col}.ra" not in ttypes:
            continue
        others = sorted({m.group(1) for t in ttypes if (m := _SKYCOORD_COL_RE.match(t))
                         and m.group(1) != f1.lower()})
        if others:
            best = (p, others); rank = (tier, mtime)
    if best is None:
        return None
    p, others = best

    def _wl(name):                                          # "f212n" -> 212
        m = re.search(r"f(\d{3})", name); return int(m.group(1)) if m else 9999
    f2 = min(others, key=lambda c: abs(_wl(c) - _wl(f1.lower())))
    try:
        t = Table.read(_used(p, f"cross-band catalogue ({f1} + {f2})"))
    except (OSError, ValueError):
        return None
    sc1 = t[sc1col]; sc2 = t[f"skycoord_{f2}"]
    g = (np.isfinite(sc1.ra.deg) & np.isfinite(sc1.dec.deg)
         & np.isfinite(sc2.ra.deg) & np.isfinite(sc2.dec.deg))
    # keep only WELL-MEASURED stars in BOTH bands (flux S/N > 10 where the columns exist), so the
    # per-star scatter is the real centroid precision, not blends/faint junk -- this is what makes
    # a coherent sub-mas distortion recoverable above a shuffled-position null (see stage8).
    for fb in (f1.lower(), f2):
        fc, ec = f"flux_{fb}", f"flux_err_{fb}"
        if fc in t.colnames and ec in t.colnames:
            with np.errstate(invalid="ignore", divide="ignore"):
                sn = np.asarray(t[fc], float) / np.asarray(t[ec], float)
            g &= np.isfinite(sn) & (sn > 10)
    if int(g.sum()) < 200:
        return None
    sc1 = sc1[g]; sc2 = sc2[g]
    cosd = float(np.cos(np.radians(np.median(sc1.dec.deg))))
    dra = (sc1.ra - sc2.ra).to(u.mas).value * cosd
    dde = (sc1.dec - sc2.dec).to(u.mas).value
    dra -= np.median(dra); dde -= np.median(dde)           # bulk-removed -> residual = distortion
    return sc1.ra.deg, sc1.dec.deg, dra, dde, f2.upper(), os.path.basename(p)


def _clip_to_core(ra, dec, nmad=15.0):
    """Boolean mask dropping wild-coordinate strays: points more than ``nmad`` robust MADs from the
    median in RA or Dec.

    MAD-based rather than a fixed percentile, so it is insensitive to the stray FRACTION: a handful
    of mismatched cross-band pairs land ~1° off the ~0.1° mosaic (~100 MADs out) and are dropped
    whether they are 0.1% or 3% of the rows, while a clean, uniformly-sampled field lies within ~4
    MADs of its median and is returned entirely (so edge stars are not trimmed).  Dropping these
    keeps a binning grid from being stretched across empty sky and the map from going mostly blank.
    Factored out for testing."""
    ra = np.asarray(ra, float); dec = np.asarray(dec, float)

    def _keep(x):
        med = np.nanmedian(x)
        mad = 1.4826 * np.nanmedian(np.abs(x - med))
        if not np.isfinite(mad) or mad <= 0:
            return np.ones(x.shape, bool)
        return np.abs(x - med) <= nmad * mad

    return _keep(ra) & _keep(dec)


def _binned_median_2d(x, y, vals, nb, minn=3, cosd=1.0):
    """Median of ``vals`` on an ``nb`` x ``nb`` grid over (x, y), plus the per-cell count.
    Numpy-only (avoids a scipy dependency that the CI env lacks).  Returns (med, xe, ye, cnt)
    with med/cnt shaped ``[nb (x), nb (y)]`` and NaN in cells below ``minn`` points.

    When ``x`` is RA in degrees, pass ``cosd = cos(dec)`` so the x bins span equal on-sky
    distance (a degree of RA is ``cosd`` of a degree of Dec on the sky, ~1.14x at dec=-28.9);
    the returned edges ``xe`` are converted back to native RA degrees for plotting."""
    xs = np.asarray(x, float) * cosd
    xse = np.linspace(np.min(xs), np.max(xs), nb + 1)
    ye = np.linspace(np.min(y), np.max(y), nb + 1)
    ix = np.clip(np.digitize(xs, xse) - 1, 0, nb - 1)
    iy = np.clip(np.digitize(y, ye) - 1, 0, nb - 1)
    xe = xse / cosd if cosd else xse
    med = np.full((nb, nb), np.nan); cnt = np.zeros((nb, nb), int)
    for i in range(nb):
        xi = ix == i
        for j in range(nb):
            m = xi & (iy == j)
            c = int(m.sum())
            if c >= minn:
                med[i, j] = float(np.median(vals[m])); cnt[i, j] = c
    return med, xe, ye, cnt


def _amp90(mx, my, cnt):
    """90th-percentile per-cell residual amplitude (mas) over POPULATED cells; 0 if none."""
    cell_amp = np.hypot(np.nan_to_num(mx), np.nan_to_num(my))[cnt > 0]
    return float(np.nanpercentile(cell_amp, 90)) if cell_amp.size else 0.0


def _shuffled_null_amp90(ra, dec, dra, dde, nb, cosd, minn=3, n_perm=20, seed=0):
    """Null distribution of the 90th-percentile cell amplitude under permuting the
    (residual-vector) -> (position) association.  Positions and cell membership are held fixed and
    the (ΔRA, ΔDec) pairs are shuffled together, so each permutation is the cell amplitude expected
    from finite-sample noise with NO spatial coherence.  This carries the nearest-neighbour tail
    (``frac_gt_20mas``) and the median's efficiency penalty, both of which the per-cell SEM omits,
    so it is a less optimistic significance floor.  Returns (median null amp90, all null amp90s)."""
    rng = np.random.default_rng(seed)
    dra = np.asarray(dra); dde = np.asarray(dde)
    nulls = np.empty(int(n_perm))
    for k in range(int(n_perm)):
        perm = rng.permutation(len(dra))
        mxp, _, _, cp = _binned_median_2d(ra, dec, dra[perm], nb, minn=minn, cosd=cosd)
        myp, _, _, _ = _binned_median_2d(ra, dec, dde[perm], nb, minn=minn, cosd=cosd)
        nulls[k] = _amp90(mxp, myp, cp)
    return float(np.median(nulls)), nulls


def _intradet_inputs(o: Observation, filt):
    """(per-frame catalogue paths, consensus catalogue path) for the stage-8 intra-detector map,
    or (frames, None).  The consensus is the vetted per-filter merge of the SAME exposures, read
    from the directory the frames came from (roll-corrected frames get the roll-corrected
    consensus), else from ``catalogs/``; the unvetted merge is the fallback."""
    frames = _daophot_glob(o, filt, "*", rollcorr=True)
    if not frames:
        return [], None
    fl = filt.lower()
    names = [f"{fl}_merged_o{o.obs}_indivexp_merged_m3_dao_basic_vetted.fits",
             f"{fl}_merged_o{o.obs}_indivexp_merged_m3_dao_basic.fits"]
    fdir = os.path.dirname(frames[0])
    for n in names:
        p = os.path.join(fdir, n)
        if os.path.exists(p):
            return frames, p
    for n in names:
        hits = _fglob(o, f"catalogs/{n}")
        if hits:
            return frames, hits[0]
    return frames, None


def _stage8_intradetector(o: Observation, filt):
    """Intra-detector residual map of ``filt``: every per-frame catalogue against the consensus
    catalogue, bulk offset removed per frame by the pair-histogram peak, mutual-NN matched,
    flux-vetted, residual rotated into detector axes and stacked per detector over all frames of
    the tile (``data_qa.intradetector``).  Returns (png or None, metrics dict).  Reported only; no
    pass/fail and no flag.  When the inputs are missing it returns no figure."""
    from . import intradetector as I
    m = dict(filter=filt)
    frames, cons = _intradet_inputs(o, filt)
    if not frames or not cons:
        m.update(available=False, na_reason=("no per-frame catalogues" if not frames
                                             else "no consensus (per-filter merged) catalogue"))
        return None, m
    # An unreadable file or a catalogue missing a column skips this part (or that frame) so the
    # inter-filter map that follows still posts.
    try:
        ref = I.load_consensus(_used(cons, f"intra-detector consensus ({filt})"))
    except (OSError, KeyError, ValueError) as e:
        m.update(available=False, na_reason=f"consensus catalogue unreadable ({type(e).__name__})")
        return None, m
    _used_many(frames, f"intra-detector per-frame catalogues ({filt})")
    per_det, reasons, bulks = {}, {}, []
    for p in frames:
        try:
            fr = I.load_frame(p)
        except (OSError, KeyError, ValueError) as e:
            why = f"unreadable ({type(e).__name__})"
            reasons[why] = reasons.get(why, 0) + 1
            continue
        r = I.frame_residuals(fr, ref)
        det = fr["detector"] or "unknown"
        per_det.setdefault(det, []).append(r)
        if "dx" in r:
            bulks.append(np.hypot(r["bulk_dra"], r["bulk_ddec"]))
        else:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    by_det = {d: I.concat(rs) for d, rs in per_det.items()}
    by_det = {d: r for d, r in by_det.items() if len(r["dx"]) >= I.MIN_PER_CELL * 4}
    if not by_det:
        m.update(available=False, na_reason="no frame matched the consensus catalogue",
                 frames_failed=reasons)
        return None, m
    stacks = I.stack_maps(by_det)
    deb = {d: s["sysrms_debiased_mas"] for d, s in stacks.items()}
    m.update(available=True, consensus=os.path.basename(cons),
             rollcorr=_is_rollcorr(frames), n_frames=len(frames),
             n_frames_used=len(bulks), frames_failed=reasons,
             frame_bulk_median_mas=float(np.median(bulks)) if bulks else None,
             sysrms_mas={d: round(s["sysrms_mas"], 3) for d, s in stacks.items()},
             null_rms_mas={d: round(s["null_rms_mas"], 3) for d, s in stacks.items()},
             sysrms_debiased_mas={d: round(v, 3) for d, v in deb.items()},
             perstar_rms_mas={d: round(s["perstar_rms_mas"], 3) for d, s in stacks.items()},
             n_pairs={d: s["n"] for d, s in stacks.items()},
             sysrms_debiased_max_mas=round(max(deb.values()), 3),
             sysrms_debiased_median_mas=round(float(np.median(list(deb.values()))), 3))
    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, f"{o.obsid}_stage8_intradet_{filt.lower()}.png")
    title = (f"{o.target} {o.obsid} — intra-detector residual, {filt}: each frame − consensus "
             f"(bulk removed), stacked over {len(bulks)} frames")
    I.plot_stacks(stacks, by_det, title, out)
    return out, m


def stage8_distortion(o: Observation, sw):
    """Distortion diagnostic: the INTER-FILTER position residual (bulk-removed) as a function of
    position across the field -- ``sw`` minus a second JWST filter of the same field, same source
    rows.  Two filters share the frames, the offsets table, the DVA correction and the
    registration onto VIRAC, so the residual is a per-filter WCS (distortion) term measured with no
    external catalogue in it (rows are paired across bands upstream at ~100 mas per band, far above
    the ~1 mas signal; see ``_interfilter_residuals``).
    LEFT/MIDDLE are binned-median ΔRA/ΔDec maps; RIGHT is a per-cell quiver.  A flat map = no
    differential distortion; a coherent gradient/swirl = a distortion residual between the two
    filters' solutions, whose significance is quoted against a shuffled-position null."""
    import matplotlib
    matplotlib.use("Agg")
    metrics = dict(stage=8, sw=sw)
    # Intra-detector part: each frame against the consensus catalogue, stacked per detector.  It
    # needs no second filter, so it is built first and survives an n/a inter-filter part.
    intra_png, metrics["intradetector"] = _stage8_intradetector(o, sw)
    # Prefer the cross-band MERGED catalogue (both filters registered onto a common frame, so the
    # residual is a per-filter WCS/distortion term).  When none exists yet, fall back to the two
    # per-filter jicama DAO merges: a PROVISIONAL measurement that still carries the not-yet-cross-tied
    # inter-filter frame difference, so it is reported but NOT graded as a defect (see #247).
    res = _interfilter_residuals(o, sw)
    provisional = False
    if res is None:
        res = _perfilter_interfilter_residuals(o, sw)
        provisional = res is not None
    if res is None and intra_png:
        # inter-filter part not applicable; the intra-detector map is the figure (no grey note)
        metrics.update(measurable=False, passed=None,
                       na_reason="no second-filter positions for an inter-filter distortion map")
        return intra_png, metrics
    if res is None:
        # NOT APPLICABLE, not a defect: a single-filter or not-yet-reduced obs simply has no second
        # band to difference.  Use a distinct "measurement unavailable" state -- do NOT red_flag it
        # and do NOT mark it failed (either would post a non-defect as a defect).
        png = _note_figure(o, "stage8", "DISTORTION MAP NOT APPLICABLE",
                               f"No inter-filter distortion map for {sw}: need either a merged "
                               f"catalogue carrying {sw} positions plus a second filter's, or a "
                               f"per-filter catalogue for {sw} and a second filter of this obs. "
                               f"(Not a defect — a single-filter or not-yet-reduced obs simply has "
                               f"no second band to difference.)")
        metrics.update(measurable=False, passed=None,
                       na_reason="no second-filter positions for an inter-filter distortion map")
        return png, metrics
    ra, dec, dra, dde, f2, catname = res
    if provisional:
        metrics.update(provisional=True, provisional_reason=(
            "measured from two per-filter jicama catalogues (no cross-band merge yet); the filters "
            "are not yet registered to a common frame, so any bulk/gradient inter-filter offset here "
            "is pipeline-progress state, not a data defect — reported, not graded"))
    cosd = float(np.cos(np.radians(np.median(dec))))
    rad = np.hypot(dra, dde)                                # bulk already removed upstream
    # Published metrics describe the FULL cross-band residual population and are computed BEFORE any
    # clip: frac_gt_20mas is DEFINED as the nearest-neighbour-ambiguous tail (see
    # _interfilter_residuals), and the strays clipped below are exactly that tail, so clipping first
    # would silently divide this QA number by ~5.  n_stars is likewise the measurement count.
    metrics.update(f2=f2, catalog=catname, n_stars=int(len(ra)),
                   resid_rms_mas=float(np.hypot(aa.mad_std(dra), aa.mad_std(dde))),
                   frac_gt_20mas=float(np.mean(rad > 20.0)))
    # For the MAP ONLY, clip the wild-coordinate strays (mismatched cross-band pairs land ~1° off the
    # ~0.1° mosaic) that would otherwise stretch the bin grid across empty sky and leave the map a sea
    # of blank cells (the reported symptom).  _clip_to_core drops points >15 robust MADs from the
    # median in RA or Dec; real field shapes (square, thin strip, split tiles) sit within ~1.4 MADs so
    # none is trimmed.  Binning/null/quiver below run on this mapped subset; the metrics above are
    # unaffected.
    core = _clip_to_core(ra, dec)
    if int(core.sum()) >= 200:
        metrics["n_stars_offfield_clipped"] = int(len(ra)) - int(core.sum())
        ra, dec, dra, dde, rad = ra[core], dec[core], dra[core], dde[core], rad[core]
    else:
        metrics["n_stars_offfield_clipped"] = 0
    metrics["n_stars_mapped"] = int(len(ra))

    nb = 12; minn = 3
    fig, ax = _fig(1, 3, 5.6, 5.2)
    fig.subplots_adjust(wspace=0.34, top=0.85, bottom=0.12)
    # binned-median maps.  med is [x(RA), y(Dec)] -> med.T is [Dec, RA] with column 0 = LOWEST RA,
    # so extent runs ra.min..ra.max then invert_xaxis() -> RA-increases-left, matching the quiver.
    mx, xe, ye, cnt = _binned_median_2d(ra, dec, dra, nb, minn=minn, cosd=cosd)
    my, _, _, _ = _binned_median_2d(ra, dec, dde, nb, minn=minn, cosd=cosd)
    extent = [xe[0], xe[-1], ye[0], ye[-1]]
    # aspect = 1/cosd draws a degree of RA and a degree of Dec at their true on-sky ratio (RA is
    # compressed by cosd on the sky), so a separation read off the map is correct.
    aspect = (1.0 / cosd) if cosd else "auto"
    vlim = max(2.0, float(np.nanpercentile(rad, 90)))
    for col, (med, lab) in enumerate(((mx, "ΔRA"), (my, "ΔDec"))):
        a = ax[0][col]
        im = a.imshow(med.T, origin="lower", extent=extent, aspect=aspect,
                      cmap="RdBu_r", vmin=-vlim, vmax=vlim)
        fig.colorbar(im, ax=a, label=f"median {lab} ({sw}−{f2}) [mas]", shrink=0.85)
        a.set_xlabel("RA [deg]"); a.set_ylabel("Dec [deg]"); a.invert_xaxis()
        a.set_title(f"{lab} residual vs position ({sw}−{f2})", fontsize=9)
    # per-cell quiver (same binned medians)
    aq = ax[0][2]
    xc = 0.5 * (xe[1:] + xe[:-1]); yc = 0.5 * (ye[1:] + ye[:-1])
    XX, YY = np.meshgrid(xc, yc)
    q = aq.quiver(XX, YY, mx.T, my.T, np.hypot(mx.T, my.T), angles="xy", cmap="viridis")
    aq.quiverkey(q, 0.82, 1.08, vlim, f"{vlim:.1f} mas", labelpos="E", coordinates="axes",
                 fontproperties={"size": 8})
    aq.invert_xaxis(); aq.set_xlabel("RA [deg]"); aq.set_ylabel("Dec [deg]")
    if aspect != "auto":
        aq.set_aspect(aspect)

    cells_total = nb * nb
    cells_used = int(np.count_nonzero(cnt >= minn))
    spb = float(np.median(cnt[cnt > 0])) if np.any(cnt > 0) else 0.0
    per_cell_sem = metrics["resid_rms_mas"] / np.sqrt(max(spb, 1.0))
    amp = _amp90(mx, my, cnt)
    # significance from a shuffled-position NULL, not the per-cell SEM.  The SEM (scatter/sqrt n) is
    # ~2x optimistic because the nearest-neighbour-ambiguous tail (frac_gt_20mas) inflates the
    # sampling noise of a cell median; the null carries that tail, so it is the reported floor.
    null_amp, nulls = _shuffled_null_amp90(ra, dec, dra, dde, nb, cosd, minn=minn)
    signif = float(amp / null_amp) if null_amp > 0 else float("inf")
    p_value = float((int(np.count_nonzero(nulls >= amp)) + 1) / (len(nulls) + 1))
    metrics.update(binned_amp90_mas=amp, per_cell_sem_mas=float(per_cell_sem),
                   null_amp90_mas=float(null_amp), amp90_significance=signif,
                   amp90_p_value=p_value, stars_per_cell=spb,
                   cells_used=cells_used, cells_total=cells_total)
    aq.set_title(f"per-cell residual quiver\n({len(ra)} stars, {metrics['resid_rms_mas']:.2f} mas "
                 f"per-star; amp90 {amp:.2f} vs null {null_amp:.2f} mas = {signif:.1f}×)",
                 fontsize=9, pad=16)
    # A real ~1 mas inter-filter distortion term is an EXPECTED measurement, not a defect, so
    # pass/fail reflects only whether the MEASUREMENT SUCCEEDED (enough populated cells) -- it is
    # NOT gated on the amplitude vs a self-derived noise level, so injecting noise cannot flip it
    # (noise leaves the cells populated).  Amplitude + null significance are reported for reading.
    metrics["passed"] = bool(cells_used >= minn)
    # red_flag ONLY on a GROSS absolute inter-filter offset -- a fixed threshold a normal ~1 mas
    # distortion residual never reaches, so it fires only on a genuine per-filter WCS break.  Skip it
    # on the PROVISIONAL per-filter path: those two filters are not yet registered to a common frame,
    # so a large offset there is expected pipeline-progress state, not a per-filter WCS defect (#247).
    if amp > _STAGE8_GROSS_OFFSET_MAS and not provisional:
        metrics.update(red_flag=True,
                       red_flag_reason=(f"gross inter-filter offset: amp90 {amp:.1f} mas "
                                        f"(> {_STAGE8_GROSS_OFFSET_MAS:.0f} mas) between {sw} and "
                                        f"{f2} — likely a per-filter WCS break"))
    suptitle = f"{o.target} {o.obsid} — inter-filter distortion residual ({sw} − {f2})"
    if provisional:
        suptitle += "\nprovisional: per-filter catalogues, not yet cross-tied to a common frame"
    fig.suptitle(suptitle, fontsize=11, y=0.98)
    if intra_png:
        metrics.setdefault("extra_figures", []).append(
            (f"intra-detector residual ({sw}, each frame − consensus)", intra_png))
    return _save(fig, f"{o.obsid}_stage8.png"), metrics


# --------------------------------------------------------------------------- MIRI overview
# Spitzer comparison mosaics (GC-wide; overridable via env).  IRAC ch4 = 8 um (GLIMPSE),
# MIPS = 24 um (MIPSGAL).  Cropped to the MIRI footprint at plot time.
SPITZER_IRAC4 = os.environ.get(
    "QA_IRAC4", "/orange/adamginsburg/cmz/glimpse_data/GLM_00000+0000_mosaic_I4.fits")
SPITZER_MIPS24 = os.environ.get(
    "QA_MIPS24", "/orange/adamginsburg/cmz/mipsgal_24micron_data/gc_mosaic_MIPSGAL.fits")
# central wavelength (um) of each MIRI imaging filter, to pick the nearest Spitzer band
_MIRI_WAVE = {"F560W": 5.6, "F770W": 7.7, "F1000W": 10.0, "F1130W": 11.3, "F1280W": 12.8,
              "F1500W": 15.0, "F1800W": 18.0, "F2100W": 21.0, "F2550W": 25.5}


# How `metrics["i2d_source"]` reads in the figure title and in the caption (which starts the
# sentence, so it capitalises).  An absent key -- an older metrics JSON written before #163, or
# the no-image red-flag path -- names no provenance at all rather than guessing one.
_MIRI_I2D_TITLE = {"mast": "MAST i2d", "reduced": "reduced i2d"}
_MIRI_I2D_CAPTION = {"mast": "MAST i2d image", "reduced": "Reduced i2d image"}


# The two names our own reduction gives a MIRI level-3 mosaic in ``<field>/<FILT>/pipeline/``,
# in preference order: the reduction's stage-3 product first, the cataloging stage's resampled
# ``_data`` mosaic second.  Both exact -- see ``_miri_i2d``.
_MIRI_REDUCED_STEMS = ("{obsid}_t*_miri_{filt}_i2d.fits",
                       "{obsid}_t*_miri_*{filt}*_data_i2d.fits")

# The filter a MIRI level-3 mosaic basename declares, for BOTH of those stems and for the MAST
# delivery -- and nothing else.  An outlier intermediate (``..._f770w_0_o002_outlier_i2d.fits``)
# or a model/residual mosaic declares no filter, which is what lets ``_miri_obs_from_disk`` glob
# loosely and still refuse a directory holding only by-products.
_MIRI_FILT_RES = (re.compile(r"miri_([a-z0-9]+)_i2d\.fits$"),
                  re.compile(r"miri_(?:[a-z0-9]+-)?(f\d+[wn])(?:-[a-z0-9]+)?_data_i2d\.fits$"))


def _miri_filters(paths):
    """Uppercase filters declared by ``paths`` under ``_MIRI_FILT_RES``, sorted; ``[]`` if none."""
    out = set()
    for p in paths:
        b = os.path.basename(p).lower()
        for rx in _MIRI_FILT_RES:
            if (m := rx.search(b)):
                out.add(m.group(1).upper()); break
    return sorted(out)


def _miri_i2d(o, filt):
    """MIRI level-3 mosaic for one filter, or None.

    MAST stages L3 products under ``mastDownload/JWST/<product>/`` subdirs (so the search must
    recurse), the tile token varies (``_t001_``/``_t002_``/``_t003_``), and some obs have no
    field-named mastDownload dir of their own -- e.g. cloudc's ``jw02221-o002`` mosaic lives in
    the sibling ``brick/mastDownload`` tree.  A cross-field wildcard therefore backs up the
    field-scoped hit; the field-scoped hit is PREFERRED (tried first) so the wildcard cannot
    grab a wrong field's file when a scoped one exists.

    A MAST copy is not guaranteed to exist.  Our own reduction writes into
    ``<field>/<FILT>/pipeline/`` and a treasury F770W tile reduced with no MAST copy staged into a
    field tree has ONLY that -- so MIRI QA saw nothing for it (JWST-GC/data-qa#163).  Searched
    AFTER the MAST delivery, so no observation that resolves today resolves differently.

    TWO stems live there, and both are matched (``_MIRI_REDUCED_STEMS``):

    * ``<obsid>_t<nnn>_miri_<filt>_i2d.fits`` -- the reduction's own level-3 mosaic
      (``PipelineMIRI`` names the stage-3 association product ``...-o<obs>_t001_miri_<filt>``).
      Preferred, because it is the same product stage 1 shows for NIRCam: the reduction mosaic,
      not a cataloging by-product.
    * ``<obsid>_t<nnn>_miri_clear-<filt>-mirimage_data_i2d.fits`` -- the cataloging stage's
      resample of the input data onto its own grid.  A ``<FILT>/pipeline/`` dir can hold ONLY
      this one: sgrb2 ``jw05365-o002`` F2550W has no stage-3 mosaic of its own there (it is
      served from MAST today, so nothing regressed, but the fallback could not have caught it).

    Both stems are EXACT: the same directories hold outlier-detection intermediates
    (``..._miri_f770w_0_o002_outlier_i2d.fits``) and photometry model/residual mosaics, and a
    trailing wildcard sorts an outlier intermediate AHEAD of the science mosaic.  ``_data_i2d``
    discriminates on its own -- every by-product beside it ends ``_model_i2d`` /
    ``_residual_i2d`` / ``_residual_smoothed_bg_i2d`` / ``_outlier_i2d``."""
    filt = filt.lower()
    for pat in [f"{root}/mastDownload/**/{o.obsid}_t*_miri_*{filt}*_i2d.fits"
                for root in _mast_roots(o)]:
        hits = glob.glob(pat, recursive=True)
        if hits:
            return sorted(hits)[0]
    for d in _field_dirs(o, f"{filt.upper()}/pipeline", "*/pipeline"):
        for stem in _MIRI_REDUCED_STEMS:
            hits = sorted(glob.glob(f"{d}/{stem.format(obsid=o.obsid, filt=filt)}"))
            if hits:
                return hits[0]
    return None


def _spitzer_for_miri(filt):
    """(label, mosaic path) of the nearer Spitzer band for this MIRI filter: IRAC 8 um below
    ~14 um, MIPS 24 um above.  None if the mosaic isn't on disk.

    The split sits at the geometric midpoint of the two Spitzer bands (sqrt(8*24) = 13.9 um) so
    F1280W (12.8 um, 4.8 um from IRAC 8 vs 11.2 um from MIPS 24) maps to the closer IRAC band."""
    w = _MIRI_WAVE.get(filt.upper())
    if w is None:
        return None
    path, lbl = ((SPITZER_IRAC4, "Spitzer IRAC 8 µm (GLIMPSE)") if w < 14
                 else (SPITZER_MIPS24, "Spitzer MIPS 24 µm (MIPSGAL)"))
    return (lbl, path) if os.path.exists(path) else None


def _saturation_mask(o):
    """Saturation summary from the SATURATED DQ bit (=2) across the per-exposure MAST products
    of this obs, or None.  The i2d carries no DQ, so saturation comes from the per-exposure
    frames.  A single frame is one arbitrary exposure of many, so this scans every readable
    ``_cal`` (falling back to ``_rate`` when no ``_cal`` opens -- brick's 72 ``_cal`` are empty
    FITS) and reports the spread.

    Returns a dict: ``sat_median`` / ``sat_max`` (saturated pixel FRACTION, over readable frames),
    ``n_frames`` (how many were read), ``kind`` ("_cal"/"_rate"), ``mask`` (the DQ mask of the
    worst frame), and ``source`` (that frame's filename)."""
    from astropy.io import fits
    # per-exposure MAST filenames are jw<prog><obs><visit>_..._mirimage_cal.fits (e.g.
    # jw02221001001_..._mirimage_cal.fits), NOT the o.obsid form jw02221-o001 -- so scope on the
    # jw<prog><obs> prefix.  An unscoped fallback would silently show a DIFFERENT obs's DQ.
    stem = f"jw{int(o.program):05d}{o.obs}"
    for kind in ("_cal", "_rate"):
        pats = [f"{root}/mastDownload/**/{stem}*mirimage{kind}.fits"
                for root in _mast_roots(o, cross_field=False)]
        fracs = []      # (frac, mask, name) per readable frame of this product type
        for p in sorted({q for pat in pats for q in glob.glob(pat, recursive=True)}):
            try:
                with fits.open(_used(p, f"MIRI {kind.lstrip('_')} frame (DQ)")) as h:
                    if "DQ" not in h:
                        continue
                    dq = h["DQ"].data
                    if dq is None:
                        continue
                    sat = (np.asarray(dq).astype(int) & 2) > 0     # SATURATED = bit 1 (value 2)
                    fracs.append((float(sat.mean()), sat, os.path.basename(p)))
            except (OSError, ValueError, KeyError, IndexError):
                continue
        if not fracs:
            continue                                              # try the next product type
        vals = np.array([f for f, _, _ in fracs])
        worst = max(fracs, key=lambda t: t[0])                    # display the most-saturated frame
        return dict(sat_median=float(np.median(vals)), sat_max=float(vals.max()),
                    n_frames=len(fracs), kind=kind, mask=worst[1], source=worst[2])
    return None


def miri_overview(o: Observation, filt=None):
    """MIRI basics for a MIRI observation: the level-3 i2d image, a Spitzer side-by-side at the
    matching wavelength (IRAC 8 um / MIPS 24 um, reprojected onto the MIRI grid), and a saturation
    mask from the MAST DQ.  Picks the first MIRI filter with an i2d on disk if ``filt`` is None.

    The image is the MAST delivery where one is staged and our own reduced mosaic otherwise;
    ``metrics["i2d_source"]`` records which, so the caption never labels a reduced mosaic MAST."""
    import matplotlib
    matplotlib.use("Agg")
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.nddata import Cutout2D
    from astropy.visualization import ZScaleInterval, ImageNormalize, AsinhStretch
    filts = [filt] if filt else list(o.filters)
    mpath = None
    for f in filts:
        mpath = _miri_i2d(o, f)
        if mpath:
            filt = f; break
    metrics = dict(stage="miri", filt=filt)
    if not mpath:
        # No image, so no provenance: leave `i2d_source` absent rather than recording "reduced"
        # for a figure that shows nothing.
        png = _note_figure(o, "miri", "NO MIRI i2d ON DISK",
                               f"No MIRI i2d for {o.obsid} in mastDownload/ or in a "
                               f"<FILT>/pipeline/ reduction dir "
                               f"(filters tried: {', '.join(filts)}).")
        metrics.update(available=False, na_reason="no MIRI i2d on disk", passed=None)
        return png, metrics
    # Which image the figure shows, so the panel TITLE and the caption can both name it.
    metrics["i2d_source"] = "mast" if "/mastDownload/" in mpath else "reduced"

    with fits.open(_used(mpath, f"MIRI {filt} mosaic")) as h:
        sci = h["SCI"] if "SCI" in h else h[1]
        mdata = sci.data.astype("float32"); mwcs = WCS(sci.header)
    spz = _spitzer_for_miri(filt)
    sat = _saturation_mask(o)
    ncol = 1 + (1 if spz else 0) + (1 if sat else 0)
    fig, ax = _fig(1, ncol, 5.4, 5.2); fig.subplots_adjust(top=0.86, wspace=0.28)
    col = 0

    def _gray(a, d, title):
        # scale from finite, NON-ZERO pixels only: a MIRI mosaic can carry a wide exact-zero
        # border (brick o001 F2550W is ~19% zeros) that drags ZScale limits so far the real
        # ~90-count signal flattens to invisible.
        sample = d[np.isfinite(d) & (d != 0)]
        ref = sample if sample.size else np.nan_to_num(d)
        norm = ImageNormalize(ref, interval=ZScaleInterval(), stretch=AsinhStretch())
        a.imshow(d, origin="lower", cmap="gray", norm=norm)
        a.set_xticks([]); a.set_yticks([]); a.set_title(title, fontsize=9)

    a0 = ax[0][col]; col += 1
    # Name the image the panel ACTUALLY shows.  This title was hardcoded "MAST i2d", so on the
    # locally-reduced fallback added for #163 the PNG a human opens labelled our own mosaic as a
    # MAST delivery.  Same idiom as the stage-1 panel (`kind = "reduced mosaic" / "MAST i2d"`).
    _gray(a0, mdata, f"MIRI {filt} {_MIRI_I2D_TITLE.get(metrics.get('i2d_source'), 'i2d')}")

    if spz:                                              # Spitzer, reprojected onto the MIRI grid
        lbl, spath = spz
        a1 = ax[0][col]; col += 1
        try:
            with fits.open(_used(spath, "Spitzer comparison image")) as h:
                hd = h[0] if h[0].data is not None else h[1]
                sd = hd.data.astype("float32"); swcs = WCS(hd.header)
            cen = mwcs.pixel_to_world(mdata.shape[1] / 2, mdata.shape[0] / 2)
            # cut a generous window around the MIRI centre (with slack for the ~266 deg PA
            # rotation) so reproject has enough coverage, then resample onto the MIRI WCS.
            from astropy.wcs.utils import proj_plane_pixel_scales
            mscale = float(np.mean(proj_plane_pixel_scales(mwcs)))
            sscale = float(np.mean(proj_plane_pixel_scales(swcs)))
            size = int(max(mdata.shape) * mscale / sscale * 1.6)
            px, py = swcs.world_to_pixel(cen)
            cut = Cutout2D(sd, (float(px), float(py)), max(size, 20), wcs=swcs, mode="trim")
            # GLIMPSE (GLON-CAR) / MIPSGAL (RA-TAN) are ~quarter-turn from the MIRI PA; reproject
            # onto the MIRI WCS+shape so the two panels share orientation and pixel grid.
            reprojected = False
            panel = cut.data
            from reproject import reproject_interp
            try:
                rep, _ = reproject_interp((cut.data, cut.wcs), mwcs, shape_out=mdata.shape)
                panel = rep; reprojected = True
            except (ValueError, MemoryError, RuntimeError, TypeError):
                panel = cut.data                             # fall back to the un-reprojected cut
            # coverage is measured on the panel ACTUALLY DRAWN: an archival mosaic that does not
            # overlap the field (e.g. sickle o001 vs MIPS24), or that only partly overlaps after the
            # reprojection onto the MIRI grid, leaves the drawn panel mostly NaN -- do NOT then claim
            # a matched footprint.  (Measuring the raw cutout instead over-counts coverage, since the
            # generous pre-reproject window can be half-full while the reprojected panel is far less.)
            covered = float(np.isfinite(panel).mean()) >= 0.5
            metrics["spitzer_panel_finite_frac"] = float(np.isfinite(panel).mean())
            matched = bool(reprojected and covered)
            note = ("\n(same footprint)" if matched
                    else "\n(not covered)" if not covered
                    else "\n(not reprojected)")
            _gray(a1, panel, f"{lbl}{note}")
            metrics["spitzer"] = os.path.basename(spath)
            metrics["spitzer_footprint_matched"] = matched
        except (ValueError, IndexError, OSError):
            a1.text(0.5, 0.5, f"{lbl}\nfootprint not covered", ha="center", va="center", fontsize=8)
            a1.axis("off")

    if sat:                                              # saturation mask from MAST DQ
        a2 = ax[0][col]; col += 1
        a2.imshow(sat["mask"], origin="lower", cmap="Reds", vmin=0, vmax=1)
        a2.set_xticks([]); a2.set_yticks([])
        a2.set_title(f"saturated pixels (MAST DQ)\nmedian {100 * sat['sat_median']:.2f}%, "
                     f"max {100 * sat['sat_max']:.2f}% over {sat['n_frames']} {sat['kind']} frames",
                     fontsize=8)
        metrics.update(sat_median=sat["sat_median"], sat_max=sat["sat_max"],
                       sat_n_frames=sat["n_frames"], sat_kind=sat["kind"], sat_source=sat["source"])
    # MIRI basics is a display panel, not a numeric gate; the one condition that carries information
    # is whether the primary product -- the MIRI i2d -- actually rendered usable data.  A blank or
    # mostly-empty mosaic (finite fraction below 20%) does NOT pass, so a degenerate i2d is
    # distinguishable from a real one rather than both reading passed=True.  Record the component
    # states so a reader can tell a complete panel from a partial one (Spitzer present / footprint
    # matched / saturation product present).
    miri_finite_frac = float(np.isfinite(mdata).mean())
    metrics.update(miri_finite_frac=miri_finite_frac,
                   spitzer_present=bool(spz), sat_present=bool(sat), red_flag=False)
    metrics["passed"] = bool(miri_finite_frac > 0.2)
    fig.suptitle(f"{o.target} {o.obsid} — MIRI {filt} basics", fontsize=11, y=0.98)
    return _save(fig, f"{o.obsid}_miri.png"), metrics


# --------------------------------------------------------------------------- STAGE 6
def _internal_pos_rms(o, filt):
    """(mag_vega, internal-position-rms in mas) per star from the highest-tier catalog carrying
    ``std_ra_<filt>``/``std_dec_<filt>`` (the empirical scatter of a star's position ACROSS
    exposures, in deg) + ``mag_vega_<filt>``.  This is rms(jwst) -- JWST internal repeatability.
    Returns None if unavailable."""
    from astropy.io import fits
    from astropy.table import Table
    sr = f"std_ra_{filt.lower()}"; sd = f"std_dec_{filt.lower()}"
    mv = f"mag_vega_{filt.lower()}"; sccol = f"skycoord_{filt.lower()}"
    best = None; rank = (-1.0, -1.0)
    for p, kind, tier, mtime in _catalog_candidates(o):
        if (tier, mtime) <= rank:
            continue
        try:
            hdr = fits.getheader(p, ext=1)
        except (OSError, IndexError):
            continue
        low = {str(hdr.get(f"TTYPE{i}", "")).lower() for i in range(1, hdr.get("TFIELDS", 0) + 1)}
        if sr in low and sd in low and mv in low:
            best = p; rank = (tier, mtime)
    if best is None:
        return None
    try:
        t = Table.read(_used(best, f"merged catalogue, per-star position scatter ({filt})"))
    except (OSError, ValueError):
        return None
    ra_std = np.asarray(t[sr], float); de_std = np.asarray(t[sd], float)
    m = np.asarray(t[mv], float)
    cosd = (float(np.cos(np.radians(np.nanmedian(t[sccol].dec.deg))))
            if sccol in t.colnames else 1.0)
    rms = np.hypot(ra_std * cosd, de_std) * 3.6e6 / np.sqrt(2.0)   # deg -> mas, PER-AXIS (match σ_pos)
    # a position scatter is only meaningful with several exposures; 1-2 detections give a
    # degenerate std (0 or near-0).  Require >=3 detections AND drop unphysically-tiny values
    # (< 0.1 mas, well below the real ~1 mas internal floor) so a degenerate tail can't drag the
    # binned median toward zero at the faint end.
    g = np.isfinite(rms) & np.isfinite(m) & (rms > 0.1)
    nmcol = f"nmatch_{filt.lower()}"
    if nmcol in t.colnames:
        g &= np.asarray(t[nmcol], float) >= 3
    return (m[g], rms[g]) if int(g.sum()) >= 50 else None


# peppar (Matt Hosek's WebbPSF PSF photometry/astrometry) products live under a DIFFERENT root than
# BASE for brick/cloudc (/blue), everything else on /orange -- mirrors fields.yaml.
_PEPPAR_ROOTS = {"brick": "/blue/adamginsburg/adamginsburg/jwst",
                 "cloudc": "/blue/adamginsburg/adamginsburg/jwst"}
_PEPPAR_DEFAULT_ROOT = "/orange/adamginsburg/jwst"


_PEPPAR_EXP_RE = re.compile(r"^jw\d{5}(\d{3})\d{3}_")     # jw<prog5><obs3><visit3>_...

# PEPPAR v3.0 (galacticcenter/peppar tag v3.0, cbe9907) was run on every gc-treasury observation on
# 2026-11-20/21 into <field>/peppar_v3/o<obs>/<FILT>/<DET>/extracted_catalogs/<exp>_<det>_cal_o<obs>_<FILT>_*.fits
# (FLEET_REPORT.md beside it).  The September run lives in <field>/peppar/o<obs>/<FILT>/<DET>/ with the field
# name in the file name instead.  The per-frame products carry the same columns, so the stages read either;
# v3 is preferred whenever it exists for the observation+filter (QA_PEPPAR_VERSION=sept forces the old run).
_PEPPAR_V3_DIRNAME = "peppar_v3"
_PEPPAR_DIRNAMES = ("peppar", _PEPPAR_V3_DIRNAME)
_PEPPAR_VERSION_ENV = "QA_PEPPAR_VERSION"
_PEPPAR_VERSION_CHOICES = ("v3", "v3.0", "sept")
_PEPPAR_VERSION_WARNED = set()


def _peppar_version_wanted():
    """'sept' when ``QA_PEPPAR_VERSION=sept`` asks for the September run, else 'v3'.  An unset value
    means v3; any other value also falls back to v3, so a typo ('september', 'v2') is reported once
    rather than silently reading a different run than the one the user asked for."""
    raw = os.environ.get(_PEPPAR_VERSION_ENV, "")
    val = raw.strip().lower()
    if val and val not in _PEPPAR_VERSION_CHOICES and val not in _PEPPAR_VERSION_WARNED:
        _PEPPAR_VERSION_WARNED.add(val)
        print(f"WARNING: {_PEPPAR_VERSION_ENV}={raw!r} is not one of "
              f"{', '.join(_PEPPAR_VERSION_CHOICES)}; reading the v3.0 run", file=sys.stderr)
    return "sept" if val == "sept" else "v3"
_FILT_TOKEN_RE = re.compile(r"^F\d{3}[WMN]2?$")        # F212N, F480M, F150W2, ...


def _peppar_glob(pdir, pattern, det="*"):
    """Per-frame peppar products matching ``pattern`` under ``pdir``, for either run layout: directly
    in the detector directory (September run) or one level down in ``extracted_catalogs/`` (v3.0)."""
    return sorted(glob.glob(f"{pdir}/{det}/{pattern}")
                  + glob.glob(f"{pdir}/{det}/extracted_catalogs/{pattern}"))


def _peppar_version(pdir):
    """'v3.0' for a ``peppar_v3`` directory, else 'sept' (the September run); None for no directory."""
    if not pdir:
        return None
    return "v3.0" if f"/{_PEPPAR_V3_DIRNAME}/" in f"{pdir}/" else "sept"


def _peppar_cal_for_cat(catpath):
    """The per-frame cal.fits that a peppar ``*_iter1_cat.fits`` was fit on, or None.  Cat lives at
    ``<field>/peppar/<FILT>/<DET>/<exp>_<det>_cal_<field>_iter1_cat.fits``; the cal sits at
    ``<field>/<FILT>/pipeline/<exp>_<det>_cal.fits``.

    On a SPLIT field the peppar catalogues stay under ``<field>/peppar`` while the frames move to
    ``<field>_o<obs>/<FILT>/pipeline`` (gc2211), so the sibling split tree is searched too -- the
    observation number is read off the exposure name, which carries it (``jw<prog><obs><visit>``).
    Without this every gc2211 peppar catalogue resolves to no cal image and stage 11 and the
    peppar half of stage 6 go blank (JWST-GC/data-qa#119)."""
    base = os.path.basename(catpath)
    m = re.match(r"(.+_cal)_.*_iter1_cat\.fits$", base)          # strip the _<field>_iter1_cat tail
    if not m:
        return None
    calname = m.group(1) + ".fits"
    # Walk up to the "peppar" directory so this works for BOTH layouts: flat
    # (<field>/peppar/<FILT>/<DET>/cat) and per-observation (<field>/peppar/o<obs>/<FILT>/<DET>/cat,
    # gc-treasury's disjoint tiles).  The field dir is peppar's parent either way; the extra o<obs>
    # level would otherwise make dirname-counting resolve field_dir to '.../peppar' and filt to the
    # obs token, so the cal lookup finds nothing and stage 11 / stage 6's peppar half go blank.
    peppar_dir = os.path.dirname(catpath)
    while peppar_dir and os.path.basename(peppar_dir) not in _PEPPAR_DIRNAMES:
        parent = os.path.dirname(peppar_dir)
        if parent == peppar_dir:        # reached the filesystem root with no "peppar" ancestor
            return None
        peppar_dir = parent
    if not peppar_dir:
        return None
    field_dir = os.path.dirname(peppar_dir)
    # <FILT> is the path component that names a filter: two dirs up in the September layout, three in
    # v3.0 (which adds extracted_catalogs/ below the detector directory)
    rel = os.path.relpath(os.path.dirname(catpath), peppar_dir).split(os.sep)
    filt = next((c for c in rel if _FILT_TOKEN_RE.match(c)),
                os.path.basename(os.path.dirname(os.path.dirname(catpath))))
    roots = [field_dir]
    mo = _PEPPAR_EXP_RE.match(base)
    if mo:
        split = f"{field_dir}_o{mo.group(1)}"
        if os.path.isdir(split):
            roots.insert(0, split)
    for root in roots:
        for cand in (f"{root}/{filt}/pipeline/{calname}",
                     f"{root}/images-merged/{calname}"):
            if os.path.isfile(cand):
                return cand
    return None


_PEPPAR_REG_ITERS = 3        # per-catalogue registration iterations (converges in ~2)
_PEPPAR_MIN_FIT = 12         # min repeated stars a catalogue needs for a 6-param affine fit


def _peppar_frame_std(pdir, pixscale, max_frames=12, nbright=2000, tol_mas=40.0, min_frames=3,
                      exclude=None):
    """Frame-to-frame position scatter from the per-frame peppar catalogues, for fields with no
    combined starlist (every current field): the standard deviation of each star's position across
    the exposures it appears in, AFTER registering every frame to a common astrometric frame.

    The exposures are dithered AND mosaicked, so a star sits at different detector pixels -- and
    appears on different chips -- in different frames; matching is done in SKY coordinates via each
    frame's cal WCS.  Those cal WCS carry each exposure's independent guide-star pointing solution,
    which scatters by a few mas between exposures; taking the raw sky-position std would therefore
    report the per-frame POINTING jitter (~2.5 mas), not the intrinsic across-exposure repeatability
    (issue #129).  So each per-frame(-detector) catalogue is first mapped onto the common frame by a
    per-catalogue linear (6-param affine) transform fitted to the repeated stars -- the same bulk
    offset/rotation/scale removal Jay Anderson's ``xym2mat`` does -- leaving only the intrinsic
    residual (~0.3-0.4 mas).  Detections within ``tol_mas`` are grouped; a group seen in >=
    ``min_frames`` distinct exposures yields one scatter point.  Returns (mag, framestd_mas) or None.
    Bounded (brightest ``nbright``/frame, ``max_frames`` exposures)."""
    from astropy.table import Table
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return None
    cats = _exclude_frames(_peppar_glob(pdir, "*_iter1_cat.fits"), exclude)
    # cap the number of exposures (by exposure token), not raw files: keep all detectors of the
    # chosen exposures so a star's chip-to-chip appearances are all available.
    exps = []
    for c in cats:
        mo = re.search(r"(jw\d+_\d+_\d+)_nrc", os.path.basename(c))
        if mo and mo.group(1) not in exps:
            exps.append(mo.group(1))
    keep_exps = set(exps[:max_frames])
    # cid = index of the source catalogue (one detector-exposure, one cal WCS) -> the registration
    # unit; fid = exposure index -> the unit the scatter is measured ACROSS.
    ra, dec, mag, fid, cid = [], [], [], [], []
    ci = 0
    for c in cats:
        mo = re.search(r"(jw\d+_\d+_\d+)_nrc", os.path.basename(c))
        if not mo or mo.group(1) not in keep_exps:
            continue
        cal = _peppar_cal_for_cat(c)
        if cal is None:
            continue
        try:
            t = Table.read(c)
            with fits.open(cal) as hd:
                w = WCS(hd["SCI"].header if "SCI" in hd else hd[1].header)
        except (OSError, ValueError, KeyError):
            continue
        if not {"x_fit", "y_fit", "m"} <= set(t.colnames):
            continue
        m = np.asarray(t["m"], float); x = np.asarray(t["x_fit"], float); y = np.asarray(t["y_fit"], float)
        ok = np.isfinite(m) & np.isfinite(x) & np.isfinite(y)
        idx = np.where(ok)[0]
        idx = idx[np.argsort(m[idx])][:nbright]                 # brightest per frame
        if idx.size < 20:
            continue
        r, d = w.all_pix2world(x[idx], y[idx], 0)               # peppar x/y are 0-based pixels
        ra.append(np.asarray(r, float)); dec.append(np.asarray(d, float))
        mag.append(m[idx]); fid.append(np.full(idx.size, exps.index(mo.group(1))))
        cid.append(np.full(idx.size, ci)); ci += 1
    if ci < min_frames:
        return None
    ra = np.concatenate(ra); dec = np.concatenate(dec)
    mag = np.concatenate(mag); fid = np.concatenate(fid).astype(int); cid = np.concatenate(cid).astype(int)
    good = np.isfinite(ra) & np.isfinite(dec)
    ra, dec, mag, fid, cid = ra[good], dec[good], mag[good], fid[good], cid[good]
    if ra.size < 50:
        return None
    # local tangent plane about the field centre, in mas (registration + scatter are linear here)
    ra0 = float(np.median(ra)); dec0 = float(np.median(dec))
    cosd = np.cos(np.radians(dec0))
    xi = (ra - ra0) * cosd * 3.6e6; eta = (dec - dec0) * 3.6e6
    # group detections by sky position (single-link within tol_mas on the unit sphere)
    xyz = SkyCoord(ra * u.deg, dec * u.deg).cartesian.xyz.value.T
    chord = 2.0 * np.sin(np.radians(tol_mas / 3.6e6) / 2.0)     # tol in mas -> deg is /3.6e6
    tree = cKDTree(xyz)
    grp = np.full(ra.size, -1, int)
    gid = 0
    for i in range(ra.size):
        if grp[i] >= 0:
            continue
        members = [j for j in tree.query_ball_point(xyz[i], chord) if grp[j] < 0]
        for j in members:
            grp[j] = gid
        gid += 1
    # Register each catalogue onto the running group means (xym2mat-style).  Iterate: recompute each
    # group's mean, then per catalogue fit (xi, eta) -> (group-mean xi, eta), constrained by its stars
    # that repeat (a group of >= 2 detections).  Affine when it has enough repeated stars, else a bulk
    # offset, so a sparse detector is still de-pointed without an unstable 6-param fit.
    ncat = int(cid.max()) + 1
    for _ in range(_PEPPAR_REG_ITERS):
        sx = np.zeros(gid); sy = np.zeros(gid); n = np.zeros(gid)
        np.add.at(sx, grp, xi); np.add.at(sy, grp, eta); np.add.at(n, grp, 1.0)
        gmx = sx / np.maximum(n, 1); gmy = sy / np.maximum(n, 1)
        multi = n >= 2                                          # groups that constrain a transform
        for k in range(ncat):
            mk = np.where(cid == k)[0]
            f = mk[multi[grp[mk]]]
            if f.size >= _PEPPAR_MIN_FIT:                       # affine (offset + rotation + scale)
                A = np.column_stack([xi[f], eta[f], np.ones(f.size)])
                cx, _, _, _ = np.linalg.lstsq(A, gmx[grp[f]], rcond=None)
                cy, _, _, _ = np.linalg.lstsq(A, gmy[grp[f]], rcond=None)
                Ak = np.column_stack([xi[mk], eta[mk], np.ones(mk.size)])
                xi[mk] = Ak @ cx; eta[mk] = Ak @ cy
            elif f.size >= 3:                                   # too sparse for affine -> offset only
                xi[mk] -= (xi[f] - gmx[grp[f]]).mean()
                eta[mk] -= (eta[f] - gmy[grp[f]]).mean()
    # per-group residual scatter across DISTINCT exposures (the achieved repeatability)
    mags_out, std_out = [], []
    for g in range(gid):
        mj = np.where(grp == g)[0]
        if np.unique(fid[mj]).size < min_frames:
            continue
        prec = float(np.hypot(np.std(xi[mj]), np.std(eta[mj])) / np.sqrt(2.0))   # per-axis
        if prec > 0:
            mags_out.append(float(np.median(mag[mj]))); std_out.append(prec)
    if len(std_out) < 50:
        return None
    return np.array(mags_out), np.array(std_out)


def _exclude_frames(cats, exclude):
    """Drop per-frame catalogues whose exposure token (``jw…_<vgroup>_<exp>``) is in ``exclude``."""
    if not exclude:
        return cats
    def _tok(c):
        mo = re.search(r"(jw\d+_\d+_\d+)_nrc", os.path.basename(c))
        return mo.group(1) if mo else None
    return [c for c in cats if _tok(c) not in exclude]


def _peppar_dir(o: Observation, filt):
    """The peppar directory for this obs+filter, or None.  Two layouts are supported:
      * per-observation  ``<field>/peppar/o<obs>/<FILT>/``  -- the pipeline writes gc-treasury's
        disjoint tiles here so each obs keeps its own frames (no shared combo across unrelated sky);
      * flat             ``<field>/peppar/<FILT>/``         -- a shared filter dir holding several
        observations' frames (gc2211 o023 beside o046; cloud E/F o002 beside o005).
    PEPPAR v3.0 (``<field>/peppar_v3/o<obs>/<FILT>/``, per-frame products under
    ``<DET>/extracted_catalogs/``) is preferred when it has per-frame catalogues for this obs and
    filter; ``QA_PEPPAR_VERSION=sept`` skips it.  A partial v3 run (some detectors only) therefore
    replaces a complete September run for that obs/filter, not a mix of the two.
    The per-observation path is checked first, the flat path is the fallback.  Below the returned dir
    the September layout is ``<DET>/<exp>_<det>_cal_..._iter1_cat.fits`` and v3 adds one level,
    ``<DET>/extracted_catalogs/``; callers glob through ``_peppar_glob``, which takes either.  The
    flat layout still needs the by-filename obs scoping it always had."""
    if not filt:
        return None
    field_root = f"{_PEPPAR_ROOTS.get(o.field, _PEPPAR_DEFAULT_ROOT)}/{o.field}"
    if _peppar_version_wanted() != "sept":
        v3 = f"{field_root}/{_PEPPAR_V3_DIRNAME}/o{o.obs}/{filt}"
        if _peppar_glob(v3, "*_iter1_cat.fits"):        # a v3 run with per-frame catalogues
            return v3
    root = f"{field_root}/peppar"
    perobs = f"{root}/o{o.obs}/{filt}"
    if os.path.isdir(perobs):
        return perobs
    flat = f"{root}/{filt}"
    return flat if os.path.isdir(flat) else None


def _peppar_precision(o: Observation, filt, max_frames=48, exclude=None):
    """Independent peppar astrometric-precision series vs instrumental magnitude, as a dict with the
    two quantities peppar carries (either key may be absent, whichever products exist):
      ``frame_std`` : (mag, prec_mas) -- the combined starlist's ACROSS-FRAME position scatter
                      (``x_wcs_std``/``y_wcs_std``, arcsec->mas): the **frame-to-frame standard
                      deviation**, i.e. the achieved repeatability.
      ``formal``    : (mag, prec_mas) -- the per-frame FORMAL PSF-fit position error
                      (``x_err``/``y_err``, px->mas): the predicted, noise-limited precision.
    Peppar mags are instrumental (no Vega zero-point).  None if no peppar products for this
    obs's field/filter."""
    from astropy.table import Table
    if not filt:
        return None
    pdir = _peppar_dir(o, filt)
    if pdir is None:
        return None
    pixscale = 63.0 if filt.upper() in _LW_PREF else 31.0        # NIRCam LW / SW mas per pixel

    def _pool(paths, mcol, xcol, ycol, scale):
        rows = []
        for p in paths:
            try:
                t = Table.read(p)
            except (OSError, ValueError):
                continue
            if all(k in t.colnames for k in (mcol, xcol, ycol)):
                prec = np.hypot(np.asarray(t[xcol], float), np.asarray(t[ycol], float)) * scale / np.sqrt(2.0)
                rows.append((np.asarray(t[mcol], float), prec))
        if not rows:
            return None
        m = np.concatenate([r[0] for r in rows]); pr = np.concatenate([r[1] for r in rows])
        g = np.isfinite(m) & np.isfinite(pr) & (pr > 0)
        return (m[g], pr[g]) if int(g.sum()) >= 50 else None

    out = {}
    # A combined starlist bakes in ALL exposures, so it cannot honour ``exclude``; when excluding,
    # skip it and take the per-frame computed scatter (which can drop the bad frames) instead.
    combos = [] if exclude else glob.glob(f"{pdir}/combo_starlist_{filt}_*.fits")
    if combos:
        # x_wcs/y_wcs are tangent-plane offsets in ARCSEC, not degrees: x_wcs spans 70.5" over a
        # 2227 px detector = 0.0317"/px = the SW pixel scale, so x_wcs_std is arcsec and the factor
        # to mas is 1e3 (a median x_wcs_std of 0.004" -> 4.0 mas, matching xe's 0.074 px -> 2.3 mas).
        fs = _pool(combos, "m", "x_wcs_std", "y_wcs_std", 1.0e3)    # arcsec -> mas
        if fs is not None:
            out["frame_std"] = fs
    if "frame_std" not in out:
        # no combined starlist (e.g. cloud E/F): COMPUTE the frame-to-frame scatter from the
        # per-frame catalogues by cross-matching each star across the dithered exposures.
        cf = _peppar_frame_std(pdir, pixscale, exclude=exclude)
        if cf is not None:
            out["frame_std"] = cf
    cats = _exclude_frames(_peppar_glob(pdir, "*_iter1_cat.fits"), exclude)[:max_frames]
    fm = _pool(cats, "m", "x_err", "y_err", pixscale)              # px -> mas
    if fm is not None:
        out["formal"] = fm
    return out or None


def _stage6_figure(o: Observation, sw, lw, exclude=None, png_suffix=""):
    """Astrometric precision vs Vega magnitude, one set of curves per channel (SW / LW):
      - solid  formal sigma_fit -- the PSF fitter's formal 1-sigma position error per detection.
               A formal error bar carries no systematic, so its ~0.06 mas bright-end floor is
               the noise-limited fit uncertainty.  Achieved precision is the rms(jwst) floor below.
      - dotted rms(jwst) internal -- the EMPIRICAL scatter of a star's position across exposures
               (merged std_ra/std_dec).  This is the achieved repeatability (a sub-mas floor, well
               above the formal sigma); the headline `floor_mas` is this number when available,
               else the formal floor (floor_is_empirical flag).
      - dashed rms(offset-VIRAC) -- external scatter against the reference frame (VIRAC floor incl.)
    The faint-end rise of all three tracks S/N.  A parallel lower panel histograms the source counts
    per Vega-mag bin (the sample behind each curve point)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = dict(stage=6, sw=sw, lw=lw)
    if exclude:
        metrics["excluded_exposures"] = sorted(e.split("_")[-1] for e in exclude)
    # LEFT column: two stacked panels sharing the magnitude axis -- the jicama precision curve on top
    # (a) and a parallel source-count histogram (sources per Vega-mag bin) below (ah), so the number
    # of stars behind each curve point -- and where the sample runs out at the faint end -- is visible.
    # RIGHT column: the same precision-vs-magnitude from the INDEPENDENT peppar catalogues (a2).
    fig = plt.figure(figsize=(11.2, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.0, 1.0], width_ratios=[1.0, 1.0],
                          hspace=0.08, wspace=0.28)
    a = fig.add_subplot(gs[0, 0])
    ah = fig.add_subplot(gs[1, 0], sharex=a)
    a2 = fig.add_subplot(gs[0, 1])                    # peppar curves (top-right)
    a2h = fig.add_subplot(gs[1, 1], sharex=a2)        # peppar source-count histogram (bottom-right)
    hist_series = []                 # (mag_used, colour, filt) for the count histogram below
    any_data = False
    all_vega = True
    for filt, color in [(sw, "#3366cc"), (lw, "#cc3311")]:
        if not filt:
            continue
        pooled = _pooled_daophot(o, filt, exclude=exclude)
        if pooled is None:
            continue
        _sc, sig_ra, sig_de, mag, _flux = pooled
        # Vega-calibrate the instrumental mag (vega = instr + ZP) via the merged catalog; fall
        # back to instrumental if there is no Vega catalog for this filter.
        zp = _vega_zeropoint(o, filt, _sc, mag)
        if zp is not None:
            mag = mag + zp
            metrics[f"vega_zp_{filt.lower()}"] = float(zp)
        else:
            all_vega = False
        sig = np.hypot(sig_ra, sig_de) / np.sqrt(2.0)     # per-axis-equivalent astrometric error
        # Drop failed fits: a formal sigma of hundreds-to-thousands of mas is a diverged PSF
        # fit on a noise peak, not astrometry -- keeping it compresses the informative regime.
        ok = sig < 500.0
        med, lo, hi, ctr = _binned_stat(mag[ok], sig[ok])
        if med is None:
            continue
        any_data = True
        lbl = f"{filt}  (n={int(ok.sum())}" + ("" if zp is not None else ", instr") + ")"
        # Linestyle convention matched across the jicama and peppar panels (Matt, #177): DASHED =
        # formal σ_fit (jicama here, peppar per-frame formal), SOLID = achieved repeatability
        # (jicama rms(jwst) internal, peppar frame-to-frame σ), DOTTED = jicama rms(offset−VIRAC).
        a.plot(ctr, med, "--", color=color, lw=1.7,
               label=lbl + r"  formal $\sigma_{\rm fit}$")
        a.fill_between(ctr, lo, hi, color=color, alpha=0.20)
        # This dashed curve is the fitter's FORMAL 1-sigma position error, per detection -- it has no
        # systematic in it by construction, so it is NOT the achieved astrometric precision (that is
        # the empirical rms(jwst) solid curve below, ~20x larger).  Record it under an explicit key
        # and make the headline `floor_mas` the EMPIRICAL floor (set in the rms(jwst) block), so a
        # reader of the metric gets the achieved precision (issue #1 review).  The fit error is
        # kept separately as `formal_sigma_floor_mas_<filt>`.
        metrics[f"formal_sigma_floor_mas_{filt.lower()}"] = float(np.nanmin(med))
        metrics[f"floor_mas_{filt.lower()}"] = float(np.nanmin(med))   # provisional; empirical overrides
        metrics[f"floor_is_empirical_{filt.lower()}"] = False
        metrics[f"nstars_{filt.lower()}"] = int(ok.sum())
        hist_series.append((mag[ok], color, filt))    # same sample as the curve, for the count panel
        # rms(offset): the EXTERNAL scatter vs VIRAC (includes the VIRAC error floor), dotted, same
        # colour -- shown alongside sigma_pos so "how precisely measured" vs "how well it agrees
        # with the external frame" are both visible.  (jicama-only; no peppar analogue.)
        import astropy.units as u
        ref = _viraccache_path(o) or _refcat_path(o)
        ep = _obs_epoch(o, _mosaic_path(o, filt))
        ref_sc, _ = (aa.load_reference(_used(ref, "VIRAC2/Gaia reference catalogue"), ep)
                     if (ref and ep) else (None, None))
        if ref_sc is not None:
            idx, sep, _ = ref_sc.match_to_catalog_sky(_sc)      # anchor on sparse VIRAC
            keep = (sep < 0.15 * u.arcsec).nonzero()[0]
            if keep.size >= 50:
                cosd = float(np.cos(np.radians(np.median(_sc[idx[keep]].dec.deg))))
                dra = (_sc[idx[keep]].ra - ref_sc[keep].ra).to(u.mas).value * cosd
                dde = (_sc[idx[keep]].dec - ref_sc[keep].dec).to(u.mas).value
                # PER-AXIS to match sigma_pos (which is hypot(sig_ra,sig_de)/sqrt2): the radial
                # residual hypot(dra',dde') is divided by sqrt(2) so all three curves share one
                # per-axis convention on the same axis.
                resid = np.hypot(dra - np.median(dra), dde - np.median(dde)) / np.sqrt(2.0)
                rms, rctr = _binned_rms(mag[idx[keep]], resid)
                if rms is not None:
                    a.plot(rctr, rms, ":", color=color, lw=1.5, alpha=0.9,
                           label=f"{filt}  rms(offset−VIRAC)")
                    metrics[f"rms_offset_floor_mas_{filt.lower()}"] = float(np.nanmin(rms))
        # rms(jwst): the INTERNAL per-star position scatter across exposures (merged-catalog
        # std_ra/std_dec, deg -> mas), median vs mag -- the empirical JWST repeatability, distinct
        # from the formal sigma_pos and from the external rms(offset-VIRAC).  SKIPPED in the
        # exposure-excluded recompute: the merged std bakes in ALL exposures and cannot be re-derived
        # here without re-matching, so the peppar frame-to-frame σ carries the achieved-repeatability
        # story in the clean figure instead.
        jr = None if exclude else _internal_pos_rms(o, filt)
        if jr is not None:
            jmag_v, jrms = jr
            med_j, _, _, ctr_j = _binned_stat(jmag_v, jrms)
            if med_j is not None:
                a.plot(ctr_j, med_j, "-", color=color, lw=2.2, alpha=0.95,
                       label=f"{filt}  rms(jwst) internal — achieved repeatability")
                metrics[f"rms_jwst_floor_mas_{filt.lower()}"] = float(np.nanmin(med_j))
                # the ACHIEVED precision: promote the empirical floor to the headline metric.
                metrics[f"floor_mas_{filt.lower()}"] = float(np.nanmin(med_j))
                metrics[f"floor_is_empirical_{filt.lower()}"] = True
    metrics["mag_kind"] = "vega" if all_vega else "mixed"
    if not any_data:
        plt.close(fig)          # close the empty curve fig before the red-flag builds its own
        reason = "no per-exposure DAOPHOT catalogs on disk for this obs/filter"
        png = _note_figure(o, "stage6" + png_suffix, "ASTROMETRIC-ERROR CURVE UNAVAILABLE",
                               f"Cannot build the precision-vs-magnitude curve: {reason}.")
        metrics.update(available=False, na_reason=reason, passed=None)
        return png, metrics
    a.set_yscale("log")
    a.set_ylim(0.03, 300.0)          # 0.03-300 mas: floor through S/N rise incl. faint rms(offset)
    xlbl = ("Vega magnitude" if all_vega else
            "magnitude  (Vega where calibrated, else instrumental)")
    a.set_ylabel("astrometric error (mas)")
    a.legend(fontsize=9, loc="upper left")
    a.grid(alpha=0.25, which="both")
    a.set_title(f"{o.target} {o.obsid} — jicama astrometric precision", fontsize=10)
    # LEFT-BOTTOM panel: number of sources per Vega-mag bin (same 0.5-mag binning as the curve, same
    # sample), one step histogram per channel.  Shows how many stars each curve point rests on and
    # where the sample dies out at the faint end.
    allmag = np.concatenate([m[np.isfinite(m)] for m, _c, _f in hist_series]) if hist_series else np.array([])
    if allmag.size:
        bins = np.arange(np.floor(allmag.min()), np.ceil(allmag.max()) + 0.5, 0.5)
        mids = 0.5 * (bins[:-1] + bins[1:])
        for m, color, filt in hist_series:
            cnt, _ = np.histogram(m[np.isfinite(m)], bins=bins)
            ah.step(mids, cnt, where="mid", color=color, lw=1.6)
            if cnt.max() > 0:
                metrics[f"lf_peak_mag_{filt.lower()}"] = float(mids[int(np.argmax(cnt))])
        ah.set_yscale("log")
        ah.set_ylabel("sources / 0.5 mag")
        ah.grid(alpha=0.25, which="both")
    ah.set_xlabel(xlbl)

    # RIGHT column: the same precision-vs-magnitude from the INDEPENDENT peppar (Hosek WebbPSF)
    # catalogues -- a cross-check that does not share jicama's detection/fit choices.  Two curves per
    # channel: the per-frame FORMAL PSF-fit error (dashed, predicted precision) and the combined
    # starlist's FRAME-TO-FRAME standard deviation (solid, achieved repeatability -- the analogue of
    # the jicama rms(jwst) curve).  Peppar mags are instrumental (no Vega ZP).  A parallel
    # source-count histogram (bottom-right) mirrors the jicama one.
    pep_any = False
    pep_kinds = set()
    pep_vers = set()                 # peppar run(s) read: 'v3.0' and/or 'sept'
    pep_hist = []                    # (mag, colour, filt) behind the primary (frame_std) curve
    for filt, color in [(sw, "#3366cc"), (lw, "#cc3311")]:
        if not filt:
            continue
        pp = _peppar_precision(o, filt, exclude=exclude)
        if not pp:
            continue
        pep_vers.add(_peppar_version(_peppar_dir(o, filt)))
        fl = filt.lower()
        fs = pp.get("frame_std")
        hist_mag = None                          # the sample to histogram for this channel
        if fs is not None:
            fmag, fprec = fs
            ok = fprec < 500.0
            med, lo, hi, ctr = _binned_stat(fmag[ok], fprec[ok])
            if med is not None:
                pep_any = True; pep_kinds.add("frame-to-frame σ")
                a2.plot(ctr, med, "-", color=color, lw=1.9,
                        label=f"{filt} frame-to-frame σ (n={int(ok.sum())})")
                a2.fill_between(ctr, lo, hi, color=color, alpha=0.20)
                metrics[f"peppar_framestd_floor_mas_{fl}"] = float(np.nanmin(med))
                metrics[f"peppar_floor_mas_{fl}"] = float(np.nanmin(med))   # headline = achieved
                hist_mag = fmag[ok]
        fm = pp.get("formal")
        if fm is not None:
            gmag, gprec = fm
            ok = gprec < 500.0
            med, lo, hi, ctr = _binned_stat(gmag[ok], gprec[ok])
            if med is not None:
                pep_any = True; pep_kinds.add("per-frame formal σ_fit")
                a2.plot(ctr, med, "--", color=color, lw=1.4, alpha=0.9,
                        label=f"{filt} per-frame formal σ_fit")
                metrics[f"peppar_formal_floor_mas_{fl}"] = float(np.nanmin(med))
                metrics.setdefault(f"peppar_floor_mas_{fl}", float(np.nanmin(med)))
                hist_mag = gmag[ok]              # full per-frame detection sample (mirrors jicama)
        if hist_mag is not None:
            pep_hist.append((hist_mag, color, filt))
    if pep_any:
        a2.set_yscale("log"); a2.set_ylim(0.03, 300.0)
        a2.set_ylabel("astrometric precision (mas)")
        a2.legend(fontsize=8.5, loc="upper left"); a2.grid(alpha=0.25, which="both")
        a2.set_title("peppar" + (" v3.0" if pep_vers == {"v3.0"} else "") + " (independent) — "
                     + " + ".join(sorted(pep_kinds)), fontsize=9.5)
        metrics["peppar_kind"] = ", ".join(sorted(pep_kinds))
        metrics["peppar_version"] = "v3.0" if pep_vers == {"v3.0"} else ("sept" if pep_vers == {"sept"} else "mixed")
        # BOTTOM-RIGHT: peppar source counts per instrumental-mag bin, mirroring the jicama panel.
        pallmag = (np.concatenate([m[np.isfinite(m)] for m, _c, _f in pep_hist])
                   if pep_hist else np.array([]))
        if pallmag.size:
            pbins = np.arange(np.floor(pallmag.min()), np.ceil(pallmag.max()) + 0.5, 0.5)
            pmids = 0.5 * (pbins[:-1] + pbins[1:])
            for m, color, filt in pep_hist:
                cnt, _ = np.histogram(m[np.isfinite(m)], bins=pbins)
                a2h.step(pmids, cnt, where="mid", color=color, lw=1.6)
                if cnt.max() > 0:
                    metrics[f"peppar_lf_peak_mag_{filt.lower()}"] = float(pmids[int(np.argmax(cnt))])
            a2h.set_yscale("log"); a2h.set_ylabel("sources / 0.5 mag")
            a2h.grid(alpha=0.25, which="both")
        a2h.set_xlabel("instrumental magnitude (peppar; no ZP)")
    else:
        a2.text(0.5, 0.5, "no peppar catalogues\nfor this obs/filter", ha="center", va="center",
                fontsize=10, style="italic", transform=a2.transAxes)
        a2.set_xticks([]); a2.set_yticks([])
        a2h.set_xticks([]); a2h.set_yticks([])
    if exclude:
        fig.suptitle(f"Stage 6 recomputed — EXCLUDING {len(exclude)} bad-PSF exposure(s) "
                     f"({', '.join(metrics['excluded_exposures'])}); rms(jwst) omitted",
                     fontsize=11, y=1.0)
    metrics["passed"] = True
    return _save(fig, f"{o.obsid}_stage6{png_suffix}.png"), metrics


def stage6_astrom_error(o: Observation, sw, lw):
    """Stage 6 = the astrometric-precision figure.  When stage 11 has flagged bad-PSF (streaked)
    exposures for this obs, ALSO build a SECOND, separate figure recomputed with those exposures
    excluded, so the reader sees how much the flagged exposures cost the precision.  The clean figure
    is returned in ``metrics['clean_png']`` and posted under its own marker by ``main``."""
    png, metrics = _stage6_figure(o, sw, lw)
    if metrics.get("red_flag"):
        return png, metrics
    bad = set()
    for f in (sw, lw):
        if f:
            bad |= _streaked_exposures(o, f)
    if bad:
        cpng, cm = _stage6_figure(o, sw, lw, exclude=bad, png_suffix="clean")
        if not cm.get("red_flag"):
            metrics["clean_png"] = cpng
            metrics["excluded_exposures"] = cm.get("excluded_exposures")
            # carry the clean floors for the caption / metrics JSON
            for k, v in cm.items():
                if k.endswith("_floor_mas") or k.startswith(("floor_mas_", "peppar_framestd_floor",
                                                             "peppar_formal_floor", "rms_offset_floor",
                                                             "formal_sigma_floor")):
                    metrics[f"clean_{k}"] = v
    return png, metrics


# --------------------------------------------------------------------------- STAGE 11
# A streaked/broadened PSF (e.g. arches jw02045-o001 exposure 4, "tracking failed for a second")
# shows two ways in the peppar products: the per-frame PSF-fit quality-of-fit (qfit) jumps for that
# exposure's bright stars (the empirical PSF no longer fits), and the effective PSF built from that
# exposure's own stars is visibly fatter/washed-out.  Stage 11 shows BOTH, from OUR data (peppar
# per-frame catalogues + the cal images) -- no JWST1PASS run required.
_EPSF_HALF = 11                      # ePSF stamp half-size (px) -> 23x23
_EPSF_NBRIGHT = 40                   # max stars stacked per exposure (brightest isolated first)
_EPSF_THRESH_SIGMA = 30.0            # DAOStarFinder detection threshold for the stack
_EPSF_ISO_PX = 25                    # isolation radius (px): drop a star with any neighbour within
_EPSF_QFIT_STREAK_FACTOR = 2.0       # exposure qfit > this x the median-of-exposures = streak flag
_EPSF_LOG_VMIN = 0.003               # log-stretch floor (fraction of the peak) for the ePSF stamps
_EPSF_DET_MAXEXP = 4                  # exposures stacked per detector for the per-detector ePSF overview
# NIRCam detector display order for the per-detector ePSF overview (SW module A, SW module B, LW).
_NRC_DET_ORDER = ["NRCA1", "NRCA2", "NRCA3", "NRCA4", "NRCB1", "NRCB2", "NRCB3", "NRCB4",
                  "NRCALONG", "NRCBLONG"]


def _exposure_qfit(o: Observation, filt):
    """Median PSF-fit quality-of-fit of the bright stars in each exposure, pooled over detectors, from
    the peppar per-frame catalogues.  A streaked/broadened exposure fits the empirical PSF far worse,
    so its qfit spikes above the run's baseline.  Returns {exposure_token: (median_qfit, n_bright)}
    or {} if no peppar catalogues."""
    from astropy.table import Table
    pdir = _peppar_dir(o, filt)
    if pdir is None:
        return {}
    # SCOPE to this observation: a peppar filter dir can hold the frames of several observations
    # (gc2211 o023 sits beside o046/o049; cloudef o002 beside o005), so filter the exposure token to
    # this obs -- an unscoped glob would grid a DIFFERENT obs's exposures under this one's issue.
    pref = f"jw{int(o.program):05d}{o.obs}"
    per_exp = {}
    for c in _peppar_glob(pdir, "*_iter1_cat.fits"):
        if not os.path.basename(c).startswith(pref):
            continue
        mo = re.search(r"(jw\d+_\d+_\d+)_nrc", os.path.basename(c))
        if not mo:
            continue
        try:
            t = Table.read(_used(c, f"peppar per-frame catalogue ({filt})"))
        except (OSError, ValueError):
            continue
        if not {"m", "qfit"} <= set(t.colnames):
            continue
        m = np.asarray(t["m"], float); q = np.asarray(t["qfit"], float)
        g = np.isfinite(m) & np.isfinite(q)
        if g.sum() < 50:
            continue
        bright = g & (m < np.nanpercentile(m[g], 20))     # brightest 20% -- cleanest fit regime
        per_exp.setdefault(mo.group(1), []).append(q[bright])
    out = {}
    for exp, arrs in per_exp.items():
        qq = np.concatenate(arrs)
        qq = qq[np.isfinite(qq)]
        if qq.size >= 30:
            out[exp] = (float(np.median(qq)), int(qq.size))
    return out


def _streaked_exposures(o: Observation, filt):
    """The set of exposure tokens (``jw…_<vgroup>_<exp>``) stage 11 flags as bad-PSF for this
    obs/filter: qfit above ``_EPSF_QFIT_STREAK_FACTOR`` x the median qfit across the run's exposures.
    Empty set when there is no peppar data or nothing is flagged."""
    qf = _exposure_qfit(o, filt)
    if not qf:
        return set()
    base = float(np.median([v[0] for v in qf.values()]))
    thr = _EPSF_QFIT_STREAK_FACTOR * base
    return {tok for tok, (q, _n) in qf.items() if q > thr}


def _daophot_key_for_token(token):
    """Map a peppar exposure token ``jw<prog><obs><visit>_<vgroup>_<exp>`` to the substring the
    per-exposure DAOPHOT catalogues carry for that same exposure, ``vgroup<vgroup>_exp<exp>``."""
    parts = token.split("_")
    return f"vgroup{parts[-2]}_exp{parts[-1]}" if len(parts) >= 3 else token


_DQ_SATURATED = 2                    # JWST DQ SATURATED flag (bit 1)


def _effective_psf(cal_path, half=_EPSF_HALF, nbright=_EPSF_NBRIGHT, thresh_sigma=_EPSF_THRESH_SIGMA):
    """The effective PSF of one exposure/detector: the MEAN of the peak-normalised cutouts of its
    bright, isolated, UNSATURATED stars, detected directly on the cal image (independent of any fit).
    A streaked exposure yields a stretched/washed-out stamp.  Saturated stars are excluded (their
    flat-topped cores hide the trail and are the brightest, so they would otherwise dominate); the
    mean (not median) keeps the asymmetric trail a streak leaves.  Returns (stamp, n_stars) or
    (None, n_found)."""
    from astropy.io import fits
    from astropy.stats import sigma_clipped_stats
    try:
        from photutils.detection import DAOStarFinder
        from scipy.spatial import cKDTree
    except ImportError:
        return None, 0
    try:
        with fits.open(cal_path) as hd:
            img = np.asarray((hd["SCI"] if "SCI" in hd else hd[1]).data, float)
            dq = np.asarray(hd["DQ"].data, int) if "DQ" in hd else np.zeros(img.shape, int)
    except (OSError, ValueError, KeyError):
        return None, 0
    fin = np.isfinite(img)
    if fin.sum() < 1000:
        return None, 0
    _mean, med, std = sigma_clipped_stats(img[fin], sigma=3.0)
    tb = DAOStarFinder(fwhm=2.5, threshold=thresh_sigma * std)(img - med)
    if tb is None or len(tb) < 20:
        return None, 0
    x = np.asarray(tb["xcentroid"]); y = np.asarray(tb["ycentroid"]); flux = np.asarray(tb["flux"])
    xy = np.column_stack([x, y])
    d, _ = cKDTree(xy).query(xy, k=2)
    iso = d[:, 1] > _EPSF_ISO_PX                         # isolated: no neighbour inside the stamp
    stamps = []
    for i in np.where(iso)[0][np.argsort(-flux[np.where(iso)[0]])]:   # brightest isolated first
        xi, yi = int(round(x[i])), int(round(y[i]))
        if xi - half < 0 or yi - half < 0 or xi + half + 1 > img.shape[1] or yi + half + 1 > img.shape[0]:
            continue
        if (dq[yi - 2:yi + 3, xi - 2:xi + 3] & _DQ_SATURATED).any():  # drop saturated cores
            continue
        c = (img - med)[yi - half:yi + half + 1, xi - half:xi + half + 1]
        if not (np.isfinite(c).all() and c.max() > 0):
            continue
        # peak must sit at the stamp centre: a cosmic ray in the corner would otherwise contribute a
        # full-amplitude off-centre pixel to the peak-normalised mean (the median used to absorb it).
        py, px = np.unravel_index(int(np.argmax(c)), c.shape)
        if abs(py - half) > 1 or abs(px - half) > 1:
            continue
        stamps.append(c / c.max())
        if len(stamps) >= nbright:
            break
    if len(stamps) < 10:
        return None, len(stamps)
    return np.mean(stamps, axis=0), len(stamps)


def _epsf_rms_radius(stamp):
    """Flux-weighted rms radius (px) of an ePSF stamp -- a size/breadth measure that separates a
    broadened (streaked) exposure from the sharp ones even when the axis ratio does not."""
    s = np.clip(np.asarray(stamp, float), 0, None)
    tot = s.sum()
    if tot <= 0:
        return None
    yy, xx = np.mgrid[0:s.shape[0], 0:s.shape[1]]
    cx = (xx * s).sum() / tot; cy = (yy * s).sum() / tot
    return float(np.sqrt((((xx - cx) ** 2 + (yy - cy) ** 2) * s).sum() / tot))


def _detector_epsf(o: Observation, filt, det, max_exp=_EPSF_DET_MAXEXP):
    """Effective PSF of one DETECTOR: the mean of that chip's per-exposure ePSFs (each itself the mean
    of the exposure's bright, isolated, unsaturated stars) over up to ``max_exp`` of its exposures.  A
    per-detector version of the per-exposure stamp, so an ePSF defect confined to one chip is visible
    even when the representative detector looks fine.  Returns (stamp, n_exposures_used, n_stars) or
    (None, 0, 0)."""
    pdir = _peppar_dir(o, filt)
    if pdir is None:
        return None, 0, 0
    pref = f"jw{int(o.program):05d}{o.obs}"          # scope to THIS obs (see _exposure_qfit)
    exps = []; cat_of = {}
    for c in sorted(_peppar_glob(pdir, "*_iter1_cat.fits", det)):
        if not os.path.basename(c).startswith(pref):
            continue
        mo = re.search(r"(jw\d+_\d+_\d+)_nrc", os.path.basename(c))
        if mo and mo.group(1) not in exps:
            exps.append(mo.group(1)); cat_of[mo.group(1)] = c
    stamps = []; nst = 0
    for exp in exps[:max_exp]:
        cal = _peppar_cal_for_cat(cat_of[exp])
        e, ns = (_effective_psf(cal) if cal else (None, 0))
        if e is not None:
            stamps.append(e); nst += int(ns)
    if not stamps:
        return None, 0, 0
    return np.mean(stamps, axis=0), len(stamps), nst


def stage11_effective_psf(o: Observation, sw, lw):
    """Effective PSF per exposure, to catch a streaked/broadened PSF (e.g. a momentary tracking
    failure).  For each exposure of a representative detector the empirical PSF is built by stacking
    its bright isolated stars (from the cal image), shown as a stamp; the exposure's peppar
    quality-of-fit -- which spikes when the PSF no longer fits -- labels each stamp and flags the bad
    exposures.  Independent of JWST1PASS (uses our peppar catalogues + cal images)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = dict(stage=11, sw=sw, lw=lw)
    filt = next((f for f in (sw, lw) if f and _peppar_dir(o, f)), None)
    if filt is None:
        reason = "no peppar per-frame catalogues on disk for this obs/filter"
        png = _note_figure(o, "stage11", "EFFECTIVE-PSF CHECK UNAVAILABLE",
                               f"Cannot build the per-exposure effective PSF: {reason}.")
        metrics.update(available=False, na_reason=reason, passed=None)
        return png, metrics
    metrics["filter"] = filt
    metrics["peppar_version"] = _peppar_version(_peppar_dir(o, filt))
    qf = _exposure_qfit(o, filt)          # {exp_token: (median_qfit, n)} pooled over detectors
    # a representative detector to show the ePSF stamps for (NRCA1 if present, else the first)
    pdir = _peppar_dir(o, filt)
    dets = sorted(os.path.basename(d) for d in glob.glob(f"{pdir}/NRC*"))
    det = "NRCA1" if "NRCA1" in dets else (dets[0] if dets else None)
    pref = f"jw{int(o.program):05d}{o.obs}"          # scope to THIS obs (see _exposure_qfit)
    cats = (sorted(c for c in _peppar_glob(pdir, "*_iter1_cat.fits", det)
                   if os.path.basename(c).startswith(pref)) if det else [])
    exps = []; cat_of = {}
    for c in cats:
        mo = re.search(r"(jw\d+_\d+_\d+)_nrc", os.path.basename(c))
        if mo and mo.group(1) not in exps:
            exps.append(mo.group(1)); cat_of[mo.group(1)] = c
    if not exps:
        reason = f"no exposures found under peppar {filt}/{det}"
        png = _note_figure(o, "stage11", "EFFECTIVE-PSF CHECK UNAVAILABLE", reason + ".")
        metrics.update(available=False, na_reason=reason, passed=None)
        return png, metrics

    # The streak flag lives in ONE place: _streaked_exposures (shared with the stage-6 clean
    # recompute), so the two stages can never disagree on which exposures are bad.  qbase is kept
    # only for the display/metric baseline.
    qvals = np.array([qf[e][0] for e in exps if e in qf], float)
    qbase = float(np.median(qvals)) if qvals.size else None
    flagged = _streaked_exposures(o, filt)
    streaked = []

    from astropy.visualization import LogStretch, ImageNormalize
    # LOG stretch: compress the bright core hardest so the faint WINGS -- the six diffraction spikes,
    # and the broadened halo a streaked exposure grows -- are visible; asinh/sqrt still buried them.
    # Floor at _EPSF_LOG_VMIN of the peak (stamps are peak-normalised to 1).
    norm = ImageNormalize(vmin=_EPSF_LOG_VMIN, vmax=1.0, stretch=LogStretch())
    n = len(exps)
    ncol = min(6, n); nrow = int(np.ceil(n / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(2.35 * ncol, 2.9 * nrow), squeeze=False)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([]); a.set_axis_off()
    nstars_by_exp = {}; rms_by_exp = {}
    for k, exp in enumerate(exps):
        a = ax.flat[k]; a.set_axis_on(); a.set_xticks([]); a.set_yticks([])
        cal = _peppar_cal_for_cat(cat_of[exp])
        e, ns = (_effective_psf(cal) if cal else (None, 0))
        nstars_by_exp[exp] = int(ns)
        rr = _epsf_rms_radius(e) if e is not None else None
        rms_by_exp[exp] = rr
        if e is not None:
            a.imshow(np.clip(e, 0, None), origin="lower", cmap="inferno", norm=norm)
        else:
            a.text(0.5, 0.5, "no ePSF", ha="center", va="center", fontsize=8,
                   style="italic", transform=a.transAxes)
        q = qf.get(exp, (None, 0))[0]
        bad = exp in flagged
        if bad:
            streaked.append(exp)
        lbl = exp.split("_")[-1]                       # the exposure number
        qtxt = f"qfit={q:.1f}" if q is not None else "qfit —"
        rtxt = f"  r={rr:.1f}px" if rr is not None else ""
        a.set_title(f"exp {lbl}  {qtxt}\n{ns} stars{rtxt}" + ("  ⚠STREAK" if bad else ""),
                    fontsize=8.5, color=("#c33" if bad else "black"))
    ntot = sum(nstars_by_exp.values())
    metrics.update(n_exposures=n, detector_shown=det,
                   qfit_baseline=qbase, qfit_by_exposure={e: qf[e][0] for e in exps if e in qf},
                   epsf_nstars_by_exposure={e.split("_")[-1]: nstars_by_exp[e] for e in exps},
                   epsf_nstars_total=ntot, epsf_nstars_median=int(np.median(list(nstars_by_exp.values()))),
                   epsf_rms_radius_by_exposure={e.split("_")[-1]: rms_by_exp[e] for e in exps
                                                if rms_by_exp[e] is not None},
                   streaked_exposures=[e.split("_")[-1] for e in streaked],
                   n_streaked=len(streaked))
    metrics["passed"] = (len(streaked) == 0)
    ttl = (f"{o.target} {o.obsid} — effective PSF per exposure ({filt}, {det}); each stamp is the "
           f"mean of bright, isolated, unsaturated stars (log stretch)")
    if streaked:
        ttl += f"  —  {len(streaked)} flagged exposure(s) (high qfit / broadened PSF)"
    fig.suptitle(ttl, fontsize=10, y=0.995)
    primary_png = _save(fig, f"{o.obsid}_stage11.png")

    # Per-DETECTOR ePSF overview (keflavich, #177): each NIRCam chip is analysed independently, so an
    # ePSF defect can appear on one detector and not another.  The primary figure shows per-exposure
    # stamps for one representative detector; this companion stacks one ePSF per detector (SW A1-4,
    # SW B1-4, LW), so a chip-specific problem stands out.
    order = ([d for d in _NRC_DET_ORDER if d in dets]
             + [d for d in dets if d not in _NRC_DET_ORDER])
    if len(order) > 1:
        ncol2 = min(5, len(order)); nrow2 = int(np.ceil(len(order) / ncol2))
        fig2, ax2 = plt.subplots(nrow2, ncol2, figsize=(2.35 * ncol2, 2.9 * nrow2), squeeze=False)
        for a in ax2.flat:
            a.set_xticks([]); a.set_yticks([]); a.set_axis_off()
        det_rms = {}
        for k, dd in enumerate(order):
            a = ax2.flat[k]; a.set_axis_on(); a.set_xticks([]); a.set_yticks([])
            e, nexp, ns = _detector_epsf(o, filt, dd)
            rr = _epsf_rms_radius(e) if e is not None else None
            det_rms[dd] = rr
            if e is not None:
                a.imshow(np.clip(e, 0, None), origin="lower", cmap="inferno", norm=norm)
                rtxt = f"  r={rr:.1f}px" if rr is not None else ""
                a.set_title(f"{dd}\n{nexp} exp, {ns} stars{rtxt}", fontsize=8.5)
            else:
                a.text(0.5, 0.5, "no ePSF", ha="center", va="center", fontsize=8,
                       style="italic", transform=a.transAxes)
                a.set_title(dd, fontsize=8.5)
        metrics["epsf_rms_radius_by_detector"] = {d: det_rms[d] for d in order
                                                  if det_rms.get(d) is not None}
        fig2.suptitle(f"{o.target} {o.obsid} — effective PSF per detector ({filt}); each stamp stacks "
                      f"bright isolated unsaturated stars over up to {_EPSF_DET_MAXEXP} of that chip's "
                      f"exposures (log stretch)", fontsize=10, y=0.998)
        metrics.setdefault("extra_figures", []).append(
            ("stage 11 — effective PSF per detector", _save(fig2, f"{o.obsid}_stage11_perdet.png")))
    return primary_png, metrics


# --------------------------------------------------------------------------- STAGE 12
# Photometric linearity: does measured flux scale with true brightness at a CONSTANT ratio across
# the dynamic range, or does the ratio drift with brightness (a saturation roll-over at the bright
# end, a PSF-model / crowding bias, or a brighter-fatter response)?  Measured PER FILTER as the
# aperture-minus-PSF magnitude (aper − PSF) versus PSF magnitude: on a linear detector this is a
# FLAT line at the aperture correction; a non-zero slope is a brightness-dependent photometric
# systematic, and a bright-end departure marks where the photometry stops being linear.  Reuses the
# stage-9 aperture re-measurement machinery (isolated stars, recentroid, local-annulus background,
# SNR/recentroid quality gate); stage 9 reports the single aperture correction + its scatter, this
# stage reports the SLOPE of that offset with brightness and the turn-over magnitude.

# Bright-end departure (mag) of the binned aper−PSF median from the faint-baseline aperture
# correction that marks the onset of non-linearity (saturation roll-over).
_LIN_TURNOVER_DMAG = 0.05
# |slope| (mag per mag, over the linear range) above which the filter is flagged as showing a
# brightness-dependent photometric trend.  Informational: stage 12 is display-only (does not drive
# an issue-body checkbox); the flag surfaces the number, it does not gate a release.
_LIN_SLOPE_FLAG = 0.02
_LIN_BIN_WIDTH = 0.5                     # magnitude bin width for the binned median
_LIN_MIN_PER_BIN = 8                     # a bin with fewer stars than this is dropped from the fit
_LIN_MIN_BINS = 4                        # need at least this many linear-range bins to fit a slope


def _measure_psf_aper(o: Observation, filt, r_ap=3.0, r_in=6.0, r_out=9.0, iso_px=12.0, maxn=20000):
    """Re-measure aperture photometry on the ``filt`` mosaic at the catalog PSF-flux positions and
    return ``(m_psf, dmag, meta)`` for the clean isolated stars, where ``m_psf`` is the PSF
    instrumental magnitude and ``dmag = m_aper − m_psf``.  Returns ``(None, None, reason)`` (a short
    string) when the filter cannot be measured.  This is the stage-9 measurement, factored so
    stage 12 can run it per filter; the gates match stage 9 (isolation, recentroid < 3 px, aperture
    SNR > ``_APER_SNR_MIN``, no NaN in the aperture)."""
    import matplotlib
    matplotlib.use("Agg")
    from astropy.io import fits
    from astropy.wcs import WCS
    from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry, ApertureStats
    from scipy.spatial import cKDTree
    sc, psf_flux, src = _psf_flux_positions(o, filt)
    mpath = _mosaic_path(o, filt)
    if sc is None:
        return None, None, "no jicama catalogue with a PSF flux column"
    if not mpath:
        return None, None, "no mosaic on disk"
    try:
        with fits.open(_used(mpath, f"{filt} mosaic (linearity aperture photometry)")) as h:
            sci = h["SCI"] if "SCI" in h else h[1]
            data = sci.data.astype("float32"); w = WCS(sci.header)
    except (OSError, ValueError, KeyError):
        return None, None, "mosaic unreadable"
    x, y = w.world_to_pixel(sc)
    ny, nx = data.shape
    inb = (x > r_out + 1) & (x < nx - r_out - 1) & (y > r_out + 1) & (y < ny - r_out - 1)
    xy = np.c_[x, y]
    nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
    keep = inb & (nn > iso_px)
    if int(keep.sum()) < 50:
        return None, None, f"only {int(keep.sum())} isolated in-bounds stars"
    idx = np.where(keep)[0]
    if idx.size > maxn:
        idx = idx[np.argsort(psf_flux[idx])[::-1][:maxn]]
    xr, yr, moved = _recentroid_com(data, x[idx], y[idx], box=11)
    pos = np.c_[xr, yr]
    ap = CircularAperture(pos, r=r_ap)
    ann = CircularAnnulus(pos, r_in=r_in, r_out=r_out)
    apstats = ApertureStats(data, ann)
    bkg = apstats.median
    bkg_std = np.asarray(apstats.std, float)
    raw = aperture_photometry(np.nan_to_num(data, nan=0.0), ap)["aperture_sum"]
    aper_flux = np.asarray(raw, float) - np.asarray(bkg, float) * ap.area
    nanmask = (~np.isfinite(data)).astype("float32")
    nan_in_ap = np.asarray(aperture_photometry(nanmask, ap)["aperture_sum"], float) > 0.5
    pf = psf_flux[idx]
    aper_noise = bkg_std * np.sqrt(float(ap.area))
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = aper_flux / aper_noise
    good = (np.isfinite(aper_flux) & (aper_flux > 0) & np.isfinite(pf) & (pf > 0) & (~nan_in_ap)
            & np.isfinite(snr) & (snr > _APER_SNR_MIN) & (moved < 3.0))
    if int(good.sum()) < 50:
        return None, None, f"only {int(good.sum())} clean stars after quality gate"
    m_psf = -2.5 * np.log10(pf[good]); m_aper = -2.5 * np.log10(aper_flux[good])
    dmag = m_aper - m_psf
    return m_psf, dmag, dict(src=src, n=int(good.sum()), r_ap=r_ap, iso_px=iso_px)


def _linearity_fit(m_psf, dmag, turnover_dmag=_LIN_TURNOVER_DMAG):
    """Bin ``dmag`` (aper − PSF) by magnitude and fit its trend with brightness.  Returns a dict:
    binned centres/medians/counts, the faint-baseline aperture correction, the bright turn-over
    magnitude, and the linear-range slope (mag per mag) + its standard error.

    The turn-over is measured as a departure from the fitted LINEAR TREND (a line fit to the faint
    60% of bins), not from a flat baseline: a filter with a global brightness-dependent slope but no
    saturation feature then reports NO turn-over (the bins lie on the trend line), and the turn-over
    marks a genuine roll-over away from linearity.  The slope is refit over the resulting linear
    range (bins fainter than the turn-over)."""
    m_psf = np.asarray(m_psf, float); dmag = np.asarray(dmag, float)
    lo, hi = np.nanpercentile(m_psf, [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return None
    edges = np.arange(lo, hi + _LIN_BIN_WIDTH, _LIN_BIN_WIDTH)
    if edges.size < 3:
        return None
    centres, medians, counts = [], [], []
    for b in range(1, len(edges)):
        sel = (m_psf >= edges[b - 1]) & (m_psf < edges[b])
        c = int(sel.sum())
        if c < _LIN_MIN_PER_BIN:
            continue
        centres.append(0.5 * (edges[b - 1] + edges[b]))
        medians.append(float(np.median(dmag[sel])))
        counts.append(c)
    if len(centres) < _LIN_MIN_BINS:
        return None
    centres = np.array(centres); medians = np.array(medians); counts = np.array(counts)
    # Faint 60% of bins: the clean linear part the bright roll-over does not reach.  The reported
    # aperture correction is the faint-baseline median; the turn-over reference is a LINE fit there.
    faint = centres >= np.percentile(centres, 40)
    baseline = float(np.median(medians[faint])) if faint.any() else float(np.median(medians))
    if int(faint.sum()) >= 2:
        ref = np.polyfit(centres[faint], medians[faint], 1, w=np.sqrt(counts[faint]))
    else:
        ref = np.array([0.0, baseline])              # too few faint bins: fall back to a flat trend
    model = np.polyval(ref, centres)
    # Bright turn-over: brightest→faint, the run of bins whose median departs the trend line by more
    # than turnover_dmag; the turn-over is the faintest bin of that contiguous bright run (None if
    # the brightest bin is already on the trend).
    order = np.argsort(centres)                      # ascending magnitude = bright→faint
    dev = np.abs(medians - model) > turnover_dmag
    turnover = None
    for i in order:
        if dev[i]:
            turnover = float(centres[i])
        else:
            break
    # Linear range: bins fainter than the turn-over (or all bins if no turn-over).
    lin = centres > turnover if turnover is not None else np.ones(centres.shape, bool)
    slope = slope_err = None
    lin_coef = None
    if int(lin.sum()) >= _LIN_MIN_BINS:
        wts = np.sqrt(counts[lin])
        coef, cov = np.polyfit(centres[lin], medians[lin], 1, w=wts, cov=True)
        slope = float(coef[0]); slope_err = float(np.sqrt(cov[0, 0]))
        lin_coef = (float(coef[0]), float(coef[1]))
    return dict(centres=centres, medians=medians, counts=counts, baseline=baseline,
                turnover=turnover, slope=slope, slope_err=slope_err, lin_mask=lin,
                lin_coef=lin_coef, n_lin_bins=int(lin.sum()))


def _stage12_figure_one(o, filt, m_psf, dmag, fit, meta):
    """One filter's linearity panel: aper−PSF vs PSF magnitude (hexbin), the binned median, the
    faint-baseline aperture correction, the linear-range slope fit, and the turn-over marker."""
    import matplotlib.pyplot as plt
    fig, ax = _fig(1, 1, 6.4, 4.6)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.88, bottom=0.13)
    a = ax[0][0]
    hb = a.hexbin(m_psf, dmag, gridsize=55, bins="log", cmap="viridis", mincnt=1)
    fig.colorbar(hb, ax=a, label="log N", shrink=0.85)
    base = fit["baseline"]
    a.errorbar(fit["centres"], fit["medians"], fmt="o", ms=5, color="white",
               mec="black", mew=0.7, ecolor="black", zorder=5, label="binned median")
    a.axhline(base, color="cyan", lw=1.3, zorder=4,
              label=f"aper. corr. (faint baseline) {base:+.3f}")
    if fit["slope"] is not None and fit.get("lin_coef"):
        cl = fit["centres"][fit["lin_mask"]]
        xx = np.array([cl.min(), cl.max()])
        yy = np.polyval(fit["lin_coef"], xx)         # the actual linear-range fit
        a.plot(xx, yy, color="red", lw=1.6, zorder=6,
               label=f"linear-range slope {fit['slope']:+.3f} ± {fit['slope_err']:.3f} mag/mag")
    if fit["turnover"] is not None:
        a.axvline(fit["turnover"], color="orange", lw=1.4, ls="--", zorder=4,
                  label=f"bright turn-over {fit['turnover']:.1f} mag")
    dlo, dhi = np.nanpercentile(dmag, [1, 99])
    pad = 0.15 * (dhi - dlo + 1e-3)
    a.set_ylim(min(dlo, base - 0.1) - pad, max(dhi, base + 0.1) + pad)
    a.set_xlabel("PSF instrumental magnitude  (brighter at left)")
    a.set_ylabel("aperture − PSF  [mag]")
    a.legend(fontsize=7.5, loc="best", framealpha=0.9)
    a.set_title(f"{filt}: {meta['n']} isolated stars (>{meta['iso_px']:.0f} px), "
                f"r_ap={meta['r_ap']:.0f}px", fontsize=9)
    fig.suptitle(f"{o.target} {o.obsid} — photometric linearity ({filt})", fontsize=11, y=0.97)
    suffix = f"_{filt}"
    return _save(fig, f"{o.obsid}_stage12{suffix}.png")


def stage12_photometric_linearity(o: Observation, sw, lw=None, r_ap=3.0, iso_px=12.0):
    """Per-filter photometric-linearity check.  For every filter with a mosaic + PSF-flux catalogue,
    re-measure aperture photometry on isolated stars and fit the aperture-minus-PSF magnitude as a
    function of brightness: the slope (mag per mag) is the brightness-dependent photometric trend and
    the bright turn-over marks where linearity ends.  One figure per filter; the representative SW
    filter is the primary figure and the rest are returned in ``metrics['extra_figures']`` for the
    poster to fold into an expandable block."""
    metrics = dict(stage=12, sw=sw, lw=lw)
    filts = _available_filters(o) or list(o.filters)
    # measure every filter; keep the order stable and SW-first so the primary is a short-wave filter
    per_filter, figures, reasons = {}, [], {}
    for filt in filts:
        m_psf, dmag, meta = _measure_psf_aper(o, filt, r_ap=r_ap, iso_px=iso_px)
        if m_psf is None:
            reasons[filt] = meta
            continue
        fit = _linearity_fit(m_psf, dmag)
        if fit is None:
            reasons[filt] = "too few binned points for a linearity fit"
            continue
        png = _stage12_figure_one(o, filt, m_psf, dmag, fit, meta)
        per_filter[filt] = dict(
            slope=fit["slope"], slope_err=fit["slope_err"], turnover_mag=fit["turnover"],
            aper_corr=fit["baseline"], n=meta["n"], n_lin_bins=fit["n_lin_bins"],
            catalog=meta["src"], png=png,
            flagged=(fit["slope"] is not None and abs(fit["slope"]) > _LIN_SLOPE_FLAG),
        )
        figures.append((filt, png))
    metrics["reasons"] = reasons
    if not figures:
        why = "no filter had a mosaic + PSF-flux catalogue with enough clean isolated stars"
        png = _note_figure(o, "stage12", "LINEARITY UNMEASURABLE",
                               f"Cannot measure photometric linearity: {why}.")
        metrics.update(available=False, na_reason=why, passed=None,
                       filters_measured=[], per_filter={})
        return png, metrics
    # primary = representative SW filter if it was measured, else the first measured filter
    primary = sw if (sw in per_filter) else figures[0][0]
    metrics["primary_filter"] = primary
    metrics["filters_measured"] = [f for f, _ in figures]
    metrics["per_filter"] = {f: {k: v for k, v in d.items() if k != "png"}
                             for f, d in per_filter.items()}
    # flat convenience keys for the primary filter (what tests / a quick scan read)
    pf = per_filter[primary]
    metrics.update(slope=pf["slope"], slope_err=pf["slope_err"], turnover_mag=pf["turnover_mag"],
                   aper_corr=pf["aper_corr"], n_isolated=pf["n"],
                   n_flagged=sum(1 for d in per_filter.values() if d["flagged"]),
                   passed=not any(d["flagged"] for d in per_filter.values()))
    # the primary figure is ALSO saved under the canonical stage asset name so the in-place asset
    # (obsid_stage12.png) is stable across runs even if the SW pick changes
    import shutil
    primary_png = os.path.join(OUTDIR, f"{o.obsid}_stage12.png")
    shutil.copyfile(per_filter[primary]["png"], primary_png)
    metrics["extra_figures"] = [(f, per_filter[f]["png"]) for f, _ in figures if f != primary]
    return primary_png, metrics


# --------------------------------------------------------------------------- STAGE 13
# Neighbour-overlap agreement.  Adjacent pointings of a mosaic program (10678 tiles overlap their
# neighbours by 0.2-3.5 arcmin^2) observe the same stars twice, reduced independently.  Their m8
# catalogues must agree on position and brightness in the overlap; a bulk disagreement is a
# registration or zero-point defect in one of the two tiles.
_NB_MIN_OVERLAP_ARCMIN2 = 0.05      # smaller slivers (corner touches) hold too few stars to grade
_NB_OFFSET_FLAG_MAS = 50.0          # red flag: bulk positional disagreement beyond this
# 50 mas is a maintainer decision (#344).  On the 2026-09-27 survey of 101 graded 10678 overlap
# pairs the median bulk offset was 26 mas and 71 pairs exceeded 20 mas, with ~2 mas per-pair
# scatter; 50 mas flags the 30 pairs whose registration disagrees well beyond that population.
_NB_DMAG_FLAG = 0.1                 # red flag: bulk F212N (Vega) magnitude disagreement beyond this
_NB_MIN_SNR = 20.0                  # per-source S/N floor for the comparison sample
_NB_MAX_QFIT = 0.2                  # PSF-fit quality ceiling (drops blends / poor fits)
_NB_MATCH_RADIUS_AS = 0.1           # pair radius AFTER removing the xcorr bulk shift
_NB_FLUX_VET_MAG = 0.5              # pairs this far from the median Δmag are mismatches, not stars
_NB_MIN_PAIRS = 50                  # fewest flux-vetted pairs for a graded neighbour


def _sregion_radec(path):
    """(N, 2) array of footprint vertices (RA, Dec in deg) from an i2d's ``S_REGION`` POLYGON, or
    None.  The SCI header carries it for every jwst level-3 mosaic; the primary header does not."""
    from astropy.io import fits
    for ext in ("SCI", 0):
        try:
            sreg = fits.getheader(path, ext).get("S_REGION")
        except (OSError, KeyError, IndexError):
            continue
        if not sreg:
            continue
        toks = str(sreg).split()
        if not toks or toks[0].upper() != "POLYGON":
            continue
        nums = []
        for t in toks[1:]:
            try:
                nums.append(float(t))
            except ValueError:
                continue                        # the frame token (ICRS) and any stray words
        if len(nums) >= 6 and len(nums) % 2 == 0:
            return np.array(nums).reshape(-1, 2)
    return None


def _footprint_path(o, filt):
    """The mosaic whose ``S_REGION`` gives this observation's ``filt`` footprint: our reduced
    mosaic when present, else the MAST level-3 i2d (same pointing, so the same footprint)."""
    return _mosaic_path(o, filt) or _mast_i2d(o, filt)


def _program_obs_with_footprint(o, filt):
    """Every OTHER observation of ``o.program`` with a ``filt`` mosaic on disk under this field's
    roots (reduced ``-merged`` mosaic or MAST i2d), as sorted 3-digit obs strings."""
    prog = f"jw{int(o.program):05d}"
    fl = filt.lower()
    pats = [f"{d}/{prog}-o*_t001_nircam_clear-{fl}-merged_i2d.fits"
            for d in _field_dirs(o, f"{filt}/pipeline", "*/pipeline", "images-merged")]
    pats += [f"{root}/mastDownload/JWST/{prog}-o*_t*_nircam_clear-{fl}/{prog}-o*_i2d.fits"
             for root in _mast_roots(o, cross_field=False)]
    found = set()
    for pat in pats:
        for p in glob.glob(pat):
            m = re.search(rf"{prog}-o(\d{{3}})_", os.path.basename(p))
            if m and m.group(1) != o.obs:
                found.add(m.group(1))
    return sorted(found)


def _radec_to_plane(radec, ra0, dec0):
    """Local tangent-plane coordinates in arcsec (x = ΔRA·cos δ0, y = ΔDec), for polygon tests."""
    radec = np.asarray(radec, float)
    return np.c_[(radec[:, 0] - ra0) * np.cos(np.radians(dec0)) * 3600.0,
                 (radec[:, 1] - dec0) * 3600.0]


def _overlapping_neighbors(o, filt, min_area_arcmin2=_NB_MIN_OVERLAP_ARCMIN2):
    """Observations of the same program whose ``filt`` footprint overlaps this one's.

    Returns ``(this_vertices, [dict(obs, vertices, overlap_xy, area_arcmin2, frame), ...])``, where
    ``overlap_xy`` is the intersection polygon in the tangent plane of ``frame=(ra0, dec0)``; or
    ``(None, [])`` when this observation has no footprint on disk."""
    from shapely.geometry import Polygon
    mine_path = _footprint_path(o, filt)
    mine = _sregion_radec(_used(mine_path, "footprint (this obs)")) if mine_path else None
    if mine is None:
        return None, []
    ra0, dec0 = float(np.mean(mine[:, 0])), float(np.mean(mine[:, 1]))
    pm = Polygon(_radec_to_plane(mine, ra0, dec0)).buffer(0)
    out = []
    for nb in _program_obs_with_footprint(o, filt):
        onb = replace(o, obs=nb, merged_obsids=[])
        path = _footprint_path(onb, filt)
        v = _sregion_radec(path) if path else None
        if v is None:
            continue
        pn = Polygon(_radec_to_plane(v, ra0, dec0)).buffer(0)
        if not pm.intersects(pn):
            continue
        inter = pm.intersection(pn)
        area = inter.area / 3600.0
        if area < min_area_arcmin2 or inter.geom_type != "Polygon":
            continue
        _used(path, "footprint (neighbour)")
        out.append(dict(obs=nb, vertices=v, overlap_xy=np.asarray(inter.exterior.coords),
                        area_arcmin2=float(area), frame=(ra0, dec0)))
    return mine, out


def _m8_catalog_path(o):
    """This observation's m8 catalogue (newest ``m8_dedup``, else newest plain m8), or None.  Stage 13 compares
    only m8 against m8: an earlier merge level in either tile is not yet the product to grade."""
    best = None
    for p, kind, tier, mtime in _catalog_candidates(o):
        # the deduplicated m8 is the deliverable; a plain m8 is used only when no dedup exists
        rank = (kind == "m8_dedup", mtime)
        if tier == 8 and (best is None or rank > best[1]):
            best = (p, rank)
    return best[0] if best else None


def _load_nb_sample(path, filt, overlap_xy, frame):
    """Clean ``filt`` sources of an m8 catalogue that fall inside the overlap polygon: detected in
    ``filt`` on their own (not forced-filled), unsaturated, S/N > _NB_MIN_SNR, qfit <
    _NB_MAX_QFIT, finite Vega magnitude.  Positions are the per-band ``skycoord_<filt>`` so the
    comparison is band-to-band.  Returns a dict of arrays, or None if a column is missing."""
    from astropy.io import fits
    from matplotlib.path import Path as MPath
    fl = filt.lower()
    need = [f"skycoord_{fl}.ra", f"skycoord_{fl}.dec", f"flux_jy_{fl}", f"eflux_jy_{fl}",
            f"mag_vega_{fl}", f"qfit_{fl}"]
    flags_bad = [f"is_saturated_{fl}", f"near_saturated_{fl}_{fl}", f"replaced_saturated_{fl}"]
    with fits.open(_used(path, "m8 catalogue"), memmap=True) as hdul:
        d = hdul[1].data
        names = set(d.columns.names)
        if not all(c in names for c in need):
            return None
        cols = {c: np.asarray(d[c]) for c in need}
        bad = np.zeros(len(d), bool)
        for c in flags_bad:
            if c in names:
                bad |= np.asarray(d[c]).astype(bool)
        indep = (np.asarray(d[f"independently_detected_{fl}"]).astype(bool)
                 if f"independently_detected_{fl}" in names else np.ones(len(d), bool))
    ra, dec = cols[f"skycoord_{fl}.ra"], cols[f"skycoord_{fl}.dec"]
    flux, eflux = cols[f"flux_jy_{fl}"], cols[f"eflux_jy_{fl}"]
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = flux / eflux
    good = (indep & ~bad & np.isfinite(ra) & np.isfinite(dec) & np.isfinite(cols[f"mag_vega_{fl}"])
            & (snr > _NB_MIN_SNR) & (cols[f"qfit_{fl}"] < _NB_MAX_QFIT))
    xy = _radec_to_plane(np.c_[ra[good], dec[good]], *frame)
    inside = MPath(overlap_xy).contains_points(xy)
    sel = np.flatnonzero(good)[inside]
    return dict(ra=ra[sel], dec=dec[sel], flux=flux[sel], mag=cols[f"mag_vega_{fl}"][sel])


def _neighbor_agreement(a, b):
    """Bulk positional + photometric agreement of two overlap samples (``a`` = this obs, ``b`` =
    neighbour).  Offsets are reported as **this − neighbour**.

    Positions: coarse bulk from the ``xcorr`` pair-separation histogram peak (robust at GC
    crowding), then pairs within _NB_MATCH_RADIUS_AS of the shifted catalogue, kept one-to-one
    (mutual nearest), flux-vetted (|Δmag − median| < _NB_FLUX_VET_MAG).  The bulk is the median
    per-pair offset of the vetted pairs; the scatter is 1.4826·MAD.  Returns a dict, or None when
    the xcorr peak is unsupported or too few pairs survive."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord, match_coordinates_sky
    if a is None or b is None or len(a["ra"]) < _NB_MIN_PAIRS or len(b["ra"]) < _NB_MIN_PAIRS:
        return None
    sa = SkyCoord(a["ra"] * u.deg, a["dec"] * u.deg)
    sb = SkyCoord(b["ra"] * u.deg, b["dec"] * u.deg)
    xc = aa.xcorr(sa, sb, maxsep=1.5 * u.arcsec)
    if not (xc and xc.get("peak_ratio", 0) >= aa.MIN_PEAK_RATIO):
        return None
    cosd = float(np.cos(np.radians(np.median(a["dec"]))))
    # xcorr's (dra, ddec) moves a ONTO b (b − a); shift a by it, then pair mutual nearest neighbours
    sa_al = SkyCoord((a["ra"] + xc["dra"] / 3.6e6 / cosd) * u.deg,
                     (a["dec"] + xc["ddec"] / 3.6e6) * u.deg)
    ib, sep_ab, _ = match_coordinates_sky(sa_al, sb)
    ia_back, _, _ = match_coordinates_sky(sb, sa_al)
    ia = np.arange(len(sa_al))
    ok = (sep_ab.to(u.arcsec).value < _NB_MATCH_RADIUS_AS) & (ia_back[ib] == ia)
    ia, ib = ia[ok], ib[ok]
    if len(ia) < _NB_MIN_PAIRS:
        return None
    # total this − neighbour = (aligned − neighbour) − (b − a shift)
    dra = (sa_al[ia].ra - sb[ib].ra).to(u.mas).value * cosd - xc["dra"]
    dde = (sa_al[ia].dec - sb[ib].dec).to(u.mas).value - xc["ddec"]
    dmag = a["mag"][ia] - b["mag"][ib]
    vet = np.abs(dmag - np.median(dmag)) < _NB_FLUX_VET_MAG
    if int(vet.sum()) < _NB_MIN_PAIRS:
        return None
    ia, ib, dra, dde, dmag = ia[vet], ib[vet], dra[vet], dde[vet], dmag[vet]

    def _mad(x):
        return float(1.4826 * np.median(np.abs(x - np.median(x))))
    bra, bde = float(np.median(dra)), float(np.median(dde))
    return dict(ia=ia, ib=ib, dra=dra, dde=dde, dmag=dmag,
                n_pairs=int(len(ia)), dra_mas=bra, ddec_mas=bde,
                offset_mas=float(np.hypot(bra, bde)),
                astrom_scatter_mas=float(np.hypot(_mad(dra), _mad(dde)) / np.sqrt(2)),
                dmag_bulk=float(np.median(dmag)), dmag_scatter=_mad(dmag),
                xcorr_peak_ratio=float(xc["peak_ratio"]), xcorr_npeak=int(xc.get("npeak", 0)))


def _nb_flagged(res):
    return (res["offset_mas"] > _NB_OFFSET_FLAG_MAS) or (abs(res["dmag_bulk"]) > _NB_DMAG_FLAG)


def _stage13_pair_figure(o, nb, filt, a, b, res):
    """Per-neighbour figure: flux vs flux (log-log, Jy), Δmag (Vega) vs magnitude, and the
    per-source astrometric offset cloud with the bulk marked against the red-flag radius."""
    fig, ax = _fig(1, 3, 4.6, 4.4)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.14, wspace=0.32)
    fa, fb = a["flux"][res["ia"]], b["flux"][res["ib"]]
    ma = a["mag"][res["ia"]]
    p = ax[0][0]
    p.hexbin(np.log10(fb), np.log10(fa), gridsize=60, bins="log", cmap="viridis", mincnt=1)
    lo, hi = np.nanpercentile(np.log10(np.r_[fa, fb]), [0.2, 99.8])
    p.plot([lo, hi], [lo, hi], color="red", lw=1.0, label="1:1")
    p.set_xlim(lo, hi); p.set_ylim(lo, hi)
    p.set_xlabel(f"log10 {filt} flux, o{nb} [Jy]")
    p.set_ylabel(f"log10 {filt} flux, o{o.obs} [Jy]")
    p.legend(fontsize=8, loc="upper left")
    p.set_title(f"{filt} flux vs flux ({res['n_pairs']} pairs)", fontsize=9)
    p = ax[0][1]
    p.hexbin(ma, res["dmag"], gridsize=60, bins="log", cmap="viridis", mincnt=1)
    p.axhline(res["dmag_bulk"], color="cyan", lw=1.3, label=f"bulk {res['dmag_bulk']:+.3f} mag")
    for s in (-1, 1):
        p.axhline(s * _NB_DMAG_FLAG, color="red", lw=0.9, ls="--")
    p.set_ylim(-_NB_FLUX_VET_MAG, _NB_FLUX_VET_MAG)
    p.set_xlabel(f"{filt} o{o.obs} [Vega mag]")
    p.set_ylabel(f"Δ{filt} (o{o.obs} − o{nb}) [Vega mag]")
    p.legend(fontsize=8, loc="upper left")
    p.set_title(f"Δmag: σ={res['dmag_scatter']:.3f} mag (red: ±{_NB_DMAG_FLAG} flag)", fontsize=9)
    p = ax[0][2]
    lim = max(60.0, 1.3 * res["offset_mas"], 3 * res["astrom_scatter_mas"])
    lim = min(lim, 1000 * _NB_MATCH_RADIUS_AS + 40)
    p.hexbin(res["dra"], res["dde"], gridsize=50, bins="log", cmap="viridis", mincnt=1,
             extent=(-lim, lim, -lim, lim))
    p.add_patch(plt_circle(_NB_OFFSET_FLAG_MAS, "red"))
    p.plot([res["dra_mas"]], [res["ddec_mas"]], "x", color="cyan", ms=10, mew=2,
           label=f"bulk {res['offset_mas']:.1f} mas")
    p.axhline(0, color="k", lw=0.5); p.axvline(0, color="k", lw=0.5)
    p.set_xlim(-lim, lim); p.set_ylim(-lim, lim); p.set_aspect("equal")
    p.set_xlabel(f"ΔRA·cosδ (o{o.obs} − o{nb}) [mas]")
    p.set_ylabel("ΔDec [mas]")
    p.legend(fontsize=8, loc="upper left")
    p.set_title(f"per-source offset: σ={res['astrom_scatter_mas']:.1f} mas/axis "
                f"(red: {_NB_OFFSET_FLAG_MAS:.0f} mas flag)", fontsize=9)
    flag = " — RED FLAG: DISAGREE" if _nb_flagged(res) else ""
    fig.suptitle(f"{o.target} {o.obsid} vs neighbour o{nb} — {filt} m8 overlap{flag}",
                 fontsize=11, y=0.97)
    return _save(fig, f"{o.obsid}_stage13_o{nb}.png")


def _stage13_summary_figure(o, filt, mine, nbrs, per_nb):
    """Footprint map: this tile filled, each overlapping neighbour outlined and labelled with its
    bulk offset / Δmag, coloured green (agrees), red (disagrees) or grey (not graded)."""
    fig, ax = _fig(1, 1, 7.0, 6.0)
    p = ax[0][0]
    ra0, dec0 = nbrs[0]["frame"]
    xy = _radec_to_plane(mine, ra0, dec0) / 60.0
    p.fill(xy[:, 0], xy[:, 1], color="#9ecae1", alpha=0.6, lw=1.5, ec="#08519c")
    p.text(*xy.mean(0), f"o{o.obs}\n(this)", ha="center", va="center", fontsize=10,
           fontweight="bold", color="#08306b")
    for nb in nbrs:
        d = per_nb[nb["obs"]]
        col = {"agree": "#2ca02c", "disagree": "#d62728"}.get(d["status"], "#7f7f7f")
        v = _radec_to_plane(nb["vertices"], ra0, dec0) / 60.0
        p.plot(np.r_[v[:, 0], v[:, 0][:1]], np.r_[v[:, 1], v[:, 1][:1]], color=col, lw=1.4)
        ov = nb["overlap_xy"] / 60.0
        p.fill(ov[:, 0], ov[:, 1], color=col, alpha=0.35, lw=0)
        if d["status"] in ("agree", "disagree"):
            lab = f"o{nb['obs']}\n{d['offset_mas']:.0f} mas\n{d['dmag_bulk']:+.3f} mag"
        else:
            lab = f"o{nb['obs']}\n{d['status_text']}"
        p.text(*v.mean(0), lab, ha="center", va="center", fontsize=8, color=col)
    p.invert_xaxis()
    p.set_aspect("equal")
    p.set_xlabel("ΔRA·cosδ [arcmin] (east left)")
    p.set_ylabel("ΔDec [arcmin]")
    p.set_title(f"{filt} m8 overlap with neighbouring tiles (this − neighbour; Vega mag)\n"
                f"green: agrees; red: > {_NB_OFFSET_FLAG_MAS:.0f} mas or > {_NB_DMAG_FLAG} mag; "
                f"grey: not graded", fontsize=9)
    fig.suptitle(f"{o.target} {o.obsid} — neighbour agreement", fontsize=11)
    return _save(fig, f"{o.obsid}_stage13.png")


def stage13_neighbor_overlap(o: Observation, sw, lw=None):
    """Agreement of this tile's m8 catalogue with each overlapping neighbour's m8 catalogue.

    1. Find every observation of the same program whose ``sw`` footprint (mosaic ``S_REGION``)
       overlaps this one by at least _NB_MIN_OVERLAP_ARCMIN2.  None -> not applicable.
    2. For each neighbour with an m8 catalogue on BOTH sides, cross-match the clean overlap
       samples (``_neighbor_agreement``) and plot flux vs flux, Δmag and the per-source offset.
    3. Red flag only when both m8 catalogues exist and the bulk disagreement exceeds
       _NB_OFFSET_FLAG_MAS or _NB_DMAG_FLAG.  A neighbour lacking m8, or one whose match is
       unsupported, is listed as not graded and never raises a flag."""
    metrics = dict(stage=13, sw=sw, lw=lw, filter=sw)
    mine, nbrs = _overlapping_neighbors(o, sw)
    if mine is None:
        metrics.update(available=False, passed=None,
                       na_reason=f"no {sw} mosaic footprint on disk for this observation")
        return None, metrics
    if not nbrs:
        metrics.update(available=False, passed=None, n_neighbors=0, no_neighbors=True,
                       na_reason=f"no other {o.program} observation overlaps this {sw} footprint")
        return None, metrics
    my_cat = _m8_catalog_path(o)
    metrics["neighbors_overlapping"] = [n["obs"] for n in nbrs]
    if my_cat is None:
        metrics.update(available=False, passed=None, n_neighbors=len(nbrs),
                       na_reason="this observation has no m8 catalogue yet")
        return None, metrics
    metrics["catalog"] = my_cat
    per_nb, figs = {}, []
    for nb in nbrs:
        onb = replace(o, obs=nb["obs"], merged_obsids=[])
        d = dict(overlap_arcmin2=round(nb["area_arcmin2"], 3))
        nb_cat = _m8_catalog_path(onb)
        if nb_cat is None:
            d.update(status="pending", status_text="no m8 yet")
            per_nb[nb["obs"]] = d
            continue
        d["catalog"] = nb_cat
        a = _load_nb_sample(my_cat, sw, nb["overlap_xy"], nb["frame"])
        b = _load_nb_sample(nb_cat, sw, nb["overlap_xy"], nb["frame"])
        res = _neighbor_agreement(a, b)
        if res is None:
            d.update(status="unmeasured", status_text="too few matches",
                     n_this=0 if a is None else len(a["ra"]),
                     n_neighbor=0 if b is None else len(b["ra"]))
            per_nb[nb["obs"]] = d
            continue
        flagged = _nb_flagged(res)
        d.update({k: v for k, v in res.items() if k not in ("ia", "ib", "dra", "dde", "dmag")})
        d.update(status="disagree" if flagged else "agree", flagged=flagged)
        png = _stage13_pair_figure(o, nb["obs"], sw, a, b, res)
        figs.append((nb["obs"], png, flagged, res["offset_mas"]))
        per_nb[nb["obs"]] = d
    graded = {k: v for k, v in per_nb.items() if v["status"] in ("agree", "disagree")}
    flagged = sorted(k for k, v in graded.items() if v["status"] == "disagree")
    metrics.update(neighbors=per_nb, n_neighbors=len(nbrs), n_graded=len(graded),
                   n_flagged=len(flagged), flagged_neighbors=flagged,
                   n_pending=sum(1 for v in per_nb.values() if v["status"] == "pending"))
    if graded:
        metrics["worst_offset_mas"] = max(v["offset_mas"] for v in graded.values())
        metrics["worst_abs_dmag"] = max(abs(v["dmag_bulk"]) for v in graded.values())
        metrics["passed"] = not flagged
    else:
        metrics["passed"] = None                   # nothing graded yet: neutral, never a flag
    if flagged:
        metrics["red_flag"] = True
        metrics["red_flag_reason"] = (
            f"bulk disagreement with neighbour(s) {', '.join('o' + k for k in flagged)} beyond "
            f"{_NB_OFFSET_FLAG_MAS:.0f} mas or {_NB_DMAG_FLAG} mag")
    png = _stage13_summary_figure(o, sw, mine, nbrs, per_nb)
    # worst-first so the first expandable plot is the one that needs attention
    figs.sort(key=lambda t: (not t[2], -t[3]))
    metrics["extra_figures"] = [(f"neighbour o{nb} ({'🚩 disagrees' if fl else 'agrees'})", p)
                                for nb, p, fl, _ in figs]
    return png, metrics


# --------------------------------------------------------------------------- stage 14
# Per-iteration fit animation: a 3"x3" cutout of image / model / background / residual for the SW
# and LW filter, one GIF frame per photometry iteration (raw, m2 ... m7, m8).
_S14_SIZE_ARCSEC = 3.0
_S14_MATCH_ARCSEC = 0.10          # merge_catalogs cross-filter default: mutual NN within 0.10"
_S14_ITERS = (2, 3, 4, 5, 6, 7)   # iterations that write model/residual/background mosaics
# Okabe-Ito colours: readable on a grey image and for red/green colour-blind viewers
_S14_COLORS = {"sw": "#56B4E9", "lw": "#D55E00", "both": "#F0E442"}


def _s14_iter_products(o: Observation, filt):
    """{iteration: dict(tag, model, residual, background)} for every iteration whose model and
    residual mosaics exist for this obs+filter.  ``background`` is None when the smoothed-background
    mosaic is gone: the pipeline prunes all but the last two (jwst-gc-pipeline#1105), and the
    gc-treasury F212N maps were swept entirely on 2026-10-06."""
    dirs = _field_dirs(o, f"{filt}/pipeline", "*/pipeline", "images-merged")
    out = {}
    for n in _S14_ITERS:
        # hybrid-PSF products first (data_qa.psf_generation), then the plain ones
        for tag in (f"hybpsf_m{n}", f"resbgsub_hybpsf_m{n}", f"m{n}", f"resbgsub_m{n}"):
            stem = f"{o.obsid}_t001_nircam_clear-{filt.lower()}-merged_{tag}_daophot_basic_mergedcat"
            hit = {}
            for kind, suffix in (("model", "model_i2d"), ("residual", "residual_i2d"),
                                 ("background", "residual_smoothed_bg_i2d")):
                for d in dirs:
                    g = sorted(glob.glob(f"{d}/{stem}_{suffix}.fits"))
                    if g:
                        hit[kind] = g[-1]
                        break
            if "model" in hit and "residual" in hit:
                out[n] = dict(tag=tag, background=hit.get("background"),
                              model=hit["model"], residual=hit["residual"])
                break
    return out


def _s14_cat_radec(path, prefix="skycoord"):
    from astropy.io import fits
    with fits.open(path, memmap=True) as h:
        d = h[1].data
        return np.asarray(d[f"{prefix}.ra"], float), np.asarray(d[f"{prefix}.dec"], float)


def _s14_perfilter_catalog(o: Observation, filt, tag):
    """Per-filter catalogue of iteration ``tag``.  The hybrid-PSF re-catalogue (pipeline #1169,
    2026-10-12) writes ``hybpsf_m<n>`` mosaics but plain-named ``m<n>`` catalogues (header
    PSFMODEL=STPSF+EPSFCORE, written minutes before the mosaics), so a hybpsf tag falls back to
    the plain name."""
    for t in dict.fromkeys((tag, tag.replace("hybpsf_", ""))):
        hits = _fglob(o, f"catalogs/{filt.lower()}_merged_o{o.obs}_indivexp_merged_{t}_dao_basic.fits")
        if hits:
            return hits[0]
    return None


def _s14_m8_catalog(o: Observation):
    for pat in (f"catalogs/basic_merged_indivexp_photometry_tables_merged_resbgsub_m8_dedup_o{o.obs}.fits",
                f"catalogs/basic_merged_indivexp_photometry_tables_merged_resbgsub_m8_o{o.obs}.fits"):
        hits = _fglob(o, pat)
        if hits:
            return hits[0]
    return None


def _s14_in_box(ra, dec, c, half):
    """Boolean mask of sources inside a square of half-width ``half`` arcsec around SkyCoord c."""
    dx = (ra - c.ra.deg) * np.cos(np.deg2rad(c.dec.deg)) * 3600.0
    dy = (dec - c.dec.deg) * 3600.0
    return (np.abs(dx) < half) & (np.abs(dy) < half)


def _s14_classify(sw_rd, lw_rd, radius=_S14_MATCH_ARCSEC):
    """Mutual-nearest-neighbour cross-match of two small (ra, dec) sets within ``radius``.
    Returns {class: (ra, dec)} for 'both' (at the SW position), 'sw' only and 'lw' only."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    (ra1, de1), (ra2, de2) = sw_rd, lw_rd
    m1 = np.zeros(len(ra1), bool); m2 = np.zeros(len(ra2), bool)
    if len(ra1) and len(ra2):
        c1 = SkyCoord(ra1 * u.deg, de1 * u.deg); c2 = SkyCoord(ra2 * u.deg, de2 * u.deg)
        i12, s12, _ = c1.match_to_catalog_sky(c2)
        i21, _, _ = c2.match_to_catalog_sky(c1)
        ok = (s12.arcsec < radius) & (i21[i12] == np.arange(len(ra1)))
        m1[ok] = True; m2[i12[ok]] = True
    return {"both": (ra1[m1], de1[m1]), "sw": (ra1[~m1], de1[~m1]), "lw": (ra2[~m2], de2[~m2])}


def _s14_m8_classes(path, sw, lw, c, half):
    """Classes from the m8 merged catalogue.  m8 force-fits every source in the band it was not
    found in, so a band counts as a detection only where it is matched AND not a forced fill."""
    from astropy.io import fits
    s, l = sw.lower(), lw.lower()
    with fits.open(path, memmap=True) as h:
        d = h[1].data
        rr, dr = np.asarray(d["skycoord_ref.ra"], float), np.asarray(d["skycoord_ref.dec"], float)
        sel = np.flatnonzero(_s14_in_box(rr, dr, c, half))
        cols = h[1].columns.names
        if not all(f"mask_{b}" in cols and f"skycoord_{b}.ra" in cols for b in (s, l)):
            return None

        def det(b):
            ok = ~np.asarray(d[f"mask_{b}"][sel]).astype(bool)
            if f"forced_filled_{b}" in cols:
                ok &= ~np.asarray(d[f"forced_filled_{b}"][sel]).astype(bool)
            return ok
        ds, dl = det(s), det(l)
        ras, des = np.asarray(d[f"skycoord_{s}.ra"][sel], float), np.asarray(d[f"skycoord_{s}.dec"][sel], float)
        ral, del_ = np.asarray(d[f"skycoord_{l}.ra"][sel], float), np.asarray(d[f"skycoord_{l}.dec"][sel], float)
    both, so, lo = ds & dl, ds & ~dl, dl & ~ds
    return {"both": (ras[both], des[both]), "sw": (ras[so], des[so]), "lw": (ral[lo], del_[lo])}


def _s14_cutout(path, c, role):
    """(data, wcs) of a _S14_SIZE_ARCSEC square cutout of a mosaic's SCI plane, or None when the
    cutout falls off the mosaic."""
    from astropy.io import fits
    from astropy.nddata import Cutout2D, NoOverlapError
    from astropy.wcs import WCS
    import astropy.units as u
    with fits.open(_used(path, role), memmap=True) as h:
        sci = h["SCI"] if "SCI" in h else h[1]
        w = WCS(sci.header)
        try:
            co = Cutout2D(sci.data, c, _S14_SIZE_ARCSEC * u.arcsec, wcs=w, mode="partial",
                          fill_value=np.nan)
        except NoOverlapError:
            return None
        return np.array(co.data, dtype="float32"), co.wcs


def _s14_data(path, c, role):
    """Cutout data of ``path`` around ``c``, or None when the file is absent or misses the cutout."""
    cut = _s14_cutout(path, c, role) if path else None
    return None if cut is None else cut[0]


def _s14_pick_center(o, sw, lw, sw_rd, image_paths, final_paths, seed=None):
    """A reproducible 'somewhere' in the field: candidate centres are random SW sources (seeded
    by the obsid); keep those whose image cutouts AND final-iteration model/residual/background
    cutouts are fully finite in both filters, and take the candidate with the median source
    count, so the frame is typical for the tile rather than its emptiest or most crowded spot."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    import zlib
    rng = np.random.default_rng(zlib.crc32(o.obsid.encode()) if seed is None else seed)
    ra, de = sw_rd
    half = _S14_SIZE_ARCSEC / 2.0
    cand = []
    for i in rng.choice(len(ra), size=min(60, len(ra)), replace=False):
        c = SkyCoord(ra[i] * u.deg, de[i] * u.deg)
        ok = True
        for p in list(image_paths) + list(final_paths):
            cut = _s14_cutout(p, c, "stage14 centre test")
            if cut is None or not np.isfinite(cut[0]).all():
                ok = False
                break
        if ok:
            cand.append((int(_s14_in_box(ra, de, c, half).sum()), c))
        if len(cand) >= 15:
            break
    if not cand:
        return None, 0
    cand.sort(key=lambda t: t[0])
    n, c = cand[len(cand) // 2]
    return c, n


def _s14_frame(fig_axes, frame, norms, colors=_S14_COLORS):
    """Draw one animation frame onto a fresh 2x4 axes grid."""
    axes = fig_axes
    for row, band in enumerate(("sw", "lw")):
        b = frame["bands"][band]
        panels = [("image", b["image"]), ("model", b["model"]),
                  ("background", b["background"]), ("residual", b["residual"])]
        for col, (name, data) in enumerate(panels):
            ax = axes[row][col]
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor("0.85")
            if data is None:
                # a NaN image of the cutout's shape keeps the panel geometry fixed across frames
                ax.imshow(np.full(b["image"].shape, np.nan), origin="lower", cmap="gray")
                msg = ("no model yet" if frame["label"] == "raw" else
                       "map not kept\n(pipeline retention)" if name == "background" and not b.get("bg_kept")
                       else "no coverage")
                ax.text(0.5, 0.5, msg, ha="center", va="center",
                        transform=ax.transAxes, fontsize=9, color="0.35")
            else:
                ax.imshow(data, origin="lower", cmap="gray", norm=norms[band],
                          interpolation="nearest")
            if name == "model" and frame["classes"] is not None:
                w = b["wcs"]
                for cls in ("both", "sw", "lw"):
                    ra, de = frame["classes"][cls]
                    if len(ra):
                        x, y = w.world_to_pixel_values(ra, de)
                        ax.scatter(x, y, s=4, c=colors[cls], lw=0, alpha=0.9)
                ny, nx = data.shape if data is not None else b["image"].shape
                ax.set_xlim(-0.5, nx - 0.5); ax.set_ylim(-0.5, ny - 0.5)
            if row == 0:
                ax.set_title(name, fontsize=10)
            if col == 0:
                ax.set_ylabel(frame["band_names"][band], fontsize=10)


def stage14_iteration_animation(o: Observation, sw, lw):
    """GIF stepping a 3"x3" cutout through the photometry iterations.

    Rows: SW and LW filter.  Columns: released image, PSF model mosaic, smoothed background
    mosaic, residual mosaic.  Frames: raw (image only), then every iteration with model, residual
    and background mosaics (m2 ... m7), then m8 (catalogue only: m8 adds forced cross-band
    photometry and writes no new mosaics, so its frame reuses the m7 images).  Dots on the model
    panels mark that iteration's sources: SW only, LW only, or found in both (mutual nearest
    neighbour within 0.10\", the pipeline's cross-filter rule)."""
    import io
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from astropy.visualization import ImageNormalize, AsinhStretch
    from PIL import Image
    metrics = dict(stage=14, sw=sw, lw=lw)
    if lw is None:
        metrics.update(available=False, passed=None, na_reason="no long-wavelength filter on disk")
        return None, metrics
    img = {"sw": _mosaic_path(o, sw), "lw": _mosaic_path(o, lw)}
    prods = {"sw": _s14_iter_products(o, sw), "lw": _s14_iter_products(o, lw)}
    iters = sorted(set(prods["sw"]) & set(prods["lw"]))
    if not (img["sw"] and img["lw"]) or not iters:
        metrics.update(available=False, passed=None,
                       na_reason="no iteration with model/residual/background mosaics in both filters")
        return None, metrics
    cats = {n: (_s14_perfilter_catalog(o, sw, prods["sw"][n]["tag"]),
                _s14_perfilter_catalog(o, lw, prods["lw"][n]["tag"])) for n in iters}
    last = iters[-1]
    if cats[last][0] is None:
        metrics.update(available=False, passed=None,
                       na_reason=f"no {sw} m{last} catalogue to choose a cutout from")
        return None, metrics
    sw_last = _s14_cat_radec(_used(cats[last][0], f"{sw} m{last} catalogue"))
    finals = [prods[b][last][k] for b in ("sw", "lw") for k in ("model", "residual", "background")
              if prods[b][last][k]]
    c, nsrc = _s14_pick_center(o, sw, lw, sw_last, img.values(), finals)
    if c is None:
        metrics.update(available=False, passed=None,
                       na_reason="no 3\" cutout fully covered by both filters' mosaics")
        return None, metrics
    half = _S14_SIZE_ARCSEC / 2.0
    pad = half + 0.3

    def classes_for(n):
        ps, pl = cats[n]
        if ps is None or pl is None:
            return None
        rds = []
        for p, f in ((ps, sw), (pl, lw)):
            ra, de = _s14_cat_radec(_used(p, f"{f} m{n} catalogue"))
            k = _s14_in_box(ra, de, c, pad)
            rds.append((ra[k], de[k]))
        cl = _s14_classify(*rds)
        return {k: (ra[_s14_in_box(ra, de, c, half)], de[_s14_in_box(ra, de, c, half)])
                for k, (ra, de) in cl.items()}

    cut_img = {b: _s14_cutout(img[b], c, "mosaic (displayed)") for b in ("sw", "lw")}
    band_names = {"sw": sw, "lw": lw}
    frames = [dict(label="raw", note="released mosaic, nothing subtracted", classes=None,
                   bands={b: dict(image=cut_img[b][0], wcs=cut_img[b][1], model=None,
                                  background=None, residual=cut_img[b][0]) for b in ("sw", "lw")},
                   band_names=band_names)]
    for n in iters:
        bands = {}
        for b in ("sw", "lw"):
            p = prods[b][n]
            bands[b] = dict(image=cut_img[b][0], wcs=cut_img[b][1],
                            model=_s14_data(p["model"], c, f"m{n} model mosaic"),
                            background=_s14_data(p["background"], c, f"m{n} background mosaic"),
                            residual=_s14_data(p["residual"], c, f"m{n} residual mosaic"),
                            bg_kept=bool(p["background"]))
        frames.append(dict(label=f"m{n}", note=prods["sw"][n]["tag"], classes=classes_for(n),
                           bands=bands, band_names=band_names))
    m8 = _s14_m8_catalog(o)
    m8_classes = _s14_m8_classes(_used(m8, "m8 catalogue"), sw, lw, c, half) if m8 else None
    if m8_classes is not None:
        frames.append(dict(label="m8", note="m8 catalogue (forced fills excluded); images are m7",
                           classes=m8_classes,
                           bands=frames[-1]["bands"], band_names=band_names))

    # one fixed stretch per band for the whole animation, so frames compare directly
    norms = {}
    for b in ("sw", "lw"):
        # the residual mosaic is image - model (background NOT subtracted), so all four panels
        # share the image stretch: image = model + residual reads directly off the row, and the
        # background panel is the smooth part of the residual
        # sky-anchored asinh: linear to ~3 sigma above sky, logarithmic above, top at the
        # brightest pixel so saturated stars and their artifacts stay resolved, not clipped
        im = cut_img[b][0]
        sky = np.nanmedian(im)
        sig = 1.4826 * np.nanmedian(np.abs(im - sky))
        lo, hi = sky - 2.0 * sig, np.nanpercentile(im, 99.95)
        soft = float(np.clip(3.0 * sig / max(hi - lo, 1e-12), 1e-4, 0.1))
        norms[b] = ImageNormalize(vmin=lo, vmax=hi, stretch=AsinhStretch(soft))

    pil, counts = [], {}
    for fr in frames:
        fig, axes = _fig(2, 4, w=2.6, h=2.75)
        fig.subplots_adjust(left=0.05, right=0.99, bottom=0.10, top=0.84, wspace=0.04, hspace=0.06)
        _s14_frame(axes, fr, norms)
        if fr["classes"] is not None:
            k = {cls: len(v[0]) for cls, v in fr["classes"].items()}
            counts[fr["label"]] = k
            ctxt = f"   dots: {k['both']} both · {k['sw']} {sw} only · {k['lw']} {lw} only"
        else:
            ctxt = ""
        fig.suptitle(f"{o.obsid}  {fr['label']}  ({fr['note']}){ctxt}\n"
                     f"3\"x3\" at RA {c.ra.deg:.5f} Dec {c.dec.deg:+.5f};  one asinh stretch per row; "
                     f"residual = image − model (background not subtracted)",
                     fontsize=8.5)
        handles = [Line2D([], [], marker="o", ls="", ms=6, mfc=_S14_COLORS[k_], mec="none", label=lab)
                   for k_, lab in (("sw", f"{sw} only"), ("lw", f"{lw} only"), ("both", "both (same star)"))]
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=90)
        plt.close(fig)
        buf.seek(0)
        pil.append(Image.open(buf).convert("RGB").copy())
    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, f"{o.obsid}_stage14.gif")
    dur = [1200] * len(pil)
    dur[0] = dur[-1] = 2500
    # ONE palette for every frame: per-frame adaptive palettes shift the dot colours between frames
    sheet = Image.new("RGB", (pil[0].width, pil[0].height * len(pil)))
    for i, im in enumerate(pil):
        sheet.paste(im, (0, i * im.height))
    pal = sheet.quantize(colors=253, method=Image.Quantize.MEDIANCUT)
    # pin the dot colours: they cover too few pixels to survive median-cut on their own
    entries = pal.getpalette()[:253 * 3]
    for hexc in _S14_COLORS.values():
        entries += [int(hexc[i:i + 2], 16) for i in (1, 3, 5)]
    pal = Image.new("P", (1, 1)); pal.putpalette(entries)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in pil]
    q[0].save(out, save_all=True, append_images=q[1:], duration=dur, loop=0)
    metrics.update(available=True, passed=None, center_ra=float(c.ra.deg), center_dec=float(c.dec.deg),
                   n_sw_sources_final=int(nsrc), iterations=[f["label"] for f in frames],
                   background_not_kept=[f"{band_names[b]} m{n}" for n in iters for b in ("sw", "lw")
                                        if not prods[b][n]["background"]],
                   counts=counts)
    return out, metrics


# --------------------------------------------------------------------------- stage 15
# Residual maps of one ~5"x5" cutout side by side, one column per photometry tool (jicama, peppar,
# starfinder, jwst1pass) and one row per filter.  A tool with no residual map covering the cutout
# loses its column; the reason is recorded in the metrics.
_S15_SIZE_ARCSEC = 5.0
_S15_TOOLS = ("jicama", "peppar", "starfinder", "jwst1pass")
_S15_ITERS = (7, 6, 5, 4, 3, 2)
# (generation, tags): every hybrid-PSF iteration outranks every plain one (_s15_jicama)
_S15_JICAMA_GENERATIONS = (("hybrid PSF", ("hybpsf_m{n}", "resbgsub_hybpsf_m{n}")),
                           ("plain PSF", ("m{n}", "resbgsub_m{n}")))
_S15_MIN_FINITE = 0.9             # a map "covers" the cutout when >= 90% of its pixels are finite
_S15_NCAND = 40                   # seeded candidate centres tried
_S15_CLIP_PCT = 99.0              # row colour limit: this percentile of |residual| over the row


def _s15_jicama(o: Observation, filt):
    """The jicama residual mosaic for this obs+filter as a product dict, or a reason string.

    Hybrid PSF first (user rule, 2026-10-12: "use hybrid psfs when they are available"): when any
    non-quarantined hybrid-PSF residual mosaic exists, the highest hybrid iteration is shown even
    if a plain-PSF generation reaches a higher iteration -- a tile mid-re-catalogue (10678 o068:
    hybpsf m2/m3 beside the older plain m4-m7) would otherwise show the stale plain generation.
    Otherwise the highest plain iteration.  Mosaics quarantined by the pipeline
    (``..._residual_i2d_im0_badastrom*.fits``) are never shown; every quarantined tag of the
    obs+filter is returned in ``quarantined`` so the metrics say what was skipped.  jicama's residual mosaic is
    image − model; its smoothed background is NOT subtracted."""
    dirs = _field_dirs(o, f"{filt}/pipeline", "*/pipeline", "images-merged")

    def stem(tag):
        return (f"{o.obsid}_t001_nircam_clear-{filt.lower()}-merged_{tag}"
                f"_daophot_basic_mergedcat_residual_i2d")

    def find(tag):
        for d in dirs:
            g = sorted(glob.glob(f"{d}/{stem(tag)}.fits"))
            if g:
                return g[-1]
        return None

    # every quarantined residual mosaic of this obs+filter, whichever generation is shown
    quarantined = [t.format(n=n) for _, tags in _S15_JICAMA_GENERATIONS for n in _S15_ITERS
                   for t in tags
                   if any(glob.glob(f"{d}/{stem(t.format(n=n))}_im0_badastrom*.fits") for d in dirs)]
    for generation, tags in _S15_JICAMA_GENERATIONS:
        for n in _S15_ITERS:
            for tag in (t.format(n=n) for t in tags):
                path = find(tag)
                if path:
                    return dict(tool="jicama", kind="mosaic", path=path, wcs_path=path,
                                iteration=f"m{n}", tag=tag, generation=generation,
                                quarantined=quarantined)
    if quarantined:
        return (f"every jicama residual mosaic is quarantined (`*_im0_badastrom`: "
                f"{', '.join(quarantined)})")
    return "no jicama residual mosaic (`*-merged_<tag>_daophot_basic_mergedcat_residual_i2d.fits`)"


# Frames of the same exposure that carry the realigned WCS, in order of preference.  The pipeline
# writes the alignment into these (``RAOFFSET``/``DEOFFSET`` in the SCI header, from
# fix_alignment); the ``_cal`` frame keeps the guide-star pointing WCS, which sits 0.2-0.3" off the
# released mosaics on 10678 and brick o001 and 7.9" off on cloudc o002 (JWST-GC/data-qa#6).
_S15_ALIGNED_SUFFIXES = ("destreak_o{obs}_crf", "align_o{obs}_crf", "destreak", "align")


def _s15_aligned_frame(cal, obs):
    """The realigned frame of ``cal``'s exposure (same detector grid, SCI header carrying
    ``RAOFFSET``), or None.  A same-named frame without ``RAOFFSET`` is skipped: cloudc's stale
    ``align_o002_crf`` predates the realignment and its WCS misses the mosaic as well."""
    from astropy.io import fits
    if not cal.endswith("_cal.fits"):
        return None
    root = cal[: -len("_cal.fits")]
    for suf in _S15_ALIGNED_SUFFIXES:
        p = f"{root}_{suf.format(obs=obs)}.fits"
        if not os.path.isfile(p):
            continue
        try:
            hdr = fits.getheader(p, "SCI")
        except (OSError, KeyError):
            continue
        if hdr.get("RAOFFSET") is not None:
            return p
    return None


def _s15_peppar(o: Observation, filt):
    """Every peppar per-frame residual for this obs+filter, as a list of product dicts (one per
    frame), or a reason string.  The residual FITS hold only a bare image on the cal frame's pixel
    grid.  The units come from the cal frame (``unit_path``); the WCS comes from the realigned
    frame of the same exposure when there is one (``_s15_aligned_frame``), else from the cal frame,
    whose pointing WCS does not match the released mosaics (``wcs_aligned`` says which)."""
    pdir = _peppar_dir(o, filt)
    if pdir is None:
        return "no peppar directory for this filter"
    prefix = f"jw{int(o.program):05d}{o.obs}"          # obs-scoping for the flat layout
    for pat, it in (("*_res_FINAL.fits", "FINAL"), ("*_iter1_res.fits", "iter1")):
        hits = [p for p in _peppar_glob(pdir, pat)
                if os.path.basename(p).startswith(prefix)]
        if not hits:
            continue
        out = []
        for p in hits:
            stem = p[: -len(pat) + 1]                   # drop the suffix after the '*'
            cal = _peppar_cal_for_cat(stem + "_iter1_cat.fits")
            if cal:
                aligned = _s15_aligned_frame(cal, o.obs)
                ver = _peppar_version(pdir)
                out.append(dict(tool="peppar", kind="frame", path=p, wcs_path=aligned or cal,
                                unit_path=cal, wcs_aligned=aligned is not None, iteration=it,
                                peppar_version=ver,
                                tag=(f"v3.0, single frame, {it}" if ver == "v3.0"
                                     else f"single frame, {it}")))
        if out:
            return out
        return f"peppar {it} residuals found but none maps to a cal frame (no WCS)"
    return "no peppar per-frame residuals (`*_res_FINAL.fits` / `*_iter1_res.fits`)"


def _s15_starfinder(o: Observation, filt):
    """A StarFinder residual image for this obs+filter, or a reason string.  Shallow, obs-scoped
    globs only: the one StarFinder residual on disk today (sickle F480M) sits in a
    ``v4_tainted_backup_*`` directory and is deliberately not picked up."""
    pats = [f"starfinder/o{o.obs}/{filt}/*resid*.fits", f"starfinder/{filt}/*o{o.obs}*resid*.fits",
            f"{filt}/starfinder*{o.obsid}*resid*.fits", f"{filt}/pipeline/*{o.obsid}*starfinder*resid*.fits"]
    for pat in pats:
        hits = _fglob(o, pat)
        if hits:
            return dict(tool="starfinder", kind="mosaic", path=hits[-1], wcs_path=hits[-1],
                        iteration="", tag="")
    return "no StarFinder residual images on disk"


def _s15_jwst1pass(o: Observation, filt):
    """A jwst1pass residual image for this obs+filter, or a reason string.  jwst1pass writes PSF
    grids (``*_psf.fits``), ``LOG.psfperts.fits`` (PSF-perturbation residuals, not sky residuals)
    and catalogues; no residual images exist yet (2026-10-13), so this normally returns the reason."""
    base = f"{_JWST1PASS_ROOTS.get(o.field, _JWST1PASS_DEFAULT_ROOT)}/{o.field}/jwst1pass/{filt}/o{o.obs}"
    for pat in (f"{base}/*resid*.fits", f"{base}/*/*resid*.fits", f"{base}/*_res.fits"):
        hits = [h for h in sorted(glob.glob(pat)) if "psfperts" not in os.path.basename(h)]
        if hits:
            return dict(tool="jwst1pass", kind="mosaic", path=hits[-1], wcs_path=hits[-1],
                        iteration="", tag="")
    return "no residual images written by jwst1pass (PSF grids and catalogues only)"


_S15_FINDERS = {"jicama": _s15_jicama, "peppar": _s15_peppar,
                "starfinder": _s15_starfinder, "jwst1pass": _s15_jwst1pass}


class _S15Map:
    """An open residual map: memory-mapped data, its celestial WCS, its unit and the factor that
    brings it to that unit.

    peppar fits each cal frame divided by its ``PHOTMJSR`` (DN/s): on 10678 o066 and brick o001,
    SW and LW, the peppar ``_iter1_orig`` image is the cal SCI plane times 1/PHOTMJSR to 7 digits.
    Its residuals are therefore multiplied back by the cal frame's PHOTMJSR to put them in the
    cal frame's MJy/sr, the unit of the jicama mosaics."""

    def __init__(self, prod):
        import warnings
        from astropy.io import fits
        from astropy.wcs import WCS, FITSFixedWarning
        self.prod = prod
        self.hdul = fits.open(prod["path"], memmap=True)
        hdu = self.hdul["SCI"] if "SCI" in self.hdul else next(
            h for h in self.hdul if getattr(h, "data", None) is not None and h.data.ndim == 2)
        self.data = hdu.data
        self.scale = 1.0
        self.wcs_offset = None          # (RAOFFSET, DEOFFSET) of a separate WCS frame, arcsec
        if prod["wcs_path"] == prod["path"]:
            hdr = hdu.header
            self.unit = str(hdr.get("BUNIT", "") or "").strip()
        else:                       # peppar: unit from the cal frame, WCS from the aligned frame
            hdr = fits.getheader(prod["wcs_path"], "SCI")
            uhdr = fits.getheader(prod.get("unit_path") or prod["wcs_path"], "SCI")
            if hdr.get("RAOFFSET") is not None:
                self.wcs_offset = (float(hdr["RAOFFSET"]), float(hdr.get("DEOFFSET", float("nan"))))
            photmjsr = uhdr.get("PHOTMJSR")
            if photmjsr:
                self.scale = float(photmjsr)
                self.unit = str(uhdr.get("BUNIT", "") or "MJy/sr").strip()
            else:
                self.unit = "DN/s"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            self.wcs = WCS(hdr).celestial
        self.ny, self.nx = self.data.shape

    def close(self):
        self.hdul.close()

    def covers(self, c, half_pix):
        """Cheap footprint test: is the full cutout inside the array?  The linear WCS core screens
        first (with a margin for the distortion), because the SIP inverse of a cal frame does not
        converge for points far off the detector."""
        if not self.wcs.has_celestial:
            return False
        x, y = self.wcs.wcs_world2pix([[c.ra.deg, c.dec.deg]], 0)[0]
        m = half_pix - 50.0
        if not ((m <= x <= self.nx - 1 - m) and (m <= y <= self.ny - 1 - m)):
            return False
        x, y = self.wcs.world_to_pixel(c)
        return (half_pix <= x <= self.nx - 1 - half_pix) and (half_pix <= y <= self.ny - 1 - half_pix)

    def cutout(self, c):
        """(data, wcs) of the _S15_SIZE_ARCSEC cutout, or None when it misses the map or is mostly
        blank."""
        from astropy.nddata import Cutout2D, NoOverlapError
        import astropy.units as u
        if not self.wcs.has_celestial:
            return None
        try:
            co = Cutout2D(self.data, c, _S15_SIZE_ARCSEC * u.arcsec, wcs=self.wcs, mode="partial",
                          fill_value=np.nan)
        except NoOverlapError:
            return None
        d = np.array(co.data, dtype="float32") * np.float32(self.scale)
        if np.isfinite(d).mean() < _S15_MIN_FINITE:
            return None
        return d, co.wcs

    def pixscale(self):
        from astropy.wcs.utils import proj_plane_pixel_scales
        return float(np.mean(proj_plane_pixel_scales(self.wcs)) * 3600.0)


def _s15_open(prods):
    """Open every product, skipping files that will not open or carry no celestial WCS."""
    out = []
    for p in prods:
        try:
            m = _S15Map(p)
        except (OSError, ValueError, KeyError, StopIteration):
            continue
        if m.wcs.has_celestial:
            out.append(m)
        else:
            m.close()
    return out


def _s15_cover(maps, c):
    """The first map (sorted order) whose cutout around ``c`` is >= 90% finite, with its cutout."""
    for m in maps:
        half_pix = 0.5 * _S15_SIZE_ARCSEC / m.pixscale()
        if not m.covers(c, half_pix):
            continue
        cut = m.cutout(c)
        if cut is not None:
            return m, cut
    return None, None


def _s15_candidates(o, sw, opened, rng):
    """Seeded candidate centres: random SW sources from the jicama catalogue of the displayed
    iteration when it exists, else random positions inside the first SW map's footprint."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    jm = opened.get(("jicama", sw)) or []
    cat = _s14_perfilter_catalog(o, sw, jm[0].prod["tag"]) if jm else None
    if cat:
        ra, de = _s14_cat_radec(cat)
        ok = np.isfinite(ra) & np.isfinite(de)
        ra, de = ra[ok], de[ok]
        if len(ra):
            idx = rng.choice(len(ra), size=min(_S15_NCAND, len(ra)), replace=False)
            return [SkyCoord(ra[i] * u.deg, de[i] * u.deg) for i in idx], (ra, de)
    ref = next((ms[0] for (t, f), ms in sorted(opened.items()) if f == sw and ms), None)
    if ref is None:
        return [], None
    x = rng.uniform(0.1 * ref.nx, 0.9 * ref.nx, _S15_NCAND)
    y = rng.uniform(0.1 * ref.ny, 0.9 * ref.ny, _S15_NCAND)
    return [ref.wcs.pixel_to_world(xi, yi) for xi, yi in zip(x, y)], None


def _s15_pick_center(o, sw, filters, opened, seed=None):
    """A reproducible centre (rng seeded by the obsid) that the most (tool, filter) residual maps
    cover; ties go to the candidate with the median SW source count in the box."""
    import zlib
    rng = np.random.default_rng(zlib.crc32(o.obsid.encode()) if seed is None else seed)
    cands, srcs = _s15_candidates(o, sw, opened, rng)
    half = _S15_SIZE_ARCSEC / 2.0
    scored = []
    for c in cands:
        ncov = sum(1 for f in filters for t in _S15_TOOLS
                   if opened.get((t, f)) and _s15_cover(opened[(t, f)], c)[0] is not None)
        nsrc = int(_s14_in_box(*srcs, c, half).sum()) if srcs else 0
        scored.append((ncov, nsrc, c))
    if not scored:
        return None
    best = max(s[0] for s in scored)
    if best == 0:
        return None
    keep = sorted((s for s in scored if s[0] == best), key=lambda s: s[1])
    return keep[len(keep) // 2][2]


def _s15_target_wcs(c, pixscale):
    """North-up TAN grid centred on ``c`` spanning _S15_SIZE_ARCSEC at ``pixscale`` arcsec/pix."""
    from astropy.wcs import WCS
    n = int(np.ceil(_S15_SIZE_ARCSEC / pixscale))
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [c.ra.deg, c.dec.deg]
    w.wcs.crpix = [(n + 1) / 2.0, (n + 1) / 2.0]
    w.wcs.cdelt = [-pixscale / 3600.0, pixscale / 3600.0]
    return w, (n, n)


def _s15_stats(d):
    """Median-subtracted residual RMS and 1.4826·MAD of a native-pixel cutout."""
    v = d[np.isfinite(d)]
    med = float(np.median(v))
    return dict(median=med, rms=float(np.sqrt(np.mean((v - med) ** 2))),
                mad_sigma=float(1.4826 * np.median(np.abs(v - med))), n_pix=int(v.size))


# --- extra Stage-15 figures: per-exposure 3-panel views and the merged-image catalogue overlay ---
_S15_MAX_EXPOSURES = 8            # per-exposure figures posted; the metrics keep the full count
_S15_GROUP_MAS = 40.0             # peppar detections of one star from different exposures group within this
_S15_HEAD_IN = 1.05               # inches above the panels for the suptitle and the panel titles
_S15_FRAME_RE = re.compile(r"^jw\d{5}\d{3}(\d{3})_(\d{5})_(\d{5})_(nrc[ab](?:\d|long))_")
_S15_FRAME_RES_RE = re.compile(r"-(nrc[ab](?:\d|long))_visit(\d{3})_vgroup(\d{5})_exp(\d{5})_(.+?)"
                               r"_daophot_basic(_mergedcat)?_residual\.fits$")


def _s15_frame_key(path):
    """(visit, vgroup, exp, detector) of a per-frame product from its ``jw<prog><obs><visit>_<vgroup>_
    <exp>_<det>_...`` basename, or None."""
    mo = _S15_FRAME_RE.match(os.path.basename(path))
    return mo.groups() if mo else None


def _s15_asinh_norm(img):
    """Sky-anchored asinh stretch of the reference image panels (released i2d and single exposures)."""
    from astropy.visualization import ImageNormalize, AsinhStretch
    sky = np.nanmedian(img)
    sig = 1.4826 * np.nanmedian(np.abs(img - sky))
    lo, hi = sky - 2.0 * sig, np.nanpercentile(img, 99.95)
    soft = float(np.clip(3.0 * sig / max(hi - lo, 1e-12), 1e-4, 0.1))
    return ImageNormalize(vmin=lo, vmax=hi, stretch=AsinhStretch(soft))


def _s15_jicama_frame_index(o: Observation, filt):
    """{(det, visit, vgroup, exp): {(tag, mergedcat): path}} of the per-frame jicama residuals of
    this obs+filter.  One directory listing per directory, not one glob per frame and tag."""
    idx = {}
    for d in _field_dirs(o, f"{filt}/pipeline", "*/pipeline", "images-merged"):
        pat = (f"{d}/{o.obsid}_t*_nircam_clear-{filt.lower()}-nrc*_visit*_vgroup*_exp*"
               f"_daophot_basic*_residual.fits")
        for p in sorted(glob.glob(pat)):
            mo = _S15_FRAME_RES_RE.search(os.path.basename(p))
            if mo:
                det, visit, vgroup, exp, tag, merged = mo.groups()
                idx.setdefault((det, visit, vgroup, exp), {}).setdefault((tag, bool(merged)), p)
    return idx


def _s15_frame_tags(shown, quarantined=()):
    """jicama tags to try for a per-frame residual: the tag of the displayed mosaic first, then the
    same hybrid-before-plain, highest-iteration order the mosaic finder uses, skipping quarantined
    tags.  The pipeline retires the per-frame files of superseded iterations, so the displayed tag
    is often the only one left."""
    tags = [t.format(n=n) for _, ts in _S15_JICAMA_GENERATIONS for n in _S15_ITERS for t in ts]
    skip = set(quarantined) - {shown}       # a quarantined copy can sit beside the shown mosaic's tag
    return [t for t in dict.fromkeys(([shown] if shown else []) + tags) if t not in skip]


def _s15_jicama_frame(index, key, tags):
    """The per-frame jicama residual product for frame ``key`` = (visit, vgroup, exp, det), or None.
    Per tag the merged-catalogue fit (the one the mosaic is built from) outranks the frame's
    own-catalogue fit; ``variant`` says which one it is."""
    visit, vgroup, exp, det = key
    have = index.get((det, visit, vgroup, exp)) or {}
    for tag in tags:
        for merged in (True, False):
            p = have.get((tag, merged))
            if p:
                return dict(tool="jicama", kind="frame", path=p, wcs_path=p, iteration="", tag=tag,
                            variant="merged-catalogue fit" if merged else "own-catalogue fit")
    return None


def _s15_open_one(prod):
    """One ``_S15Map`` or None when the file will not open or carries no celestial WCS."""
    maps = _s15_open([prod])
    return maps[0] if maps else None


def _s15_exposure_figures(o: Observation, filters, c, opened, metrics):
    """One figure per exposure that covers the cutout: for each filter row, the exposure's own
    image (the realigned frame the peppar WCS comes from), its jicama per-frame residual and its
    peppar residual, on the same 5" cutout as the primary figure.  Returns ``[(label, png)]``;
    ``metrics`` gains ``n_exposures`` / ``n_exposures_shown`` / ``per_exposure``."""
    from matplotlib.colors import Normalize
    from reproject import reproject_interp
    exposures = {}               # (visit, vgroup, exp) -> {filter: (peppar map, cutout, detector)}
    for f in filters:
        for m in opened.get(("peppar", f)) or []:
            key = _s15_frame_key(m.prod["path"])
            if key is None or f in exposures.get(key[:3], {}):
                continue
            if not m.covers(c, 0.5 * _S15_SIZE_ARCSEC / m.pixscale()):
                continue
            cut = m.cutout(c)
            if cut is not None:
                exposures.setdefault(key[:3], {})[f] = (m, cut, key[3])
    metrics.update(n_exposures=len(exposures), n_exposures_shown=0, per_exposure=[])
    if not exposures:
        metrics["exposures_na_reason"] = "no peppar single-frame residual covers the cutout"
        return []
    jidx, jtags = {}, {}
    for f in filters:
        jm = opened.get(("jicama", f)) or []
        if jm:
            jidx[f] = _s15_jicama_frame_index(o, f)
            jtags[f] = _s15_frame_tags(jm[0].prod.get("tag"), jm[0].prod.get("quarantined") or ())
    keys = sorted(exposures)[:_S15_MAX_EXPOSURES]
    out = []
    for i, ek in enumerate(keys, start=1):
        rows = [f for f in filters if f in exposures[ek]]
        total_h = 2.85 * len(rows) + _S15_HEAD_IN
        fig, axes = _fig(len(rows), 3, w=2.7, h=total_h / len(rows))
        fig.subplots_adjust(left=0.06, right=0.90, bottom=0.04, top=1.0 - _S15_HEAD_IN / total_h,
                            wspace=0.05, hspace=0.30)
        rec = {}
        srcs = []
        for row, f in enumerate(rows):
            pm, pcut, det = exposures[ek][f]
            frame_prod = dict(path=pm.prod["wcs_path"], wcs_path=pm.prod["wcs_path"])
            img = _s15_open_one(frame_prod)
            icut = img.cutout(c) if img is not None else None
            jprod = _s15_jicama_frame(jidx.get(f, {}), ek + (det,), jtags.get(f, []))
            jmap = _s15_open_one(jprod) if jprod else None
            jcut = jmap.cutout(c) if jmap is not None else None
            native = [m for m in (pm, img, jmap) if m is not None]
            tw, shape = _s15_target_wcs(c, min(m.pixscale() for m in native))
            for m, role in ((pm, "peppar residual"), (img, "exposure image"), (jmap, "jicama frame residual")):
                if m is not None:
                    _used(m.prod["path"], f"{f} {ek[0]}/{ek[1]}/{ek[2]} {role} (displayed)")
            shown = {}
            for name, cut in (("jicama", jcut), ("peppar", pcut)):
                if cut is not None:
                    shown[name] = reproject_interp(cut, tw, shape_out=shape)[0]
            pool = (np.concatenate([np.abs(v[np.isfinite(v)]) for v in shown.values()])
                    if shown else np.array([1.0]))
            vlim = float(np.nanpercentile(pool, _S15_CLIP_PCT)) if pool.size else 1.0
            norm = Normalize(-(vlim if vlim > 0 else 1.0), vlim if vlim > 0 else 1.0)
            ax = axes[row][0]
            ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("0.85")
            if icut is not None:
                ri = reproject_interp(icut, tw, shape_out=shape)[0]
                ax.imshow(ri, origin="lower", cmap="gray", interpolation="nearest",
                          norm=_s15_asinh_norm(ri))
            else:
                ax.text(0.5, 0.5, "no exposure image\ncovers here", ha="center", va="center",
                        transform=ax.transAxes, fontsize=9, color="0.35")
            ax.set_title(f"{f} exposure image\n{det.upper()} (asinh)", fontsize=8)
            ax.set_ylabel(f, fontsize=10)
            im = None
            units = set()
            frec = {}
            for col, (name, m, cut) in enumerate((("jicama", jmap, jcut), ("peppar", pm, pcut)), start=1):
                ax = axes[row][col]
                ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("0.85")
                if cut is not None:
                    im = ax.imshow(shown[name], origin="lower", cmap="RdBu_r", norm=norm,
                                   interpolation="nearest")
                    st = _s15_stats(cut[0])
                    units.add(m.unit or "unitless")
                    stem = os.path.basename(m.prod["path"]).replace(".fits", "")
                    stem = stem if len(stem) <= 34 else "…" + stem[-33:]
                    lab = (f"jicama frame ({m.prod['tag']}, {m.prod['variant']})" if name == "jicama"
                           else ("peppar v3.0 single frame" if m.prod.get("peppar_version") == "v3.0"
                                 else "peppar single frame"))
                    ax.set_title(f"{lab}\n{stem}", fontsize=7)
                    ax.text(0.03, 0.03, f"median {st['median']:.3g}\nRMS {st['rms']:.3g}\n"
                            f"MAD-σ {st['mad_sigma']:.3g}", transform=ax.transAxes, fontsize=7,
                            va="bottom", bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.5))
                    frec[name] = dict(file=os.path.basename(m.prod["path"]), unit=m.unit,
                                      rms=st["rms"], mad_sigma=st["mad_sigma"], median=st["median"],
                                      n_pix=st["n_pix"], **({"tag": m.prod["tag"],
                                                             "variant": m.prod["variant"]}
                                                            if name == "jicama" else {}))
                    srcs.append(f"jicama-{m.prod['tag']}" if name == "jicama"
                                else ("peppar v3.0" if m.prod.get("peppar_version") == "v3.0" else "peppar"))
                else:
                    why = ("no per-frame jicama residual on disk" if name == "jicama" and jprod is None
                           else f"no {name}\nresidual here")
                    ax.text(0.5, 0.5, why, ha="center", va="center", transform=ax.transAxes,
                            fontsize=9, color="0.35")
                    ax.set_title(name, fontsize=8)
                    frec[name] = None
            if im is not None:
                pos = axes[row][-1].get_position()
                cax = fig.add_axes([pos.x1 + 0.01, pos.y0, 0.012, pos.height])
                cb = fig.colorbar(im, cax=cax)
                cb.set_label(f"residual [{units.pop() if len(units) == 1 else 'mixed'}]", fontsize=8)
                cb.ax.tick_params(labelsize=7)
            frec["detector"] = det
            frec["image_file"] = os.path.basename(frame_prod["path"]) if icut is not None else None
            rec[f] = frec
            for m in native:
                if m is not pm:
                    m.close()
        fig.suptitle(f"{o.obsid}  exposure {i} of {len(exposures)}: visit {ek[0]}, group {ek[1]}, "
                     f"exp {ek[2]}\n{_S15_SIZE_ARCSEC:.0f}\"×{_S15_SIZE_ARCSEC:.0f}\" at RA "
                     f"{c.ra.deg:.5f} Dec {c.dec.deg:+.5f} (north up), the primary figure's cutout\n"
                     f"one symmetric linear scale per row (±{_S15_CLIP_PCT:.0f}th pct |residual|); "
                     f"residuals as written (no median removed)", fontsize=8)
        fig.text(0.5, 0.002, "Data source: exposure image, " + ", ".join(dict.fromkeys(srcs)),
                 ha="center", fontsize=7.5, color="0.4")
        png = _save(fig, f"{o.obsid}_stage15_exp{ek[0]}_{ek[1]}_{ek[2]}.png")
        out.append((f"exposure {i}/{len(exposures)} (visit {ek[0]}, {ek[1]}_{ek[2]})", png))
        metrics["per_exposure"].append(dict(exposure="_".join(ek), filters=rec))
    metrics["n_exposures_shown"] = len(out)
    return out


def _s15_peppar_cat(res_path):
    """The per-frame peppar catalogue that goes with a ``*_res_FINAL.fits`` / ``*_iter1_res.fits``
    residual (``*_cat_FINAL.fits`` and ``*_iter1_cat.fits`` hold the same rows), or None."""
    for suffix, cats in (("_res_FINAL.fits", ("_cat_FINAL.fits", "_iter1_cat.fits")),
                         ("_iter1_res.fits", ("_iter1_cat.fits",))):
        if res_path.endswith(suffix):
            for cat in cats:
                p = res_path[: -len(suffix)] + cat
                if os.path.isfile(p):
                    return p
    return None


def _s15_peppar_groups(maps, c, half, tol_mas=_S15_GROUP_MAS):
    """peppar has no merged catalogue for these tiles, so build one for the overlay: the per-frame
    catalogues of every exposure are mapped to the sky through the realigned frame WCS and the
    detections inside the box are grouped single-link within ``tol_mas``.  Returns (ra, dec, n_det,
    n_exp, n_frames): one entry per group at its mean position, the detections and distinct
    exposures in it, and the number of frames that contributed."""
    from astropy.table import Table
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    margin = 0.3                                    # arcsec beyond the box so edge groups are whole
    dx, dy, ex = [], [], []
    nframes = 0
    cosd = np.cos(np.deg2rad(c.dec.deg))
    for m in maps:
        cat = _s15_peppar_cat(m.prod["path"])
        key = _s15_frame_key(m.prod["path"])
        if cat is None or key is None:
            continue
        px, py = m.wcs.wcs_world2pix([[c.ra.deg, c.dec.deg]], 0)[0]
        lim = (half + margin) / m.pixscale() + 50.0   # linear-WCS screen; the SIP shifts tens of pixels
        if not (-lim <= px <= m.nx - 1 + lim and -lim <= py <= m.ny - 1 + lim):
            continue
        try:
            t = Table.read(cat)
        except (OSError, ValueError):
            continue
        if not {"x_fit", "y_fit"} <= set(t.colnames):
            continue
        x = np.asarray(t["x_fit"], float)
        y = np.asarray(t["y_fit"], float)
        ok = np.isfinite(x) & np.isfinite(y)
        ra, de = m.wcs.all_pix2world(x[ok], y[ok], 0)          # peppar x/y are 0-based pixels
        sel = _s14_in_box(ra, de, c, half + margin)
        if not sel.any():
            continue
        nframes += 1
        dx.append((ra[sel] - c.ra.deg) * cosd * 3600.0)
        dy.append((de[sel] - c.dec.deg) * 3600.0)
        ex.append(np.full(int(sel.sum()), "_".join(key[:3])))
    if not dx:
        return np.array([]), np.array([]), np.array([], int), np.array([], int), 0
    dx, dy, ex = np.concatenate(dx), np.concatenate(dy), np.concatenate(ex)
    pairs = np.array(sorted(cKDTree(np.c_[dx, dy]).query_pairs(tol_mas / 1000.0)), dtype=int).reshape(-1, 2)
    n = dx.size
    g = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)),
                             directed=False)[1]
    ng = int(g.max()) + 1
    cnt = np.bincount(g, minlength=ng)
    gx = np.bincount(g, weights=dx, minlength=ng) / cnt
    gy = np.bincount(g, weights=dy, minlength=ng) / cnt
    nexp = np.array([len(set(ex[g == k])) for k in range(ng)])
    inbox = (np.abs(gx) < half) & (np.abs(gy) < half)
    return (c.ra.deg + gx[inbox] / (cosd * 3600.0), c.dec.deg + gy[inbox] / 3600.0,
            cnt[inbox], nexp[inbox], nframes)


def _s15_overlay_figure(o: Observation, filters, c, opened, ref_cut, metrics):
    """The released i2d cutout per filter with the peppar groups (circles) and jicama catalogue
    sources (crosses) in the same 5" box, like the catalogue-on-mosaic views of data-qa#313.
    Returns ``[(label, png)]`` (empty when no filter has an i2d cutout) and sets ``metrics['overlay']``."""
    from astropy.wcs.utils import proj_plane_pixel_scales
    from matplotlib.lines import Line2D
    from reproject import reproject_interp
    panels = [f for f in filters if f in ref_cut]
    if not panels:
        return []
    half = _S15_SIZE_ARCSEC / 2.0
    total_h = 4.6 + _S15_HEAD_IN + 0.6
    fig, axes = _fig(1, len(panels), w=4.6, h=total_h)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.6 / total_h, top=1.0 - _S15_HEAD_IN / total_h,
                        wspace=0.06)
    ov = {}
    for ax, f in zip(axes[0], panels):
        rd, rw = ref_cut[f]
        scale = float(np.mean(proj_plane_pixel_scales(rw)) * 3600.0)
        tw, shape = _s15_target_wcs(c, scale)
        ri = reproject_interp((rd, rw), tw, shape_out=shape)[0]
        ax.imshow(ri, origin="lower", cmap="gray", interpolation="nearest", norm=_s15_asinh_norm(ri))
        ax.set_xticks([]); ax.set_yticks([])
        rec = dict(group_tol_mas=_S15_GROUP_MAS)
        handles = []
        pm = opened.get(("peppar", f)) or []
        if pm:
            ra, de, ndet, nexp, nfr = _s15_peppar_groups(pm, c, half)
            px, py = tw.world_to_pixel_values(ra, de)
            ax.scatter(px, py, s=70, facecolors="none", edgecolors="#4cff2e", linewidths=1.0)
            handles.append(Line2D([], [], marker="o", ls="", mfc="none", mec="#4cff2e", mew=1.0,
                                  label=f"peppar: {len(ra)} groups from {nfr} frames"))
            rec.update(n_peppar_groups=int(len(ra)), n_peppar_frames=int(nfr),
                       n_peppar_groups_ge2_exposures=int((nexp >= 2).sum()))
        jm = opened.get(("jicama", f)) or []
        cat = _s14_perfilter_catalog(o, f, jm[0].prod["tag"]) if jm else None
        if cat:
            ra, de = _s14_cat_radec(_used(cat, f"{f} jicama catalogue (overlay)"))
            ok = np.isfinite(ra) & np.isfinite(de)
            ra, de = ra[ok], de[ok]
            sel = _s14_in_box(ra, de, c, half)
            px, py = tw.world_to_pixel_values(ra[sel], de[sel])
            ax.scatter(px, py, s=45, marker="x", c="#35e0ff", linewidths=1.1)
            handles.append(Line2D([], [], marker="x", ls="", mec="#35e0ff", mew=1.1,
                                  label=f"jicama {jm[0].prod['tag']}: {int(sel.sum())} sources"))
            rec.update(n_jicama=int(sel.sum()), jicama_tag=jm[0].prod["tag"],
                       jicama_catalog=os.path.basename(cat))
        ax.set_xlim(-0.5, shape[1] - 0.5); ax.set_ylim(-0.5, shape[0] - 0.5)
        ax.set_title(f"{f} released i2d (asinh)", fontsize=9)
        if handles:
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), fontsize=7.5,
                      frameon=False, handletextpad=0.3)
        ov[f] = rec
    if not any(len(r) > 1 for r in ov.values()):
        import matplotlib.pyplot as plt
        plt.close(fig)
        return []
    fig.suptitle(f"{o.obsid}  released i2d with peppar (○) and jicama (×) catalogues\n"
                 f"{_S15_SIZE_ARCSEC:.0f}\"×{_S15_SIZE_ARCSEC:.0f}\" at RA {c.ra.deg:.5f} "
                 f"Dec {c.dec.deg:+.5f} (north up), the primary figure's cutout\n"
                 f"peppar writes no merged catalogue: its per-frame detections are grouped within "
                 f"{_S15_GROUP_MAS:.0f} mas", fontsize=8)
    fig.text(0.5, 0.002, "Data source: released i2d, peppar per-frame catalogues, jicama merged catalogue",
             ha="center", fontsize=7.5, color="0.4")
    metrics["overlay"] = ov
    return [("catalogue overlay on the released i2d", _save(fig, f"{o.obsid}_stage15_overlay.png"))]


def stage15_residual_comparison(o: Observation, sw, lw):
    """Residual maps of one 5"x5" cutout from every photometry tool that wrote one.

    Rows: the SW and LW filter.  Columns: the released i2d (reference, own asinh stretch) and then
    one column per tool with a residual map covering the cutout (jicama mosaic of the highest
    iteration, one peppar single-frame residual, StarFinder, jwst1pass).  A tool missing in every
    row loses its column.  Each residual cutout is shown as written, with no median or pedestal
    removed (jicama keeps its background in the residual, peppar subtracts it), resampled onto one
    north-up grid per row; all residual panels in a row share one symmetric linear colour scale."""
    from matplotlib.colors import Normalize
    from reproject import reproject_interp
    metrics = dict(stage=15, sw=sw, lw=lw)
    filters = [f for f in (sw, lw) if f]
    found, missing = {}, {}
    for t in _S15_TOOLS:
        per = {}
        reasons = []
        for f in filters:
            r = _S15_FINDERS[t](o, f)
            if isinstance(r, str):
                reasons.append((f, r))
            else:
                per[f] = r if isinstance(r, list) else [r]
        if per:
            found[t] = per
        else:                                   # one reason when every filter gives the same one
            texts = {r for _, r in reasons}
            missing[t] = texts.pop() if len(texts) == 1 else "; ".join(f"{f}: {r}" for f, r in reasons)
    if len(found) < 2:
        metrics.update(available=False, passed=None, tools_present=sorted(found, key=_S15_TOOLS.index),
                       tools_missing=missing,
                       na_reason=f"fewer than two tools wrote a residual map for this tile "
                                 f"(present: {', '.join(found) or 'none'})")
        return None, metrics
    opened = {(t, f): _s15_open(ps) for t, per in found.items() for f, ps in per.items()}
    try:
        c = _s15_pick_center(o, sw, filters, opened)
        if c is None:
            metrics.update(available=False, passed=None, tools_present=[], tools_missing=missing,
                           na_reason="no 5\" cutout is covered by any tool's residual map")
            return None, metrics
        cuts = {}
        for (t, f), maps in opened.items():
            m, cut = _s15_cover(maps, c)
            if m is not None:
                cuts[(t, f)] = (m, cut)
        present = [t for t in _S15_TOOLS if any((t, f) in cuts for f in filters)]
        for t in found:
            if t not in present:
                missing[t] = "no residual map of this tool covers the cutout centre"
        metrics.update(center_ra=float(c.ra.deg), center_dec=float(c.dec.deg),
                       tools_present=present, tools_missing=missing)
        if len(present) < 2:
            metrics.update(available=False, passed=None,
                           na_reason=f"fewer than two tools cover the chosen cutout "
                                     f"(present: {', '.join(present) or 'none'})")
            return None, metrics
        ref = {f: _mosaic_path(o, f) for f in filters}
        ref_cut = {}
        for f, p in ref.items():
            if p:
                rm = _s15_open([dict(path=p, wcs_path=p)])
                if rm:
                    rc = rm[0].cutout(c)
                    if rc is not None:
                        _used(p, f"{f} released mosaic (reference)")
                        ref_cut[f] = rc
                    rm[0].close()
        has_ref = bool(ref_cut)
        ncol = len(present) + (1 if has_ref else 0)
        fig, axes = _fig(len(filters), ncol, w=2.7, h=2.85)
        fig.subplots_adjust(left=0.06, right=0.90, bottom=0.04, top=0.84, wspace=0.05, hspace=0.22)
        per_tool = {t: {} for t in present}
        for row, f in enumerate(filters):
            row_maps = [cuts[(t, f)][0] for t in present if (t, f) in cuts]
            scale = min(m.pixscale() for m in row_maps) if row_maps else 0.031
            tw, shape = _s15_target_wcs(c, scale)
            shown, units = {}, set()
            for t in present:
                if (t, f) not in cuts:
                    continue
                m, (d, w) = cuts[(t, f)]
                _used(m.prod["path"], f"{f} {t} residual (displayed)")
                if m.prod.get("unit_path") and m.prod["unit_path"] != m.prod["wcs_path"]:
                    _used(m.prod["unit_path"], f"{f} {t} cal frame (unit)")
                    _used(m.prod["wcs_path"], f"{f} {t} aligned frame (WCS)")
                elif m.prod["wcs_path"] != m.prod["path"]:
                    _used(m.prod["wcs_path"], f"{f} {t} cal frame (WCS + unit)")
                st = _s15_stats(d)
                rs, _ = reproject_interp((d, w), tw, shape_out=shape)
                shown[t] = rs
                units.add(m.unit or "unitless")
                per_tool[t][f] = dict(file=os.path.basename(m.prod["path"]), iteration=m.prod["iteration"],
                                      tag=m.prod.get("tag"), generation=m.prod.get("generation"),
                                      quarantined_skipped=list(m.prod.get("quarantined") or []),
                                      unit=m.unit, rms=st["rms"], mad_sigma=st["mad_sigma"],
                                      median=st["median"], n_pix=st["n_pix"],
                                      native_pixscale_arcsec=m.pixscale(),
                                      **({"wcs_file": os.path.basename(m.prod["wcs_path"]),
                                          "wcs_aligned": bool(m.prod.get("wcs_aligned")),
                                          "wcs_raoffset_arcsec": (m.wcs_offset or (None, None))[0],
                                          "wcs_deoffset_arcsec": (m.wcs_offset or (None, None))[1]}
                                         if m.prod["wcs_path"] != m.prod["path"] else {}))
            pool = np.concatenate([np.abs(v[np.isfinite(v)]) for v in shown.values()]) if shown else np.array([1.0])
            vlim = float(np.nanpercentile(pool, _S15_CLIP_PCT)) if pool.size else 1.0
            vlim = vlim if vlim > 0 else 1.0
            norm = Normalize(-vlim, vlim)
            col = 0
            if has_ref:
                ax = axes[row][col]; col += 1
                ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("0.85")
                if f in ref_cut:
                    rd, rw = ref_cut[f]
                    ri, _ = reproject_interp((rd, rw), tw, shape_out=shape)
                    ax.imshow(ri, origin="lower", cmap="gray", interpolation="nearest",
                              norm=_s15_asinh_norm(ri))
                else:
                    ax.text(0.5, 0.5, "no i2d", ha="center", va="center", transform=ax.transAxes,
                            fontsize=9, color="0.35")
                ax.set_title(f"{f} released i2d\n(asinh, reference)", fontsize=8)
                ax.set_ylabel(f, fontsize=10)
            im = None
            for t in present:
                ax = axes[row][col]; col += 1
                ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("0.85")
                if t in shown:
                    im = ax.imshow(shown[t], origin="lower", cmap="RdBu_r", norm=norm,
                                   interpolation="nearest")
                    pt = per_tool[t][f]
                    stem = pt["file"].replace(".fits", "")
                    stem = stem if len(stem) <= 34 else "…" + stem[-33:]
                    it = cuts[(t, f)][0].prod["tag"] or pt["iteration"]
                    if pt.get("generation"):
                        it += f", {pt['generation']}"
                    ax.set_title(f"{t}" + (f" ({it})" if it else "") + f"\n{stem}", fontsize=7)
                    ax.text(0.03, 0.03, f"median {pt['median']:.3g}\nRMS {pt['rms']:.3g}\nMAD-σ {pt['mad_sigma']:.3g}",
                            transform=ax.transAxes, fontsize=7, va="bottom",
                            bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.5))
                else:
                    ax.text(0.5, 0.5, f"no {t}\nresidual here", ha="center", va="center",
                            transform=ax.transAxes, fontsize=9, color="0.35")
                    ax.set_title(t, fontsize=8)
                if col == 1:
                    ax.set_ylabel(f, fontsize=10)
            if im is not None:
                pos = axes[row][-1].get_position()
                cax = fig.add_axes([pos.x1 + 0.01, pos.y0, 0.012, pos.height])
                cb = fig.colorbar(im, cax=cax)
                ulab = units.pop() if len(units) == 1 else "mixed: " + ", ".join(sorted(units))
                cb.set_label(f"residual [{ulab}]", fontsize=8)
                cb.ax.tick_params(labelsize=7)
        miss = "; ".join(f"{t}: {r}" for t, r in missing.items())
        fig.suptitle(f"{o.obsid}  residual maps by tool — {_S15_SIZE_ARCSEC:.0f}\"×{_S15_SIZE_ARCSEC:.0f}\" "
                     f"at RA {c.ra.deg:.5f} Dec {c.dec.deg:+.5f} (north up)\n"
                     f"one symmetric linear scale per row (±{_S15_CLIP_PCT:.0f}th pct |residual|); "
                     f"residuals as written (no median removed)"
                     + (f"\nskipped — {miss}" if miss else ""), fontsize=8)
        # own footer: peppar residual basenames carry no "peppar" token for _annotate_sources
        srcs = (["released i2d"] if has_ref else []) + [
            f"{t}-{cuts[(t, f)][0].prod['iteration']}" if t == "jicama" else t
            for t in present for f in filters[:1] if (t, f) in cuts] + [
            t for t in present if (t, filters[0]) not in cuts]
        pvers = {m.prod.get("peppar_version") for f in filters for m in (opened.get(("peppar", f)) or [])}
        srcs = ["peppar v3.0" if (x == "peppar" and pvers == {"v3.0"}) else x for x in srcs]
        fig.text(0.5, 0.002, "Data source: " + ", ".join(dict.fromkeys(srcs)),
                 ha="center", fontsize=7.5, color="0.4")
        png = _save(fig, f"{o.obsid}_stage15.png")
        # extra figures on the same cutout; the primary figure above is unchanged
        extra = _s15_overlay_figure(o, filters, c, opened, ref_cut, metrics)
        extra += _s15_exposure_figures(o, filters, c, opened, metrics)
        if extra:
            metrics["extra_figures"] = extra
    finally:
        for maps in opened.values():
            for m in maps:
                m.close()
    metrics.update(available=True, passed=None, per_tool=per_tool, has_reference=has_ref,
                   peppar_version=(next(iter(pvers)) if len(pvers) == 1 else ("mixed" if pvers else None)))
    return png, metrics


# Stages that need an SW filter name to build at all.  A treasury tile whose LW mosaic lands
# before its SW reduction (10678 o075-o087: F480M reduced, F212N still at image2) crashed these on
# ``sw.lower()`` (stages 8/9 via _interfilter_residuals on o077/o084); they now report
# "pending" until the SW products exist.  (Stages 4, 6, 7 and 10-12 already degrade to a neutral
# n/a card on their own.)
_STAGES_NEEDING_SW = (2, 3, 5, 8, 9, 13, 14, 15)


def _dispatch_stage(o, n, sw, lw):
    if n == 1:
        return stage1_mosaics(o, sw, lw)
    if sw is None and n in _STAGES_NEEDING_SW:
        return None, dict(stage=n, sw=sw, lw=lw, available=False, passed=None,
                          na_reason="no reduced short-wavelength (SW) filter on disk yet")
    if n == 2:
        return stage2_cmd(o, sw, lw)
    if n == 3:
        return stage3_calibration(o, sw)
    if n == 4:
        return stage4_offsets(o, sw)
    if n == 5:
        return stage5_intermodule(o, sw)
    if n == 6:
        return stage6_astrom_error(o, sw, lw)
    if n == 7:
        return stage7_mast_vs_pipeline(o, sw)
    if n == 8:
        return stage8_distortion(o, sw)
    if n == 9:
        return stage9_psf_vs_aper(o, sw)
    if n == 10:
        return stage10_photometric_consistency(o, sw, lw)
    if n == 11:
        return stage11_effective_psf(o, sw, lw)
    if n == 12:
        return stage12_photometric_linearity(o, sw, lw)
    if n == 13:
        return stage13_neighbor_overlap(o, sw, lw)
    if n == 14:
        return stage14_iteration_animation(o, sw, lw)
    if n == 15:
        return stage15_residual_comparison(o, sw, lw)
    raise ValueError(n)


def _stage3_units_note(m):
    """Caption sentence naming the magnitude system of every stage-3 panel (always stated: a
    magnitude is instrumental, Vega or AB), with the reason whenever a panel is not Vega."""
    sw = m.get("sw", "SW")
    parts = []
    for kind, name in (("our", m.get("our_source") or "pipeline catalogue"), ("mast", "MAST catalogue")):
        sysn = m.get(f"{kind}_mag_system")
        if not sysn:
            continue
        txt = f"{name} {sw} in **{sysn}** magnitudes"
        if sysn in ("Vega", "AB") and m.get(f"{kind}_mag_system_verified") is False:
            txt += (f", which FAILED the unit check (locus {m.get(f'{kind}_locus_offset', float('nan')):+.1f}"
                    f" mag from Ks, beyond ±{_STAGE3_MAG_SYSTEM_MAX_OFFSET:.0f})")
        elif sysn == "instrumental" and kind == "our":
            txt += (f" (-2.5 log10 flux, no zero point) because {m.get('our_not_vega_reason')}"
                    if m.get("our_not_vega_reason") else " (-2.5 log10 flux, no zero point)")
        elif sysn == "AB":
            txt += " (the catalogue carries no Vega column)"
        parts.append(txt)
    if not parts:
        return ""
    return "Magnitude systems: VIRAC Ks in **Vega**; " + "; ".join(parts) + ". "


def build_stage(o, n, sw, lw):
    """Build stage ``n`` and attach the full path of every file it read as ``metrics['inputs']``.

    The single choke point for all nine stages, so no stage can be added without its provenance
    coming with it.  ``record_inputs`` runs even when the stage red-flags or raises partway: what
    it read up to that point is exactly what a reader needs to see."""
    with _recording_inputs() as rec:
        try:
            png, metrics = _dispatch_stage(o, n, sw, lw)
        except BaseException:
            # the caller turns this into a stage error record; the paths read before it failed are
            # the most useful thing about that record, so do not lose them
            _LAST_FAILED_INPUTS[:] = [dict(role=r, path=q) for r, q in rec]
            raise
    metrics["inputs"] = [dict(role=r, path=q) for r, q in rec]
    return png, metrics


# Paths read by the most recent stage that raised, so the error record in ``main`` can carry them.
_LAST_FAILED_INPUTS = []


# Every posted caption links its shorthand to docs/qa_methods.md so no term is left undefined.
# Templates carry the sentinel ``DOCROOT`` (kept out of ``str.format`` so the metric braces stay
# clean); ``_linkify`` swaps it for the live blob URL at the single return choke-point.
_DOC_REPO = os.environ.get("QA_REPO", "JWST-GC/data-qa")
_DOC_URL = f"https://github.com/{_DOC_REPO}/blob/main/docs/qa_methods.md"


def _linkify(s):
    return s.replace("DOCROOT", _DOC_URL)


# Link-safe headline fallback (the generic .split('.') fallback would truncate a URL at '.md').
_HEADLINE = {
    1: "**Stage 1 — first mosaics.**",
    2: "**Stage 2 — colour–magnitude diagram.**",
    3: "**Stage 3 — photometric calibration.**",
    4: "**Stage 4 — positional offsets (JWST catalogue − VIRAC).**",
    5: "**Stage 5 — inter-detector / inter-module agreement.**",
    6: "**Stage 6 — astrometric precision.**",
    7: "**Stage 7 — MAST vs pipeline.**",
    8: "**Stage 8 — distortion residual map.**",
    9: "**Stage 9 — PSF vs aperture photometry.**",
    10: "**Stage 10 — JWST1PASS across-exposure consistency.**",
    11: "**Stage 11 — effective PSF per exposure.**",
    12: "**Stage 12 — photometric linearity.**",
    13: "**Stage 13 — agreement with neighbouring tiles.**",
    14: "**Stage 14 — fit by iteration (animated cutout).**",
    15: "**Stage 15 — residual maps by photometry tool.**",
}

# Templates reached via the generic `CAPTIONS[n].format(...)` fallback in _caption_for_impl.  Only
# stage 1's caption is NOT built in code.  Stages 2/3/4/5/6/7 build their caption in code (variant-
# or availability-dependent), so no template exists for them -- avoids a dead duplicate that drifts.
CAPTIONS = {
    1: "**Stage 1 — first mosaics.** Grayscale {sw} (SW) and {lw} (LW) `i2d`. "
       "([how this is made](DOCROOT#stage1))",
}


# A directory holding more filenames than this is rendered as its path, its count and a sample.
# The per-exposure daophot sets are the reason: gc2211 F200W pools 592 catalogs, and at ~101
# characters a path that one role alone is ~60 kB against GitHub's 65 kB comment limit.  The
# COMPLETE list is always in the metrics JSON, which is where a script should read it from.
_INPUTS_SAMPLE_AT = 12
_INPUTS_SAMPLE_HEAD = 3
# Hard ceiling on the whole block.  The per-directory sampling above bounds each directory, but the
# number of ROLES is not bounded (stage 5 already emits 11), so a many-filter or many-detector field
# could in principle still grow past what GitHub accepts.  Past this size the block drops to one
# line per role.  A comment that fails to post carries no provenance at all.
_INPUTS_BLOCK_MAX = 20000


def _inputs_block_compact(by_role, distinct):
    """One line per role: its count and the directories it read from.  The fallback when the full
    listing would be too large to post."""
    lines = []
    for role, paths in by_role.items():
        dirs = sorted({os.path.dirname(q) for q in paths})
        shown = ", ".join(f"`{d}/`" for d in dirs[:3]) + (f" +{len(dirs) - 3} more" if len(dirs) > 3 else "")
        lines.append(f"- **{role}** — {len(paths)} file{'s' if len(paths) != 1 else ''} in {shown}")
    return (f"\n\n<details><summary>Files read for this stage ({len(distinct)})</summary>\n\n"
            + "\n".join(lines)
            + "\n\nToo many to list individually here. The complete list of full paths is the "
              "`inputs` key of this stage in `data_qa/metrics/<obsid>.json`.\n\n</details>")


def _inputs_block(metrics):
    """A collapsed ``<details>`` listing the full path of every file the stage read.

    Grouped by role, then by directory, so every path is reconstructible as
    ``<directory>/<filename>``.  A directory holding more than ``_INPUTS_SAMPLE_AT`` files is
    summarised (count + first few + last), and the block SAYS it summarised and points at the
    metrics JSON holding the complete list -- a silent truncation would read as "these are all the
    files the stage used", which is the claim this exists to make honestly."""
    inputs = metrics.get("inputs") or []
    if not inputs:
        return ""
    # A file read for two purposes is two entries (one per role), so the per-role counts below can
    # sum to more than the number of distinct files -- stage 5 reads the same 192 per-exposure
    # catalogs for the module positions, the S/N cut and the per-detector quiver.  The headline is
    # the DISTINCT count, since that is what "which files did this use" means, and the block says
    # so when the two differ.
    distinct = {d.get("path", "") for d in inputs}
    by_role = {}
    for d in inputs:
        by_role.setdefault(d.get("role", "input"), []).append(d.get("path", ""))
    lines, summarised = [], False
    for role, paths in by_role.items():
        lines.append(f"**{role}** — {len(paths)} file{'s' if len(paths) != 1 else ''}")
        by_dir = {}
        for q in paths:
            by_dir.setdefault(os.path.dirname(q), []).append(os.path.basename(q))
        for d, names in by_dir.items():
            lines.append(f"- `{d}/`")
            if len(names) > _INPUTS_SAMPLE_AT:
                summarised = True
                lines += [f"  - `{x}`" for x in names[:_INPUTS_SAMPLE_HEAD]]
                lines.append(f"  - … {len(names) - _INPUTS_SAMPLE_HEAD - 1} more not listed here …")
                lines += [f"  - `{names[-1]}`"]
            else:
                lines += [f"  - `{x}`" for x in names]
        lines.append("")
    tail = ""
    if len(inputs) > len(distinct):
        tail += (f"\n{len(inputs) - len(distinct)} of the entries above are the same file read for "
                 f"a second purpose, so the per-role counts sum to more than {len(distinct)}.")
    if summarised:
        tail += ("\nThe complete list, with nothing summarised, is the `inputs` key of this stage "
                 "in `data_qa/metrics/<obsid>.json`.")
    block = (f"\n\n<details><summary>Files read for this stage ({len(distinct)})</summary>\n\n"
             + "\n".join(lines) + tail + "\n\n</details>")
    return block if len(block) <= _INPUTS_BLOCK_MAX else _inputs_block_compact(by_role, distinct)


def caption_for(n, metrics):
    """Public entry: build the stage caption, swap the DOCROOT sentinel for the live doc URL, and
    append the full path of every file the stage read."""
    return _linkify(_caption_for_impl(n, metrics) + _peppar_version_note(n, metrics)) + _inputs_block(metrics)


def _peppar_version_note(n, metrics):
    """One line naming the peppar run a peppar-based stage (6, 11, 15) read, when it is v3.0."""
    if n not in (6, 11, 15) or metrics.get("peppar_version") != "v3.0":
        return ""
    return ("\n\nPEPPAR products: the **v3.0** run of 2026-11-20/21 (galacticcenter/peppar tag v3.0, "
            "`<field>/peppar_v3/`), not the September run.")


def _caption_stage8_intra(im, primary=False):
    """Caption text for the stage-8 intra-detector figure ('' when it was not built)."""
    if not im or not im.get("available"):
        return ""
    filt = im.get("filter", "SW")
    deb = im.get("sysrms_debiased_mas") or {}
    worst = max(deb, key=deb.get) if deb else None
    where = "Figure" if primary else "The second figure"
    txt = (f"**Intra-detector residual ({filt}).** {where} shows each per-frame catalogue minus "
           f"the consensus catalogue (`{im.get('consensus')}`, the vetted merge of the same "
           f"exposures), with each frame's bulk offset removed by the pair-histogram peak, stars "
           f"paired by mutual nearest neighbour within 60 mas, flux-vetted, S/N > 30 and "
           f"unflagged (so unsaturated). The residual is rotated into detector axes and stacked "
           f"per detector over {im.get('n_frames_used')} of {im.get('n_frames')} frames on an "
           f"8×8 grid of 256-px cells; the bottom row gives the median residual along each "
           f"detector axis. ")
    if worst is not None:
        txt += (f"The binned-map RMS, with a shuffled-position null subtracted in quadrature, has "
                f"a median of {im.get('sysrms_debiased_median_mas'):.2f} mas over detectors and a "
                f"maximum of {deb[worst]:.2f} mas ({worst}). ")
    txt += ("The consensus includes each frame and averages each star over its dithers, so this "
            "is a lower bound on the residual distortion. Reported only; no pass/fail. "
            "([how this is made](DOCROOT#stage8-intradetector))")
    return txt


def _caption_stage8(metrics):
    """Stage-8 caption: the inter-filter part (``_caption_stage8_interfilter``) followed by the
    intra-detector part.  When only the intra-detector map exists it leads."""
    inter = _caption_stage8_interfilter(metrics)
    im = metrics.get("intradetector") or {}
    if metrics.get("measurable") is False and im.get("available"):
        sw = metrics.get("sw", "SW")
        return (f"**Stage 8 — distortion residuals ({sw}).** "
                + _caption_stage8_intra(im, primary=True)
                + f" The inter-filter map is not applicable here: no second-filter positions for "
                  f"{sw} in a merged or per-filter catalogue.")
    intra = _caption_stage8_intra(im)
    return inter + (" " + intra if intra else "")


def _caption_stage8_interfilter(metrics):
    """Stage-8 caption.  Handles three states: not-applicable (no second band, so no pass/fail is
    set), a normal measured residual (amplitude + null-based significance), and a gross
    inter-filter offset (red-flagged).  Kept out of the generic red-flag branch, whose wording
    describes an empty plot; a red-flagged gross offset still renders a full map."""
    sw = metrics.get("sw", "SW")
    if metrics.get("measurable") is False:
        return ("**Stage 8 — inter-filter distortion residual: not applicable.** No second-filter "
                f"positions for {sw} in a merged or per-filter catalogue, so there is no band to "
                "difference (a single-filter or not-yet-reduced obs). No pass/fail is set. "
                "([how this is made](DOCROOT#stage8))")
    f2 = metrics.get("f2", "a 2nd filter")
    if metrics.get("provisional"):
        nS = metrics.get("n_stars"); rms = metrics.get("resid_rms_mas")
        amp = metrics.get("binned_amp90_mas"); signif = metrics.get("amp90_significance")
        head = (f"**Stage 8 — inter-filter distortion residual ({sw} − {f2}): provisional.** "
                f"No cross-band merged catalogue exists for this obs yet, so this map cross-matches "
                f"the two per-filter jicama catalogues directly. The filters are not yet registered "
                f"to a common frame (refcat comparison / offsets table / re-alignment still pending), "
                f"so any bulk or gradient offset here is pipeline-progress state, **not a data "
                f"defect** — it is reported, not graded, and never red-flagged. ")
        if nS is not None and rms is not None:
            head += f"Here: {nS} stars, {rms:.2f} mas per-star"
            if amp is not None and signif is not None:
                head += f"; 90th-percentile cell amplitude {amp:.1f} mas ({signif:.1f}× a shuffled null)"
            head += ". It becomes a graded distortion measurement once the cross-band merge lands. "
        return head + "([how this is made](DOCROOT#stage8))"
    nS = metrics.get("n_stars"); rms = metrics.get("resid_rms_mas")
    amp = metrics.get("binned_amp90_mas"); null = metrics.get("null_amp90_mas")
    signif = metrics.get("amp90_significance"); frac = metrics.get("frac_gt_20mas")
    base = (f"**Stage 8 — inter-filter distortion residual ({sw} − {f2}).** The per-star position "
            f"difference between two JWST filters of the same field (the SAME source rows, "
            f"[S/N > 10](DOCROOT#glossary-snr) in both, field [bulk](DOCROOT#glossary-bulk) "
            f"removed) as a function of position. The two filters share the frames, the offsets "
            f"table, the DVA correction and the registration onto VIRAC, which leaves a per-filter "
            f"WCS (distortion) term measured **with no external catalogue in it**. Sources are "
            f"paired across bands upstream, by mutual nearest neighbour within ~100 mas in "
            f"`merge_catalogs` (visible as truncation near 100 mas) — ~100× the ~1 mas signal, so "
            f"the radius does little to shape this map. LEFT/MIDDLE: binned-median ΔRA/ΔDec maps; "
            f"RIGHT: per-cell quiver. ")
    if nS is not None and rms is not None:
        base += f"Here: {nS} stars, {rms:.2f} mas per-star"
        if amp is not None and null is not None and signif is not None:
            base += (f"; the map's 90th-percentile cell amplitude is {amp:.2f} mas against a "
                     f"shuffled-position null of {null:.2f} mas, so {signif:.1f}× the null. That "
                     f"ratio is the significance quoted here; a per-cell standard error reads "
                     f"about 2× more optimistic and is not used")
        if frac is not None:
            base += (f". {100 * frac:.1f}% of kept rows have |Δ| > 20 mas, from nearest-neighbour "
                     f"ambiguity inside the match radius, which inflates a standard error")
        base += ". "
    if metrics.get("red_flag"):
        base += f"🚩 {metrics.get('red_flag_reason', 'gross inter-filter offset')}. "
    return base + "([how this is made](DOCROOT#stage8))"


def _caption_stage12(metrics):
    """Stage-12 caption: the method, the primary filter's numbers, and a per-filter table so every
    filter's slope and turn-over appear even though only the primary plot is shown inline (the rest
    are in the expandable block)."""
    if metrics.get("available") is False:
        return (f"**Stage 12 — pending.** The input data for this stage are not yet on disk "
                f"({metrics.get('na_reason', 'not available')}); it will appear once the data land.")
    if metrics.get("red_flag"):
        return (f"🚩 **Stage 12 — photometric linearity: unmeasurable.** "
                f"{metrics.get('red_flag_reason', 'no measurable filter')}. "
                f"([how this is made](DOCROOT#stage12))")
    prim = metrics.get("primary_filter", metrics.get("sw", "SW"))
    pf = metrics.get("per_filter", {})
    base = (f"**Stage 12 — photometric linearity.** For each filter, aperture photometry is "
            f"[re-measured](DOCROOT#stage9) on the mosaic at the catalogue PSF-flux positions of "
            f"isolated stars (nearest neighbour > 12 px, [aperture S/N > 30](DOCROOT#glossary-snr), "
            f"local-annulus background, recentred < 3 px), and the aperture-minus-PSF magnitude is "
            f"binned against PSF magnitude. A flat line at the aperture correction is a linear "
            f"response; the fitted **slope (mag per mag)** is the brightness-dependent trend and the "
            f"**bright turn-over** is the magnitude where the binned median departs the fitted linear "
            f"trend by more than {_LIN_TURNOVER_DMAG:.2f} mag (a roll-over away from linearity, "
            f"measured against the trend so a constant slope alone does not trip it). The plot shown "
            f"is **{prim}**; the other filters are in the expandable block below. ")
    dprim = pf.get(prim)
    if dprim and dprim.get("slope") is not None:
        to = dprim.get("turnover_mag")
        to_str = f"{to:.1f} mag" if to is not None else "none within range"
        base += (f"{prim}: slope {dprim['slope']:+.3f} ± {dprim['slope_err']:.3f} mag/mag, "
                 f"aperture correction {dprim['aper_corr']:+.3f} mag, bright turn-over {to_str}, "
                 f"{dprim['n']} stars. ")
    if len(pf) > 1:
        rows = ["", "| filter | slope (mag/mag) | turn-over (mag) | aper. corr. | N |",
                "|---|---|---|---|---|"]
        for f in metrics.get("filters_measured", sorted(pf)):
            d = pf.get(f) or {}
            sl = d.get("slope"); se = d.get("slope_err"); to = d.get("turnover_mag")
            sl_str = f"{sl:+.3f} ± {se:.3f}" if sl is not None else "—"
            to_str = f"{to:.1f}" if to is not None else "—"
            flag = " 🚩" if d.get("flagged") else ""
            ac = d.get("aper_corr")
            ac_str = f"{ac:+.3f}" if ac is not None else "—"
            rows.append(f"| {f}{flag} | {sl_str} | {to_str} | {ac_str} | {d.get('n', '—')} |")
        base += "\n".join(rows) + "\n\n"
    nfl = metrics.get("n_flagged") or 0
    if nfl:
        base += (f"🚩 {nfl} filter(s) show |slope| > {_LIN_SLOPE_FLAG:.2f} mag/mag "
                 f"(flagged in the table). ")
    return base + "([how this is made](DOCROOT#stage12))"


def _caption_stage13(metrics):
    """Stage-13 caption: the method, a per-neighbour table (every neighbour, graded or not), and
    the flag line.  Offsets and Δmag are this tile − neighbour."""
    if metrics.get("no_neighbors"):
        r = metrics.get("na_reason", "")
        return (f"**Stage 13 — not applicable.** {r[:1].upper() + r[1:]}, so "
                f"there is no overlap to compare. No pass/fail is set.")
    if metrics.get("available") is False:
        return (f"**Stage 13 — pending.** The input data for this stage are not yet on disk "
                f"({metrics.get('na_reason', 'not available')}); it will appear once the data land.")
    filt = metrics.get("filter") or metrics.get("sw") or "SW"
    base = (f"**Stage 13 — agreement with neighbouring tiles ({filt}).** Every other observation of "
            f"this program whose {filt} footprint overlaps this one is a neighbour. In each overlap, "
            f"the two m8 catalogues are cross-matched on clean {filt} sources (independently "
            f"detected, unsaturated, [S/N > {_NB_MIN_SNR:.0f}](DOCROOT#glossary-snr), qfit < "
            f"{_NB_MAX_QFIT}): a pair-separation histogram peak gives the coarse "
            f"[bulk](DOCROOT#glossary-bulk), then one-to-one pairs within "
            f"{1000 * _NB_MATCH_RADIUS_AS:.0f} mas of the shifted positions, flux-vetted "
            f"(|Δmag − median| < {_NB_FLUX_VET_MAG} mag), give the bulk offset (median) and scatter "
            f"(1.4826·MAD). Magnitudes are **Vega**; fluxes are in Jy. Offsets and Δmag are "
            f"**this tile − neighbour**. The map shows each overlap; per-neighbour flux-vs-flux, "
            f"Δmag and per-source offset plots are in the expandable block below. A neighbour "
            f"without an m8 catalogue is listed as not graded and raises no flag. ")
    per = metrics.get("neighbors") or {}
    if per:
        rows = ["", "| neighbour | overlap (arcmin²) | pairs | bulk offset (mas) | ΔRA, ΔDec (mas) "
                "| σ_pos (mas/axis) | Δmag (Vega) | σ_mag | status |",
                "|---|---|---|---|---|---|---|---|---|"]
        for nb in sorted(per):
            d = per[nb]
            if d.get("status") in ("agree", "disagree"):
                flag = "🚩 disagrees" if d["status"] == "disagree" else "agrees"
                rows.append(f"| o{nb} | {d['overlap_arcmin2']:.2f} | {d['n_pairs']} | "
                            f"{d['offset_mas']:.1f} | {d['dra_mas']:+.1f}, {d['ddec_mas']:+.1f} | "
                            f"{d['astrom_scatter_mas']:.1f} | {d['dmag_bulk']:+.3f} | "
                            f"{d['dmag_scatter']:.3f} | {flag} |")
            else:
                rows.append(f"| o{nb} | {d.get('overlap_arcmin2', float('nan')):.2f} | — | — | — "
                            f"| — | — | — | not graded ({d.get('status_text', d.get('status'))}) |")
        base += "\n".join(rows) + "\n\n"
    ng = metrics.get("n_graded") or 0
    if metrics.get("red_flag"):
        base += f"🚩 {metrics.get('red_flag_reason')}. "
    elif ng:
        base += (f"All {ng} graded neighbour(s) agree within {_NB_OFFSET_FLAG_MAS:.0f} mas and "
                 f"{_NB_DMAG_FLAG} mag (worst {metrics.get('worst_offset_mas', float('nan')):.1f} "
                 f"mas, {metrics.get('worst_abs_dmag', float('nan')):.3f} mag). ")
    else:
        base += "No neighbour is graded yet, so no pass/fail is set. "
    return base + "([how this is made](DOCROOT#stage13))"


def _caption_stage14(metrics):
    """Stage-14 caption: what the animation shows and how each panel is made."""
    if metrics.get("available") is False:
        return (f"**Stage 14 — pending.** The input data for this stage are not yet on disk "
                f"({metrics.get('na_reason', 'not available')}); it will appear once the data land.")
    sw, lw = metrics.get("sw", "SW"), metrics.get("lw", "LW")
    its = metrics.get("iterations") or []
    has_m8 = "m8" in its
    return (f"**Stage 14 — fit by iteration (animated cutout).** A 3\"×3\" cutout at RA "
            f"{metrics.get('center_ra', float('nan')):.5f}, Dec {metrics.get('center_dec', float('nan')):+.5f} "
            f"steps through the photometry iterations ({' → '.join(its)}). Top row {sw}, bottom row "
            f"{lw}; columns are the released image, the PSF model mosaic, the smoothed background "
            f"mosaic and the residual mosaic (image − model, background not subtracted). All four "
            f"panels in a row share one asinh stretch, fixed for the whole animation: black at sky − "
            f"2σ, linear to about 3σ above sky, logarithmic up to the 99.95th-percentile pixel. Dots "
            f"on the model panels mark that iteration's sources: blue = {sw} only, orange = {lw} "
            f"only, yellow = found in both (mutual nearest neighbour within 0.10\", the pipeline's "
            f"cross-filter rule). "
            + ("The m8 frame shows the m8 catalogue (forced cross-band fills excluded) over the m7 "
               "images, since m8 writes no new mosaics. " if has_m8 else "")
            + (f"Background maps not kept on disk (pipeline retention, jwst-gc-pipeline#1105), "
               f"shown blank: {', '.join(metrics['background_not_kept'])}. "
               if metrics.get("background_not_kept") else "")
            + "The cutout centre is a seeded-random typical spot in the field (median source "
              "count among fully covered candidates). No pass/fail is set. "
              "([how this is made](DOCROOT#stage14))")


def _s15_jicama_note(per_filter):
    """'F212N hybpsf_m3 (hybrid PSF), ...' plus any quarantined iterations passed over."""
    parts = []
    for f, d in per_filter.items():
        txt = f"{f} {d.get('tag') or d.get('iteration')}"
        if d.get("generation"):
            txt += f" ({d['generation']})"
        if d.get("quarantined_skipped"):
            txt += f", quarantined and skipped: {', '.join(d['quarantined_skipped'])}"
        parts.append(txt)
    return "; ".join(parts) or "none"


def _caption_stage15(metrics):
    """Stage-15 caption: which tools are shown, which are skipped and why, and how panels are made."""
    if metrics.get("available") is False:
        return (f"**Stage 15 — pending.** The input data for this stage are not yet on disk "
                f"({metrics.get('na_reason', 'not available')}); it will appear once the data land.")
    sw, lw = metrics.get("sw", "SW"), metrics.get("lw")
    present = metrics.get("tools_present") or []
    pt = metrics.get("per_tool") or {}
    rows = ["| tool | filter | file | residual RMS | 1.4826·MAD | unit |", "|---|---|---|---|---|---|"]
    for t in present:
        for f, d in (pt.get(t) or {}).items():
            rows.append(f"| {t} | {f} | `{d['file']}` | {d['rms']:.3g} | {d['mad_sigma']:.3g} "
                        f"| {d.get('unit') or 'unitless'} |")
    skipped = metrics.get("tools_missing") or {}
    return (f"**Stage 15 — residual maps by photometry tool.** A {_S15_SIZE_ARCSEC:.0f}\"×"
            f"{_S15_SIZE_ARCSEC:.0f}\" cutout at RA {metrics.get('center_ra', float('nan')):.5f}, Dec "
            f"{metrics.get('center_dec', float('nan')):+.5f}, top row {sw}"
            + (f", bottom row {lw}" if lw else "") + ". "
            + ("The first column is the released i2d (asinh stretch) for reference. "
               if metrics.get("has_reference") else "")
            + f"The other columns are the residual maps of {', '.join(present)}: jicama's merged "
              f"residual mosaic of its highest non-quarantined iteration, hybrid PSF whenever any "
              f"hybrid-PSF mosaic exists (image − model, background kept; shown: "
              f"{_s15_jicama_note(pt.get('jicama') or {})}), and "
              f"peppar's residual of one single exposure that covers the cutout (background "
              f"subtracted; fit in DN/s and multiplied back by the cal frame's PHOTMJSR; WCS from "
              f"the realigned frame of the same exposure{_s15_peppar_wcs_note(pt.get('peppar') or {})}). Each cutout is shown as written, with no median removed, "
              f"and is resampled onto one north-up grid per row; the residual panels of a row share "
              f"one symmetric linear colour scale (±{_S15_CLIP_PCT:.0f}th percentile of |residual| "
              f"over the row), so a pedestal such as jicama's kept background shows as an "
              f"overall tint. Median, RMS about the median, and MAD are measured on the "
              f"native-pixel cutout. "
            + ("Skipped: " + "; ".join(f"{t} ({r})" for t, r in skipped.items()) + ". "
               if skipped else "")
            + "The centre is a seeded-random spot covered by the most maps. No pass/fail is set. "
              "([how this is made](DOCROOT#stage15))" + _s15_extra_note(metrics)
            + "\n\n" + "\n".join(rows))


def _s15_extra_note(metrics):
    """Caption paragraph for the extra figures (catalogue overlay, per-exposure views), or ''."""
    parts = []
    if metrics.get("overlay"):
        parts.append(f"the released i2d with the peppar groups (circles) and jicama catalogue "
                     f"sources (crosses) in the same box; peppar writes no merged catalogue, so its "
                     f"circles are the per-frame detections of all exposures grouped within "
                     f"{_S15_GROUP_MAS:.0f} mas")
    if metrics.get("n_exposures"):
        n, k = metrics["n_exposures"], metrics.get("n_exposures_shown", 0)
        lead = "each of the" if k == n else f"the first {k} of the {n}"
        parts.append(f"{lead} exposures that cover "
                     f"the box (rows are the filters that exposure observed), with the exposure's own "
                     f"image, its jicama per-frame residual (the merged-catalogue fit where the pipeline "
                     f"kept it, else the frame's own-catalogue fit, named on the panel) and its peppar "
                     f"residual")
    if not parts:
        return ""
    return "\n\nFurther figures on the same cutout, under the expandable block: " + "; and ".join(parts) + "."


def _s15_peppar_wcs_note(per_filter):
    """Caption suffix naming the peppar filters whose WCS fell back to the cal frame."""
    raw = [f for f, d in per_filter.items() if d.get("wcs_aligned") is False]
    if not raw:
        return ""
    return (f"; {', '.join(raw)}: no realigned frame found, so the cal frame's guide-star WCS is "
            f"used and the panel can sit up to several arcseconds off the mosaic")


def _roll_note(metrics):
    """Stage-5 caption suffix saying whether the per-exposure cats carry the per-visit roll
    correction (JWST-GC/data-qa#346)."""
    if metrics.get("roll_corrected") and metrics.get("roll_tag") == _FRAME_ROLL:
        return ("\n\nPositions come from per-exposure catalogues with the per-visit roll "
                "correction applied in the frame WCS before cataloguing (`ROLLARC` header; "
                "JWST-GC/data-qa#346).")
    if metrics.get("roll_corrected"):
        return (f"\n\nPositions come from per-exposure catalogues with the per-visit roll "
                f"correction applied (JWST-GC/data-qa#346, set `{metrics['roll_tag']}`).")
    if metrics.get("roll_tag"):
        return ("\n\n⚠️ No complete set of roll-corrected per-exposure catalogues exists for this "
                "observation, so these positions are uncorrected (JWST-GC/data-qa#346).")
    return ""


def _stage5_caption(metrics):
    # Built entirely in code, which lets it (a) gate the S/N>10 clause on the panel actually
    # being present (ov_hi), (b) get the panel POSITION right ("to its right", it is gs[0,2]),
    # and (c) survive a missing intermodule_diff without a KeyError.
    diff = metrics.get("intermodule_diff")
    diff_clause = (f" The [per-detector quiver](DOCROOT#glossary-quiver) shows an A–B diff of "
                   f"{diff:.1f} mas." if diff is not None else "")
    if metrics.get("intermodule_off") is None:
        # a legitimate single-module obs, or two modules sharing no stars to compare
        if metrics.get("single_module"):
            return (f"**Stage 5 — inter-detector agreement.** Single module "
                    f"({metrics['single_module']}) for this observation, so there is no "
                    f"NRCA–NRCB comparison to make and the "
                    f"[JWST-against-itself](DOCROOT#glossary-reffree) overlap panel is "
                    f"omitted.{diff_clause} ([how this is made](DOCROOT#stage5))")
        return ("**Stage 5 — inter-detector / inter-module agreement.**"
                f"{diff_clause} ([how this is made](DOCROOT#stage5))")
    # overlap measured -> full caption; the S/N>10 panel is only present when ov_hi succeeded
    off = metrics.get("intermodule_off"); rms = metrics.get("intermodule_rms")
    no = metrics.get("n_overlap")
    # top row is quiver + all-stars + optional S/N>10; the all-stars panel is TOP-MIDDLE when
    # the S/N panel is present (3 cols), else TOP-RIGHT (2 cols).  The footprint is its own
    # full-width row below.
    ov_pos = "TOP-MIDDLE" if metrics.get("n_overlap_hi") else "TOP-RIGHT"
    base = ("**Stage 5 — inter-detector / inter-module agreement.**\n\n"
            "TOP-LEFT [per-detector quiver](DOCROOT#glossary-quiver): each detector's median "
            "residual **against VIRAC** (field offset removed); every detector gets a vector, "
            "including NRCB2, which shares no sky with NRCA. NRCA−NRCB difference "
            f"{(diff if diff is not None else float('nan')):.1f} mas.\n\n"
            f"{ov_pos} panel: [JWST against itself](DOCROOT#glossary-reffree) in the "
            f"NRCA∩NRCB overlap — {off:.1f} mas offset, {rms:.1f} mas scatter (ΔRA and ΔDec "
            f"combined) over {no} shared stars, with ΔRA/ΔDec marginal histograms.")
    pk = metrics.get("intermodule_peak_off")
    if pk is not None and off is not None:
        base += (f" The offset is the [xcorr histogram peak](DOCROOT#glossary-xcorr) refined on "
                 f"the SAME stars the peak pairs; the peak alone reads {pk:.1f} mas. The "
                 f"residual cloud is drawn about the peak, so its displacement from the centre "
                 f"is the peak's error, which the refinement takes out.")
    if metrics.get("n_overlap_hi"):
        base += (f"\n\nThe panel to its right repeats it for "
                 f"[S/N > 10](DOCROOT#glossary-snr) stars ({metrics['n_overlap_hi']} stars, "
                 f"{metrics.get('intermodule_rms_hi', float('nan')):.1f} mas scatter).")
    if metrics.get("n_overlap_footprint"):
        base += ("\n\nThe full-width row below maps the overlap stars on the sky, "
                 "coloured by per-star |A−B|.")
    if metrics.get("cutout_footprint_mismatch"):
        base += ("\n\n⚠️ The BOTTOM cutout strip is empty because **no drizzled mosaic covers the "
                 "module-overlap zone — the catalogue and the mosaic are on disjoint footprints** "
                 "(a reduction mismatch, not a QA gap).\n\n([how this is made](DOCROOT#stage5))")
    else:
        base += ("\n\nThe BOTTOM strip shows overlap-star cutouts from the SW merged `i2d`."
                 "\n\n([how this is made](DOCROOT#stage5))")
    return base


def _caption_for_impl(n, metrics):
    if n == "6clean":
        exps = ", ".join(metrics.get("excluded_exposures") or [])
        sw = metrics.get("sw"); lw = metrics.get("lw")
        base = (f"**Stage 6 (recomputed) — astrometric precision EXCLUDING bad-PSF exposures.** "
                f"The same curves as the stage-6 figure above, but with the exposure(s) "
                f"[stage 11](DOCROOT#stage11) flagged as streaked/broadened (**{exps}**) left out of "
                f"the per-exposure pools, so a momentary tracking failure no longer inflates the "
                f"precision. The **peppar frame-to-frame σ** carries the achieved-repeatability "
                f"story here (the jicama rms(jwst) curve is omitted — it comes from the merged "
                f"catalogue's all-exposure std, which cannot be re-derived per-exposure). ")
        for f in (sw, lw):
            if not f:
                continue
            fl = f.lower()
            full = metrics.get(f"peppar_framestd_floor_mas_{fl}")
            clean = metrics.get(f"clean_peppar_framestd_floor_mas_{fl}")
            if full is not None and clean is not None:
                base += (f"{f} peppar frame-to-frame σ floor: {full:.2f} → **{clean:.2f} mas** "
                         f"with the bad exposure(s) excluded. ")
        return base + "([how this is made](DOCROOT#stage6))"
    if n == 8:
        return _caption_stage8(metrics)
    if n == 12:
        return _caption_stage12(metrics)
    if n == 13:
        return _caption_stage13(metrics)
    if n == 14:
        return _caption_stage14(metrics)
    if n == 15:
        return _caption_stage15(metrics)
    # Stage 7, and stage 3's registration / magnitude-system flags, build their own red-flag captions (those
    # cases still render a full figure, so the generic "the plot is empty" wording would not fit).
    if metrics.get("available") is False:
        return (f"**Stage {n} — pending.** The input data for this stage are not yet on disk "
                f"({metrics.get('na_reason', 'not available')}); it will appear once the data land.")
    if metrics.get("red_flag") and n != 7 and not (
            n == 3 and (metrics.get("registration_flag") or metrics.get("mag_system_flag"))):
        return (f"🚩 **Stage {n} — RED FLAG.** The plot is empty: "
                f"{metrics.get('red_flag_reason', 'no data to show')}. "
                f"An empty result here means the measurement could not be made — investigate. "
                f"([how this stage works](DOCROOT#stage{n}))")
    if n == 1 and (metrics.get("dropped_filters") or metrics.get("awaiting_reduction")
                   or metrics.get("sw") is None):
        base = CAPTIONS[1].format(sw=metrics.get("sw") or "no filter reduced yet",
                                  lw=metrics.get("lw") or "no filter")
        notes = []
        if metrics.get("sw") is None:
            notes.append("no short-wavelength (SW) filter has a reduced product on disk yet, so "
                         "the SW-based stages are pending until the SW reduction finishes")
        if metrics.get("awaiting_reduction"):
            # a filter with a raw MAST i2d / catalogue but no reduced science mosaic yet: its panel
            # reads 'no i2d' while the MAST product still exists -- say so, don't imply data loss
            ar = ", ".join(metrics["awaiting_reduction"])
            mf = ", ".join(metrics.get("mosaic_filters") or []) or "none"
            notes.append(f"filter(s) with MAST/raw data but NO reduced science mosaic yet "
                         f"(awaiting reduction): {ar} — the representative SW/LW panels use a "
                         f"reduced filter ({mf}) instead")
        if metrics.get("dropped_filters"):
            # a nominal (proposed) filter with no product on disk at all must leave a trace
            notes.append(f"nominal filter(s) with no mosaic/catalogue on disk (observed but not "
                         f"reduced, or not delivered): {', '.join(metrics['dropped_filters'])}")
        return base + " NOTE: " + "; ".join(notes) + "."
    if n == 2:
        # Built in code so the three CMD variants (full CMD / single-filter LF / crossmatch) each
        # read correctly and a missing lf_turnover never drops the caption to a bare fragment.
        kind = str(metrics.get("kind", "catalog")).replace("_dedup", ""); ns = metrics.get("n_stars")
        nstr = f"{ns} stars" if ns is not None else "the catalogue"
        lf = metrics.get("lf_turnover")
        cat = f"the `{kind}` [catalog](DOCROOT#glossary-mtier)"
        if metrics.get("single_filter"):
            body = (f"**Stage 2 — {metrics.get('sw','SW')} luminosity function** from {cat} "
                    f"({nstr}): star counts vs magnitude (no colour — single filter). ")
        else:
            body = (f"**Stage 2 — colour–magnitude diagram (CMD)** from {cat} ({nstr}): "
                    f"LW magnitude vs (SW−LW) colour, with the "
                    f"[luminosity function](DOCROOT#glossary-lf) (star counts vs magnitude) as the "
                    f"right-side marginal. ")
        if lf is not None:
            body += (f"[Luminosity-function](DOCROOT#glossary-lf) turnover ≈ {lf:.1f} mag. ")
        if metrics.get("n_stars_hi_sn") is not None:
            body += (f"A second CMD below is limited to [S/N > 10](DOCROOT#glossary-snr) in both "
                     f"bands ({metrics['n_stars_hi_sn']} stars, turnover ≈ "
                     f"{metrics.get('lf_turnover_hi_sn', float('nan')):.1f} mag). ")
        if kind == "crossmatch":
            body += ("The colour width here is set by the positional cross-match tolerance. ")
        if metrics.get("extra_figures"):
            body += (f"The dropdown below shows the same CMD with {metrics.get('sw') or 'the SW band'} "
                     f"on the y axis. ")
        return body + "([how this is made](DOCROOT#stage2))"
    if n == 4:
        jm = metrics.get("jicama")
        if metrics.get("primary_figure") == "jicama" and jm:
            # no MAST catalogue yet: the jicama version is the figure shown, and it carries no verdict
            inner = caption_for(4, {**jm, "sw": metrics.get("sw")})
            return inner.replace(
                "**Stage 4 — positional offsets (JWST catalogue − VIRAC).**",
                "**Stage 4 — positional offsets (jicama catalogue − VIRAC; ungraded).** No MAST L3 "
                "catalogue is on disk for this filter yet, so this figure measures the jicama release "
                "catalogue and the stage carries no verdict.", 1)
        # Built in code so it renders cleanly whatever was measured, and gated on the CELL COUNT:
        # a field whose cells all agree has zero spread and must still pass.
        om = metrics.get("offset_med_mas"); nc = metrics.get("n_cells") or 0
        if om is None or nc == 0:
            return ("**Stage 4 — positional offsets.** The JWST−VIRAC offset could not be measured "
                    "(no usable spatial cells). ([how this is made](DOCROOT#stage4))"
                    + _stage4_jicama_note(jm))
        sp = metrics.get("offset_scatter_mas")
        nd = metrics.get("n_cells_dropped") or 0; ncf = metrics.get("n_cells_confirmed") or 0
        badf = metrics.get("bad_src_frac")
        unc = ("" if metrics.get("cell_map_unreliable") or sp is None
               else f", and the cells scatter by {sp:.0f} mas about it")
        om_str = f"{om:.1f}" if abs(om) < 10 else f"{om:.0f}"
        _bits = []
        if ncf:
            _bits.append("outlined cells [deviate together](DOCROOT#glossary-adjacency) "
                         "from the field value")
        if nd:
            _bits.append("grey cells were not measurable")
        dev_or_unmeas = ("; " + "; ".join(_bits)) if _bits else ""
        # The (ΔRA, ΔDec) scatter is the 2nd panel: MIDDLE only when the NRCA−NRCB panel is drawn
        # as a 3rd column (intermodule_off set); otherwise it is the RIGHT of a 2-column figure.
        has_im = metrics.get("intermodule_off") is not None
        scatter_pos = "MIDDLE" if has_im else "RIGHT"
        base = (f"**Stage 4 — positional offsets (JWST catalogue − VIRAC).** \n\n"
                # NOTE TO CLAUDE: this was commented out as irrelevant text.  I asked for concise and relevant, I want concise and relevant.
                # This is a "
                #f"different quantity from the *internal* ties in stages [5](DOCROOT#stage5)/"
                #f"[6](DOCROOT#stage6) (module-to-module, exposure-to-exposure), which can be small "
                #f"even when this is large: a large value here means the frame needs re-tying to the "
                #f"reference, not that the data are internally bad."
                f" The [offset between the JWST-mean and the VIRAC position](DOCROOT#glossary-bulk) is measured separately in each spatial cell."
                f" The measurement is the 'mode' (i.e., the peak of the histogram) of [all JWST−VIRAC pair "
                f"separations](DOCROOT#glossary-xcorr) in that cell.\n\n"
                f"Positions are the **{metrics.get('sw', 'SW')}** short-wavelength catalogue "
                f"({metrics.get('source', 'MAST')}); the coarser-pixel long-wavelength band "
                f"(e.g. F480M) is not used here.\n\n"
                f"LEFT maps that offset across the mosaic{dev_or_unmeas}, with each measured cell "
                f"annotated by the number of sources it used.\n\n"
                f"{scatter_pos} plots the **per-cell** offsets as (ΔRA, ΔDec) points sized by source "
                f"count, with the field value in the title, a circle at the 75 mas gate, and "
                f"ΔRA/ΔDec marginal histograms.\n\n"
                f"The field offset is {om_str} mas over {nc} measured cells ({nd} without a "
                f"peak){unc}. ")
        # Cell-method breakdown (issue #38, cloudef o005): the cells scatter by ~arcsec, so the
        # per-cell histogram peaks are noise, not a tie or a real discontinuity.  Say the map failed;
        # then either quote the confident swept whole-field offset, or -- if even that has no peak --
        # say the offset is UNMEASURABLE (do NOT pass off the collapse-biased isolated median as a tie).
        if metrics.get("cell_map_unreliable"):
            base += (f"⚠️ **The per-cell map is unreliable here.** The cells scatter by "
                     f"{(sp or 0):.0f} mas (≈{(sp or 0) / 1000:.1f}″) — far more than any real tie or "
                     f"sub-region discontinuity — so the per-cell peaks are chance coincidences: the "
                     f"frame is offset beyond the 2.5″ per-cell window, and **no "
                     f"spatial-discontinuity verdict is drawn**. ")
            if metrics.get("offset_unmeasurable"):
                ibn = metrics.get("isolated_bulk_n")
                base += (f"The whole-field swept cross-correlation also finds no peak within its "
                         f"search window, so the JWST−VIRAC offset is **not measured** here — most "
                         f"likely an un-registered frame offset larger than the window. The "
                         f"isolated-star value ({om_str} mas, n={ibn}) is a **nearest-neighbour "
                         f"collapse** — the true offset exceeds the 0.15″ match window, so only chance "
                         f"matches survive and their median falls to ~0 — read it as indicative only, "
                         f"and this observation does not auto-pass. ")
            else:
                base += (f"The offset quoted above ({om_str} mas) is instead the confident **swept "
                         f"whole-field cross-correlation**, which is density-immune. ")
        # Reliability + provenance guards (issue #37/#38): say plainly when the number is measured
        # on a pre-re-tie catalogue, or when the histogram peak disagrees with clean isolated matches.
        if metrics.get("catalog_stale"):
            base += (f"⚠️ **Measured on a stale catalogue.** The merged catalogue read "
                     f"(`{metrics.get('stale_catalog_name', '?')}`, dated {metrics.get('catalog_date')}) "
                     f"predates this field's current alignment ({metrics.get('alignment_date')}), so "
                     f"the offset shown is the **pre-re-tie** frame, not the reduction now on disk — "
                     f"re-run the cross-band merge and re-measure. ")
        if metrics.get("bulk_low_confidence"):
            ib = metrics.get("isolated_bulk_off_mas"); ibn = metrics.get("isolated_bulk_n")
            dg = metrics.get("bulk_vs_isolated_disagree_mas")
            base += (f"⚠️ **Low confidence.** The histogram-peak offset disagrees with clean, "
                     f"unambiguous isolated-star matches ({ib:.0f} mas, n={ibn}) by {dg:.0f} mas — "
                     f"the frame offset is likely larger than the search window, so the peak is "
                     f"chance-dominated — read the quoted value as indicative only. ")
        # Which of the two measurements the quoted number came from.  They differ: see the comment
        # in stage4_offsets on the dense-reference pull on the histogram peak.
        if metrics.get("bulk_source") == "same-star":
            ssn = metrics.get("same_star_npairs"); sss = metrics.get("same_star_scatter_mas")
            cellm = metrics.get("cell_off_med")
            base += (f"That offset is measured **star by star**, from {ssn} pairs that are each "
                     f"other's nearest neighbour in the two catalogues"
                     + (f", scattering {sss:.0f} mas per star" if sss is not None else "")
                     + (f". The per-cell histogram reads {cellm:.0f} mas for the same field: it "
                        f"works on every pair at once, and against a reference as dense as VIRAC "
                        f"the wrong pairs pile up in a way that pulls its peak by several mas. The "
                        f"pass gate tests the larger of the two" if cellm is not None
                        else "") + ". ")
        if ncf and not metrics.get("cell_map_unreliable"):
            base += (f"{ncf} adjacent cell(s) holding {100 * (badf or 0):.0f}% of the sources sit "
                     f"at a different offset from the rest of the field — an internal "
                     f"discontinuity, so this observation does NOT pass. ")
        if has_im:
            base += ("The RIGHT panel is the NRCA-minus-NRCB offset, measured "
                     "[without any external catalogue](DOCROOT#glossary-reffree). ")
        if metrics.get("cell_map_unreliable"):
            # cells exist but are noise; the per-cell spatial-consistency check is void (not skipped
            # for lack of cells), and an unmeasurable offset is left for a human rather than passed.
            base += ("The per-cell spatial-consistency check is void because the cell map broke "
                     "down, so a subtle sub-region discontinuity could go unseen. "
                     "([how this is made](DOCROOT#stage4))")
        elif metrics.get("spatial_assessed", True):
            base += ("A pass needs a small field offset AND cells that agree with each other. "
                     "([how this is made](DOCROOT#stage4))")
        elif (metrics.get("n_cells") or 0) <= 1:
            # whole-field fallback: only one cell measured, so the per-cell spatial check did not
            # run.  Say so, since a caption claiming it ran would be false.
            base += ("NOTE: too few stars in common to sub-divide the field, so the offset was "
                     "measured WHOLE-FIELD (one cell). A small value passes the magnitude gate; "
                     "the per-cell spatial-consistency check did not run, and a sub-region "
                     "discontinuity would go unseen here. ([how this is made](DOCROOT#stage4))")
        else:
            # a grid ran, but too few of its cells held enough reference stars for the adjacency
            # test to conclude.  It still fires on real evidence (adjacent cells at a different
            # offset fail the field); what it cannot do here is certify the field as clean.
            base += (f"NOTE: only {metrics.get('n_cells')} cells held enough reference stars to "
                     f"measure, too few for the per-cell spatial-consistency check to be "
                     f"conclusive. The magnitude and coverage gates still apply, and adjacent "
                     f"cells at a different offset would still fail the field; a subtle "
                     f"sub-region discontinuity could go unseen. "
                     f"([how this is made](DOCROOT#stage4))")
        if str(metrics.get("source", "")).startswith("release-dao"):
            base += (" (Positions here come from a per-filter DAO catalogue. This observation has "
                     "yet to be photometrically catalogued, which is what stage 3 red-flags.)")
        base += _stage4_jicama_note(jm)
        return base
    if n == 5:
        return _stage5_caption(metrics) + _roll_note(metrics)
    if n == 9:
        ni = metrics.get("n_isolated"); ac = metrics.get("aper_corr_med")
        sct = metrics.get("aper_psf_scatter")
        base = ("**Stage 9 — PSF vs aperture photometry.** The jicama catalogue reports PSF-fit "
                "fluxes; QA **re-measures** simple aperture photometry (local-annulus background) on "
                "the mosaic at the catalogue positions and compares them, restricted to **isolated** "
                "stars (nearest catalogue neighbour beyond the sky annulus) so a neighbour's light "
                "doesn't contaminate the aperture or its background. LEFT: aperture vs PSF "
                "instrumental mag with the 1:1 + aperture-correction line. RIGHT: (aperture − PSF) "
                "vs PSF mag. ")
        if ni is not None and ac is not None and sct is not None:
            base += (f"Here: {ni} isolated stars"
                     + (" (capped)" if metrics.get("n_capped") else "")
                     + f", aperture correction {ac:+.2f} mag, scatter {sct:.3f} mag")
            tf = metrics.get("frac_gt_0p3mag")
            if tf is not None:
                base += f", {100 * tf:.1f}% beyond ±0.3 mag"
            base += ". "
        base += "([how this is made](DOCROOT#stage9))"
        return base
    if n == 7:
        if metrics.get("red_flag"):
            return (f"🚩 **Stage 7 — RED FLAG.** "
                    f"{metrics.get('red_flag_reason', 'MAST-vs-pipeline comparison unavailable')}. "
                    f"([how this is made](DOCROOT#stage7))")
        # counts in the COMMON WINDOW (fair), not the full-field totals
        nj = metrics.get("n_jicama_window"); nm = metrics.get("n_mast_window")
        mo = metrics.get("mast_offset_med_mas"); jo = metrics.get("jicama_offset_med_mas")
        base = ("**Stage 7 — MAST vs pipeline.** ")
        if metrics.get("primary_figure") == "jicama_offset":
            base += ("The figure shown is the [jicama](DOCROOT#glossary-jicama) catalogue's "
                     "per-cell offset from VIRAC; the MAST-vs-pipeline comparison figure described "
                     "next is in the dropdown below. ")
            if metrics.get("jicama_cell_offset_unmeasurable") and jo is not None:
                base += ("That per-cell figure uses only rows whose position passed the "
                         "position-validity cut, and that selection has no confident whole-field "
                         "xcorr peak, so its field offset reads UNMEASURABLE; the offset quoted "
                         "below comes from the full catalogue. ")
            base += "In that comparison, the "
        else:
            base += "The "
        base += ("TOP row shows the "
                "[MAST-delivered](DOCROOT#glossary-mtier) level-3 `i2d` mosaic next to our pipeline "
                "mosaic over the same sky region. The BOTTOM-LEFT panel compares source counts — the "
                "[jicama](DOCROOT#glossary-jicama) catalogue vs the MAST catalogue "
                "(the MAST-delivered `_cat.fits` when archived, else approximated by running "
                "DAOStarFinder at 5σ on the MAST i2d — an approximation of the STScI L3 catalogue "
                "step, which uses segmentation with deblending). ")
        if nj is not None and nm is not None:
            base += f"jicama holds {nj} vs {nm} (MAST) in the compared window. "
        if metrics.get("jicama_is_release") is False:
            base += ("(NOTE: no merged/release jicama catalogue exists yet for this obs, so the "
                     "pipeline side falls back to the per-i2d MAST catalogue — both sides of this "
                     "comparison are MAST.) ")
        base += ("The BOTTOM-RIGHT panel (the main result) is each catalogue's "
                 "[offset from VIRAC](DOCROOT#glossary-bulk), the "
                 "[xcorr histogram peak](DOCROOT#glossary-xcorr) refined by a same-star tie on the "
                 "residual (the peak locates the bulk out to 1.5″, the residual tie is unbiased once "
                 "the frames are aligned — a bare same-star tie on the unshifted catalogue collapses "
                 "toward 0 at its 0.05″ radius and would understate a real offset)")
        # Improvement clause is CONDITIONAL: assert tightening only when both offsets are measured
        # AND jicama is the smaller.  Otherwise report the numbers, or state that the comparison is
        # unavailable, and claim no improvement.
        if mo is not None and jo is not None:
            base += f" — {jo:.0f} mas (jicama) vs {mo:.0f} mas (MAST)"
            if jo < mo:
                base += ", so the pipeline sits closer to VIRAC. "
            elif jo > mo + _STAGE7_MISREG_MARGIN_MAS:
                # jicama materially FARTHER from VIRAC than raw MAST -> a real mis-registration of
                # the pipeline catalogue, not an estimator quirk (MAST is tied independently of our
                # offsets table).  On gc-treasury this is the m2 refused-tie population.
                base += (f", so the pipeline catalogue is **{jo - mo:.0f} mas farther from VIRAC "
                         f"than raw MAST** — a real astrometric mis-registration to fix (re-tie), "
                         f"not a MAST-quality issue. ")
            else:
                base += " (MAST is about as close to VIRAC as the pipeline here). "
        elif jo is not None:
            base += (f" — {jo:.0f} mas (jicama); the MAST comparison is unavailable "
                     f"(the MAST offset is unmeasurable, possibly MAST mis-registration). ")
        elif mo is not None:
            base += f" — {mo:.0f} mas (MAST); the pipeline offset is unmeasurable here. "
        else:
            base += ". "
        base += ("The cloud's WIDTH is bounded by the 0.1″ cross-match radius; "
                 "[stage 5](DOCROOT#stage5) and [stage 6](DOCROOT#stage6) are where the per-star "
                 "scatter is measured. ([how this is made](DOCROOT#stage7))")
        return base
    if n == 6:
        # Built in code so the rms(jwst) sentence is only stated when that curve is actually drawn:
        # without per-exposure catalogs (e.g. w51 o002, gc2211 o046) `floor_mas` falls back to the
        # FORMAL floor (floor_is_empirical false), and the generic template's unconditional
        # "floor_mas is the empirical rms(jwst)" would name a curve that is absent and misattribute
        # the metric -- the exact formal-sold-as-achieved conflation this stage was fixed to avoid.
        sw, lw = metrics.get("sw"), metrics.get("lw")
        emp = any(metrics.get(f"floor_is_empirical_{f.lower()}") for f in (sw, lw) if f)
        base = ("**Stage 6 — astrometric precision.** Error curves vs Vega magnitude per channel. "
                "Linestyles match across the jicama (LEFT) and peppar (RIGHT) panels: **dashed** = "
                "formal σ_fit, **solid** = achieved repeatability.\n\n"
                "**formal σ_fit** (dashed) is the PSF fitter's formal per-detection position error. "
                "**rms(offset)** (dotted) is the RMS of the per-star JWST−[VIRAC](DOCROOT#glossary-virac) "
                "offset (external scatter, incl. the VIRAC floor). ")
        if emp:
            base += ("**rms(jwst)** (solid) is the empirical scatter of a star across exposures — "
                     "the **achieved internal repeatability** (sub-mas, well above the formal σ_fit), "
                     "and the number the headline `floor_mas` reports (`floor_is_empirical` true). ")
        else:
            base += ("The empirical **rms(jwst)** repeatability curve needs per-exposure catalogs, "
                     "absent for this obs, so it is not drawn and `floor_mas` falls back to the "
                     "formal σ_fit floor (`floor_is_empirical` false). ")
        base += ("\n\nShaded band = 16–84th percentile. The **lower-left panel** histograms the "
                 "source counts per Vega-mag bin.\n\n"
                 "The **RIGHT column** repeats the precision-vs-magnitude from the peppar "
                 "(Hosek WebbPSF) catalogues, whose magnitudes are instrumental with no zero-point. "
                 "It draws **per-frame formal σ_fit** (dashed, the noise-limited fit error) and the "
                 "**frame-to-frame σ** (solid, the standard deviation of each star's position across "
                 "the exposures, after registering every frame to a common frame with a per-frame "
                 "linear fit that removes pointing/rotation/scale — so this is the intrinsic "
                 "repeatability, not per-frame pointing jitter). That scatter is measured by "
                 "cross-matching the per-frame catalogues.\n\n([how this is made](DOCROOT#stage6))")
        return base
    if n == 10:
        # Built in code so the floors are only quoted when a curve was actually drawn.  The
        # no-product case is handled by the generic red-flag branch above (n != 7).
        filt = metrics.get("filter", "?")
        xf = metrics.get("x_rms_floor_mas"); mf = metrics.get("mag_rms_floor")
        base = (f"**Stage 10 — JWST1PASS across-exposure consistency ({filt}).** From Jay Anderson's "
                f"`MATCHUP.XYMEEE`: for each of {metrics.get('n_stars', 0)} stars found in ≥2 of the "
                f"{metrics.get('n_exposures', 0)} exposures, the RMS of its position (X, Y) and "
                f"instrumental magnitude across those exposures, plus mean quality-of-fit, all vs "
                f"instrumental magnitude — the four panels of Jay's `show_matchup.sm`. Position RMS "
                f"is in mas ({metrics.get('meta_pix_mas', _META_PIX_MAS):.0f} mas/META-pixel). ")
        if xf is not None and mf is not None:
            base += (f"Bright-end floors: {xf:.2f} mas in X, {mf:.3f} mag. ")
        if metrics.get("meta_scale_assumed_sw"):
            base += ("⚠️ Position RMS assumes the 32 mas/pixel **SW** META grid; this is an LW "
                     "filter, whose META grid is coarser — read the X/Y-RMS-in-mas as unconfirmed "
                     "until the LW grid scale is applied. ")
        if metrics.get("saturation_turnover_mag") is not None:
            base += (f"The mag-RMS doubles above its floor brighter than "
                     f"{metrics['saturation_turnover_mag']:.1f} mag (blue dashed — saturation onset). ")
        dets = metrics.get("psfperts_dets") or []
        if dets:
            pv = metrics.get("psfperts_vlim")
            scale = (f"a ±{pv:.3f} fractional-flux scale (data-scaled to the perturbation, capped at "
                     f"Jay's ±0.1)" if pv is not None else "a ±0.1 fractional-flux scale")
            base += (f"\n\nBelow, one full-width row per detector ({', '.join(dets)}) shows that "
                     f"chip's **perturbation-PSF residual** (`LOG.psfperts.fits`): the correction "
                     f"jwst1pass fit from the bright-star fit residuals and added to the library "
                     f"STDPSF, on {scale}, titled with its interior rms. ")
        if metrics.get("extra_figures"):
            base += ("\n\nA companion figure repeats the four consistency panels with a **log** "
                     "y-scale so the bright-end floor and its rise are easier to read. ")
        return base + "([how this is made](DOCROOT#stage10))"
    if n == 11:
        # Built in code so the streak-flag sentence is only stated when an exposure is actually
        # flagged.  The no-product case is the generic red-flag branch above.
        filt = metrics.get("filter", "?"); det = metrics.get("detector_shown", "?")
        ne = metrics.get("n_exposures", 0)
        base = (f"**Stage 11 — effective PSF per exposure ({filt}, {det}).** Each panel is the "
                f"peak-normalised mean of up to {_EPSF_NBRIGHT} stars from one exposure's `_cal` "
                f"image, detected above {_EPSF_THRESH_SIGMA:.0f}σ, isolated (no neighbour within "
                f"{_EPSF_ISO_PX} px), and unsaturated (SATURATED-flagged cores dropped). ")
        ns = metrics.get("n_streaked") or 0
        if ns:
            exps = ", ".join(metrics.get("streaked_exposures") or [])
            qb = metrics.get("qfit_baseline")
            base += (f"⚠️ **{ns} exposure(s) flagged:** {exps} — peppar `qfit` above "
                     f"{_EPSF_QFIT_STREAK_FACTOR:.0f}× the run median"
                     + (f" ({qb:.1f})" if qb is not None else "") + ". ")
        if metrics.get("epsf_rms_radius_by_detector"):
            nd = len(metrics["epsf_rms_radius_by_detector"])
            base += (f"\n\nA companion figure shows one stacked ePSF per detector ({nd} chips) so a "
                     "chip-specific ePSF defect stands out, since each detector is analysed "
                     "independently. ")
        return base + "([how this is made](DOCROOT#stage11))"
    if n == 3:
        # MAST is always shown for information; the pipeline ("our") catalogue, when present, carries
        # the graded verdict.  Built in code so the informational (MAST-only) and graded cases each
        # read correctly and a missing slope/scatter never drops the caption to a bare fragment.
        virac = "[VIRAC reference](DOCROOT#glossary-virac)"
        xm = "[cross-matched](DOCROOT#glossary-crossmatch)"
        # The graded reference band is the VIRAC2 NIR magnitude, which is VVV/VISTA Ks
        # (the refcat keeps only VIRAC-sourced rows for the fit); name it + link the profile.
        refband = ("The reference magnitude is VVV/VISTA **Ks** ([SVO filter profile]"
                   "(http://svo2.cab.inta-csic.es/theory/fps/index.php?id=Paranal/VISTA.Ks)). ")
        match_note = ("Stars are paired one-to-one (mutual nearest neighbour within 0.1″) after "
                      "removing each catalogue's bulk offset from VIRAC. ")
        refband += _stage3_units_note(metrics)
        if metrics.get("our_slope") is not None and metrics.get("offset_to_virac_mas") is None:
            match_note += ("The bulk offset could not be measured (ambiguous cross-correlation), so "
                           "this catalogue was matched without a shift. ")
        if metrics.get("red_flag"):
            return (f"🚩 **Stage 3 — RED FLAG.** {metrics.get('red_flag_reason')}. The photometric "
                    f"locus is still shown (slope {metrics.get('slope', float('nan')):.2f}, scatter "
                    f"{metrics.get('scatter', float('nan')):.2f} mag). " + match_note + refband
                    + "([how this is made](DOCROOT#stage3))")
        if metrics.get("our_slope") is None:            # nothing graded -> informational
            src = metrics.get("primary_source") or metrics.get("source") or "MAST catalogue"
            base = (f"**Stage 3 — photometric calibration (zeropoint).** JWST catalogue magnitude "
                    f"vs {virac} for {xm} stars. The **{src}** panel is shown for information "
                    f"({metrics.get('na_reason', 'not yet gradable')}). ")
            if metrics.get("mast_slope") is not None:
                base += (f"Its slope is {metrics['mast_slope']:.2f} with "
                         f"{metrics['mast_scatter']:.2f} mag scatter; MAST aperture photometry is "
                         f"crowding-limited in the GC, so it is not graded. ")
            return base + refband + "([how this is made](DOCROOT#stage3))"
        src = metrics.get("source", "pipeline catalogue")
        base = (f"**Stage 3 — photometric calibration (zeropoint).** 2-D histogram of JWST "
                f"{metrics.get('sw', 'SW')} catalogue magnitude vs {virac} for "
                f"{metrics.get('n_matched', '?')} {xm} stars. The graded panel is the **{src}** "
                f"catalogue: slope {metrics.get('slope', float('nan')):.2f}, scatter about the "
                f"locus {metrics.get('scatter', float('nan')):.2f} mag. " + match_note)
        if metrics.get("mast_slope") is not None:
            base += (f"The **MAST catalogue** panel is in the dropdown below (slope "
                     f"{metrics['mast_slope']:.2f}, scatter {metrics['mast_scatter']:.2f}); its "
                     f"aperture photometry is crowding-limited, so it is not graded. ")
        return base + refband + "([how this is made](DOCROOT#stage3))"
    try:
        return CAPTIONS[n].format(**{k: (v if v is not None else float("nan"))
                                     for k, v in metrics.items()})
    except (KeyError, ValueError):
        return _HEADLINE.get(n, f"**Stage {n}.**") + f" ([how this is made](DOCROOT#stage{n}))"


def _disk_epoch_iso(paths):
    """ISO date of the earliest ``DATE-OBS`` among the FITS files ``paths`` ('' if none readable).
    The registry takes an observation's epoch from its earliest exposure, so a disk-built tile
    reads its epoch from the same header and shows the same 'Epoch (DATE-OBS)' row."""
    from astropy.io import fits
    dates = []
    for p in paths:
        try:
            d = fits.getheader(p, 0).get("DATE-OBS")
        except (OSError, KeyError, IndexError, ValueError):
            d = None
        if d:
            dates.append(str(d)[:10])
    return min(dates) if dates else ""


def _obs_from_disk(program, obs, base=BASE):
    """Fallback registry for on-cluster runs where the release portal is unreachable:
    find the field dir on disk holding this obs's mosaics and read its NIRCam filters.

    A tile can be DELIVERED to MAST before our pipeline has reduced it (e.g. a treasury tile
    whose reduce is held on a partial exposure set): its own merged mosaic does not exist yet, so
    the mosaic pass below finds nothing.  A MAST-only pass then builds the observation from the
    MAST-delivered NIRCam i2d, so the delivered tile still gets a QA issue driven by MAST products
    (mirrors ``_miri_obs_from_disk``).  Without it a delivered-but-unreduced tile gets no QA at all
    (JWST-GC/data-qa#161)."""
    from .observations import CURATED, FIELDS
    cur = CURATED.get(f"jw{int(program):05d}-o{obs}", {})

    def _made(fld, filts, paths=()):
        return Observation(program=str(int(program)), obs=obs,
                           target=FIELDS.get(fld, fld.title()),   # display name -> matches issue title
                           release_field=fld, instrument="NIRCam", filters=filts,
                           visits=cur.get("visits", []),
                           epoch=cur.get("epoch") or _disk_epoch_iso(paths),
                           notes=cur.get("notes", ""))

    for d in sorted(glob.glob(f"{base}/*/")):
        fld = os.path.basename(d.rstrip("/"))
        stem = f"jw{int(program):05d}-o{obs}_t001_nircam_clear-*-merged_i2d.fits"
        hits = (glob.glob(f"{base}/{fld}/*/pipeline/{stem}")
                + glob.glob(f"{base}/{fld}/images-merged/{stem}"))  # not-yet-released layout
        if not hits:
            continue
        filts = sorted({m.group(1).upper() for h in hits
                        if (m := re.search(r"clear-(f\d{3}[wnm])-merged", os.path.basename(h).lower()))})
        return _made(fld, filts, hits)

    # MAST-only pass: a delivered tile with no merged mosaic of ours yet.  Read the NIRCam filters
    # from the MAST-delivered i2d under mastDownload, accepting any tile token (_t001_../_t113_..).
    obsid = f"jw{int(program):05d}-o{obs}"
    for d in sorted(glob.glob(f"{base}/*/")):
        fld = os.path.basename(d.rstrip("/"))
        mhits = glob.glob(f"{base}/{fld}/mastDownload/**/{obsid}_t*_nircam_*_i2d.fits",
                          recursive=True)
        filts = sorted({m.group(1).upper() for h in mhits
                        if (m := re.search(r"clear-(f\d{3}[wnm])", os.path.basename(h).lower()))})
        if filts:
            return _made(fld, filts, mhits)
    return None


def _json_default(o):
    """json.dump default: coerce numpy scalars/arrays (a stage metric like ``passed`` or
    ``red_flag`` can be a ``np.bool_`` from an ndarray comparison, which stdlib json cannot
    serialize -> the whole metrics write crashes AFTER every stage already posted)."""
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def _miri_obs_from_disk(program, obs, base=BASE):
    """Construct a MIRI Observation from the MIRI i2d(s) on disk (portal-independent)."""
    from .observations import FIELDS, CURATED
    obsid = f"jw{int(program):05d}-o{obs}"

    def _made(fld, filts):
        cur = CURATED.get(obsid, {})
        return Observation(program=str(int(program)), obs=obs, target=FIELDS.get(fld, fld.title()),
                           release_field=fld, instrument="MIRI", filters=filts,
                           visits=cur.get("visits", []), epoch=cur.get("epoch", ""),
                           notes=cur.get("notes", ""))

    for d in sorted(glob.glob(f"{base}/*/")):
        fld = os.path.basename(d.rstrip("/"))
        # recurse into mastDownload/JWST/<product>/ and accept any tile token (_t001_../_t003_);
        # a locally-reduced tile can have no MAST copy at all and live only in <FILT>/pipeline/
        hits = (glob.glob(f"{base}/{fld}/mastDownload/**/{obsid}_t*_miri_*_i2d.fits",
                          recursive=True)
                + glob.glob(f"{base}/{fld}/*/pipeline/{obsid}_t*_miri_*_i2d.fits"))
        # `_miri_filters` is what makes the loose pipeline glob safe: it matches the two science
        # stems only, so an outlier intermediate or a model/residual mosaic contributes no filter.
        # Gate on the FILTERS rather than on the raw hits, or a directory holding only those
        # byproducts would claim the observation and hand back an Observation with no filters.
        filts = _miri_filters(hits)
        if not filts:
            continue
        return _made(fld, filts)

    # Last: a tile the monitor auto-downloaded and that no field tree has a copy of.  That tree is
    # field-less, so the release_field cannot come from a directory name -- take it from the
    # monitor's own program->field map, the same one it files the download under.  Without this a
    # 10678 MIRI parallel that has arrived but not yet been staged into `gc-treasury/` reads
    # "portal + on-disk empty" and gets no MIRI stage at all (#166 review, non-blocking 3).
    filts = _miri_filters(glob.glob(
        f"{_download_root()}/mastDownload/**/{obsid}_t*_miri_*_i2d.fits", recursive=True))
    if filts:
        from .mast_monitor import field_for
        fld = field_for(program, obs)
        if fld:                       # an unregistered program maps to "" -- no field, no guess
            return _made(fld, filts)
    return None


def _miri_caption(metrics, repo):
    doc = f"https://github.com/{repo}/blob/main/docs/qa_methods.md#stagemiri"
    # An older metrics JSON (written before #163) carries no `i2d_source`; say "i2d image" rather
    # than guess a provenance for it.  A caption must never assert where an image came from.
    src = _MIRI_I2D_CAPTION.get(metrics.get("i2d_source"), "i2d image")
    parts = [f"**MIRI {metrics.get('filt','')} basics.** {src}"]
    if metrics.get("spitzer"):
        # only claim a shared footprint when the Spitzer cutout was reprojected onto the MIRI grid
        # AND actually covers the field; otherwise the panel is only wavelength-matched.
        foot = (", reprojected onto the MIRI grid (same footprint)"
                if metrics.get("spitzer_footprint_matched") else " (footprint not matched)")
        parts.append("a Spitzer side-by-side at the matching wavelength (IRAC 8 µm below ~14 µm, "
                     "MIPS 24 µm above)" + foot)
    if metrics.get("sat_median") is not None:
        parts.append(f"a per-exposure saturation mask from the MAST DQ "
                     f"(median {100 * metrics['sat_median']:.2f}%, max {100 * metrics['sat_max']:.2f}% "
                     f"saturated over {metrics['sat_n_frames']} `{metrics['sat_kind']}` frames)")
    body = ", plus ".join(parts) if len(parts) > 1 else parts[0]
    if metrics.get("available") is False:
        return (f"**MIRI basics — pending.** The input data for this stage are not yet on disk "
                f"({metrics.get('na_reason', 'not available')}); it will appear once the data land. "
                f"([how this is made]({doc}))")
    if metrics.get("red_flag"):
        return (f"🚩 **MIRI basics — {metrics.get('red_flag_reason','no data')}.** "
                f"([how this is made]({doc}))")
    return f"{body}. ([how this is made]({doc}))"


def _run_miri(args):
    """Build + optionally post the MIRI overview for one observation."""
    mo = [o for o in registry(programs=[args.program])
          if o.obs == args.obs and o.instrument == "MIRI"]
    o = mo[0] if mo else _miri_obs_from_disk(args.program, args.obs)
    if o is None:
        print(f"no MIRI obs for program {args.program} obs {args.obs} (portal + on-disk empty)",
              file=sys.stderr)
        return 1
    if args.target:
        o = replace(o, target=args.target)
    with _recording_inputs() as rec:
        png, metrics = miri_overview(o)
    metrics["inputs"] = [dict(role=r, path=q) for r, q in rec]
    print(f"{o.obsid}: MIRI overview -> {png}  passed={metrics.get('passed')}")
    mdir = os.path.join(os.path.dirname(__file__), "metrics")
    os.makedirs(mdir, exist_ok=True)
    mpath = os.path.join(mdir, f"{o.obsid}.json")
    all_metrics = {}
    if os.path.exists(mpath):
        try:
            with open(mpath) as fh:
                all_metrics = json.load(fh)
        except (OSError, ValueError):
            all_metrics = {}
    all_metrics["miri"] = metrics
    with open(mpath, "w") as fh:
        json.dump(all_metrics, fh, indent=2, default=_json_default)
    if args.post:
        try:
            from .post_diagnostics import post_stage, unpost_stage, PostError
            if metrics.get("available") is False:
                unpost_stage(o, "miri", args.repo)
            else:
                post_stage(o, "miri", png, _miri_caption(metrics, args.repo), args.repo)
        except (PostError, OSError) as e:
            print(f"  MIRI: post FAILED (figure built OK): {e}", file=sys.stderr)
        _update_index(o, args.repo)
    return 0


def _update_index(o, repo):
    """Refresh the issue-body comment index once per run, after all stage posts."""
    from .post_diagnostics import update_index, PostError
    try:
        update_index(o, repo)
    except (PostError, OSError) as e:
        print(f"  index: update FAILED: {e}", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--program", required=True)
    ap.add_argument("--obs", required=True)
    ap.add_argument("--stage", nargs="+", type=int,
                    default=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
    ap.add_argument("--sw", default=None); ap.add_argument("--lw", default=None)
    ap.add_argument("--target", default=None, help="override display target (issue-title match)")
    ap.add_argument("--post", action="store_true", help="post/update the issue comments")
    ap.add_argument("--repo", default=os.environ.get("QA_REPO", "JWST-GC/data-qa"))
    ap.add_argument("--miri", action="store_true",
                    help="build the MIRI overview (i2d + Spitzer + saturation) instead of NIRCam stages")
    args = ap.parse_args(argv)

    if args.miri:
        return _run_miri(args)

    # diagnostics are NIRCam-only; when the portal registry is reachable it returns BOTH the
    # NIRCam and MIRI observation for a shared obsid (e.g. cloudc 2221-o002), so filter to
    # NIRCam explicitly -- else obs[0] can be the MIRI one (F2550W etc).
    obs = [o for o in registry(programs=[args.program])
           if o.obs == args.obs and o.instrument == "NIRCam"]
    o = obs[0] if obs else _obs_from_disk(args.program, args.obs)
    if o is None:
        print(f"no obs for program {args.program} obs {args.obs} (portal + on-disk both empty)",
              file=sys.stderr)
        return 1
    if args.target:
        o = replace(o, target=args.target)
    # Pick the CMD/QA filters from those that actually HAVE data on disk, not the program's nominal
    # filter list.  The portal lists all six Sgr A* filters, but only F212N+F405N have mosaics and
    # catalogs; picking blindly gave F212N+F444W -> a false "no catalog" red flag (issue #39).
    avail = _available_filters(o) or o.filters
    with_mosaic = _filters_with_mosaic(o)
    sw, lw = pick_filters(avail, args.sw, args.lw, prefer=with_mosaic)
    print(f"{o.obsid}: SW={sw} LW={lw} filters={o.filters} (with data: {avail}; "
          f"reduced mosaic: {with_mosaic})")
    # metrics json where make_issues.render_body reads checkbox state; write INCREMENTALLY
    # and isolate each stage so a corrupt FITS / photutils failure / GitHub 5xx on one stage
    # doesn't drop the metrics of the stages that succeeded or stop later stages.
    mdir = os.path.join(os.path.dirname(__file__), "metrics")
    os.makedirs(mdir, exist_ok=True)
    mpath = os.path.join(mdir, f"{o.obsid}.json")
    all_metrics = {}
    if os.path.exists(mpath):
        try:
            with open(mpath) as fh:
                all_metrics = json.load(fh)
        except (OSError, ValueError):
            all_metrics = {}
    for n in args.stage:
        try:
            png, metrics = build_stage(o, n, sw, lw)
        # NB: AttributeError is deliberately NOT caught -- it almost always means a typo in a
        # stage, not a data problem (the real None-attr data cases are guarded at the source).
        except (OSError, ValueError, IndexError, KeyError, RuntimeError) as e:
            print(f"  stage {n}: FAILED to build: {type(e).__name__}: {e}", file=sys.stderr)
            all_metrics[f"stage{n}"] = dict(stage=n, error=f"{type(e).__name__}: {e}",
                                            passed=False, inputs=list(_LAST_FAILED_INPUTS))
            with open(mpath, "w") as fh:
                json.dump(all_metrics, fh, indent=2, default=_json_default)
            continue
        prior = all_metrics.get(f"stage{n}")
        all_metrics[f"stage{n}"] = metrics
        print(f"  stage {n}: {png}  passed={metrics.get('passed')}")
        with open(mpath, "w") as fh:          # persist before the (fallible) network post
            json.dump(all_metrics, fh, indent=2, default=_json_default)
        if args.post:
            try:
                from .post_diagnostics import post_stage, unpost_stage, PostError, RollDowngradeError
                if metrics.get("available") is False:
                    unpost_stage(o, n, args.repo)
                else:
                    post_stage(o, n, png, caption_for(n, metrics), args.repo,
                               extra_images=metrics.get("extra_figures"))
                # Stage 6 emits a SECOND figure recomputed excluding stage-11-flagged bad-PSF
                # exposures; post it under its own marker so it sits beside, not over, the main one.
                if n == 6 and metrics.get("clean_png"):
                    post_stage(o, "6clean", metrics["clean_png"],
                               caption_for("6clean", metrics), args.repo)
                    print(f"  stage 6clean: {metrics['clean_png']}  "
                          f"excluding {metrics.get('excluded_exposures')}")
            except RollDowngradeError as e:
                # the corrected comment stays, so keep the metrics that match it on disk too
                print(f"  stage {n}: post FAILED (figure built OK): {e}", file=sys.stderr)
                if prior is not None:
                    all_metrics[f"stage{n}"] = prior
                    with open(mpath, "w") as fh:
                        json.dump(all_metrics, fh, indent=2, default=_json_default)
            except (PostError, OSError) as e:
                print(f"  stage {n}: post FAILED (figure built OK): {e}", file=sys.stderr)
    if args.post:
        _update_index(o, args.repo)
    print(f"metrics -> {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
