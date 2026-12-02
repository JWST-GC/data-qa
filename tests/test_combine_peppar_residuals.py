"""``scripts/peppar/combine_peppar_residuals.py``: which frames each PEPPAR run contributes, what the
products are called, and which sky goes back into a sky-restored product."""
import importlib.util
import os
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "scripts", "peppar", "combine_peppar_residuals.py")
EXP = "jw10678105001_02101_00001_nrca1_cal"


@pytest.fixture
def comb(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_QA_REPO", os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT))))
    spec = importlib.util.spec_from_file_location("combine_peppar_residuals", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.D, "_PEPPAR_ROOTS", {})
    monkeypatch.setattr(mod.D, "_PEPPAR_DEFAULT_ROOT", str(tmp_path))
    return mod


@pytest.fixture
def obs():
    return SimpleNamespace(field="gc-treasury", program="10678", obs="105", obsid="jw10678-o105")


def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()
    return str(path)


def _cal(tmp_path, name=EXP):
    return _touch(tmp_path / "gc-treasury" / "F212N" / "pipeline" / f"{name}.fits")


@pytest.mark.parametrize("version, tag", [("sept", "_peppar_FINAL"), ("v3", "_peppar3_FINAL"),
                                          ("nanfix", "_pepparnanfix_FINAL")])
def test_each_run_has_its_own_product_names(comb, version, tag):
    plain = comb.output_path("/x/a_i2d.fits", "/d", version=version)
    sky = comb.output_path("/x/a_i2d.fits", "/d", restore_sky=True, version=version)
    assert plain == f"/d/a{tag}_residual_mean_i2d.fits"
    assert sky == f"/d/a{tag}_skyrestored_residual_mean_i2d.fits"


def test_rerun_frames_come_from_the_given_root(comb, obs, tmp_path):
    cal = _cal(tmp_path)
    root = tmp_path / "rerun"
    res = _touch(root / "o105" / "F212N" / "NRCA1" / f"{EXP}_gc-treasury_res_FINAL.fits")
    # a residual of another observation and one with no cal frame are left out
    _touch(root / "o105" / "F212N" / "NRCA1" / "jw10678106001_02101_00001_nrca1_cal_gc-treasury_res_FINAL.fits")
    _touch(root / "o105" / "F212N" / "NRCA2" / "jw10678105001_02101_00009_nrca2_cal_gc-treasury_res_FINAL.fits")
    _cal(tmp_path, "jw10678106001_02101_00001_nrca1_cal")
    frames = comb.rooted_frames(obs, "F212N", str(root))
    assert [(f["path"], f["unit_path"], f["wcs_aligned"]) for f in frames] == [(res, cal, False)]


def test_rerun_root_without_the_tile_gives_a_reason(comb, obs, tmp_path):
    assert "no o105/F212N directory" in comb.rooted_frames(obs, "F212N", str(tmp_path / "rerun"))


def test_v3_frames_read_the_extracted_catalogs_layout(comb, obs, tmp_path):
    cal = _cal(tmp_path)
    d = tmp_path / "gc-treasury" / "peppar_v3" / "o105" / "F212N" / "NRCA1" / "extracted_catalogs"
    res = _touch(d / f"{EXP}_o105_F212N_res_FINAL.fits")
    frames = comb.v3_frames(obs, "F212N")
    assert [(f["path"], f["unit_path"]) for f in frames] == [(res, cal)]


def test_v3_frames_accept_the_box_size_suffix(comb, obs, tmp_path):
    _cal(tmp_path)
    d = tmp_path / "gc-treasury" / "peppar_v3" / "o105" / "F212N" / "NRCA1" / "extracted_catalogs"
    res = _touch(d / f"{EXP}_o105_F212N_box50_res_FINAL.fits")
    assert [f["path"] for f in comb.v3_frames(obs, "F212N")] == [res]


def test_sky_comes_from_the_highest_iteration(comb, tmp_path):
    stem = str(tmp_path / f"{EXP}_gc-treasury_")
    for n, value in ((1, 3.0), (2, 7.0)):
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.full((4, 4), value, dtype=np.float32))]
                     ).writeto(f"{stem}iter{n}_bkg.fits")
    np.testing.assert_array_equal(comb.peppar_sky(f"{stem}res_FINAL.fits"), 7.0)


def test_a_frame_without_a_sky_file_is_an_error(comb, tmp_path):
    with pytest.raises(FileNotFoundError):
        comb.peppar_sky(str(tmp_path / f"{EXP}_gc-treasury_res_FINAL.fits"))


@pytest.mark.parametrize("version, root", [("nanfix", None), ("sept", "/somewhere"), ("v3", "/somewhere")])
def test_root_goes_with_the_rerun_version_only(comb, obs, version, root):
    with pytest.raises(ValueError):
        comb.combine(obs, "F212N", version=version, peppar_root=root)


def test_september_build_pins_data_qa_to_the_september_run(comb, obs, monkeypatch):
    """With data-qa preferring peppar_v3 by default, a September build must still read <field>/peppar."""
    seen = {}
    monkeypatch.setattr(comb.D, "_mosaic_path", lambda o, filt: "/x/a_i2d.fits")
    monkeypatch.setattr(comb.D, "_peppar_dir",
                        lambda o, filt: seen.setdefault("dir", os.environ.get("QA_PEPPAR_VERSION")) and "/d")
    monkeypatch.setattr(comb.D, "_s15_peppar",
                        lambda o, filt: seen.setdefault("frames", os.environ.get("QA_PEPPAR_VERSION")) and "stub")
    monkeypatch.setenv("QA_PEPPAR_VERSION", "v3")
    assert comb.combine(obs, "F212N", log=lambda s: None) is None
    assert seen == {"dir": "sept", "frames": "sept"}
    assert os.environ["QA_PEPPAR_VERSION"] == "v3"           # the caller's setting comes back


def test_september_pin_leaves_no_variable_behind(comb, monkeypatch):
    monkeypatch.delenv("QA_PEPPAR_VERSION", raising=False)
    with comb.september_run_only():
        assert os.environ["QA_PEPPAR_VERSION"] == "sept"
    assert "QA_PEPPAR_VERSION" not in os.environ


def test_september_pin_is_undone_when_the_lookup_raises(comb, monkeypatch):
    monkeypatch.setenv("QA_PEPPAR_VERSION", "v3")
    with pytest.raises(RuntimeError):
        with comb.september_run_only():
            raise RuntimeError("lookup failed")
    assert os.environ["QA_PEPPAR_VERSION"] == "v3"
