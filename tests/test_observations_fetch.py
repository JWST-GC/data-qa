"""registry() is built from MAST over the curated PROGRAMS obsid->field map.
Covers: curated-obsid selection, calib_level>=2 gate, per-instrument grouping, and
loud recording of a MAST failure (a network error must never silently look like an
empty registry -- live issue #4: the weekly sync 'synced' an empty registry)."""
import pytest

from data_qa import make_issues, mast_monitor, observations


def _row(obs_id, filters, inst="NIRCAM/IMAGE", calib=2, t_max=59800.0):
    return {"obs_id": obs_id, "t_max": t_max, "t_obs_release": 59900.0,
            "calib_level": calib, "instrument_name": inst, "filters": filters,
            "target_name": "GC"}


@pytest.fixture(autouse=True)
def _clean_errors():
    observations.LAST_FETCH_ERRORS.clear()
    yield
    observations.LAST_FETCH_ERRORS.clear()


def test_registry_from_mast_over_curated_programs(monkeypatch):
    """All curated gc2211 obsids get an Observation from MAST -- including ones the
    web release never listed -- and uncurated obsids of the same program do not."""
    rows = [
        _row("jw02211-o023_t001_nircam", "F200W;F277W"),
        _row("jw02211-o028_t001_nircam", "F150W;F277W"),
        _row("jw02211-o046_t001_nircam", "F200W;F277W"),
        _row("jw02211-o049_t001_nircam", "F200W;F277W"),
        _row("jw02211-o050_t001_nircam", "F200W;F277W"),
        _row("jw02211-o099_t001_nircam", "F200W"),              # NOT in PROGRAMS -> excluded
        _row("jw02211-o028_t001_nircam", "CLEAR;F150W", calib=-1),  # planned dup -> ignored
    ]
    monkeypatch.setattr(mast_monitor, "query_program", lambda prog: rows)
    obs = observations.registry(programs=[2211])
    assert {o.obs for o in obs} == {"023", "028", "046", "049", "050"}
    byobs = {o.obs: o for o in obs}
    assert byobs["028"].filters == ["F150W", "F277W"]           # F277W present (MAST, not on-disk)
    # split into one field per obs (pipeline #469, #119), but the display target stays "GC 2211"
    assert all(o.instrument == "NIRCam" and o.target == "GC 2211"
               and o.field == f"gc2211_o{o.obs}" for o in obs)
    assert observations.LAST_FETCH_ERRORS == []


def test_registry_excludes_uncalibrated(monkeypatch):
    """A curated obsid with only uncalibrated products (calib_level < 2) has nothing
    to QA yet -> no Observation."""
    monkeypatch.setattr(mast_monitor, "query_program",
                        lambda prog: [_row("jw02211-o023_t001_nircam", "F200W", calib=1)])
    assert observations.registry(programs=[2211]) == []


def test_registry_groups_by_instrument(monkeypatch):
    """NIRCam and MIRI of the same (program, obs) are separate deliveries -> two
    Observations (two issues)."""
    rows = [_row("jw05365-o001_t001_nircam", "F200W", inst="NIRCAM/IMAGE"),
            _row("jw05365-o001_t001_miri", "F770W", inst="MIRI/IMAGE")]
    monkeypatch.setattr(mast_monitor, "query_program", lambda prog: rows)
    obs = observations.registry(programs=[5365])
    assert {o.instrument for o in obs} == {"NIRCam", "MIRI"}
    assert all(o.obs == "001" and o.field == "sgrb2" for o in obs)


def test_registry_2221_miri_parallels_label_by_where_they_point(monkeypatch):
    """2221 numbers its NIRCam and MIRI observations of the Brick and Cloud C in opposite
    order (issues #31, #153): o001 NIRCam=Brick / MIRI=Cloud C, o002 NIRCam=Cloud C /
    MIRI=Brick.  Both directions are pinned, and NIRCam keeps the PROGRAMS routing."""
    rows = [_row("jw02221-o001_t001_nircam", "F212N", inst="NIRCAM/IMAGE"),
            _row("jw02221-o001_t001_miri", "F2550W", inst="MIRI/IMAGE"),
            _row("jw02221-o002_t001_nircam", "F212N", inst="NIRCAM/IMAGE"),
            _row("jw02221-o002_t001_miri", "F2550W", inst="MIRI/IMAGE")]
    monkeypatch.setattr(mast_monitor, "query_program", lambda prog: rows)
    got = {(o.obs, o.instrument): o.field for o in observations.registry(programs=[2221])}
    assert got == {("001", "NIRCam"): "brick", ("001", "MIRI"): "cloudc",
                   ("002", "NIRCam"): "cloudc", ("002", "MIRI"): "brick"}


def test_registry_records_mast_failure_loudly(monkeypatch, capsys):
    """A MAST query failure contributes no observations but is RECORDED (never a
    silent empty), so make_issues can refuse to sync."""
    import requests

    def boom(prog):
        raise requests.exceptions.ConnectionError("simulated MAST outage")
    monkeypatch.setattr(mast_monitor, "query_program", boom)
    obs = observations.registry(programs=[2211])
    assert obs == []
    assert observations.LAST_FETCH_ERRORS                       # recorded, not just printed
    assert "MAST query FAILED" in capsys.readouterr().err


def test_registry_records_missing_dependency_loudly(monkeypatch, capsys):
    """A missing runtime dep (e.g. astroquery in a stdlib-only Action) is recorded
    loud-but-guarded, NOT an uncaught crash -- and is caught BEFORE the
    mast_query_errors() clause, whose evaluation would itself import astroquery and
    re-raise the ModuleNotFoundError."""
    def no_dep(prog):
        raise ModuleNotFoundError("No module named 'astroquery'")
    monkeypatch.setattr(mast_monitor, "query_program", no_dep)
    obs = observations.registry(programs=[2211])
    assert obs == []
    assert any("dependency MISSING" in m for m in observations.LAST_FETCH_ERRORS)
    assert "dependency MISSING" in capsys.readouterr().err


def test_all_program_fields_have_display_names():
    """Every field key referenced by mast_monitor.PROGRAMS must have a FIELDS display
    name: target -> issue_title (idempotency key), so a later-added name would rename
    an existing issue and spawn a duplicate."""
    keys = {f for m in mast_monitor.PROGRAMS.values() for f in m.values()}
    keys.add(mast_monitor.TREASURY_FIELD)
    missing = keys - set(observations.FIELDS)
    assert not missing, f"PROGRAMS field(s) missing from FIELDS: {sorted(missing)}"


def test_make_issues_aborts_on_empty_registry_with_fetch_errors(monkeypatch, capsys):
    def fake_registry(**kwargs):
        observations.LAST_FETCH_ERRORS.append("MAST query FAILED: program 2211: ConnectionError")
        return []
    monkeypatch.setattr(make_issues, "registry", fake_registry)
    rc = make_issues.main(["--dry-run"])
    assert rc == 3                                     # loud abort, distinct code
    err = capsys.readouterr().err
    assert "ABORT" in err and "refusing" in err


def test_make_issues_genuinely_empty_keeps_old_behavior(monkeypatch, capsys):
    monkeypatch.setattr(make_issues, "registry", lambda **kwargs: [])
    # with a token the run also lists the repo's issues to find the 10678 tiles; keep it offline
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    rc = make_issues.main(["--dry-run"])
    assert rc == 1                                     # unchanged exit path
    assert "no matching observations" in capsys.readouterr().err
