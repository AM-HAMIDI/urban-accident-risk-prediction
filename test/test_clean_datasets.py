"""Data tests: verify the cleaned datasets in dataset/clean.

One test per registered check (duplicates, invalid coordinates, complete grids, domains, ...).
Sources that have not been built yet are skipped, so the suite also runs on a fresh clone.
Run only these with:  pytest -m data
"""
import pytest

from accident_risk.clean import CLEAN_OUTPUTS
from accident_risk.common import load_config
from accident_risk.validate import CHECKS, check_manifest

pytestmark = pytest.mark.data
_cfg = load_config()


def _built(source: str) -> bool:
    return all((_cfg.paths.clean / f).exists() for f in CLEAN_OUTPUTS[source])


CASES = [pytest.param(source, name, fn, id=f"{source}: {name}")
         for source, checks in CHECKS.items() for name, fn in checks]


@pytest.mark.parametrize("source,name,fn", CASES)
def test_clean_dataset(source, name, fn):
    if not _built(source) or (source != "boundaries" and not _built("boundaries")):
        pytest.skip(f"{source} not built (run: accident-risk build -s {source})")
    ok, detail = fn(_cfg, _cfg.paths.clean, _cfg.paths.clean)
    assert ok, detail


def test_manifest_checksums_match_files():
    if not (_cfg.paths.clean / "manifest.json").exists():
        pytest.skip("no clean manifest yet")
    failed = [c for c in check_manifest(_cfg, _cfg.paths.clean) if not c.ok]
    assert not failed, [f"{c.source}: {c.name}" for c in failed]


def test_every_built_source_has_manifest_entry():
    from accident_risk.common import read_json
    m = read_json(_cfg.paths.clean / "manifest.json", {"sources": {}})["sources"]
    built = [s for s in CLEAN_OUTPUTS if _built(s)]
    if not built:
        pytest.skip("nothing built yet")
    assert set(built) <= set(m), f"missing manifest entries: {set(built) - set(m)}"
