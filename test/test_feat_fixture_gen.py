"""Tests for the ``fixture`` feature: synthetic benchmark repos with exact ground truth."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.core.types import MigrationSpec
from ariadne.eval.groundtruth import ast_ground_truth
from ariadne.features._fixture_gen_build import Options, build_fixture
from ariadne.features._fixture_gen_model import parse_apis, split_module
from ariadne.features._fixture_gen_shapes import SHAPES
from ariadne.features.fixture_gen import verify_fixture, write_fixture

REQUESTS_LIKE = {
    "id": "requests-to-httpx-mini",
    "title": "requests to httpx",
    "description": "test spec",
    "source_api": [
        "requests.get", "requests.post", "requests.put", "requests.delete", "requests.head",
        "requests.options", "requests.request", "requests.Session", "requests.session", "requests.Response",
        "requests.RequestException", "requests.exceptions.RequestException", "requests.Timeout",
        "requests.exceptions.Timeout", "requests.ConnectionError", "requests.HTTPError",
    ],
    "target_api": ["httpx.get", "httpx.post", "httpx.Client", "httpx.HTTPError", "httpx.TimeoutException"],
}
STDLIB_LIKE = {
    "id": "datetime-utcnow-mini", "title": "utcnow", "description": "stdlib attribute chain",
    "source_api": ["datetime.datetime.utcnow", "datetime.datetime.utcfromtimestamp"],
    "target_api": ["datetime.datetime.now"],
}
CONSTANTS_LIKE = {
    "id": "six-mini", "title": "six", "description": "constants and functions",
    "source_api": ["six.PY2", "six.PY3", "six.text_type", "six.iteritems", "six.moves.urllib.parse.urlparse",
                   "six.Iterator"],
    "target_api": ["str"],
}


def _spec(data: dict) -> MigrationSpec:
    return MigrationSpec(**{k: data[k] for k in ("id", "title", "description", "source_api", "target_api")})


def _spec_file(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / f"{data['id']}.json"
    path.write_text(json.dumps(data))
    return path


def _generate(tmp_path: Path, data: dict, **kw) -> tuple[Path, dict]:
    spec = _spec(data)
    fixture = build_fixture(spec, Options(**kw))
    out = tmp_path / f"out-{data['id']}-{kw.get('seed', 0)}"
    write_fixture(out, fixture.files)
    return out, fixture.truth


def _cli(capsys: pytest.CaptureFixture, *argv: str) -> tuple[int, dict | None, str]:
    rc = main(["fixture", *argv])
    captured = capsys.readouterr()
    return rc, (json.loads(captured.out) if captured.out.strip() else None), captured.err


@pytest.mark.parametrize("data", [REQUESTS_LIKE, STDLIB_LIKE, CONSTANTS_LIKE], ids=lambda d: d["id"])
@pytest.mark.parametrize("seed", [0, 3])
def test_ground_truth_agrees_with_ast(tmp_path: Path, data: dict, seed: int) -> None:
    out, truth = _generate(tmp_path, data, n_modules=12, seed=seed)
    ast_truth = ast_ground_truth(out, _spec(data))
    assert [list(k) for k in ast_truth] == truth["truth"]
    assert truth["counts"]["sites"] == len(truth["truth"]) > 0
    report = verify_fixture(out, _spec(data), truth)
    assert report["agree"], report


def test_ground_truth_file_matches_returned_truth(tmp_path: Path) -> None:
    out, truth = _generate(tmp_path, REQUESTS_LIKE, n_modules=6)
    on_disk = json.loads((out / "ground_truth.json").read_text())
    assert on_disk == truth
    assert on_disk["generator"] == "ariadne fixture"
    assert sorted(on_disk["files"]) == sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())


def test_decoys_mention_the_api_but_are_not_sites(tmp_path: Path) -> None:
    out, truth = _generate(tmp_path, REQUESTS_LIKE, n_modules=10, decoys_per_module=6)
    sites = {tuple(k) for k in truth["truth"]}
    kinds = {d["kind"] for d in truth["decoys"]}
    assert {"comment", "string", "docstring", "fstring", "attribute-lookalike", "identifier-lookalike"} <= kinds
    for d in truth["decoys"]:
        assert (d["path"], d["line"]) not in sites
        line = (out / d["path"]).read_text().splitlines()[d["line"] - 1].strip()
        assert line == d["text"]
    textual = [d for d in truth["decoys"] if d["kind"] in ("comment", "string", "fstring", "docstring")]
    assert all("requests." in d["text"] for d in textual)


def test_sites_point_at_real_lines_and_clean_modules_have_none(tmp_path: Path) -> None:
    out, truth = _generate(tmp_path, REQUESTS_LIKE, n_modules=10, clean_every=3)
    clean = {m["path"] for m in truth["modules"] if m["clean"]}
    assert len(clean) == 3
    assert not [s for s in truth["sites"] if s["path"] in clean]
    for s in truth["sites"]:
        assert (out / s["path"]).read_text().splitlines()[s["line"] - 1].strip() == s["text"]
        assert s["kind"] in ("usage", "import") and s["symbols"]


def test_coverage_of_shapes_and_import_styles(tmp_path: Path) -> None:
    _, truth = _generate(tmp_path, REQUESTS_LIKE, n_modules=20, clean_every=0)
    usage_shapes = {s["shape"] for s in truth["sites"] if s["kind"] == "usage"}
    assert set(SHAPES) - {"constant_read"} <= usage_shapes
    assert set(truth["by_style"]) == {"plain", "alias", "from", "mixed", "guarded", "star"}
    import_shapes = {s["shape"] for s in truth["sites"] if s["kind"] == "import"}
    assert {"plain-import", "alias-import", "star-import", "guarded-import", "lazy_import"} <= import_shapes
    assert truth["dependency_pins"] and {p["path"] for p in truth["dependency_pins"]} == {
        "pyproject.toml", "requirements.txt"}


def test_deterministic_per_seed() -> None:
    spec = _spec(REQUESTS_LIKE)
    a = build_fixture(spec, Options(n_modules=7, seed=11)).files
    b = build_fixture(spec, Options(n_modules=7, seed=11)).files
    c = build_fixture(spec, Options(n_modules=7, seed=12)).files
    assert a == b
    assert a != c


def test_shape_filter_and_module_split() -> None:
    spec = _spec(REQUESTS_LIKE)
    truth = build_fixture(spec, Options(n_modules=5, shapes=["dispatch_table"], clean_every=0)).truth
    assert {s["shape"] for s in truth["sites"] if s["kind"] == "usage"} == {"dispatch_table"}
    assert split_module("requests.exceptions.Timeout") == ("requests.exceptions", ("Timeout",))
    assert split_module("datetime.datetime.utcnow") == ("datetime", ("datetime", "utcnow"))
    apis, skipped = parse_apis(["requests", "logging.info", "requests.get", "bad.na-me"])
    assert [a.entry for a in apis] == ["requests.get"] and len(skipped) == 3


def test_unusable_spec_and_shape_mismatch_raise() -> None:
    with pytest.raises(ValueError, match="no usable source_api"):
        build_fixture(_spec({**REQUESTS_LIKE, "source_api": ["logging.info"]}), Options())
    with pytest.raises(ValueError, match="fit the spec"):
        build_fixture(_spec(STDLIB_LIKE), Options(shapes=["session_class"]))


def test_verify_reports_a_tampered_ground_truth(tmp_path: Path) -> None:
    out, truth = _generate(tmp_path, REQUESTS_LIKE, n_modules=4, clean_every=0)
    dropped = truth["truth"][0]
    tampered = {**truth, "truth": truth["truth"][1:]}
    report = verify_fixture(out, _spec(REQUESTS_LIKE), tampered)
    assert not report["agree"] and report["unexpected_in_ast"] == [dropped]


def test_cli_generates_verifies_and_runs_tests(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    out = tmp_path / "bench"
    rc, doc, _ = _cli(capsys, "--spec", str(_spec_file(tmp_path, REQUESTS_LIKE)), "--out", str(out),
                   "--modules", "6", "--seed", "5", "--package", "shop", "--run-tests")
    assert rc == 0, doc
    assert doc["verify"]["agree"] and doc["tests_run"]["passed"], doc
    assert doc["package"] == "shop" and doc["modules"] == 6
    assert (out / "shop" / "__init__.py").is_file() and (out / "conftest.py").is_file()
    assert json.loads((out / "ground_truth.json").read_text())["seed"] == 5


def test_cli_out_dir_safety(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    spec = str(_spec_file(tmp_path, REQUESTS_LIKE))
    out = tmp_path / "bench"
    assert _cli(capsys, "--spec", spec, "--out", str(out), "--modules", "2")[0] == 0
    rc, _, err = _cli(capsys, "--spec", spec, "--out", str(out), "--modules", "2")
    assert rc == 2 and "--force" in err  # not empty
    rc, doc, _ = _cli(capsys, "--spec", spec, "--out", str(out), "--modules", "3", "--force")
    assert rc == 0 and doc["modules"] == 3
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("mine")
    assert _cli(capsys, "--spec", spec, "--out", str(foreign), "--force")[0] == 2
    assert (foreign / "keep.txt").read_text() == "mine"


@pytest.mark.parametrize("argv", [
    ["--modules", "0"], ["--package", "not-valid"], ["--shapes", "nope"], ["--seed", "-1"],
])
def test_cli_rejects_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture, argv: list[str]) -> None:
    rc, _, err = _cli(capsys, "--spec", str(_spec_file(tmp_path, REQUESTS_LIKE)), "--out", str(tmp_path / "o"),
                      *argv)
    assert rc == 2
    assert "error" in err
    assert not (tmp_path / "o").exists()


def test_cli_missing_spec_and_list_shapes(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert _cli(capsys, "--spec", str(tmp_path / "missing.json"), "--out", str(tmp_path / "o"))[0] == 2
    assert _cli(capsys, "--out", str(tmp_path / "o"))[0] == 2
    rc, doc, _ = _cli(capsys, "--list-shapes")
    assert rc == 0 and {s["name"] for s in doc["shapes"]} == set(SHAPES)


def test_skipped_source_api_entries_are_not_pinned() -> None:
    # Dependencies were taken from the raw source_api, so skipped entries (scaffold modules,
    # non-identifiers) were pinned and a quote in one broke the generated pyproject.toml.
    import tomllib

    data = {**REQUESTS_LIKE, "source_api": [*REQUESTS_LIKE["source_api"], "pytest.fixture", 'bad"pkg.thing']}
    files = build_fixture(_spec(data), Options(n_modules=3, seed=1)).files
    deps = tomllib.loads(files["pyproject.toml"])["project"]["dependencies"]
    assert deps == ["requests"] and files["requirements.txt"] == "requests\n"
