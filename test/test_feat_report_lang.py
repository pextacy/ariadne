"""Tests for the ``report-lang`` feature (ariadne/features/report_lang.py)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _report_lang_catalog as cat
from ariadne.features import report_lang as rl
from ariadne.features._run_digest_data import load_view

SECRET = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
OPTS = dict(rl.DEFAULTS)


def make_run(root: Path, *, n_sites: int = 3, guard_block: bool = False) -> Path:
    run = root / "run1"
    run.mkdir(parents=True)
    sites = [{"id": "pkg/a.py::f::1#3", "path": "pkg/a.py", "line": 3, "snippet": "requests.get(url)", "risk": "low",
              "tags": ["pure-refactor"], "status": "applied", "skip_reason": ""}]
    sites += [{"id": f"pkg/b.py::g::1#{i}", "path": "pkg/b.py", "line": i, "snippet": "x", "risk": "high",
               "tags": ["touches-auth", "custom-tag"], "status": "skipped",
               "skip_reason": f"no rule matched {SECRET}"} for i in range(10, 10 + n_sites - 1)]
    plan = {"spec": {"id": "a-to-b", "title": "Move a to b", "description": "Use `b.get` instead of a.get."},
            "planner": "offline-rules", "batches": [
                {"id": "b01", "risk": "low", "site_ids": [sites[0]["id"]], "edits": [{"path": "pkg/a.py"}],
                 "status": "kept", "test_result": {"passed": True, "summary": "10 passed in 0.5s",
                                                   "duration_s": 1.25}},
                {"id": "b02", "risk": "high", "site_ids": [s["id"] for s in sites[1:]], "edits": [],
                 "status": "skipped", "notes": "no edits | for any site"}]}
    (run / "plan.json").write_text(json.dumps(plan))
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "summary.json").write_text(json.dumps({"spec": "a-to-b", "branch": "ariadne/x", "sie_mode": "offline"}))
    (run / "eval.json").write_text(json.dumps({"sites": {"recall": 0.5, "precision": 0.25},
                                               "retrieval": {"recall": 1.0, "precision": 0.875}}))
    events = [{"ts": 1, "event": "act.tests", "passed": True, "summary": "10 passed"}]
    if guard_block:
        events.append({"ts": 2, "event": "guard.decision", "kind": "command", "allowed": False,
                       "reasons": ["deny pattern"], "subject": "rm -rf /"})
    (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    return run


def test_all_catalogs_complete() -> None:
    for code in rl.languages():
        cov = rl.coverage(code)
        assert cov["coverage"] == 1.0 and cov["missing"] == [] and cov["extra"] == [], code


def test_placeholders_match_reference() -> None:
    fields = re.compile(r"\{(\w+)\}")
    for code, catalog in cat.CATALOGS.items():
        for key, ref in cat.EN.items():
            refs = ref.values() if isinstance(ref, dict) else [ref]
            vals = catalog[key].values() if isinstance(catalog[key], dict) else [catalog[key]]
            want = set().union(*(set(fields.findall(r)) for r in refs))
            for v in vals:
                assert set(fields.findall(v)) == want, (code, key)


def test_coverage_detects_missing(monkeypatch) -> None:
    broken = dict(cat.DE)
    del broken["risk_high"]
    broken["n_sites"] = "{n} Fundstellen"  # a plural entry must stay a dict
    monkeypatch.setitem(cat.CATALOGS, "de", broken)
    cov = rl.coverage("de")
    assert set(cov["missing"]) == {"risk_high", "n_sites"} and cov["coverage"] < 1.0
    with pytest.raises(ValueError):
        rl.coverage("fr")


def test_missing_key_falls_back_to_english(monkeypatch) -> None:
    broken = dict(cat.ES)
    del broken["guard_none"]
    monkeypatch.setitem(cat.CATALOGS, "es", broken)
    m = rl.Messages("es")
    assert m.t("guard_none") == cat.EN["guard_none"] and m.missing == {"guard_none"}


def test_plurals_and_numbers() -> None:
    en, de, tr, es = (rl.Messages(x) for x in ("en", "de", "tr", "es"))
    assert en.n("n_sites", 1) == "1 affected site" and en.n("n_sites", 2) == "2 affected sites"
    assert de.n("n_files", 1) == "1 Datei" and de.n("n_files", 3) == "3 Dateien"
    assert tr.n("n_batches", 1) == "1 parti" and tr.n("n_batches", 7) == "7 parti"
    assert es.n("n_batches", 2) == "2 lotes"
    assert en.pct(0.892) == "89.2%" and tr.pct(0.892) == "%89,2" and de.pct(0.892) == "89,2 %"
    assert tr.pct(None) == "yok" and de.secs(1.25) == "1,2 s"


def test_labels_unknown_values_kept_as_code() -> None:
    tr = rl.Messages("tr")
    assert tr.label("risk", "high") == "yüksek" and tr.label("status", "rolled_back") == "geri alındı"
    assert tr.label("tag", "touches-money") == "parasal işlemlere dokunuyor"
    assert tr.label("tag", "custom-tag") == "`custom-tag`"


def test_turkish_report(tmp_path: Path) -> None:
    md, m = rl.render(load_view(make_run(tmp_path)), "tr", OPTS)
    assert md.startswith("# Ariadne geçiş raporu: Move a to b")
    for heading in ("## Özet", "## Risk", "## Partiler", "## Değiştirilen noktalar (1)",
                    "## Atlanan, geri alınan ya da denenmeyen noktalar (2)", "## Korumanın engelledikleri (0)",
                    "## Doğru referansa göre duyarlılık ve kesinlik"):
        assert heading in md
    assert "Ariadne, 1 dosyada 3 etkilenen noktayı doğruladı." not in md  # two files here
    assert "Ariadne, 2 dosyada 3 etkilenen noktayı doğruladı." in md
    assert "| yüksek | 2 | 0 | 0 | 2 | 0 | 0 |" in md and "kimlik doğrulamaya dokunuyor ×2" in md
    assert "| `b01` | düşük | korundu | 1 | 1 | geçti: `10 passed in 0.5s`; 1,2 s |" in md
    assert "| Noktalar | %50,0 | %25,0 |" in md and "Koruma hiçbir şeyi engellemedi." in md
    assert not m.missing


def test_code_and_content_untouched(tmp_path: Path) -> None:
    for lang in rl.languages():
        md, _ = rl.render(load_view(make_run(tmp_path / lang)), lang, OPTS)
        assert "`requests.get(url)`" in md and "`pkg/a.py:3`" in md and "`a-to-b`" in md
        assert "> Use `b.get` instead of a.get." in md
        assert "no edits \\| for any site" in md  # tool text kept, pipes escaped for the table
        assert SECRET not in md and "[REDACTED]" in md


def test_guard_blocks_from_events(tmp_path: Path) -> None:
    md, _ = rl.render(load_view(make_run(tmp_path, guard_block=True)), "de", OPTS)
    assert "## Vom Guard blockiert (1)" in md and "deny pattern" in md and "`rm -rf /`" in md


def test_max_rows_truncates(tmp_path: Path) -> None:
    md, _ = rl.render(load_view(make_run(tmp_path)), "es", {**OPTS, "max_rows": 1})
    assert "... y 1 más" in md and "`b02`" not in md


def test_empty_run(tmp_path: Path) -> None:
    run = tmp_path / "r"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({"spec": "x", "dry_run": True}))
    md, _ = rl.render(load_view(run), "tr", OPTS)
    assert "Deneme çalıştırması" in md and "Herhangi bir test kanıtı kaydedilmedi." in md and "Yok." in md


def test_cli_list_json_and_md(capsys) -> None:
    assert main(["report-lang", "--list"]) == 0
    rows = json.loads(capsys.readouterr().out)["languages"]
    assert [r["lang"] for r in rows] == ["en", "tr", "de", "es"] and all(r["coverage"] == 1.0 for r in rows)
    assert main(["report-lang", "--list", "--format", "md"]) == 0
    assert "| tr | Türkçe |" in capsys.readouterr().out


def test_cli_render_stdout_json_out(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    assert main(["report-lang", "--run", str(run), "--lang", "TR"]) == 0
    assert capsys.readouterr().out.startswith("# Ariadne geçiş raporu")
    assert main(["report-lang", "--run", str(run), "--lang", "de", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["lang"] == "de" and data["markdown"].startswith("# Ariadne-Migrationsbericht")
    out = tmp_path / "o" / "r.md"
    assert main(["report-lang", "--run", str(run), "--lang", "es", "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["written"] == str(out.resolve())
    assert out.read_text(encoding="utf-8").startswith("# Informe de migración de Ariadne")


def test_cli_config_default_lang(tmp_path: Path, capsys) -> None:
    assert main(["report-lang", "--run", str(make_run(tmp_path)), "--set", "features.report-lang.lang=tr"]) == 0
    assert "## Özet" in capsys.readouterr().out


def test_cli_bad_input(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    assert main(["report-lang", "--run", str(run), "--lang", "fr"]) == 2
    assert main(["report-lang", "--lang", "tr"]) == 2
    assert main(["report-lang", "--run", str(run), "--max-rows", "0"]) == 2
    assert main(["report-lang", "--run", str(run), "--out", str(run / "report.md")]) == 2
    # regression: only top-level run artifacts were protected; anything inside the run dir was writable
    assert main(["report-lang", "--run", str(run), "--out", str(run / "sub" / "x.md")]) == 2
    assert not (run / "sub").exists()
    assert main(["report-lang", "--run", str(tmp_path / "nope")]) == 2


def test_unknown_label_is_escaped_for_tables() -> None:
    # regression: an unknown tag with "|" or "`" broke the markdown table cell
    from ariadne.features.report_lang import Messages

    assert Messages("en").label("tag", "a|b`c") == "`a\\|b'c`"
