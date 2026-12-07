"""Tests for the ``schema`` command (ariadne/features/json_schemas.py and _json_schemas_validate.py)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.core.types import Batch, Edit, MigrationSpec, Plan, Site
from ariadne.features import json_schemas as js
from ariadne.features._json_schemas_validate import Validator

ROOT = Path(__file__).resolve().parent.parent
SPEC = MigrationSpec(id="a-to-b", title="A to B", description="Replace a with b.", source_api=["a.f"],
                     target_api=["b.f"], rules=[{"match": "a\\.f", "replace": "b.f", "scope": "line"}])
SITE = Site(id="m.py::f::1#3", chunk_id="m.py::f::1", path="m.py", line=3, snippet="a.f()", risk="high",
            risk_score=0.7, status="skipped")
BATCH = Batch(id="b01", risk="high", site_ids=[SITE.id],
              edits=[Edit(path="m.py", start_line=3, end_line=3, old_text="a.f()", new_text="b.f()")])


def _errors(kind: str, doc: Any) -> list[dict[str, str]]:
    return [e.to_dict() for e in Validator(js.build_schema(kind)).errors(doc)]


def test_schema_is_derived_from_dataclasses() -> None:
    schema = js.build_schema("plan")
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    site_like = js.build_schema("sites")["$defs"]["Site"]
    assert site_like["properties"]["risk"] == {"type": "string", "enum": ["low", "medium", "high"],
                                              "default": "medium"}
    assert site_like["required"] == ["id", "chunk_id", "path", "line", "snippet"]
    batch = schema["$defs"]["Batch"]
    assert batch["properties"]["edits"]["items"] == {"$ref": "#/$defs/Edit"}
    assert batch["properties"]["id"]["pattern"] == r"^b\d+$"
    assert batch["properties"]["id"]["description"] == '"b01", "b02"...'  # the field's source comment
    assert schema["$defs"]["MigrationSpec"]["properties"]["rules"]["items"] == {"$ref": "#/$defs/Rule"}


def test_type_schema_mappings() -> None:
    defs: dict[str, Any] = {}
    assert js.type_schema(float | None, defs) == {"type": ["number", "null"]}
    assert js.type_schema(list[str], defs) == {"type": "array", "items": {"type": "string"}}
    assert js.type_schema(dict[str, Any], defs) == {"type": "object"}
    assert js.type_schema(dict[str, int], defs) == {"type": "object", "additionalProperties": {"type": "integer"}}
    assert js.type_schema(Edit, defs) == {"$ref": "#/$defs/Edit"} and "Edit" in defs
    with pytest.raises(TypeError):
        js.type_schema(set[int], defs)


def test_valid_documents_from_the_dataclasses() -> None:
    assert _errors("spec", SPEC.to_dict()) == []
    assert _errors("sites", [SITE.to_dict()]) == []
    assert _errors("plan", Plan(spec=SPEC, batches=[BATCH], planner="offline-rules").to_dict()) == []


def test_errors_carry_json_pointers() -> None:
    plan = Plan(spec=SPEC, batches=[BATCH], planner="offline-rules").to_dict()
    plan["batches"][0]["id"] = "batch-1"
    plan["batches"][0]["edits"][0]["start_line"] = 0
    plan["spec"]["source_api"] = []
    del plan["planner"]
    errs = {e["pointer"]: e["message"] for e in _errors("plan", plan)}
    assert "pattern" in errs["/batches/0/id"]
    assert "minimum" in errs["/batches/0/edits/0/start_line"]
    assert "at least 1" in errs["/spec/source_api"]
    assert "planner" in errs["/"]


def test_type_enum_and_null_errors() -> None:
    site = SITE.to_dict() | {"risk": "extreme", "line": "3", "rerank": None, "risk_score": 1.5}
    errs = {e["pointer"]: e["message"] for e in _errors("sites", [site, "not-an-object"])}
    assert "not one of" in errs["/0/risk"]
    assert "expected integer" in errs["/0/line"]
    assert "maximum" in errs["/0/risk_score"]
    assert "expected object" in errs["/1"]
    spec = SPEC.to_dict() | {"id": "bad id!", "rules": [{"scope": "everywhere"}]}
    errs = {e["pointer"] for e in _errors("spec", spec)}
    assert errs == {"/id", "/rules/0/scope"}


def test_pointer_escaping_and_validator_keywords() -> None:
    schema = {"type": "object", "additionalProperties": {"type": "integer"},
              "properties": {"k": {"anyOf": [{"type": "string"}, {"const": 1}]}}}
    errs = Validator(schema).errors({"a/b~c": "x", "k": 2})
    assert {e.pointer for e in errs} == {"/a~1b~0c", "/k"}
    assert Validator({"type": "object", "additionalProperties": False}).errors({"x": 1})[0].pointer == "/x"
    assert Validator({"type": "integer"}).errors(True)  # bool is not an integer


def test_real_repo_files_validate() -> None:
    run = ROOT / "runs" / "offline-migrate-final"
    files = sorted((ROOT / "specs").glob("*.json"))
    files += [run / n for n in ("plan.json", "sites.json", "report.json") if (run / n).is_file()]
    if not files:
        pytest.skip("no real specs/runs in this checkout")
    for path in files:
        result = js.validate_file(path, None)
        assert result["valid"], (path, result["errors"][:3])


def test_guess_kind() -> None:
    assert js.guess_kind([]) == "sites"
    assert js.guess_kind({"batches": [], "sites": [], "summary": {}}) == "report"
    assert js.guess_kind({"batches": []}) == "plan"
    assert js.guess_kind({"source_api": []}) == "spec"
    with pytest.raises(ValueError):
        js.guess_kind({"x": 1})


def test_cli_emit_and_validate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["schema", "--kind", "spec"]) == 0
    assert json.loads(capsys.readouterr().out)["$id"] == "urn:ariadne:schema:spec"
    assert main(["schema"]) == 0
    assert set(json.loads(capsys.readouterr().out)) == set(js.KINDS)
    out = tmp_path / "s" / "plan.schema.json"
    assert main(["schema", "--kind", "plan", "--out", str(out)]) == 0
    capsys.readouterr()
    assert json.loads(out.read_text())["title"] == "Ariadne plan.json"

    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(SPEC.to_dict()))
    bad.write_text(json.dumps({**SPEC.to_dict(), "title": 5}))
    assert main(["schema", "--validate", str(good), "--kind", "spec"]) == 0
    capsys.readouterr()
    assert main(["schema", "--validate", str(good), str(bad)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["n_invalid"] == 1
    assert result["files"][1]["errors"][0]["pointer"] == "/title"


def test_cli_bad_input(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    assert main(["schema", "--validate", str(broken)]) == 2
    assert main(["schema", "--validate", str(tmp_path / "missing.json")]) == 2
    odd = tmp_path / "odd.json"
    odd.write_text('{"x": 1}')
    assert main(["schema", "--validate", str(odd)]) == 2
    assert main(["schema", "--validate", str(odd), "--out", str(tmp_path / "o.json")]) == 2


def test_validator_never_reports_invalid_as_valid_and_accepts_integral_floats() -> None:
    schema = {"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}}
    assert not Validator(schema, max_errors=0).is_valid({})               # max_errors=0 used to mean "valid"
    assert Validator(schema).is_valid({"n": 3.0}) and not Validator(schema).is_valid({"n": 3.5})
