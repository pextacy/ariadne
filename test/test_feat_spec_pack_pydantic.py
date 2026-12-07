"""Tests for the pydantic spec pack: the spec loads and lints, every rule is exercised by a
before/after case through the offline planner, and planned code runs warning-free on pydantic 2."""
from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import pytest

from ariadne import cli
from ariadne.features import spec_pack_pydantic as pack
from ariadne.features.spec_test import Case, compile_indexed, run_cases
from ariadne.pipeline import load_spec

from _support import dedent as _d, make_package_repo as _make_repo, planned_texts as _planned

SPEC_ID = "pydantic-v1-to-v2"


CASES: dict[str, tuple[str, str]] = {
    "validator": ('''
        from pydantic import BaseModel, validator

        class User(BaseModel):
            name: str

            @validator("name")
            def strip(cls, v):
                return v.strip()
        ''', '''
        from pydantic import BaseModel, field_validator, validator

        class User(BaseModel):
            name: str

            @field_validator("name")
            def strip(cls, v):
                return v.strip()
        '''),
    "validator-pre-and-allow-reuse": ('''
        from pydantic import validator

        @validator("a", "b", pre=True, allow_reuse=True)
        def f(cls, v):
            return v
        ''', '''
        from pydantic import field_validator, validator

        @field_validator("a", "b", mode="before")
        def f(cls, v):
            return v
        '''),
    "validator-pre-false-and-attribute-form": ('''
        import pydantic

        @pydantic.validator("a", pre=False, check_fields=False)
        def f(cls, v):
            return v
        ''', '''
        import pydantic

        @pydantic.field_validator("a", check_fields=False)
        def f(cls, v):
            return v
        '''),
    "root-validator-pre": ('''
        from pydantic import BaseModel, root_validator

        class M(BaseModel):
            @root_validator(pre=True, allow_reuse=True)
            def fill(cls, values):
                return values
        ''', '''
        from pydantic import BaseModel, model_validator, root_validator

        class M(BaseModel):
            @model_validator(mode="before")
            def fill(cls, values):
                return values
        '''),
    "root-validator-post-left-for-review": ('''
        from pydantic import BaseModel, root_validator

        class M(BaseModel):
            @root_validator(skip_on_failure=True)
            def check(cls, values):
                return values
        ''', '''
        from pydantic import BaseModel, model_validator, root_validator

        class M(BaseModel):
            @root_validator(skip_on_failure=True)
            def check(cls, values):
                return values
        '''),
    "import-already-has-new-names": ('''
        from pydantic import field_validator, validator
        from pydantic import model_validator, root_validator
        x = 1
        ''', '''
        from pydantic import field_validator, validator
        from pydantic import model_validator, root_validator
        x = 1
        '''),
    "model-methods": ('''
        from pydantic import BaseModel

        def use(u, User, resp, row):
            a = u.dict(exclude_none=True)
            b = u.json(by_alias=True)
            c = resp.json()
            d = User.parse_obj({"x": 1})
            e = User.from_orm(row)
            f = u.copy(update={"x": 2})
            g = u.copy()
            h = u.copy(update={"x": 2}, exclude={"y"})
            i = User.construct(x=1)
            User.update_forward_refs()
            j = list(User.__fields__)
            k = u.__fields_set__
            return a, b, c, d, e, f, g, h, i, j, k
        ''', '''
        from pydantic import BaseModel

        def use(u, User, resp, row):
            a = u.model_dump(exclude_none=True)
            b = u.model_dump_json(by_alias=True)
            c = resp.json()
            d = User.model_validate({"x": 1})
            e = User.model_validate(row)
            f = u.model_copy(update={"x": 2})
            g = u.copy()
            h = u.copy(update={"x": 2}, exclude={"y"})
            i = User.model_construct(x=1)
            User.model_rebuild()
            j = list(User.model_fields)
            k = u.model_fields_set
            return a, b, c, d, e, f, g, h, i, j, k
        '''),
    "self-fields": ('''
        from pydantic import BaseModel

        class M(BaseModel):
            def names(self):
                return list(self.__fields__)
        ''', '''
        from pydantic import BaseModel

        class M(BaseModel):
            def names(self):
                return list(type(self).model_fields)
        '''),
    "field-regex": ('''
        from pydantic import BaseModel, Field, constr

        class M(BaseModel):
            a: str = Field(..., regex=r"^[a-z]+$")
            b: constr(regex="^A")
            c: str = Field("x", regex="[a-z]+")
        ''', '''
        from pydantic import BaseModel, Field, constr

        class M(BaseModel):
            a: str = Field(..., pattern=r"^[a-z]+$")
            b: constr(pattern="^A")
            c: str = Field("x", regex="[a-z]+")
        '''),
    "config-blocks-1-to-5": ('''
        from pydantic import BaseModel, Extra

        class A(BaseModel):
            class Config:
                orm_mode = True

        class B(BaseModel):
            class Config:
                allow_population_by_field_name = True
                extra = Extra.forbid

        class C(BaseModel):
            class Config:
                frozen = True
                title = "C model"
                validate_all = True

            def hello(self):
                return 1

        class D(BaseModel):
            class Config:
                anystr_strip_whitespace = True
                min_anystr_length = 1
                max_anystr_length = 10
                extra = "ignore"

        class E(BaseModel):
            class Config:
                anystr_lower = True
                arbitrary_types_allowed = True
                use_enum_values = True
                validate_assignment = True
                allow_inf_nan = False
        ''', '''
        from pydantic import BaseModel, Extra
        import pydantic

        class A(BaseModel):
            model_config = pydantic.ConfigDict(from_attributes=True)

        class B(BaseModel):
            model_config = pydantic.ConfigDict(populate_by_name=True, extra="forbid")

        class C(BaseModel):
            model_config = pydantic.ConfigDict(frozen=True, title="C model", validate_default=True)

            def hello(self):
                return 1

        class D(BaseModel):
            model_config = pydantic.ConfigDict(str_strip_whitespace=True, str_min_length=1, str_max_length=10, extra="ignore")

        class E(BaseModel):
            model_config = pydantic.ConfigDict(str_to_lower=True, arbitrary_types_allowed=True, use_enum_values=True, validate_assignment=True, allow_inf_nan=False)
        '''),
    "config-block-6": ('''
        import pydantic

        class F(pydantic.BaseModel):
            class Config:
                anystr_upper = True
                frozen = False
                extra = pydantic.Extra.allow
                title = 'F'
                validate_assignment = False
                str_max_length = 3
        ''', '''
        import pydantic

        class F(pydantic.BaseModel):
            model_config = pydantic.ConfigDict(str_to_upper=True, frozen=False, extra="allow", title='F', validate_assignment=False, str_max_length=3)
        '''),
    "config-not-simple-left": ('''
        from pydantic import BaseModel

        class A(BaseModel):
            class Config:
                orm_mode = True
                json_encoders = {bytes: str}

        class B(BaseModel):
            class Config:
                frozen = True

                validate_all = True
        ''', '''
        from pydantic import BaseModel

        class A(BaseModel):
            class Config:
                orm_mode = True
                json_encoders = {bytes: str}

        class B(BaseModel):
            class Config:
                frozen = True

                validate_all = True
        '''),
    "keep-pydantic-v1": ('''
        from pydantic.v1 import BaseModel, validator

        class M(BaseModel):
            @validator("x")
            def f(cls, v):
                return v.dict()
        ''', '''
        from pydantic.v1 import BaseModel, validator

        class M(BaseModel):
            @validator("x")
            def f(cls, v):
                return v.dict()
        '''),
    "keep-each-item": ('''
        from pydantic import BaseModel, validator

        class M(BaseModel):
            @validator("xs", each_item=True)
            def f(cls, v):
                return v
        ''', '''
        from pydantic import BaseModel, validator

        class M(BaseModel):
            @validator("xs", each_item=True)
            def f(cls, v):
                return v
        '''),
    "keep-values-signature": ('''
        from pydantic import BaseModel, validator

        class M(BaseModel):
            @validator("b")
            def f(cls, v, values):
                return v + values["a"]
        ''', '''
        from pydantic import BaseModel, validator

        class M(BaseModel):
            @validator("b")
            def f(cls, v, values):
                return v + values["a"]
        '''),
    "keep-custom-root": ('''
        from pydantic import BaseModel

        class Items(BaseModel):
            __root__: list
        x = Items.parse_obj([1])
        ''', '''
        from pydantic import BaseModel

        class Items(BaseModel):
            __root__: list
        x = Items.parse_obj([1])
        '''),
}


def _case(name: str) -> Case:
    before, after = CASES[name]
    return Case(name, _d(before), _d(after))


REPO_FILES = {
    "app/models.py": '''
        """User models (pydantic v1 style)."""
        from typing import Optional
        from pydantic import BaseModel, Field, validator, root_validator


        class Address(BaseModel):
            city: str
            zip_code: str = Field(..., regex=r"^[0-9]{5}$")

            class Config:
                anystr_strip_whitespace = True


        class User(BaseModel):
            name: str
            age: int = 0
            address: Optional[Address] = None

            class Config:
                orm_mode = True
                allow_population_by_field_name = True

            @validator("name", pre=True)
            def strip_name(cls, v):
                return v.strip() if isinstance(v, str) else v

            @validator("age")
            def non_negative(cls, v):
                if v < 0:
                    raise ValueError("age must be >= 0")
                return v

            @root_validator(pre=True)
            def default_city(cls, values):
                if isinstance(values, dict) and "address" not in values:
                    values = {**values, "address": {"city": "Nowhere", "zip_code": "00000"}}
                return values
        ''',
    "app/service.py": '''
        from pydantic import BaseModel

        from app.models import User


        class Row:
            name = " row "
            age = 3
            address = None


        def load(data):
            return User.parse_obj(data)


        def from_row():
            return User.from_orm(Row())


        def export(user):
            return user.dict(exclude_none=True), user.json(by_alias=True), sorted(User.__fields__)


        def older(user):
            return user.copy(update={"age": user.age + 1})
        ''',
    "app/plain.py": '''
        import json


        def parse(text):
            return json.loads(text)
        ''',
}


def _plan(tmp_path: Path, files: dict[str, str], capsys: pytest.CaptureFixture[str]) -> Path:
    repo = _make_repo(tmp_path / "repo", files)
    run_dir = tmp_path / "run"
    rc = cli.main(["plan", "--repo", str(repo), "--spec", str(pack.spec_paths()[0]), "--offline",
                   "--run-dir", str(run_dir), "--set", f"report.out_dir={tmp_path / 'out'}"])
    assert rc == 0
    capsys.readouterr()
    return run_dir


def test_feature_contract_and_spec_loads() -> None:
    assert pack.FEATURE["name"] == "spec-pack-pydantic" and pack.FEATURE["commands"] == []
    pack.register(object())
    specs = pack.load_pack()
    assert [s.id + ".json" for s in specs] == pack.SPECS == [f"{SPEC_ID}.json"]
    assert all(p.is_file() and p.parent == pack.spec_dir() for p in pack.spec_paths())


def test_spec_shape_and_rules_compile() -> None:
    spec = load_spec(pack.spec_paths()[0])
    assert len(spec.source_api) == len(spec.target_api) == len(set(spec.source_api))
    assert all(s != t for s, t in zip(spec.source_api, spec.target_api, strict=True))
    assert len(spec.queries) >= 5 and "SEMANTIC DIFFERENCES" in spec.description
    scopes = {r["scope"] for r in spec.rules}
    assert scopes == {"keep", "line", "import", "file"}
    for rule in spec.rules:
        assert rule["note"]
        re.compile(rule.get("match") or rule["file_match"], re.MULTILINE)
    assert len(compile_indexed(spec)) == len(spec.rules)


def test_spec_lint_strict_is_clean(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["spec-lint", str(pack.spec_paths()[0]), "--strict"]) == 0, capsys.readouterr().out


def test_specs_validate_and_features_list_the_pack(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["specs", "validate"])
    report = json.loads(capsys.readouterr().out)
    mine = [r for r in report["results"] if r["id"] == SPEC_ID]
    assert len(mine) == 1 and mine[0]["ok"] and not mine[0]["errors"] and not mine[0]["warnings"]
    assert cli.main(["features"]) == 0
    cat = json.loads(capsys.readouterr().out)
    assert "spec_pack_pydantic" not in cat["errors"]
    assert {f["module"]: f for f in cat["features"]}["spec_pack_pydantic"]["commands"] == []


@pytest.mark.parametrize("name", sorted(CASES))
def test_rule_case_through_the_offline_planner(name: str) -> None:
    spec = load_spec(pack.spec_paths()[0])
    report = run_cases(spec, [_case(name)], "planner")
    assert report["n_failed"] == 0, report["results"][0]["diff"]


def test_rules_engine_agrees_and_every_rule_is_covered() -> None:
    spec = load_spec(pack.spec_paths()[0])
    report = run_cases(spec, [_case(n) for n in sorted(CASES)], "rules")
    failed = [r["name"] for r in report["results"] if not r["passed"]]
    # The rules engine skips the planner's import bookkeeping (adding `import pydantic`).
    assert set(failed) <= {"config-blocks-1-to-5"}
    assert report["coverage"]["unmatched"] == [], report["coverage"]["unmatched"]


def test_keep_cases_are_reported_as_kept() -> None:
    spec = load_spec(pack.spec_paths()[0])
    names = [n for n in CASES if n.startswith("keep-")]
    report = run_cases(spec, [_case(n) for n in names], "planner")
    assert all(r["kept"] and r["passed"] for r in report["results"])


def test_rewritten_cases_still_parse() -> None:
    import ast

    for name, (_, after) in CASES.items():
        ast.parse(_d(after), filename=name)


def test_offline_plan_finds_sites_and_skips_unrelated_files(tmp_path: Path,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = _plan(tmp_path, REPO_FILES, capsys)
    sites = json.loads((run_dir / "sites.json").read_text())
    paths = {s["path"] for s in sites}
    assert paths == {"app/models.py", "app/service.py"}
    # the pydantic imports, the two @validator and the @root_validator decorators; method calls on
    # instances are not resolvable by import analysis and are handled by whole-file rules
    assert {(s["path"], s["line"]) for s in sites} == {("app/models.py", n) for n in (3, 23, 27, 33)} | {
        ("app/service.py", 1)}
    ev = json.loads((run_dir / "eval.json").read_text())
    assert ev["sites"]["recall"] == 1.0


def test_planned_code_runs_on_pydantic2_without_deprecation_warnings(tmp_path: Path,
                                                                     capsys: pytest.CaptureFixture[str],
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    pydantic = pytest.importorskip("pydantic")
    assert pydantic.VERSION.startswith("2")
    run_dir = _plan(tmp_path, REPO_FILES, capsys)
    repo = tmp_path / "repo"
    planned = _planned(run_dir, repo)
    models, service = planned["app/models.py"], planned["app/service.py"]
    assert "class Config" not in models and "@validator" not in models and "@root_validator" not in models
    assert 'pattern=r"^[0-9]{5}$"' in models
    assert "model_config = pydantic.ConfigDict(from_attributes=True, populate_by_name=True)" in models
    assert ".dict(" not in service and ".parse_obj(" not in service and "__fields__" not in service
    for rel, text in planned.items():
        (repo / rel).write_text(text)
    monkeypatch.syspath_prepend(str(repo))
    for mod in [m for m in sys.modules if m == "app" or m.startswith("app.")]:
        monkeypatch.delitem(sys.modules, mod)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any PydanticDeprecatedSince20 shim would fail the test
        import importlib

        svc = importlib.import_module("app.service")
        user = svc.load({"name": "  ann ", "age": 4, "address": {"city": " X ", "zip_code": "12345"}})
        assert (user.name, user.age, user.address.city) == ("ann", 4, "X")
        assert svc.load({"name": "b"}).address.city == "Nowhere"
        assert (svc.from_row().name, svc.from_row().address) == ("row", None)
        dumped, as_json, fields = svc.export(user)
        assert dumped["address"]["zip_code"] == "12345" and json.loads(as_json)["age"] == 4
        assert fields == ["address", "age", "name"]
        assert svc.older(user).age == 5
        with pytest.raises(pydantic.ValidationError):
            svc.load({"name": "c", "age": -1})
        with pytest.raises(pydantic.ValidationError):
            svc.load({"name": "c", "address": {"city": "y", "zip_code": "1234x"}})
