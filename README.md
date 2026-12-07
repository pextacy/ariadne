**Workflow:** index a large repo → retrieve the affected call sites (SIE embeddings + rerank) → confirm and type them (SIE extract) → label risk (SIE classify) → plan small batches → edit → guard → run tests → keep or roll back → report.  
**Input:** a real repository plus a migration spec (for example `requests → httpx`, `datetime.utcnow → aware UTC`, `mock → unittest.mock`).  
**Action:** Ariadne edits the code one test-gated batch at a time on a local work branch. Every shell command and outgoing message passes a guard first. It never pushes and never opens a PR without human approval.  
**Proof:** every run leaves a log in `runs/<run>/`: events, guard decisions, sites, plan, per-batch test results, the diff, snapshots and a report. Recall is measured against an AST ground truth, and `verify-run` replays the diff.

Superlinked may republish this project, in whole or in part, as an example (for instance in the Superlinked cookbook or docs).

# Ariadne

> Ariadne gave Theseus the thread that led him out of the Labyrinth.

Ariadne is an engineering agent for **safe code migrations** in large, unfamiliar codebases: library upgrades, API deprecations and config changes. It finds the affected call sites, plans small edits, applies them in batches gated on the repo's own tests, rolls back any batch that fails, and writes a reviewable report.

A frontier LLM (Claude) only plans and makes the hard edits. The cheap, high-volume and private supporting work runs on open models served by **Superlinked's SIE**.

| Job | SIE call | Model |
|---|---|---|
| Retrieval (dense + sparse) | `encode` | BAAI/bge-m3 |
| Rerank | `score` | Qwen/Qwen3-Reranker-0.6B |
| Extraction (typed facts per site) | `extract` | fastino/gliner2-base-v1 |
| Risk classification | `extract` (classify) | knowledgator/gliclass-small-v1.0 |
| Guardrail on commands and messages | guard model | Qwen/Qwen3Guard-Gen-0.6B, with policy rules as fallback |

## Safety model
- **Limited permissions.** Ariadne edits only a local clone, on an `ariadne/<spec>-<time>` branch. It never pushes, never changes remotes, and never opens a PR. `apply` needs an explicit `--yes`.
- **Guard.** Every command passes an allow-list, deny patterns (`rm -rf`, `git push`, history rewrites, DB drops and others), argument checks such as writes outside the repo, and the SIE guard model. Outgoing text is screened for secrets. Each decision is logged.
- **Test gate.** Each batch runs the repo's tests, and a red batch is rolled back from snapshots.
- **Logs.** `runs/<run>/events.jsonl` records every stage, SIE call, guard decision and test result.

## Quick start
```bash
python3.12 -m venv .venv && .venv/bin/pip install -e '.[test]'
.venv/bin/python -m ariadne doctor
# optional: SIE live (otherwise offline fallbacks are used and the report says so)
.venv-sie/bin/sie-server serve --host 127.0.0.1 --port 8080 --device auto \
  --models BAAI/bge-m3,Qwen/Qwen3-Reranker-0.6B,fastino/gliner2-base-v1,knowledgator/gliclass-small-v1.0,Qwen/Qwen3Guard-Gen-0.6B
# dry run, then the full test-gated migration
.venv/bin/python -m ariadne plan    --repo <repo> --spec specs/requests-to-httpx.json
.venv/bin/python -m ariadne migrate --repo <repo> --spec specs/requests-to-httpx.json
.venv/bin/python -m ariadne html-report --run runs/<run>
```
Secrets (for example `ANTHROPIC_API_KEY`) are only read from the environment at runtime. They are never written to disk.

## Run browser
```bash
.venv/bin/python -m ariadne serve            # http://127.0.0.1:8765
```
A read-only local web app over `runs/`: a runs list with filters, recall trend and per-spec summary, and one page per run with tabs for the overview (outcomes, risk mix, stage timings, evaluation, SIE usage), batches (edits, rationale, test results), sites, the diff, the event timeline, the report and raw files. The server only finds, reads, redacts and caps run data behind a JSON API (`/api/runs`, `/api/runs/<name>`). All rendering happens in the browser (`ariadne/features/_serve_web/`), under a strict Content-Security-Policy.

## Toolbox
Beyond the core pipeline (`index`, `search`, `plan`, `migrate`, `eval`, `guard-check`), Ariadne ships about 200 plug-in commands in `ariadne/features/`: spec authoring and spec packs, plan editing, run reports and exports (HTML, SARIF, JUnit, OpenMetrics), code and supply-chain audits, and test-suite tooling. Run `ariadne features` for the list and `ariadne <command> --help` for each one.

## Tests
```bash
.venv/bin/python -m pytest -q test
```

## License
MIT, see [LICENSE](LICENSE).
