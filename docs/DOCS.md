# DOCS: Ariadne

## 1. Hackathon facts (Luma page read 27 Nov 2026)
| Item | Value |
|---|---|
| Page | https://luma.com/f7ef30j2 |
| Format | Global, online, 7-day agentic AI hackathon. Teams of 1–4, each member registers individually with the same team name, one team lead. |
| Tracks | T1 Agentic Businesses in India · T2 Agentic Engineering (must use SIE for ≥ 1 supporting capability beyond a single embeddings call) |
| Rules | Mock APIs and sample data allowed. Originality matters, and cookbook examples must be improved, not copied. |
| Timeline | 5 Dec briefs and start · 5–11 Dec build · 12 Dec mentoring and evaluation · 14–15 Dec finalists (top 5 per track) · 20 Dec finals and winners. **Times and timezone not stated: verify.** |
| Prize | $1,500 / ₹1.5 lakh+ cash pool, one winning team per track |
| Links | WhatsApp group (on the Luma page), Superlinked cookbook https://github.com/superlinked/cookbook |

## 2. SIE (README of github.com/superlinked/sie)
- An open-source inference server: many open models behind one API, each loaded on demand. Covers embeddings, reranking, extraction, classification, guardrails, generation, translation, vision and transcription.
- Run:
  - `pip install "sie-server[local]" && sie-server serve`
  - Docker: `ghcr.io/superlinked/sie-server:latest-cuda12-default` (GPU), `latest-cpu-default` (CPU), `latest-cuda12-transformers5`, `latest-cuda12-sglang-vision-extract`, `latest-cuda12-sglang` (generation)
  - Health check: `curl http://localhost:8080/readyz`
- API: `/v1/embeddings`, `/v1/chat/completions`, `/v1/completions`, `/v1/responses`
- SDK: `pip install sie-sdk` · `npm install @superlinked/sie-sdk`
  - `client.encode(model, Item(text=…))`
  - `client.score(model, query, items)`
  - `client.extract(model, Item(…), labels=[…])` or `output_schema={…}`
  - `client.generate(…)`
- Models (configs in `packages/sie_server/models/`, used by `sie_id`): BGE-M3, SPLADE, ColBERT, Qwen3 (LLM, reranker, guard), GLiNER, GLiClass, Florence-2, Whisper, MADLAD-400, OCR models
- Docs: https://superlinked.com/docs

## 3. Verify on 5 Dec
The brief's requirements and evaluation criteria, the submission format and deadline time, and whether one team can enter both tracks.

## 4. Secrets
The planner LLM key, entered at runtime. SIE runs locally and needs no key.

## 5. Build status (4 Dec 2026)
- Demo target: https://github.com/simple-salesforce/simple-salesforce at `d8532383e0982f4f2f2ce275ad679e8ac24451f7` (Apache-2.0), cloned to `workspace/targets/simple-salesforce`, tests run in `workspace/venvs/simple-salesforce`. Baseline: 200 passed, 24 skipped, 63 subtests, about 121 s (`workspace/TARGET.json`).
- How to run (from the project root):
  - Tests of Ariadne: `.venv/bin/python -m pytest -q test` (4072 passed on 7 Dec).
  - SIE server (live mode): `.venv-sie/bin/sie-server serve --host 127.0.0.1 --port 8080 --device auto --models BAAI/bge-m3,Qwen/Qwen3-Reranker-0.6B,fastino/gliner2-base-v1,knowledgator/gliclass-small-v1.0,Qwen/Qwen3Guard-Gen-0.6B`
  - Migrate: `.venv/bin/python -m ariadne migrate --spec specs/requests-to-httpx.json --repo workspace/targets/simple-salesforce [--offline] --set 'act.test_command=["<root>/workspace/venvs/simple-salesforce/bin/python","-m","pytest","-q","-p","no:cacheprovider","--no-cov"]'`. Use `plan` instead of `migrate` for a dry run. The target must have no uncommitted changes to tracked files: a run leaves its kept edits on an `ariadne/<spec>-<time>` branch, so commit or discard them before the next run.
- SIE models and live status (checked on this Mac):
  - verified live: BAAI/bge-m3 (dense and sparse), Qwen/Qwen3-Reranker-0.6B (logits, always passed through a sigmoid), fastino/gliner2-base-v1 (97 of 99 sites carry `sie-extract`; inputs over about 2.5k chars are split, and the few items still rejected are counted as offline items, so extract shows as `mixed`), knowledgator/gliclass-small-v1.0.
  - not live: Qwen/Qwen3Guard-Gen-0.6B. The Mac MLX backend needs `mlx-lm` and `transformers>=5`, which conflict with the embedding stack in `.venv-sie` (`transformers==4.57.6`). The guard therefore runs on offline rules and the report says so. An MLX build exists (`mlx-community/Qwen3Guard-Gen-0.6B-MLX`), but it needs its own SIE server env. naver/splade-v3 is gated, so sparse comes from bge-m3.
  - The planner has run only as `offline-rules`. The Claude path (claude-opus-5-5) has never run: no key, no paid spend.
- Latest results:
  - Offline migrate run: `runs/final-offline-migrate`, 99 sites, 7 module batches. b01 (the `httpx>=0.27` pin) was kept. The bulk, bulk2, api and login module batches (each with its tests moved to respx) failed the green gate and were rolled back. The util and metadata batches were skipped: metadata is kept on requests for zeep, and util only has type references to sessions that api.py creates.
  - Recall (AST truth, 98 usages): merged retrieval 100% (precision 89%), sites 100% (precision 99%). SIE-only retrieval: 58% offline and 19% live (`runs/final-live-plan`); the lexical net carries the rest. Against grep truth (142 lines, docstrings included): 67%.
  - A small module-separable target (scratchpad toy: client module plus a responses-mocked test) migrates end to end offline. Both batches were kept with green tests, and the test file was moved to respx in the same batch.
- Known limitations:
  - simple-salesforce shares one `requests.Session` across api, login, bulk, bulk2 and util, and passes it to zeep. A migration one module at a time breaks keyword semantics (`data`→`content`, `proxies`, `hooks`), and the offline rules cannot express that. A full migration needs the Claude planner on these modules together, and that has not been verified.
  - SIE-only retrieval recall is low; rerank threshold and top-n are untuned.
  - GLiClass labels almost every site `medium`.
  - The cost and latency comparison is an estimate, not a measurement.
