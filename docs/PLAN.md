# PLAN: Ariadne

## 1. Pipeline
```
repo clone ─► index (tree-sitter chunks → SIE encode dense+sparse) ─► store (local vector index)
task "migrate X→Y" ─► planner LLM: query set ─► hybrid search ─► SIE score (rerank) ─► candidate sites
  ─► SIE extract(output_schema: {uses_deprecated, args, context}) per site ─► confirmed sites
  ─► SIE classify (risk labels) ─► ordered batches (low-risk first)
  ─► for batch: LLM edit ─► guard (SIE guardrail + allow-list) ─► run tests ─► keep | rollback
  ─► report.md + report.json
```

## 2. SIE usage (≥ 4 capabilities)
| Capability | SIE call | Model (pick on day 0, **verify** sie_id) |
|---|---|---|
| Embeddings (dense + sparse) | `client.encode` | BGE-M3 / SPLADE |
| Rerank | `client.score` | Qwen3 reranker or ColBERT |
| Extraction (typed facts) | `client.extract(..., output_schema=…)` | GLiNER / an extraction model |
| Classification (risk) | `client.extract` typed decision, or GLiClass zero-shot | GLiClass |
| Guardrails | content-safety / policy model | Qwen3 guard |

## 3. Safety
- Command allow-list: test runners, formatters, git read-only operations. Everything else needs the owner's approval.
- The guardrail model screens generated shell and any outgoing text. A failure blocks the action and logs it.
- Work happens in a temporary branch of a local clone. Never push.

## 4. Evaluation harness
- Ground truth for affected sites: an AST query plus manual labels for 30 sites. Recall and precision are reported.
- Baseline: the same migration with the frontier LLM doing retrieval itself (context stuffing). We compare tokens, cost, time and recall.

## 5. Plan B: Ariadne Khata (T1, if allowed)
- Inputs: sample multilingual invoices (PDF/photos), a ledger CSV, voice notes (mock data, allowed).
- SIE: OCR to markdown, `extract` (amount, due date, credit terms, party), Whisper, MADLAD translation, and a guard on outgoing messages.
- Output: a prioritized follow-up list, plus draft WhatsApp messages in the customer's language with a tone suited to the relationship. **Human approval before sending.** The demo sends to a mock channel only.

## 6. Brief adaptation (5 Dec)
- If the brief gives a fixed problem, keep the architecture (retrieval → extract → classify → plan → act → guard → report) and swap only the domain adapters.

## 7. Risks
- GPU availability for SIE: use the CPU image for the small models and a free or cheap GPU only if the owner approves.
- Unknown judging criteria: re-plan on 5 Dec.
