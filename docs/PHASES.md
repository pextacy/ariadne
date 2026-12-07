# PHASES: Ariadne

Rules: no git commit/push without approval · no `.env` · tests only in Phase 5 · no product code before 5 Dec.

## Phase 0: Prep (27 Nov – 4 Dec)
- The owner registers on Luma (individually, with the team name) and joins the WhatsApp group.
- Run SIE locally (CPU image). Try encode, score, extract and guard, pick the `sie_id`s, and record them in DOCS.md.
- Shortlist 3 public repos with real pending migrations.
- **Exit:** SIE answering locally, models chosen. No product code yet.

## Phase 1: Brief day (5 Dec)
- Read the brief and evaluation criteria. Update PRD and PLAN. Decide Plan A or Plan A + B. Pick the demo repo.

## Phase 2: Index + retrieval (5–6 Dec)
- Chunker, SIE embeddings, hybrid search, rerank, recall harness.
- **Exit:** call-site recall ≥ 95% on the labelled set.

## Phase 3: Extract, classify, plan, act, guard (7–9 Dec)
- Extraction schemas, risk classification, the planner, the batch editor with the test gate and rollback, the guardrails.
- **Exit:** a full migration run on the demo repo with green tests, plus the report.

## Phase 4: Baseline + polish (9–10 Dec)
- Frontier-only baseline comparison. Report formatting. Demo script. (Plan B build here if chosen.)

## Phase 5: Tests (10 Dec), the final build phase
- pytest: chunker, search/rerank wrapper, extract schema parsing, the risk batching order, the rollback on failing tests, the guard allow-list.
- **Exit:** green. Show the results to the owner.

## Phase 6: Submit (11 Dec), with owner approval
- Ask before commit and push. Repo public, README, demo video, submission per the brief.
- 12 Dec mentoring round. If a finalist, prepare the 20 Dec presentation.

### Checklist
- [ ] Registered individually with the same team name
- [ ] SIE used for ≥ 4 capabilities
- [ ] Original (not a cookbook copy)
- [ ] Submitted by 11 Dec
