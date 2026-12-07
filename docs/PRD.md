# PRD: Ariadne

## 0. Header
| Field | Value |
|---|---|
| Hackathon | Infer-a-thon with Superlinked (Geek Room × Superlinked) |
| Link | https://luma.com/f7ef30j2 · SIE: https://github.com/superlinked/sie · cookbook: https://github.com/superlinked/cookbook |
| Timeline | Briefs and start on 5 Dec · build 5–11 Dec · mentoring and evaluation 12 Dec · top 5 per track 14–15 Dec · finals 20 Dec |
| Prize | $1,500 / ₹1.5 lakh+ cash pool, one winner per track (split not published) |
| Tracks | **T1 Agentic Businesses in India** (relationship-driven deals, credit terms, WhatsApp and phone follow-ups, multilingual docs) · **T2 Agentic Engineering** (coding, testing, SRE, migrations; frontier LLM for planning plus SIE for retrieval, reranking, classification, extraction and guardrails) |
| Judging | Agent quality, capabilities, reasoning, problem-solving. Full criteria in the 5 Dec brief. |
| Team | 1–4, each member registers individually on Luma with the same team name |
| Name | **Ariadne**: the thread through the labyrinth |

## 1. Track strategy
- **Plan A:** **T2** with Ariadne. It fits the track description exactly: migrations, plus SIE for supporting tasks.
- **Plan B (only if the brief allows one team in both tracks):** **Ariadne Khata** for T1, built on the same SIE toolkit:
  - a receivables follow-up agent for Indian SMBs;
  - SIE `extract` reads multilingual invoices and ledgers (Hindi, English and others), Whisper transcribes voice notes, and MADLAD translates;
  - it drafts polite, relationship-aware WhatsApp reminders that respect credit terms, with human approval before anything is sent.
- Decide on 5 Dec, after the brief.

## 2. Problem (T2)
- Migrations are among the most hated engineering tasks: library major upgrades, deprecated APIs, config changes.
- Agents that try them fail in three ways:
  - they miss call sites, because retrieval is imprecise;
  - they make large, risky edits with no test gate;
  - they run dangerous commands.
- Sending every supporting step to a frontier model is slow and expensive, and it leaks code.

## 3. Solution
- Open models on SIE do the cheap, high-volume, private work: embedding, reranking, extraction, classification and guarding.
- The frontier LLM only does the planning and the hard edits.
- Every edit batch is gated on tests, and anything that fails is rolled back.
- The output is a reviewable migration report: what changed, what's risky, what was skipped.

## 4. Goals
- G1. Recall of affected call sites ≥ 95% on the demo repo, measured against a grep and AST ground truth.
- G2. The migration completes with all of the repo's tests passing, or with a list of the skipped sites and the reason for each.
- G3. SIE used for ≥ 4 capabilities: retrieval + rerank, extraction, classification, guardrails.
- G4. A cost and latency comparison: SIE for supporting tasks vs a frontier-only baseline, as measured.

## 5. Non-goals
Opening PRs without approval, and any repo write access beyond a local clone.

## 6. Honesty
The demo repo and migration are chosen to show real value, not a toy rename. We report misses and skipped sites.
