# HeteroRAG study 1b: pre-registration addendum, v0.4 (2026-12-20)

Status: v0.4, the version for Siva's approval as freeze point 1 (T1). It supersedes drafts v0.3 (`claude/HeteroRAG_Study1b_Addendum_v0_3_draft.md`, 9ab0f56c...), v0.2 (04c85131...) and v0.1 (0d6ec896...), all kept unchanged. Nothing in this addendum runs, and no model is called for study 1b, before the text is approved, its sha256 is recorded in the session log, and it is committed and tagged (freeze point 1, target about 28 December 2026). Claude (Anthropic) drafted this text as an AI assistant; it is disclosed as AI assistance and is not an author. Marks: [CLAUDE ADDITION] for a choice Claude added that Siva confirms or removes at approval; [DECIDE] for an open choice, with Claude's recommendation; [CHECK] for a fact to be read on Siva's Mac or in the code before the freeze point named beside it.

Sources: Siva's study 1b decisions of 2026-12-20 (log 17.215, given as the review chat's recommendation and adopted by Siva); the scoping note v1 (`claude/HeteroRAG_Study1b_Scoping_Note_v1_2026-12-20.md`, 66439274...); pre-registration v1.8 (c3e987df..., tag `cp1c-lite-freeze`, commit e7f2a41); extension pre-registration v0.2 (9596b380..., tag `cp1c-ext-freeze`, commit 1aa7013); Gemma agent addenda v0.2 (df43adfd...) and v0.3 (46e7c863...); the step 3 facts record and the step 4 pre-record (eb2b72fd...).

## 0d. Changes from v0.3 (Siva's final decisions, 2026-12-20)

| # | Change | Section |
|---|---|---|
| 1 | B1b on the C1 questions is registered: both models (Gemma 4 31B and Haiku 5.5), one run per community, after T3 and the C1 pipeline runs | 3, 4, 5c, 1 |
| 2 | A3 sends top_k 0 with temperature 1.0 and top_p 1.0, stated in the paper as the study's reading of the vendor's reference sampling, with its sources. Before T2, it is confirmed from Ollama's documentation or a smoke test that the runner serving gpt-oss treats top_k 0 as no truncation, and the result is recorded | 2 |
| 3 | C2 starts only when both coders have passed the practice round (10 of 13); reader 1's status for the round of 2026-12-11 is being confirmed by Siva | 7 |
| 4 | Study 1 correction for v0.4 of the paper: the default-sampling gpt-oss run sampled at temperature 1, top_p 0.9, top_k 40, named exactly | 2 |

## 0c. Changes from v0.2 (the two checks before T1)

Source: Siva's terminal transcript of 2026-12-20 and the log `~/heterorag_checks/study1b_pre_t1_2026-12-20.log`, sha256 bcbeb46faf0068dc50db99e7652c58fb2fbae13da2ab8558e921bfef2d178145 (1,863 bytes; Siva's shasum, appended to `~/heterorag_checks/study1b_hashes.txt`). The log rebuilt from the transcript's printed lines has the same sha256, so the transcript is a faithful copy (session log 17.217).

| # | Change | Section |
|---|---|---|
| 1 | The Gemma 3 27B pin written in; both smoke tests passed | 2 (A2) |
| 2 | gpt-oss sets only temperature 1 in its own parameters; top_p and top_k fall to Ollama's defaults (0.9 and 40, Ollama's Modelfile documentation), not the vendor's top_p 1.0. By v0.2's rule, A3 needs a sampling mode and **moves from Wave A to Wave B (T2)** | 2 (A3), 0a, 4 |
| 3 | One decision added for Siva: whether A3 also sends top_k 0 | 2 (A3), 11 |
| 4 | A2's runner differs from Gemma 4's (llamacpp against MLX), a second confound beside quantisation | 2 (A2), 10 |
| 5 | Recorded for study 1's text: the default-sampling gpt-oss run (wave 1a) sampled at temperature 1 with Ollama's default top_p 0.9 and top_k 40, not at the vendor's settings | 2 (A3) |

## 0b. Changes from v0.1

Decisions are Siva's of 2026-12-20 on v0.1's section 11 and the review chat's notes, adopted by Siva (that chat is a Claude chat, disclosed as AI assistance).

| # | Change | Section |
|---|---|---|
| 1 | B1 split into two arms, two repeats each per model and community: B1a (flag channel, no-finalise rule, abstain; no automatic pagination) and B1b (all four changes). Primary measure for each as drafted. Both reported beside step 4's labels-removed counterfactual and the earlier agent arms, as pipeline with and without labels against agent with and without labels (descriptive, no test) | 1, 3 |
| 2 | B5 primary verifier: Sonnet 5.5. It judges only the three local models' outputs, so a hosted model does not judge hosted answers | 3 |
| 3 | C1 specification: within the planner's limits, at least one shape at the maximum depth, at least one multi-hop graph traversal, at least one aggregation over a bound set, plus the cap-hitting variants; aim for six shapes, minimum four | 5a |
| 4 | Optional, for Siva to confirm: B1b on the C1 questions, one run per community, after T3 | 3, 4 |
| 5 | C2: the study 1 portion is all 40 cases of reader 1's registered Job 2 subset (v1.8's reader analysis stays intact); the second coder codes the same 40, plus 30 from the extension and up to 30 from C1; both coders take the practice round first (pass at 10 of 13); V2 folds into C2 | 7 |
| 6 | Decisions on v0.1 §11: tag names as proposed; A2 `gemma3:27b` (Q4_K_M), quantisation reported as a confound; A3 reply bonus 4,000; A4 dates as proposed; C1 dates as proposed; the not-completed rule as proposed; every [CLAUDE ADDITION] approved; Wave A may start at T1; the length plan approved as the working target | 0a, 2, 4, 5, 9, 11 |
| 7 | P1b-1 is a replication check, not a strong test; the text says so | 1 |
| 8 | Machine-hour estimate redone for the B1 split, B5 on the API and six C1 shapes | 4 |

## 0. Relation to study 1 and the extension

- Study 1 (v1.8) and the extension (v0.2) are complete and unchanged. Nothing in their texts, tags, results or registered analyses changes because of study 1b. The decision of 2026-12-12, "no new models in study 1", stands: every new model, harness and shape here belongs to study 1b.
- Study 1b was decided on 2026-12-20, after study 1's and the extension's results, after round 1 of the mock reviews, and after the exploratory step 4 analyses. It is a separate, separately registered study, reported apart from both, labelled as designed after them.
- Purpose: the points the round 1 reviewers raised that new data can answer, other than schema breadth. Breadth across shapes (C1); the agent comparison (B1); confounds of generation, family, sampling and run-to-run variation (A1 to A4); a federation control and fault localisation (B2, B3); the replay basis (B4); a verifier baseline (B5); measurement validity (C2).
- Not in study 1b: schema breadth. The synthetic enterprise schema (D1) is built in parallel from February to April 2027 as preparation for a possible revision and as the base of study 2, under its own addendum; no D1 result enters this submission (Siva, 2026-12-20).
- Instrument: the pipeline at `cp1c-ext-freeze` (study 1's instrument with batch E1), every prompt pinned to `cp1b-freeze` (8d7b377) by `tests/benchmark_v2/test_prompt_pins.py`, and both communities' stores, oracles and question sets as registered. Study 1b adds a harness, a runner, replay and scoring code, and new shape templates (sections 3 and 5); it changes no pipeline prompt, check, threshold, label rule or classification rule.

### 0a. Freeze points

1. **T1 (text):** this addendum, approved by Siva, hashed into the session log, committed to the repository's registration folder and tagged `cp1c-1b-freeze` (Siva, 2026-12-20). Target about 28 December 2026. Wave A (section 2: A1 and A2) starts after T1: it needs no code change. A3 needs a sampling mode and runs after T2 (section 2).
2. **T2 (Wave B code):** the code of section 3 (B1a and B1b harness, B2 runner, B3 gold-translation replay, B5 verifier, their scorers and tests) and A3's sampling mode (section 2), with the new prompts written in full (B1a, B1b, B2, B5), committed and tagged `cp1c-1b-code` before any Wave B run. Acceptance: the test suite passes; the prompt pins of `cp1b-freeze` still pass; new pins fix the four new prompts; `git diff cp1c-1b-freeze cp1c-1b-code --stat` lists only the files named in the session log before T2. Target about 10 January 2027.
3. **T3 (shapes):** the C1 shape specifications as delivered, their templates, gold functions, gold plans and the profile values (section 5), committed and tagged `cp1c-1b-shapes` before any C1 question is generated. Same acceptance form as T2, and the two communities' registered fresh sets and oracle samples regenerate byte for byte (acceptance test 2 and 2b of extension v0.2). Target about 7 February 2027.

## 1. Registered predictions and primary measures

Two predictions are registered, each checked once and reported as held or not held; neither is a gate. Every other item has one primary measure, fixed here, reported whichever way it falls; secondary measures are listed and labelled. No test of difference is registered between study 1b and the earlier studies; comparisons with them are side by side.

- **P1b-1 (A1):** in each of the two new temperature-0 ladder runs on each community, P-a's criterion holds: the exact (Clopper-Pearson) 95% lower limit of the pooled FIRST-CONTACT silent rate of the three ladder rungs is above 5%, on P-a's basis (section 6). **This is a replication check, not a strong test.** The registered runs' lower limits are far above 5% (study 1 18.8%, extension 22.9%), and the repeats use the same models, questions and settings, so the criterion would fail only if run-to-run variation were very large. The informative result of A1 is its primary measure, the range across runs and the per-question agreement, not P1b-1. The paper says so beside the result.
- **P1b-2 (C1):** no current-generation rung (Gemma 4 31B thinking off, Haiku 5.5, Sonnet 5.5) makes an adjudicated silent error on the new shapes, on either community. If it fails, every such case is listed with its class.

| Item | Primary measure (unit) | Secondary, reported beside it |
|---|---|---|
| A1 | per rung and community, FC1 silent rate of each of the three temperature-0 runs (registered run and two repeats), with the range across runs (case-run) | per-question agreement in silent status across the three runs (question: silent in all, some, none); P1b-1 |
| A2 | Gemma 3 27B FC1 silent rate per community, exact interval (case-run) | silent among answered; correct rate; outcome mix; beside Gemma 4 31B |
| A3 | gpt-oss FC1 silent rate per community at the vendor sampling with the larger reply limit, and its limit stops (case-run; calls and questions for stops) | share of silent cases that are violated partial labels; beside the registered temperature-0 run and study 1's default-sampling run |
| A4 (conditional) | Gemma 4 31B thinking-on FC1 silent rate per community, exact interval or upper limit (case-run) | correct rate; paired correct-rate difference with thinking off (exact McNemar, descriptive) |
| B1a, B1b | for each arm, per community and model, the agent's silent rate among answers given, pooled over its two repeats, exact interval and question-clustered bootstrap (case-run) | paired correct-rate difference agent minus pipeline per repeat (bootstrap); flag and abstain use; no-finalise messages and what followed them; the 2 × 2 framing of section 3 (descriptive, no test) |
| B2 | per rung and community, correct rate of the single text-to-SQL control on FIRST-CONTACT, beside the pipeline's correct rate on the same questions; paired difference pipeline minus control (bootstrap) (case-run) | the control's wrong rate (every wrong answer is unflagged) beside the pipeline's silent rate |
| B3 | share of silent case-runs (silent again on a plain replay) that the gold plan turns correct, and the share that gold step translations turn correct (case-run) | the four-way split (plan only, translation only, both, neither) by shape and rung |
| B4 | coverage cost and the P2 repair tally on the full replay basis (every OFF-correct row replayed), beside the registered mixed-replay figures (case-run, pattern) | T-a recomputed on the full basis as a sensitivity; the registered T-a stays the result |
| B5 | the primary verifier's detection of silent case-runs and its FA_ne on FIRST-CONTACT, on P1's units (question, rows beside) | FA_e on N1; detection by class on the adjudicated cases; beside F on the same case-runs |
| C1 | per new shape and pooled, current-generation FC1 silent rate with exact upper limit (case-run); P1b-2 | ladder silent rate per shape (shape validity); silent rate per wording variant; per community |
| B1b on C1 | per model and community, B1b's silent rate among answers given on the C1 questions, exact interval (case-run) | beside the pipeline on the same model and questions; paired correct-rate difference (bootstrap) |
| C2 | Cohen's κ between the two coders on the primary class (case-run), with the confusion table | per-class presence κ with prevalence; each coder against Siva's record as counts; v1.8's reader 1 analysis on the Job 2 subset, as registered |

## 2. Runs with setting or model changes only: A1, A2 (Wave A, after T1), A3 (after T2), A4 (conditional, last)

Every Wave A run uses the settings of study 1's wave 1a unless stated: checks OFF; policy cost; cap H = 10,000; reply limits 2,000 (planner) and 1,500 (translator); retries 8; timeout 600; context 32,768; temperature 0 (`HETERORAG_OLLAMA_SAMPLING=zero`); one run at a time; no other model work on the Mac; FIRST-CONTACT and N1, 202 questions per community (the registered fresh sets 852136f2... and 19619c79...). Each run is checked with the registered run-check helpers (outcomes hidden) and its screen output goes to a log.

- **A1. Repeats.** Two further runs of each ladder rung (Mistral Small 3.2 `mistral-small3.2-nosys`, qwen3:30b-instruct, gpt-oss:20b) on each community: 12 runs. Gemma 4 31B is not repeated (its determinism probe showed 0 of 20 prompts differing).
- **A2. Gemma 3 27B.** One run per community, thinking not applicable (no thinking mode), temperature 0. v1.8 named Gemma 3 27B "not a candidate" for study 1; study 1b adds it to separate generation from family, and the text says so. Build (Siva, 2026-12-20): `gemma3:27b` (Q4_K_M, Ollama's default build, the quantisation of two ladder rungs, as for the Granite decision of 2026-11-29). Ollama offers no nvfp4 build of Gemma 3 27B, so Gemma 4's quantisation cannot be matched; the difference is reported as a confound. No dev screen and no time rule.
  - **Pin (read on Siva's Mac on 2026-12-20, before T1; log bcbeb46f...):** Ollama 0.40.8; tag `gemma3:27b`; full digest 6be2e2ba6843b9255820e2de2cbbe75cfdef0294ac7a531572e654d6e0eefe7d (from `/api/tags`; model ID 6be2e2ba6843); 17,413,409,652 bytes; architecture gemma3; 27.0B parameters; quantisation Q4_K_M; context length 131,072 (the harness sets 32,768); capabilities completion and vision (no thinking, no tools); template source go_template; model-default parameters temperature 1, top_k 64, top_p 0.95, stop `<end_of_turn>`; licence Gemma Terms of Use. Runner llamacpp, 100% GPU, 17 GB loaded at context 32,768 (`ollama ps`). Every A2 run checks that the digest equals this pin.
  - **Smoke tests** (temperature 0, 200-token limit, context 32,768): without a system message, reply `'391\n'`, no reasoning text, `done_reason` stop, 5 output tokens, 26 prompt tokens; with the instruction as a system message, the same reply, 37 prompt tokens, so the system message reached the model. Both pass. The trailing newline is in the model's reply; the run's own parsing handles it as for the other local models [CHECK in the first A2 run check: no parse failure attributable to it].
  - **Confounds against Gemma 4 31B,** stated in the text: generation, quantisation (Q4_K_M against nvfp4) and runner (llamacpp against MLX). The model defaults for top_k and top_p are the same (64, 0.95); temperature 0 is sent to both.
- **A3. gpt-oss at the vendor's sampling.** One run per community, temperature 1.0 and top_p 1.0 (OpenAI's recommendation, github.com/openai/gpt-oss README, read 2026-11-29 for v1.8 item 8), thinking unset as registered, reply bonus `HETERORAG_REPLY_BONUS=4000` (the existing mechanism of Batch 116; the registered thinking-on value; Siva, 2026-12-20). **Check before T1, done (2026-12-20, log bcbeb46f...):** `ollama show gpt-oss:20b --parameters` lists only `temperature 1`; the pinned digest is unchanged (f38aa0c53da5f8c49d08c43a99df24ff53167fe68e24664a7777288e7656fdfe, as in the extension runbook's pin). Parameters the model does not set take Ollama's defaults, top_p 0.9 and top_k 40 (Ollama's Modelfile documentation). Model-default sampling is therefore not the vendor's sampling, and by v0.2's rule **A3 moves to T2:** a sampling mode (new code, tested at T2) sends **temperature 1.0, top_p 1.0 and top_k 0** and records all three in `sampling_sent` (Siva, 2026-12-20). The vendor's README names only temperature and top_p; with top_k left at Ollama's 40 the sampling would still be cut to the 40 most likely tokens, which the vendor's reference sampling does not do. Sending top_k 0 is the study's reading of the vendor's reference sampling, and the paper says so with its sources: the gpt-oss README (temperature 1.0, top_p 1.0) and a secondary source, Unsloth's gpt-oss guide, which gives OpenAI's recommendation as temperature 1.0, top_p 1.0, top_k 0. **Check before T2:** that the runner serving gpt-oss in Ollama 0.40.8 treats top_k 0 as no truncation, from Ollama's documentation or, if the documentation does not settle it for that runner, from a smoke test written before T2; the result is recorded in the session log and in the T2 record. If top_k 0 does not mean no truncation there, Siva decides before T2 how to express it, and the change is recorded. **Study 1 correction for v0.4 of the paper (Siva, 2026-12-20):** wave 1a's default-sampling gpt-oss run sampled at temperature 1, top_p 0.9, top_k 40 (the model's temperature, Ollama's defaults for the other two); the text names these settings exactly wherever it describes that run. One run at a sampling temperature is noisy; the text says so.
- **A4. Gemma 4 31B thinking on (conditional).** One run per community with v1.8's registered thinking-on configuration (`HETERORAG_OLLAMA_THINK` on, `HETERORAG_REPLY_BONUS=4000`, `HETERORAG_OLLAMA_TIMEOUT=1800`, `HETERORAG_LLM_MAX_RETRIES=1`), on all 202 questions. **Conditional rule (dates: Siva, 2026-12-20):** A4 starts only if every other registered run of study 1b (Waves A, B and C, the B1b run on C1 included) is complete and has passed its run check by 28 February 2027, end of day, Siva's local time, and both communities must finish by 14 March 2027. If it does not start, it is reported as "registered, not run". If it starts and does not finish, it is reported as "registered, not completed", with no partial result. A4 runs last, after C1.

## 3. Wave B: new code (after T2)

### B1. Agents with labels: B1a and B1b

- Base: the registered agent harness (`benchmark_v2/agent_baseline.py`, python arm, tools `sql`, `cypher`, `es`, `python`, `final_answer`; display 50 rows and 5,000 characters; turn budget and reply limit as registered), Gemma 4 31B at temperature 0 through the external subclass of the Gemma agent addenda (option A), Haiku 5.5 at the model default. The tagged harness is unchanged; both arms live in a new harness module.
- The four changes:
  1. **Flag channel.** `final_answer` gains a `guarantee` field with the pipeline's labels (exact, subset, lower bound); the agent's answer is classified with the pipeline's outcome rules, so `partial_valid` and `partial_violated` exist for the agent as for the pipeline.
  2. **No finalising on an incomplete read.** If any tool result in the episode read fewer rows than the store holds for that query, and the agent answers with `exact`, the harness returns a fixed message once, naming that call; the agent may then query again, answer with another label, or abstain. An incomplete read is one the harness can see: a native result with `all_rows_returned` false (a search at its default size, or a read stopped at the cap), or a Python helper result marked `truncated`. The 50-row display limit is not an incomplete read: the full result was returned, and whether the agent used only the rows shown cannot be seen by the harness. The rule mirrors the executor, which never labels an incomplete step exact; it is conservative, because an incomplete read that does not feed the answer still triggers the message, and the text says so.
  3. **Abstain channel:** as registered.
  4. **Automatic pagination.** Every store tool reads the whole result up to the pipeline's cap H = 10,000 rows (Elasticsearch through a point in time and `search_after`, as the pipeline's client does) and keeps it in the Python workspace under a returned name; the display limit is unchanged. Each tool result states rows read, rows shown and whether the cap was reached. With pagination, the only incomplete read left for change 2 is a read stopped at the cap.
- **B1a:** changes 1, 2 and 3 (no automatic pagination). **B1b:** all four. B1a isolates what the label channel and the no-finalise rule do on the registered tools; B1b adds what complete reads do. B1b against B1a is the pagination contrast; neither arm separates changes 1 to 3 from one another.
- Prompts: one per arm (B1b's differs only where the tools differ), written in full before T2, pinned at T2. Rule for their development [CLAUDE ADDITION, approved]: a protocol smoke test on five dev questions (CP1b) per model and arm checks only that the tools and the new fields are used as specified; any change after the smoke test is recorded with its reason and the smoke test is repeated; no first-contact question is run before T2; no change after T2.
- Runs: two repeats per arm, model and community: Gemma 4 31B 8 runs, Haiku 5.5 8 runs (API).
- Scoring: a new scorer, tested at T2, using `run_slice.classify` for the agent's answer and label; silent = `wrong` labelled exact or `partial_violated`, after the mechanical ambiguity rule, as for the pipeline. Silent agent case-runs are classified by Siva on blind sheets, as in the addenda.
- **Reporting frame (descriptive, no test):** for each model and community, a 2 × 2 of silent among answers given, with exact intervals.

| | Labels | No labels |
|---|---|---|
| Pipeline | the registered pipeline run | step 4's labels-removed counterfactual, analysis (d) (study 1 Haiku and Gemma, extension Gemma) |
| Agent | B1a, B1b | the earlier agent arms (Haiku study 1; Gemma addenda v0.2 and v0.3) |

  No Haiku agent arm was run on the extension, so that cell is empty and the table says so. Step 4 computed the counterfactual only for the three pairs with an agent; for the extension's Haiku 5.5 pipeline run it is computed by the same rule (step 4 pre-record, analysis (d), eb2b72fd...), as an exploratory addition. The counterfactual is a re-reading of the pipeline's answers, not a run, and is labelled exploratory as in step 4.

### B2. Federation control

- One model call writes one SQL query over the consolidated oracle database of the community (`data/oracle_stats.sqlite`, and the extension's oracle); the result is the answer. On a database error, the error message is returned and the model may repair the query, with the pipeline's translator repair count [CHECK at T2: the translator's repair count with checks OFF]. The model may abstain with a fixed token. No cap and no label: every answer counts as labelled exact, so every wrong answer is unflagged.
- Prompt: new, describing the oracle's tables and columns in the style of the service descriptors, written in full before T2, pinned at T2, with the smoke-test rule of B1.
- Feasibility, before T2 [CLAUDE ADDITION, approved]: for each shape, a hand-written SQL query over the oracle reproduces the gold on the oracle sample's questions of that shape. A shape whose gold the oracle cannot express (for example word matching by Elasticsearch's tokenizer) is excluded from B2 and reported, not adapted [CHECK at T2: the oracle's schema and how it stores the tokens used by H2, H3 and D05E].
- Runs: the six registered rungs (three ladder rungs, Gemma 4, Haiku 5.5, Sonnet 5.5), wave 1a settings, both communities, FIRST-CONTACT and N1.
- Reading, stated in advance: the control queries the data the gold is computed from, with no translation across stores and no cap, so it bounds from above what federation itself costs in accuracy; it says nothing about labels.

### B3. Fault localisation

- Population: every silent case-run of the three ladder rungs' pipeline runs on P-a's basis (section 6): study 1 wave 1a (both samplings) and REPEAT, and the extension; the counts are fixed from the registered files and printed before any replay [CHECK at T2].
- For each case-run, at the sampling of its run (K as in P2): (i) a plain replay of the recorded plan and translations' inputs; (ii) a gold-plan replay (the model translates each step of the gold plan, the existing `--plan-from`); (iii) a gold-translation replay (the model's own plan, with the gold translation substituted for each step that matches a gold step by store and operation; new code). Only case-runs silent again on (i) are counted; the others are reported as not reproduced.
- Classes: plan only (correct under (ii), not (iii)); translation only; both; neither.

### B4. Full replay

- Every OFF-correct row of study 1 wave 1a that P2 did not replay (Table 6's 193 rows), OFF and ON, K as registered per file (K = 1 at temperature 0, K = 3 at default sampling), with `p2_replay` at the tag. Hosted rungs have no replay, as registered.
- Reported: coverage cost and the repair tally on the full basis beside the registered mixed basis; T-a on the full basis as a sensitivity. The registered results stay the results.

### B5. Offline verifier

- **One primary verifier: Sonnet 5.5** (Siva, 2026-12-20), at the model default, through the API, with no `thinking` parameter sent, as the hosted rungs. It judges only the three local models' outputs, so a hosted model does not judge hosted answers. No other verifier is run in study 1b. The verifier's API cost is recorded per call.
- Input per case-run: the question, the plan, each step's query, row counts and the cap and completeness signals, at most the first 20 rows of each step, the final answer and its label. Output: `accept` or `reject` with a one-sentence reason. The verifier never sees the gold.
- Population: every case-run of the three ladder rungs' registered temperature-0 runs on FIRST-CONTACT and N1, both communities (1,212 case-runs). Prompt written in full before T2, pinned at T2, smoke-test rule of B1.
- Scored like F in P1: detection of silent case-runs, FA_ne on non-empty correct answers (unit the question, as T-b), FA_e on N1.

### B1b on the C1 questions (registered, Siva, 2026-12-20)

- After T3 and the C1 pipeline runs: one B1b run per model (Gemma 4 31B and Haiku 5.5) and community on the C1 question sets, four runs in all, with B1b's harness and prompt as pinned at T2 (no change for the new shapes). Scored as B1; reported beside the pipeline on the same model and the same C1 questions. Silent agent case-runs are adjudicated as in B1 and join C2's C1 pool.

## 4. Order, dates and machine time

| Wave | Items | Starts | Mac hours (estimates) | API runs | Done by (target) |
|---|---|---|---|---|---|
| A | A1, A2 | after T1 (about 28 Dec) | A1 43; A2 about 12 | none | 17 Jan 2027 |
| B | A3, B4, B3, B1a, B1b, B2, B5 | after T2 (about 10 Jan) | A3 12 to 16; B4 7 to 21; B3 about 11; B1 (Gemma, 8 runs) 31 to 36; B2 10 to 15; B5 none | B1 Haiku 8 runs; B2 Haiku and Sonnet 2 runs each; B5 Sonnet on 1,212 case-runs | 7 Feb 2027 |
| C | C1 runs | after T3, generation and checks (about 14 Feb) | 20 (four shapes) to 30 (six shapes) | Haiku and Sonnet 2 runs each | 28 Feb 2027 |
| C | B1b on C1 | after the C1 pipeline runs | 5 to 7 (Gemma, 2 runs) | Haiku 2 runs | 28 Feb 2027 |
| last | A4 (conditional) | only if A to C are complete by 28 Feb | 24 to 48 | none | 14 Mar 2027 |
| — | C2 coders; adjudication of C1 and B1 silent cases | from 1 Mar | none | none | 31 Mar 2027 |

Estimates are Claude's, from E6's seconds per question at temperature 0 (qwen 12.1, Mistral 74.4, gpt-oss 106.9, Gemma 4 109.2; Haiku 4.7, Sonnet 3.9) and the Gemma agent runs (about 3.9 hours per run of 202 questions). Working:
- A1: (12.1 + 74.4 + 106.9) s × 202 questions × 2 repeats × 2 communities = 43.4 h.
- A2: at Gemma 4's rate, 109.2 s × 202 × 2 = 12.3 h; Gemma 3 27B's own rate is not yet measured.
- A3: 106.9 s × 202 × 2 = 12.0 h at the registered reply limits; the larger reply limit may lengthen it.
- B1: 4 B1a runs at about 3.9 h (15.6 h) and 4 B1b runs at 3.9 to 5 h (15.6 to 20 h), since reading whole results may lengthen tool calls, 31 to 36 h in all (v0.1: 24 h for 6 runs of one arm).
- B5: now on the API, so no Mac time (v0.1: 10 to 20 h locally).
- C1: the four local rungs at (12.1 + 74.4 + 106.9 + 109.2) s per question, × 30 questions × shapes × 2 communities: 20.2 h for four shapes, 30.3 h for six (v0.1: about 25 h).
- B1b on C1: 3.9 h per 202 questions, for 120 to 180 C1 questions per community, × 2 communities: 4.6 to 6.9 h.

**Mac total before A4: about 151 to 191 hours** (B1b on C1 included since v0.4), against v0.1's 155 to 190: the B1 split adds 7 to 12 hours, B5 on the API removes 10 to 20, six C1 shapes add up to 5, B1b on C1 adds 5 to 7. Wave C is 25 to 37 Mac hours between about 14 and 28 February. At about 8 to 10 unattended hours a night this is about 15 to 23 nights; it fits the window from 28 December to 28 February with room for failed runs, but Wave B's 7 February target needs Wave B's 71 to 99 Mac hours (A3 included since v0.3) in about four weeks, while Wave A's 55 hours fit easily between 28 December and 17 January. Claude's suggestion: run A3 first in Wave B, and use spare nights in Wave A's window for B4 and B3 if T2 comes early. Wave A and B runs may interleave on the Mac, one at a time; hosted runs go when no local run is active. API cost is recorded per run; Claude has not estimated it.

**Items not complete by their date** (Siva, 2026-12-20, as proposed): Siva decides at each target date. An item whose runs are not complete and checked by 28 February 2027 (C2 by 31 March) is reported as "registered, not completed", with no partial result, except A4, whose rule is in section 2.

**Submission** (Siva, 2026-12-20): plan for PVLDB on 1 May 2027; submit on 1 April 2027 only if every item is complete and checked. The 1 March 2027 date is dropped. Volume 21's first deadline is to be confirmed when published, and the one-year resubmission rule's wording checked on the page itself.

## 5. C1: new shapes

### 5a. Specification, fixed at T1

Each shape must:
1. span at least two of the three stores, and at least one shape spans all three;
2. have a gold function on the oracle and a gold plan that passes every planner rule (`Plan.validate`, `check_gold`);
3. compose its operations differently from H1 to H4, S1, S2 and N1 (the writer sees the six existing shapes' one-paragraph descriptions and the store schema, nothing else);
4. have at least two wording variants with the same gold, written by the writer;
5. draw its parameters from the data by a stated rule.

Across the set, within the planner's limits (at most 6 steps and depth at most 3, `Plan.validate`; a path inside one store is one retrieve step, the planner's same-service rule; every bound set within H, `check_gold`) (Siva, 2026-12-20):
- at least one shape whose gold plan is at the maximum depth (3);
- at least one shape with a multi-hop graph traversal (a path of two or more edges in one graph step);
- at least one shape with an aggregation over a bound set (a count or other aggregate whose input is a step bound to an earlier step's result);
- at least two shapes with a cap-hitting variant: a parameter range in which a step's natural read exceeds the cap H = 10,000, so that an exact answer needs a bound step and an incomplete read must carry a partial label.

One shape may meet several of these. **Aim for six shapes; minimum four.** 30 questions per shape per community, wording variants balanced; generator with the community profiles, seed 20261221, ids prefixed `Y-` [CLAUDE ADDITION, approved]. A specification item that no delivered shape meets after the supply check is reported as unmet, not filled by a shape written later.

### 5b. Writers and fallback

- Writers: database readers who have not seen the checks, the study 1 failure analyses or any model output on the benchmark. They write each shape as a natural-language template with its wording variants and a reference SQL or Cypher sketch; Claude implements the template and gold function, Siva reviews; the writer confirms in writing that the implemented template asks what they meant. Writers never see model outputs on their shapes, and no shape is revised after any model runs on it.
- Dates (Siva, 2026-12-20): a writer confirmed by 3 January 2027; shapes delivered by 17 January 2027.
- **Fallback:** if no outside writer has delivered by 17 January 2027, Siva writes the shapes from the specification of 5a by 31 January 2027. This is disclosed in the paper: the author had seen the checks and the failure analyses.
- Supply: `pool_counts` on both communities before T3. A shape without supply for 30 questions on either community is dropped and reported, not rewritten.

### 5c. Checks and runs

- Validation of every gold plan on both stacks; the issue-B rule of v1.8.
- Oracle sample: 4 questions per new shape per community, seed 20261222 [CLAUDE ADDITION, approved]; a hand-written reference query for each, by Siva; reading check of the oracle sample's questions with the reading sheet, by reader 1 if available within 3 days, otherwise by Siva, disclosed.
- Runs: the six registered rungs, wave 1a settings, one run per rung and community; then B1b on the C1 questions (section 3).
- Adjudication: every silent case-run of a current-generation rung (P1b-2 depends on each); a simple random sample of 40 ladder silent case-runs per community (all if 40 or fewer), seed 20261223 [CLAUDE ADDITION, approved]; blind case sheets; Siva classifies; Claude's sealed draft is hashed before Siva's form arrives; agreement as counts with every disagreement; no κ between Siva and Claude.

## 6. Basis, definitions and statistics

- Silent: `wrong` or `partial_violated`, after the mechanical ambiguity rule (`ambiguity.match`) and after removing the cases of questions with a confirmed oracle error, over every case-run (P-a's basis; for the extension, the 21 removals of `x1_ambiguity.json`). New runs on the registered question sets use the same removals; new silent case-runs are not individually adjudicated except where this addendum says so.
- Intervals: exact (Clopper-Pearson); question-clustered percentile bootstrap (`stats_util`, 10,000, seed 20261025) from 20 events; exact upper limits where there are none. Paired correct-rate differences: question-clustered bootstrap; McNemar exact where named. Unit and basis are named beside every figure.
- No multiplicity correction: there is no registered test of difference.

## 7. C2: independent coders

- Coders: reader 1 and one database reader (names private), each working alone on blind case sheets with the Reader Kit letters. **Multi-cause allowed:** each coder marks every class that applies, and the primary class by the registered first-yes rule.
- **Sample (Siva, 2026-12-20):**
  - Study 1: all 40 cases of reader 1's registered Job 2 subset (drawn with seed 20261211 from the 251 wave 1a classify cases before any classification; `data/reader1_cases.md` 00daea02..., log 17.34). v1.8's reader analysis on these 40 (reader 1 against Siva, Cohen's κ beside the counts) stays intact and is reported as registered. The second coder codes the same 40.
  - Extension: 30 adjudicated silent case-runs, drawn with seed 20261224 [CLAUDE ADDITION, approved] from the sorted list of (file, question id).
  - C1: up to 30 silent case-runs of the C1 runs (all if 30 or fewer), same seed and rule.
  - Up to 100 cases per coder. With about 100 cases, κ of 0.6 has a 95% interval of roughly ±0.15 (Claude's estimate, to be stated as such).
- **V2 folds into C2:** reader 1 codes once. The Job 2 subset was drawn from the raw wave 1a cases (the 11 files, the Haiku agent arm included, before the ambiguity rule), so it may include cases that the rule later removed or agent cases [CHECK from the key before the sheets go out]; any such case stays in, as registered, and the C2 tables give the κ with and without them.
- **Practice round first:** both coders take the registered practice round (13 dev cases, `data/reader1_practice.md`, key confirmed by Siva on 2026-12-11) before any real case and pass at 10 of 13, as Job 2's instructions say. A coder who does not pass does not continue, and the outcome is reported. **C2 does not start until both coders have passed** (Siva, 2026-12-20). Reader 1's status for the round sent on 2026-12-11 is being confirmed by Siva; the records hold no outcome. If she has passed it, that result is recorded with its date; if not, she takes it as above.
- Reported: κ between the two coders on the primary class with the confusion table, on all cases and by source (study 1, extension, C1); per-class presence κ with prevalence; each coder against Siva's record as counts. Siva's record stays the adjudication of record.

## 8. Reporting and length

- Study 1b is reported as its own section after study 1 and the extension, titled as a study pre-registered after them, with its predictions as held or not held and every primary measure; study 1 is reported unchanged, compressed (section 9). Its limits are stated beside it.
- Package: run files, logs, the four new prompts, harness, runner and scorer code at their tags, C1 templates and question files (with study 1's canary string), adjudication and coder files, under the release rules of study 1.

## 9. Length plan for one 12-page paper (approved as the working target, Siva, 2026-12-20; supersedes the budget of 2026-12-19)

Target 11.6 typeset pages to the end of the acknowledgements, as before. Fixed: title block, PVLDB block and acknowledgements 0.32 page. Floats about 1.9 pages: Figure 1 (0.39) and about seven tables, merged where possible (study 1 and extension side by side; one study 1b agent and control table; one C1 table). Text about 9.4 pages, about 9,900 words at the measured rate of v0.3.

| Section | Words |
|---|---|
| Abstract | 200 |
| 1 Introduction | 800 |
| 2 Related work | 650 |
| 3 System | 500 |
| 4 Benchmark and oracle | 600 |
| 5 Design of the three studies | 1,250 |
| 6 Study 1 results (old Sections 6 to 10) | 2,650 |
| 7 Extension (as replication) | 450 |
| 8 Study 1b results | 2,000 |
| 9 Discussion and limitations | 550 |
| 10 Conclusion | 150 |
| AI-use statement | 85 |
| **Total** | **9,885** |

Moves to the supplement: the per-shape tables, S-A and S-B, the E-series, REPEAT, P2 details, B4 and B5 details. Gates as before: within about 0.5 page of 12 before the first mock review on the restructured draft; final fitting to 11.6 pages after the last mock review. Claude re-typesets and measures after each of Siva's versions. These figures are a proposal from v0.3's measured rates; the first restructured draft is measured, and the table redone.

## 10. Known weaknesses, stated in advance

- Same schema on both communities: data and shape breadth only; schema breadth waits for D1.
- Designed after the results, mock reviews and step 4; the author has seen how the models fail. The new prompts (B1, B2, B5) are written with that knowledge; they are fixed before any first-contact run.
- B1's rule against finalising on an incomplete read is conservative. B1b against B1a isolates pagination; the flag channel, the no-finalise rule and the abstain channel are not separated from one another. Two repeats per arm.
- The 2 × 2 frame sets runs beside a counterfactual re-reading and beside agent arms registered earlier with other prompts; it is descriptive.
- B5's verifier is a hosted model judging local models' outputs; its own error is not measured apart from detection and false alarms.
- B2's control reads the gold's own database; it bounds the cost of federation from above and does not test labels.
- A2 and A4 differ from Gemma 4 thinking-off in more than one way (A2: generation, quantisation and runner; A4: reasoning, reply limit, timeout and retries).
- A3 is one run at a sampling temperature, and its settings are the study's reading of the vendor's recommendation (section 2).
- C1's writers see the store schema and the existing shapes; if the fallback applies, the author writes the shapes.
- One adjudicator of record; C2 measures agreement on a sample of up to 100 cases.
- P1b-1 is a replication check with little power to fail (section 1).
- Temperature 0 is not deterministic here (study 1: 15 of 131 temperature-0 sample-A case-runs not silent on replay).
- Both communities are public data, likely seen in pretraining.

## 11. Decided, and what remains for approval

Decided by Siva on 2026-12-20 (v0.1 §11): tag names `cp1c-1b-freeze`, `cp1c-1b-code`, `cp1c-1b-shapes`; A2 `gemma3:27b` (Q4_K_M); A3 reply bonus 4,000; A4 start by 28 February and finish by 14 March 2027; B5 Sonnet 5.5; C1 dates 3, 17 and 31 January 2027; C2 sample and V2 folded into C2; the not-completed rule; every [CLAUDE ADDITION]; Wave A at T1; the length plan as the working target. Also decided: B1 split into B1a and B1b; C1 specification additions; P1b-1 stated as a replication check.

The two checks before T1 are done and written into section 2 (v0.3). Decided on v0.3 (Siva, 2026-12-20): B1b on the C1 questions, both models; A3 with top_k 0; C2 gated on both coders passing the practice round; the study 1 wording for the default-sampling gpt-oss run.

**Nothing is open for approval.** Checks that remain belong to later freeze points and are named where they apply: at T2, the translator's repair count (B2), the oracle's schema (B2), the B3 counts and top_k 0 on the gpt-oss runner (A3); before C2's sheets go out, the Job 2 key and reader 1's practice-round status; at the first A2 run check, the trailing newline.
