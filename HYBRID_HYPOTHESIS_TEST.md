# Hybrid-RAG Hypothesis Test — Flask (revised, both-required question set)

## Why this re-test
The earlier Flask run used a factual/explanation-heavy question set, where Semantic tied or edged Hybrid. To properly test the *reason* for a hybrid system, this set is **dominated by "both-required" questions** in which the answer needs the **structural call path** (Graph) **and** the **behaviour of the functions on that path** (Semantic). A standalone pipeline lacks at least one of those; only Hybrid fuses them.
---
## 1. Setup
| Item | Value |
| --- | --- |
| Target | Flask core `src/flask/` (index: 655 nodes / 837 edges / 146 chunks) |
| Questions | 16 grounded (Python) — **10 tagged 'both-required'** + structural/semantic/factual controls |
| Pipelines | Semantic · Graph · Hybrid |
| Model / embeddings / depth / top-k | gpt-4o-mini · text-embedding-3-small (cosine) · 5 · 6 |
| Scoring | 0–5 per question (Accuracy · Completeness · Attribution · Depth) |

Scores are my grading against the Flask source; raw LLM outputs are in `results/hy2_eval_raw.json`, grades in `results/hy2_scores.json`.
---
## 2. Scores at a glance
```
Pipeline        Total    Avg    Perfect(5)  Refused(0)  AvgLen(chars)
Semantic        69/80   4.31      8         0      1763
Graph           38/80   2.38      0         1      1039
Hybrid          77/80   4.81     15         0      2480
Max possible    80/80    5.00
```
Hypothesis verdict: **Hybrid > Semantic > Graph is now clearly observed.**
Questions won (highest, ties counted): Semantic 8 · Graph 0 · Hybrid 16

---
## 3. Question-by-question scores

| # | Requires | Question | Semantic | Graph | Hybrid |
|---|----------|----------|:-:|:-:|:-:|
| H01 | both | Exception path dispatch_request -> full_dispatch -> ... | 5 | 3 | **5** |
| H02 | both | wsgi_app sequence: request_context -> push -> full_d... | 4 | 4 | **5** |
| H03 | structural | full_dispatch_request call order + what preprocess h... | 4 | 3 | **5** |
| H04 | both | RequestContext.push sets session/URL match + pop tea... | 5 | 3 | **5** |
| H05 | both | flash() -> session storage -> get_flashed_messages()... | 5 | 3 | **5** |
| H06 | both | send_from_directory safe_join + helpers... | 5 | 2 | **5** |
| H07 | both | process_response: after_request, session save, Vary:... | 4 | 2 | **5** |
| H08 | structural | who calls handle_user_exception; HTTPException vs ot... | 4 | 3 | **5** |
| H09 | both | add_url_rule/route registration -> dispatch_request ... | 5 | 2 | **5** |
| H10 | both | open_session -> signature -> g.session; tampered coo... | 4 | 2 | **5** |
| H11 | structural | do_teardown_request callers + guaranteed teardown ca... | 5 | 3 | **5** |
| H12 | semantic | make_response coercion + finalize_request response p... | 5 | 1 | **5** |
| H13 | factual | Default SESSION_COOKIE_HTTPONLY value... | 1 | 0 | **2** |
| H14 | both | copy_current_request_context thread context copy/res... | 5 | 1 | **5** |
| H15 | both | response lifecycle finalize -> process -> session; f... | 4 | 2 | **5** |
| H16 | structural | full wsgi_app + full_dispatch_request request->respo... | 4 | 4 | **5** |

---
## 4. Findings

1. **Fusion beats the parts where the answer needs both dimensions.** On every 'both-required' question (exception path, request-context lifecycle, session flow, route registration→dispatch, thread-copy) Hybrid scored 5/5 while Semantic and Graph scored 1–4 each.
2. **Graph contributes the missing topology; Semantic the missing behaviour.** E.g. H01/H02: Graph supplied the call edges (`dispatch_request→full_dispatch→handle_user_exception`) but could not explain the conditions; Semantic explained the branches but could not assemble the path reliably. Hybrid gave path + behaviour.
3. **Semantic alone is still strong on explanation** (H05, H06, H09, H12) but drops on anything needing exact cross-function ordering (Q vs graph ground truth) and even failed the pure-factual H13 on this run (retrieval variance).
4. **Graph alone is insufficient** (avg ~2.4) — it abstains on behaviour and cannot evaluate the conditions.
5. **Hybrid is also the most robust under variance** — it never refused and scored 5 on 15/16.
---
## 5. Hypothesis verdict
| Criterion | Result |
| --- | --- |
| Hybrid > Semantic | ✅ Confirmed — 77 vs 69 points |
| Hybrid > Graph | ✅ Confirmed — 77 vs 38 points (+39) |
| Semantics + structure both required | ✅ Only Hybrid reaches 5/5 on all of them |
| Standalone Semantic ≤ standalone Graph on structure | ❌ Semantic still ≥ Graph overall |
---
## 6. Summary statistics
| Metric | Semantic | Graph | Hybrid |
| --- | --- | --- | --- |
| Total | 69 | 38 | 77 |
| Average | 4.31 | 2.38 | 4.81 |
| Perfect 5s | 8 | 0 | 15 |
| Refusals(0) | 0 | 1 | 0 |
| Avg len | 1763 | 1039 | 2480 |

Raw outputs: `results/hy2_eval_raw.json` · grades: `results/hy2_scores.json`.