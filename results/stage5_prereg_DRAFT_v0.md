# Stage 5 — scale check (14B): pre-registration (DRAFT v0, NOT FROZEN)

Project: error-cascade. Owner: Ibo. Drafted 2026-12-06, after Stage 4 results and before any Stage 5 data.
**Kill rule:** if Stage 5 is not frozen and tagged by **2026-12-10 23:59 IST**, it is dropped. The ACL short paper goes ahead without it, and the drop is noted.

## 1. Why
Reviewers will say "only 7–8B models" and "small models just ignore context". Stage 5 tests the paper's central pairing at a larger scale: within-task harm AND no cross-task spread without a marker, in the same model and the same run. It is a separate scale check. It is NOT merged into Stage 4's claim counting.

## 2. Model
- **Qwen/Qwen2.5-14B-Instruct-AWQ** (official 4-bit AWQ, ungated). Pin the revision hash.
- **Why this model:** it is the 14B sibling of Qwen2.5-7B, which showed a clear within-task effect, so this is a clean scale comparison within one family. AWQ is needed to fit two T4s.
- **Caveat stated in advance:** 4-bit weights are a different setting from the fp16 7–8B runs. The paper will say so.
- **No replacement model.** If the pilot finds no qualifying setting, Stage 5 is reported as "not testable" and stops.

## 3. Task, arms, settings
- Same grid-walk task, template, parse rule (A7), corruption (±1…5, transient) and pilot procedure as frozen Stage 4, including the A5 ceiling fallbacks, pilot n = 100 per setting, the A12 overflow and resume rules, and K for the F arms taken from the W pilot.
- **Arms:**
  - W0 (clean) and W1 (transient corruption on every turn), n = 400 each.
  - FU0 / FU1: 80 word-reversal turns (correct / near-miss wrong), then the grid, with **no marker**, n = 600 each.
  - The system prompt describes both tasks, as in Stage 4.
- **Seeds:** main block 817,000,000–817,999,999; pilot block 818,000,000–818,099,999. Disjoint from all earlier blocks, checked in code.
- Greedy decoding, vLLM 0.26.0, T4 ×2, the same engine settings as Stage 4. Zero think tags is a protocol check.

## 4. Hypotheses and pass bars
These use the same statistics as Stage 4: paired bootstrap 95% CIs (10,000 resamples, frozen seed), exact McNemar tests, and TOST with 90% CIs.

| ID | Claim | Pass bar |
|---|---|---|
| **U0** | Within-task harm exists at 14B (gate) | W0 − W1 ≥ 10 pp, CI lower > 0 |
| **U1** | No cross-task spread without a marker at 14B (primary) | FU0 − FU1 within ±5 pp (TOST) |

**Reported only (no pass bar):** FU0 − FU1 point estimate and 95% CI; the A9 five-category G1-error breakdown for W0 and W1; the copy fingerprint with its null; parse failures; token counts.

## 5. How results become paper claims
- **Floor rule:** if the baseline arm (W0 or FU0) is below 25%, that claim is uninformative.
- **U1 counts whatever U0's result is.** The pairing statement ("harm within, none across, same model and run") is made only if BOTH pass.
- **If U1 passes:** "the cross-task null also holds for a 14B model (4-bit)."
- **If U1 fails:** the paper says the far null was not confirmed at 14B. This is a finding, not something to hide, and the scope of the main claim is narrowed to 7–8B.
- **If U0 fails:** report "within-task harm below our bar at 14B", with the CI.
- No new models, arms or metrics after data. Anything extra is labelled exploratory.

## 6. Sanity gate, freeze, reporting
- **Sanity gate:** if parse failures exceed 20% in any arm, stop and write an amendment.
- **Freeze:** builders, notebook, template, seeds, analysis and this file are frozen with SHA-256 (CRLF→LF normalised), committed, tagged `stage5-freeze-v1` and pushed BEFORE any generation, including the pilot.
- **Reporting:** results go in the paper (appendix plus one main-text sentence) whatever they are.
