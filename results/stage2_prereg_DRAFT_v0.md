# Stage 2 — Confirmatory pre-registration (DRAFT v0, NOT FROZEN)

Project: "Self-conditioning is copying" · Folder: `c:\projects\error-cascade`
Status: draft. Slots marked **[TBD-E]** get filled from the exploratory Stage 1c re-analysis (E1–E5). Slots marked **[TBD-P]** get filled from pilot runs on seeds that are thrown away. After that, the file is frozen with SHA-256 hashes, together with the analysis code. No confirmatory data is collected before the freeze.

---

## Decisions confirmed by Ibo (2026-12-02, before any Stage 2 data)

- **Primary copy-proof test:** two-register Task B (also serves as the second task). The `???` mask is secondary only (A6).
- **Natural-error test:** confirmatory, run as the KEEP vs HEAL fork design (§5). The observational hazard model is secondary.
- **Fourth model:** Llama-3.1-8B-Instruct if a team member accepts the license on their own HF account. Otherwise an ungated OLMo or Granite instruct model that passes the headroom rule.
- **Kernel model test:** held-out corruption patterns (§7), not a held-out p.
- **Decoding:** greedy with paired prompts is primary for Task B and the forks. T = 0.7 is the secondary check.
- **Headroom band:** clean G1 accuracy between 25% and 90% at the target turn. This replaces the Stage 1 rule (clean error ≤ 40%), which would have excluded Qwen3-8B, the model that reproduced Sinha.

## 0. Freeze record (fill at freeze time)

| Item | Path | SHA-256 |
|---|---|---|
| This file | `results/stage2_prereg.md` | |
| Analysis code | `analysis/stage2_*.py` | |
| Classifier rules | `analysis/stage2_classify.py` | |
| Kernel model code | `analysis/stage2_kernel.py` | |
| Sinha code pin | commit d95e009 + blob IDs | |
| Seed lists | `data/stage2_seeds.json` | |

Confirmatory seeds must not overlap with Stage 1, Stage 1c or any pilot seeds. The analysis code checks this.

---

## 1. The claim in plain words

Sinha et al. (ICLR 2026) found that models make more mistakes when their history contains errors, and they read this as general degradation. **Our claim:** the extra mistakes come from the model *building its answer from a corrupted number it can see* (copying or anchoring). Merely having seen errors does not make the model worse.

The two hypotheses make different predictions:

| Test | Copying predicts | General degradation predicts |
|---|---|---|
| Last K totals clean, older ones corrupted | ~no drop (once K exceeds the kernel width) | drop that grows with the number of visible errors |
| Two registers, only A corrupted | register B unaffected | B also drops |
| Persistent (consistent) errors | ~no drop | drop |
| Natural error kept vs healed (fork) | same error rate afterwards | higher error rate when kept |
| Kernel model on held-out patterns | copy model wins | degradation model wins |

---

## 2. Models

**Main set (3):**
- Qwen3-8B (fp16, thinking off): the replication model
- Qwen2.5-7B-Instruct (fp16)
- One non-Qwen model:
  - Llama-3.1-8B-Instruct if a team member accepts the license. Their HF token goes in Kaggle Secrets on their own account, and only they run this model.
  - Otherwise an ungated option (OLMo or Granite, latest instruct version), chosen by the pilot rule below.

**Scale check:** Qwen3-32B-AWQ (vLLM, TP=2, `disable_custom_all_reduce=True`, `enforce_eager=True`).

**Headroom rule (pilot, on throw-away seeds):** clean (p = 0) G1 accuracy at the target turn must be between 25% and 90%, so there is room both to drop and to rise. A model outside this band at turn 100 may use the largest target turn in {50, 75, 100} that satisfies the band. This turn is fixed per model before freezing. **[TBD-P]**

**Thinking-off check:** 0 think tags in all outputs. Any output that contains one counts as a protocol failure and is reported.

"Most models" = at least 2 of the 3 main models.

---

## 3. Task A — Sinha's running sum (their code, imported, not copied)

Format, dictionary, K = 1, `fill_history` and the grading follow Stage 1c. T = 0.7, top-p = 0.8 (Sinha's settings). Target turn T (default 100; see the headroom rule).

**Notation.** True totals y_t. Shown totals s_t. Noise e_t = s_t − y_t. The value added at turn t is v_t.
- G1 target: g = s_{T−1} + v_T.
- G2 target: y_T.
- Corruption indicator: e_t ≠ 0, using the *realized* noise. Zero draws count as clean.

**Conditions (n per cell: [TBD-E], see §9):**

| ID | Condition | Corrupted turns | Role |
|---|---|---|---|
| A0 | Clean | none | baseline |
| A1 | Transient (Sinha) p ∈ {0.25, 0.5, 1.0} | i.i.d. per turn, ±10 transient | replication |
| A2 | Persistent p ∈ {0.5, 1.0} | i.i.d., each error shifts all later totals | consistent-history control |
| A3 | Clean window K ∈ {1, 2, 5, 10}, p = 1 | turns ≤ T−1−K | **primary copy test** |
| A4 | Single corruption at distance d ∈ {1, 2, 3, 5, 10, 20} | only turn T−d | measures the kernel directly |
| A5 | Block | contiguous block T−40 … T−21, p = 1 | held-out pattern |
| A6 | Mask (secondary) | corrupted totals shown as `???`, p = 0.5, turn T−1 always clean | secondary copy-proof check |

**Length control:** all conditions use the same history length and token count, within ±1% on average. The analysis checks this.

---

## 4. Task B — two-register running sum (new; second task + copy-proof test)

**Spec:**
- Same 100-word dictionary format. Each word maps to a pair (a, b), with both values in [−99, 99] and drawn independently. The pairs are fixed per dictionary seed.
- Each turn the model outputs `<A>total_A</A><B>total_B</B>`. The prompt template is a minimal edit of Sinha's, frozen in `data/stage2_taskB_template.txt`.
- Grading is per register: G1_A and G2_A, G1_B and G2_B.
- **Target turn:** the largest T_B ∈ {30, 50, 75, 100} where clean per-register G1 accuracy is ≥ 50% for that model, set by pilot. **[TBD-P]**

**Conditions:**

| ID | Condition | Role |
|---|---|---|
| B0 | Clean | baseline |
| B1-A | Only A corrupted, transient p = 1 | measure B |
| B1-B | Only B corrupted, transient p = 1 | measure A (counterbalances the print order) |
| B2 | Both corrupted, p = 1 | replication within Task B |

**Primary outcome:** accuracy of the *clean* register, averaged over B1-A (B measured) and B1-B (A measured), versus the same register in B0.

**Manipulation check:** the corrupted register's G1 drop must be ≥ 10 pp. If it isn't, Task B is uninformative for that model, which is reported and not claimed.

**Leak check (secondary):** how often the clean-register answer moves toward the other register's corrupted value. Reported.

**Decoding:**
- **Primary: greedy, with paired prompts.** B0 and B1 share the dictionary, the keys and the clean register's history. The only difference is the corrupted register, so any change in the clean register is caused by the corruption.
- **Secondary:** T = 0.7 on half the n, for comparability with Sinha.

---

## 5. Natural errors — fork experiment (confirmatory)

**Why forks:** comparing error rates before and after a natural error is confounded. Errors happen on harder turns and in harder samples. Forking removes this, because both branches share the same sample, the same turns and the same future keys.

**Procedure (per model, greedy primary):**
1. Run Task A freely from turn 1, with the model's own answers fed back as history (Sinha's free-run setting). Stop at the first natural G1 error at turn t\*. Runs with no error by turn 100 are kept out of the fork analysis but reported.
2. Fork at t\*:
   - **KEEP:** the history keeps the model's own wrong total (the natural, persistent error).
   - **HEAL:** the wrong total is replaced by the correct one.
3. Continue both branches for H = 10 turns with identical future keys, greedy decoding and turn-wise G1 grading.
4. **Outcome:** mean per-turn G1 error rate over turns t\*+1 … t\*+H, compared KEEP − HEAL with paired bootstrap CIs.
5. **Number of runs:** free runs continue until N_fork = [TBD-E] first errors are collected, capped at [TBD-P] runs per model.

**Secondary (descriptive, not a pass bar):** an observational discrete-time hazard model of the first vs. the second error. It includes turn fixed effects, step-difficulty covariates (|v_t|, sign change of the total, magnitude of the total) and sample random effects.

---

## 6. Answer classification (rules fixed after E4, before confirmatory data)

For the target answer a, define the **source candidates**:
- **build-from-d:** r_d = s_{T−d} + Σ_{j=T−d+1}^{T} v_j for d = 1 … D_max (D_max = 20). Note that r_1 = g (follow), and r_d = y_T whenever e_{T−d} = 0 (repair = building from a clean total).
- **stale-d:** a = s_{T−d} (no addition).
- **other:** anything else.

When several candidates give the same value, the answer is marked as a *tie*. The likelihood in §7 sums over all matching sources, so ties need no arbitrary choice.

**Placebo baseline (required):** the same rules are applied to p = 0 answers using phantom noise drawn from the same distribution (1,000 draws). Any "copy" rate is reported net of this chance rate.

Final category list and D_max: **[TBD-E]** (from E4).

---

## 7. The math: source-kernel model vs degradation model

**M_copy (source kernel).** The model picks a source σ ∈ {build-from-d, stale-d} with probabilities π(σ). It then computes the source's value, succeeding with probability c (one c per model, *not* depending on how many errors are visible):

P(a) = Σ_σ π(σ) · [ c · 1{a = value(σ)} + (1 − c) · h(a − value(σ)) ]

Here h is the "other error" distribution, estimated from p = 0 answers (empirical, add-one smoothed over the integer offset range [TBD-E]). π(build-from-d) is parametrized as a decaying kernel w(d) = w₁ · exp(−λ(d−1)) for d ≥ 2 plus a free w(1). Stale weights get the same form with their own parameters.

**M_deg (general degradation).** The model always builds from d = 1 (π(build-from-1) = 1), and its success probability falls with the number of visible corrupted turns m:

c(m) = logistic(γ₀ − γ₁ · m)

**M_full (nested).** M_copy with c(m) in place of c. It is used to estimate how much degradation remains once copying is accounted for.

**Proposition 1 (to prove in the paper).**
- Under M_copy, accuracy among samples whose last K totals are clean (K beyond the kernel's effective width) does not depend on the corruption outside the window.
- Under M_deg, it falls with m.
- Aggregate accuracy curves over i.i.d. p mix the two through the composition of the window, so they separate the models only weakly. This is why the primary tests condition on windows and patterns.

**Prediction for persistent errors:** M_copy predicts a G1 drop of Σ_{d>1} π(d) · P(a shift occurred between T−d and T−1). This is near 0 if the kernel is concentrated at d = 1, matching Stage 1. It is a held-out prediction.

**Fit / held-out split (frozen):**
- **Fit on:** A0, A1 p ∈ {0.5, 1.0}, A4 d ∈ {1, 5}.
- **Predict (held out):** A1 p = 0.25, A2 (persistent), A3 (all K), A4 d ∈ {2, 3, 10, 20}, A5 (block).

**Metrics:**
- Mean per-sample held-out log-likelihood: M_copy − M_deg, with a paired bootstrap CI over samples.
- Calibration of the predicted G1 and G2 accuracy per held-out pattern (absolute error, reported).

Both models have the same number of free parameters, or the difference is reported with AIC as a side note. **[TBD-E: final parameter count]**

---

## 8. Hypotheses, pass bars, stop rules

| ID | Hypothesis | Pass bar |
|---|---|---|
| H1 | Sinha's drop replicates | A1 p = 1 vs A0: G1 drop ≥ 10 pp, 95% CI > 0, in most models |
| H2 | **Clean window removes the drop** (primary) | A3 K = 10 vs A0: TOST equivalence within ±δ, in most models |
| H3 | **Clean register is unaffected** (primary) | Task B clean-register accuracy vs B0: TOST within ±δ, in most models where the manipulation check passes |
| H4 | Persistent errors cause no drop | A2 p = 1 vs A0: TOST within ±δ, in most models |
| H5 | Natural errors don't raise later error rates | Fork KEEP − HEAL: TOST within ±δ_fork, in most models |
| H6 | Copy kernel beats degradation on held-out patterns | Held-out log-lik difference CI > 0 in most models, AND in M_full, γ₁ per 10 visible errors within ±δ_γ (TOST) |
| H7 | Scale | H1 + H2 + H3 pass bars hold for Qwen3-32B-AWQ (reported as pass/fail) |

Margins: δ = 5 pp; δ_fork = **[TBD-E]** (per-turn rate scale); δ_γ = **[TBD-E]**. TOST uses 90% CIs (α = 0.05 per side). All CIs are paired bootstraps, 10,000 resamples, with a frozen seed.

**Secondary (reported either way, no pass bar):**
- Copy share vs corruption density (H8)
- Task B leak rate
- Mask condition A6
- Observational hazard model
- Thinking check (§10)
- Sampling (T = 0.7) versions of H3 and H5

**Stop rules:**
- **H1 fails in most models:** nothing to explain. Write a replication note and stop.
- **H2 and H3 both fail:** the pure copying claim is dead. Switch to the "copying + measured degradation" framing using M_full estimates. That is a smaller paper.
- **H5 fails:** drop the "Sinha's method overstates it" headline. The rest stands.
- **H6 fails but H2/H3 pass:** keep the causal claims and report the kernel model as descriptive only.

No new conditions, models or metrics are added to the confirmatory claims after data is seen. Anything added later is labeled exploratory.

---

## 9. Sample size (power)

Rough calculation, to be updated with the E1 variances **[TBD-E]**:
- With a baseline accuracy of about 0.4, an unpaired TOST at ±5 pp needs **about 1,650 samples per cell** for 80% power when the true effect is 0. At n = 400 unpaired, TOST fails even when the true effect is zero.
- Paired designs cut this by a factor of (1 − ρ), where ρ is the within-pair correlation:
  - Task B and the forks use greedy paired prompts, where ρ should be high. Analyze them with paired differences (McNemar for binary outcomes).
  - For Task A, conditions share seeds (same dictionary and keys), so ρ comes from E1. n per cell is set so the 90% CI half-width ≤ δ/1.5 under the estimated ρ.

Final n per cell: **[TBD-E]**. GPU-hours are estimated from Stage 1c throughput logs before freezing.

---

## 10. Thinking check (secondary)

- Qwen3-8B with thinking on, A1 p ∈ {0, 1}, n = 200 each.
- Two history variants:
  - **Kept:** past reasoning stays in the history.
  - **Stripped:** only the answers are kept.
- Report the G1 drop and the source-kernel π for each.
- **Question:** does thinking remove copying (π concentrated on repair), or something else?

---

## 11. Exclusions and reporting

- **Zero-noise draws:** treated as clean via the realized indicator. Never dropped from the denominators.
- **Parse failures:** count as errors. Reported separately for each condition.
- **Model-level exclusion:** only by the headroom rule or the thinking-off check, decided before confirmatory data.
- **Every table** reports the "other" error rate across conditions, which is the key signature.
- **Deviations from this plan:** logged in an amendments section with date and reason, before the affected data is analyzed.
