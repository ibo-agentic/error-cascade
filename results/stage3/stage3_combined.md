Stage 3 combined claims (pre-registration section 6)

S0: PER-MODEL  [Sinha's effect exists (gate): A0 - A1] (passes in 1 of 3 testable models; fails in ['qwen3_8b', 'llama31_8b'])
S1: PER-MODEL  [Clean recent totals do not remove the drop: A0 - A3] (testable and passing in only one model (qwen25_7b): not general)
S1b: PER-MODEL  [...and barely reduce it (secondary): A3 - A1 within +-5 pp] (passes in 0 of 1 testable models; fails in ['qwen25_7b'])
S2: PER-MODEL  [The drop exists for never-seen target keys: A0u - A1u] (testable and passing in only one model (qwen25_7b): not general)
S3: GENERAL  [Far contagion is null: F0 - F1 within +-5 pp] (passes in all 3 models where it was testable)
S4: PER-MODEL  [Correct own history works as a cache: Nin0 - Nout0] (passes in 2 of 3 testable models; fails in ['llama31_8b'])
S5: GENERAL  [Wrong history removes the cache: Nin0 - Nin1] (passes in all 3 models where it was testable)
S6: PER-MODEL  [...with no effect when there is no cache: Nout0 - Nout1 within +-5 pp] (passes in 2 of 3 testable models; fails in ['qwen3_8b'])

S0 FAILS IN EVERY NON-QWEN MODEL: the paper says the self-conditioning effect itself is Qwen-specific in our setup (a finding to report, not hide).

Per-model results:

qwen3_8b (qwen3), L = 100, R = 20: S0 gate FAILED
  S0: FAIL  +9.2 pp [+4.5, +14.0]
  S1: UNINFORMATIVE (S0 gate failed: reported, no claim)  +6.8 pp [+3.0, +10.5]
  S1b: UNINFORMATIVE (S0 gate failed: reported, no claim)  +2.5 pp [-0.8, +5.8]
  S2: UNINFORMATIVE (S0 gate failed: reported, no claim)  +10.0 pp [+5.2, +14.8]
  S3: PASS  -1.3 pp [-3.2, +0.3]
  S4: PASS  +25.5 pp [+18.8, +32.2]
  S5: PASS  +36.5 pp [+31.5, +41.5]
  S6: FAIL  -11.2 pp [-15.0, -7.5]
  Nin copy fingerprint: Nin1 15.8% (offset-null excess +12.6 pp); Nin0 baseline 0.5%; share of the drop 42%
  A2 dose (A0 - A2): +6.8 pp [+2.8, +10.8]
llama31_8b (llama), L = 50 MARGINAL, R = 40 MARGINAL: S0 gate FAILED
  S0: FAIL  +3.0 pp [+0.2, +6.0]
  S1: UNINFORMATIVE (S0 gate failed: reported, no claim)  +0.8 pp [-2.0, +3.2]
  S1b: UNINFORMATIVE (S0 gate failed: reported, no claim)  +2.2 pp [+0.0, +4.5]
  S2: UNINFORMATIVE (S0 gate failed: reported, no claim)  +3.2 pp [+0.0, +6.5]
  S3: PASS  +0.3 pp [-0.5, +1.3]
  S4: FAIL  +8.5 pp [+4.5, +12.8]
  S5: PASS  +11.0 pp [+7.8, +14.2]
  S6: PASS  +1.0 pp [-0.5, +2.5]
  Nin copy fingerprint: Nin1 2.8% (offset-null excess +0.8 pp); Nin0 baseline 1.2%; share of the drop 14%
  A2 dose (A0 - A2): +3.5 pp [+0.8, +6.2]
qwen25_7b (qwen25), L = 100, R = 20: S0 gate passed
  S0: PASS  +18.0 pp [+13.0, +23.0]
  S1: PASS  +15.2 pp [+11.2, +19.5]
  S1b: FAIL  +2.8 pp [-1.0, +6.2]
  S2: PASS  +14.5 pp [+10.0, +19.2]
  S3: PASS  -2.5 pp [-4.0, -1.0]
  S4: PASS  +23.2 pp [+16.8, +29.8]
  S5: PASS  +50.0 pp [+44.7, +55.0]
  S6: PASS  +1.5 pp [-1.2, +4.2]
  Nin copy fingerprint: Nin1 33.2% (offset-null excess +29.3 pp); Nin0 baseline 1.2%; share of the drop 64%
  A2 dose (A0 - A2): +13.2 pp [+8.8, +17.8]
