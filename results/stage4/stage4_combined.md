Stage 4 combined claims (pre-registration section 6)

T0: PER-MODEL  [Self-conditioning exists on the grid walk (gate): W0 - W1] (passes in 2 of 3 informative models; fails in ['qwen3_8b'])
T1: GENERAL  [Clean recent positions do not remove the drop: W0 - W3] (passes in all 2 models where it was testable and informative (non-Qwen among them: ['llama31_8b']))
T1b: PER-MODEL  [...and barely reduce it (secondary): W3 - W1 within +-5 pp] (passes in 0 of 2 informative models; fails in ['llama31_8b', 'qwen25_7b'])
T2: GENERAL  [Far contagion is null, with a marker: FM0 - FM1 within +-5 pp] (passes in all 3 models where it was testable and informative (non-Qwen among them: ['llama31_8b']))
T3: GENERAL  [Far contagion is null, without a marker: FU0 - FU1 within +-5 pp] (passes in all 3 models where it was testable and informative (non-Qwen among them: ['llama31_8b']))


Per-model results:

qwen3_8b (qwen3), K = 2, L = 100, R = 40: T0 gate FAILED; baseline G1 %: W0 55.2, FM0 45.0, FU0 45.5
  T0: FAIL  +7.8 pp [+2.8, +12.8]
  T1: UNINFORMATIVE (T0 gate failed: reported, no claim)  +5.2 pp [+1.5, +9.2]
  T1b: UNINFORMATIVE (T0 gate failed: reported, no claim)  +2.5 pp [-1.2, +6.2]
  T2: PASS  -0.7 pp [-1.8, +0.5]
  T3: PASS  -0.8 pp [-2.0, +0.3]
  marker interaction (FU0 - FU1) - (FM0 - FM1): -0.2 pp [-2.0, +1.7]; FU0 - FM0: +0.5 pp [-1.3, +2.3]
  W1 copy fingerprint: 3.8% of 210 errors vs offset-matched null 3.6% (excess +0.2 pp)
llama31_8b (llama), K = 2, L = 100, R = 40: T0 gate passed; baseline G1 %: W0 48.2, FM0 41.2, FU0 41.2
  T0: PASS  +15.0 pp [+10.2, +19.8]
  T1: PASS  +9.5 pp [+6.2, +13.0]
  T1b: FAIL  +5.5 pp [+2.0, +9.0]
  T2: PASS  +0.5 pp [+0.0, +1.2]
  T3: PASS  -0.5 pp [-1.2, +0.2]
  marker interaction (FU0 - FU1) - (FM0 - FM1): -1.0 pp [-2.0, +0.0]; FU0 - FM0: +0.0 pp [-1.2, +1.2]
  W1 copy fingerprint: 4.1% of 267 errors vs offset-matched null 3.4% (excess +0.7 pp)
qwen25_7b (qwen25), K = 2, L = 100, R = 40: T0 gate passed; baseline G1 %: W0 44.8, FM0 30.3, FU0 28.2
  T0: PASS  +11.8 pp [+7.0, +16.5]
  T1: PASS  +5.5 pp [+2.0, +9.2]
  T1b: FAIL  +6.2 pp [+2.8, +9.8]
  T2: PASS  -0.7 pp [-1.7, +0.3]
  T3: PASS  -0.3 pp [-1.3, +0.7]
  marker interaction (FU0 - FU1) - (FM0 - FM1): +0.3 pp [-1.2, +1.8]; FU0 - FM0: -2.2 pp [-3.7, -0.7]
  W1 copy fingerprint: 3.7% of 268 errors vs offset-matched null 3.1% (excess +0.6 pp)
