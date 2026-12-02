# Stage 4 commitment note (written 2026-12-02, while the Stage 3 runs are in progress and BEFORE any Stage 3 result has been seen)

**Purpose:** to record, with a timestamped commit, that a second-task experiment is planned **whatever Stage 3 shows**. It answers two known weak points of the paper, and does not depend on Stage 3 results:

1. **Single task:** every result so far uses Sinha's running-sum task.
2. **Task marker:** the far-contagion null was measured with an explicit "New task:" boundary.

**Planned (to be fully pre-registered and frozen before any Stage 4 data):**
- **Task:** a different long-horizon state-tracking task with no dictionary lookup. Current candidate is a **grid walk**: each turn gives a move ("move 3 east"), and the model reports its position (x, y).
- **Tests carried over:**
  - Sinha-style transient corruption (does the effect exist on this task?)
  - last-5-states-clean (is it density, not the last state?)
  - far contagion **with** and **without** an explicit task marker
- **Models:** 2–3, including a non-Qwen family. Greedy decoding with paired seeds, the same protocol as Stage 3.
- **Not carried over:** the "cache" claims, which are specific to lookups. They remain running-sum results.

**Commitment:** Stage 4 runs regardless of Stage 3's outcome. Its full pre-registration will be written and frozen (commit + tag `stage4-freeze-v1`) before any Stage 4 generation. The paper will report Stage 4 results, whatever they are.
