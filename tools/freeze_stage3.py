"""Freeze preparation for Stage 3: writes results/stage3_prereg.md = results/stage3_prereg_DRAFT_v0.md with the status changed to FROZEN plus the FROZEN-ANALYSIS table
(SHA-256, CRLF -> LF normalised) and the machine-readable FROZEN-ANALYSIS line that analysis/analyze_stage3.py's frozen_check() verifies (and analysis/combine_stage3.py
runs first). Prints every notebook's BUILD_ID and SHA-256, the full hash table and the GPU estimates.
    python tools/freeze_stage3.py        (re-run after ANY change to a frozen file; rebuild the notebooks first: python notebooks/build_stage3_notebook.py)
It refuses to freeze if a notebook is not exactly what the builder makes. It does not commit, tag or push anything."""
import hashlib, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "notebooks"))
import analyze_stage3 as A  # noqa: E402

DRAFT = ROOT / "results" / "stage3_prereg_DRAFT_v0.md"
TITLE_OLD = "# Stage 3 — confirmatory pre-registration for the TMLR paper (DRAFT v0, NOT FROZEN)"
TITLE_NEW = "# Stage 3 — confirmatory pre-registration for the TMLR paper (FROZEN v1)"


def build_text(frozen_at):
    d = DRAFT.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert TITLE_OLD in d and "Decisions confirmed by Ibo (2026-12-02, before any Stage 3 data)" in d and "Amendments before any data (v1)" in d, "draft title / decisions block changed; update tools/freeze_stage3.py"
    body = d.replace(TITLE_OLD, TITLE_NEW)
    body = body.replace("Project: error-cascade", "**Status: FROZEN**  (frozen " + frozen_at + "; the spec below is the draft v0 text with the confirmed-decisions block, the implementation notes and the pre-data amendments (v1) of section 8)\n\nProject: error-cascade", 1)
    body = body.rstrip("\n") + "\n\n---\n\n## 9. FROZEN-ANALYSIS\n\nSHA-256 of each file (CRLF normalised to LF). `analysis/analyze_stage3.py` and `analysis/combine_stage3.py` run `frozen_check()` before computing anything and refuse to run if " \
        "any of these, or this file's text outside the table and the FROZEN-ANALYSIS line, differs, or if the Stage 1c / contagion freeze they depend on does not verify.\n\n<!-- FROZEN-TABLE-BEGIN -->\n<!-- FROZEN-TABLE-END -->\n"
    h = A.current_hashes(ROOT, body)
    rows = "\n".join(f"| `{k}` | `{v}` |" for k, v in h.items())
    body = body.replace("<!-- FROZEN-TABLE-BEGIN -->\n<!-- FROZEN-TABLE-END -->", "<!-- FROZEN-TABLE-BEGIN -->\n| file | SHA-256 |\n|---|---|\n" + rows + "\n<!-- FROZEN-TABLE-END -->")
    line = "FROZEN-ANALYSIS: " + json.dumps({"frozen_at": frozen_at, "note": "SHA-256 (LF) of the Stage 3 analysis, combiner, builders, seeds and notebook builder, of the reused frozen contagion / Sinha code, "
                                      "templates and seeds, and of this prereg without the table and this line. Frozen before any Stage 3 data.", "hashes": h})
    return body + line + "\n", h


def main():
    import build_stage3_notebook as B
    for f in B.FORBIDDEN:
        if f.exists():
            raise SystemExit(f"REFUSED: {f.name} exists: OLMo runs as part A + part B; run python notebooks/build_stage3_notebook.py (it deletes the single notebook)")
    for k, p in B.NOTEBOOKS.items():
        if not p.exists() or json.loads(p.read_text(encoding="utf-8")) != B.NBS[k]:
            raise SystemExit(f"REFUSED: {p.name} is missing or not what notebooks/build_stage3_notebook.py makes: run python notebooks/build_stage3_notebook.py first")
    frozen_at = time.strftime("%Y-%m-%d %H:%M:%S %z")
    text, h = build_text(frozen_at)
    (ROOT / "results" / "stage3_prereg.md").write_text(text, encoding="utf-8", newline="\n")
    fz, probs = A.frozen_check()
    assert probs == [], probs
    print("wrote results/stage3_prereg.md; frozen_check() (incl. the contagion and Stage 1c freezes): clean")
    print("COMMON_ID:", B.COMMON_ID)
    print("notebooks:")
    for k, p in B.NOTEBOOKS.items():
        print(f"  {p.name}\n    BUILD_ID {B.build_id(*B.RUNS[k])}\n    SHA-256 (raw bytes) {hashlib.sha256(p.read_bytes()).hexdigest()}\n    SHA-256 (CRLF->LF)  {hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()}")
    print("FROZEN-ANALYSIS hashes (SHA-256, CRLF->LF):")
    for k, v in h.items():
        print(f"  {v}  {k}")
    print("\nGPU estimate (analysis/stage3_gpu_estimate.py):")
    print(subprocess.run([sys.executable, str(ROOT / "analysis" / "stage3_gpu_estimate.py")], capture_output=True, text=True, encoding="utf-8").stdout)


if __name__ == "__main__":
    main()
