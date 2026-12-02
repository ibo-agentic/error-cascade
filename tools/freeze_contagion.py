"""Freeze preparation for the contagion test: writes results/contagion_prereg.md = results/contagion_prereg_DRAFT_v0.md with the status changed to
FROZEN plus the FROZEN-ANALYSIS table (SHA-256, CRLF -> LF normalised) and the machine-readable FROZEN-ANALYSIS line that
analysis/analyze_contagion.py's frozen_check() verifies. Prints the BUILD_ID, the notebook SHA-256 and the full hash table.
    python tools/freeze_contagion.py            (re-run after ANY change to a frozen file; rebuild the notebook first)
It does not commit or push anything."""
import hashlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "notebooks"))
import analyze_contagion as A  # noqa: E402

DRAFT = ROOT / "results" / "contagion_prereg_DRAFT_v0.md"
TITLE_OLD = "# Contagion test — pre-registration (DRAFT v1, NOT FROZEN)"
TITLE_NEW = "# Contagion test — pre-registration (FROZEN v1)"


def build_text(frozen_at):
    d = DRAFT.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert TITLE_OLD in d, "draft title changed; update tools/freeze_contagion.py"
    body = d.replace(TITLE_OLD, TITLE_NEW)
    body = body.replace("Project: error-cascade", "**Status: FROZEN**  (frozen " + frozen_at + "; the spec below is the draft v1 text: draft v0 plus the amendments listed in the last section)\n\nProject: error-cascade", 1)
    body = body.rstrip("\n") + "\n\n---\n\n## 7. FROZEN-ANALYSIS\n\nSHA-256 of each file (CRLF normalised to LF). `analysis/analyze_contagion.py` runs `frozen_check()` before computing anything and refuses to run if " \
        "any of these, or this file's text outside the table and the FROZEN-ANALYSIS line, differs.\n\n<!-- FROZEN-TABLE-BEGIN -->\n<!-- FROZEN-TABLE-END -->\n"
    h = A.current_hashes(ROOT, body)
    rows = "\n".join(f"| `{k}` | `{v}` |" for k, v in h.items())
    table = "| file | SHA-256 |\n|---|---|\n" + rows
    body = body.replace("<!-- FROZEN-TABLE-BEGIN -->\n<!-- FROZEN-TABLE-END -->", "<!-- FROZEN-TABLE-BEGIN -->\n" + table + "\n<!-- FROZEN-TABLE-END -->")
    line = "FROZEN-ANALYSIS: " + json.dumps({"frozen_at": frozen_at, "note": "SHA-256 (LF) of the analysis, builder, templates, seeds and notebook builder, and of this prereg without the table and this line. Frozen before any contagion data.", "hashes": h})
    return body + line + "\n", h


def main():
    frozen_at = time.strftime("%Y-%m-%d %H:%M:%S %z")
    text, h = build_text(frozen_at)
    (ROOT / "results" / "contagion_prereg.md").write_text(text, encoding="utf-8", newline="\n")
    fz, probs = A.frozen_check()
    assert probs == [], probs
    import build_contagion_notebook as B
    nbp = ROOT / "notebooks" / "contagion.ipynb"
    print("wrote results/contagion_prereg.md; frozen_check(): clean")
    print("BUILD_ID:", B.BUILD_ID)
    print("notebooks/contagion.ipynb SHA-256 (raw bytes):", hashlib.sha256(nbp.read_bytes()).hexdigest())
    print("notebooks/contagion.ipynb SHA-256 (CRLF->LF):", hashlib.sha256(nbp.read_bytes().replace(b"\r\n", b"\n")).hexdigest())
    print("FROZEN-ANALYSIS hashes:")
    for k, v in h.items():
        print(f"  {v}  {k}")


if __name__ == "__main__":
    main()
