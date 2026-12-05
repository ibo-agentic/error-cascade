"""Freeze preparation for Stage 4: takes the final pre-registration results/stage4_prereg.md (built from results/stage4_prereg_DRAFT_v0.md with the v1 amendments; the draft stays unchanged
as a record), sets its status to FROZEN and (re)writes the FROZEN-ANALYSIS section at its end: a table of SHA-256 hashes (CRLF -> LF normalised) and the machine-readable FROZEN-ANALYSIS line
that analysis/analyze_stage4.py's frozen_check() verifies (and analysis/combine_stage4.py runs first). Prints every notebook's BUILD_ID and SHA-256, the hash table and the GPU estimates.
    python tools/freeze_stage4.py            freeze (idempotent: re-running rewrites the FROZEN-ANALYSIS section; rebuild the notebooks first: python notebooks/build_stage4_notebook.py)
    python tools/freeze_stage4.py --verify   verify only (writes nothing): frozen_check() incl. the Stage 3 / contagion / Stage 1c freezes, notebooks == builder output, prints the hashes
It REFUSES to freeze while results/stage4_prereg.md contains [TBD markers or while a notebook is not exactly what the builder makes. It does not commit, tag or push anything (the owner
commits and tags `stage4-freeze-v1` BEFORE any Stage 4 generation, including the pilot)."""
import hashlib, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "notebooks"))
import analyze_stage4 as A  # noqa: E402

PREREG = ROOT / "results" / "stage4_prereg.md"
MARK = "\n---\n\n## FROZEN-ANALYSIS\n"
STATUS = "**Status: FROZEN**"


def base_text():
    """The pre-registration without a previous FROZEN-ANALYSIS section or status line."""
    d = PREREG.read_text(encoding="utf-8").replace("\r\n", "\n")
    if "[TBD" in d:
        raise SystemExit("REFUSED: results/stage4_prereg.md still contains [TBD markers (" + ", ".join(sorted({w for w in d.split() if w.startswith('[TBD')})) + ")")
    if MARK in d:
        d = d[:d.index(MARK)] + "\n"
    d = "\n".join(l for l in d.split("\n") if not l.startswith(STATUS)).rstrip("\n") + "\n"
    assert d.startswith("# Stage 4"), "unexpected title"
    return d


def build_text(frozen_at):
    body = base_text()
    body = body.replace("Project: error-cascade", STATUS + f"  (frozen {frozen_at}; final pre-registration v1: draft v0 with the amendments A1-A12 listed at its end)\n\nProject: error-cascade", 1)
    body = body.rstrip("\n") + "\n" + MARK.rstrip("\n") + "\n\nSHA-256 of each file (CRLF normalised to LF). `analysis/analyze_stage4.py` and `analysis/combine_stage4.py` run `frozen_check()` before computing anything and refuse to run if " \
        "any of these, or this file's text outside the table and the FROZEN-ANALYSIS line, differs, or if the Stage 3 / contagion / Stage 1c freeze they depend on does not verify.\n\n<!-- FROZEN-TABLE-BEGIN -->\n<!-- FROZEN-TABLE-END -->\n"
    h = A.current_hashes(ROOT, body)
    rows = "\n".join(f"| `{k}` | `{v}` |" for k, v in h.items())
    body = body.replace("<!-- FROZEN-TABLE-BEGIN -->\n<!-- FROZEN-TABLE-END -->", "<!-- FROZEN-TABLE-BEGIN -->\n| file | SHA-256 |\n|---|---|\n" + rows + "\n<!-- FROZEN-TABLE-END -->")
    line = "FROZEN-ANALYSIS: " + json.dumps({"frozen_at": frozen_at, "note": "SHA-256 (LF) of the Stage 4 analysis, combiner, builders, template, seeds and notebook builder, of the reused frozen Stage 3 / contagion / Sinha "
                                      "code and seeds, and of this prereg without the table and this line. Frozen before any Stage 4 generation.", "hashes": h})
    return body + line + "\n", h


def report(h, B):
    print("COMMON_ID:", B.COMMON_ID)
    print("notebooks:")
    for k, p in B.NOTEBOOKS.items():
        raw = p.read_bytes()
        print(f"  {p.name}\n    BUILD_ID {B.build_id(k)}\n    SHA-256 (raw bytes) {hashlib.sha256(raw).hexdigest()}\n    SHA-256 (CRLF->LF)  {hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest()}")
    print("FROZEN-ANALYSIS hashes (SHA-256, CRLF->LF); table in results/stage4_prereg.md:")
    for k, v in h.items():
        print(f"  {v}  {k}")


def check_notebooks(B):
    for k, p in B.NOTEBOOKS.items():
        if not p.exists() or json.loads(p.read_text(encoding="utf-8")) != B.NBS[k]:
            raise SystemExit(f"REFUSED: {p.name} is missing or not what notebooks/build_stage4_notebook.py makes: run python notebooks/build_stage4_notebook.py first")


def main(argv=None):
    import build_stage4_notebook as B
    verify = "--verify" in (argv if argv is not None else sys.argv[1:])
    check_notebooks(B)
    if verify:
        fz, probs = A.frozen_check()
        if probs:
            for p in probs:
                print("PROBLEM:", p)
            raise SystemExit("VERIFY FAILED: " + str(len(probs)) + " problem(s)")
        print(f"verify: frozen_check() (incl. the Stage 3, contagion and Stage 1c freezes): clean; frozen_at {fz.get('frozen_at')}; {len(B.NOTEBOOKS)} notebooks == builder output")
        report(fz["hashes"], B)
        return
    frozen_at = time.strftime("%Y-%m-%d %H:%M:%S %z")
    text, h = build_text(frozen_at)
    PREREG.write_text(text, encoding="utf-8", newline="\n")
    fz, probs = A.frozen_check()
    assert probs == [], probs
    print("wrote results/stage4_prereg.md (FROZEN-ANALYSIS section); frozen_check() (incl. the Stage 3, contagion and Stage 1c freezes): clean")
    report(h, B)
    print("\nGPU estimate (analysis/stage4_gpu_estimate.py):")
    print(subprocess.run([sys.executable, str(ROOT / "analysis" / "stage4_gpu_estimate.py")], capture_output=True, text=True, encoding="utf-8").stdout)


if __name__ == "__main__":
    main()
