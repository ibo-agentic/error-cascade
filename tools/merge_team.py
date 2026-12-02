"""README A11.5: merge the team's full-run output folders, then run the pre-registered analysis on the merged data only.
    python tools/merge_team.py FOLDER_A FOLDER_B FOLDER_C --dest runs/full_merged
Each FOLDER is an unzipped error-cascade-out from one member. Refuses (exit code 2, every problem listed) on: checksum
mismatches, different notebook build IDs / headroom_decision.json / vLLM versions / GPU types, a model run twice or missing,
files of a model the folder did not run, engine settings other than A11.1 or mixed engine signatures within a model,
incomplete conditions, foreign deltas outside the fixed pool. Then runs analyze.py DEST --results DEST/results."""
import argparse, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ec.merge import MergeError, merge  # noqa: E402
from ec.pilot import is_pilot_folder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+"); ap.add_argument("--dest", required=True)
    ap.add_argument("--no-analysis", action="store_true")
    a = ap.parse_args()
    pilots = [f for f in a.folders if is_pilot_folder(f)]
    if pilots:                                       # Stage 2 pilot output is throw-away: never part of confirmatory data
        print("MERGE REFUSED:\nPILOT output (results/pilot, Stage 2 pilot) is never merged into confirmatory results: " + ", ".join(pilots))
        sys.exit(2)
    try:
        M = merge([Path(f) for f in a.folders], Path(a.dest))
    except MergeError as e:
        print("MERGE REFUSED:\n" + str(e))
        sys.exit(2)
    print(f"merged {len(a.folders)} folders -> {a.dest}: models {M['models']}, build {M['build_id'][:16]}, "
          f"decision {M['decision_sha256'][:16]}, vLLM {M['vllm_version']}, GPU {M['gpu']}, {len(M['files'])} data files")
    for s in M["sources"]:
        if s["failures"]:
            print(f"note: {s['folder']} recorded failures that were resumed with identical engine settings: {s['failures']}")
    if not a.no_analysis:
        r = subprocess.run([sys.executable, str(ROOT / "analyze.py"), a.dest, "--results", str(Path(a.dest) / "results")])
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
