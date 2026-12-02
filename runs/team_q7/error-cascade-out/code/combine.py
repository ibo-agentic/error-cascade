"""Combine checksum-verified inject_*.jsonl files into injection.parquet (README D8).
Usage: python -m ec.combine OUT_DIR PARQUET_PATH"""
import hashlib, json, sys
from pathlib import Path

import pandas as pd

COLS = ["model", "variant", "condition", "kind", "k", "where", "pad_turns", "greedy", "temperature", "sample", "positions",
        "deltas", "own_prev", "true_prev", "probe_key", "probe_value", "prompt_tokens", "extra_tokens_vs_clean", "raw",
        "n_out_tokens", "finish", "parsed", "status", "category", "new_error", "new_error_strict", "engine"]


def verified_records(out_dir):
    recs = []
    files = sorted(Path(out_dir).glob("inject_*.jsonl"))
    for p in files:
        side = Path(str(p) + ".sha256")
        if not side.exists() or side.read_text().split()[0] != hashlib.sha256(p.read_bytes()).hexdigest():
            raise SystemExit(f"checksum mismatch or missing sidecar: {p}")
        recs += [json.loads(l) for l in open(p, encoding="utf-8")]
    return recs, files


def combine(out_dir, parquet):
    recs, files = verified_records(out_dir)
    for r in recs:                         # README A11.1: engine signature as canonical JSON text (None if not recorded)
        r["engine"] = json.dumps(r["engine"], sort_keys=True) if r.get("engine") is not None else None
    df = pd.DataFrame(recs, columns=COLS)
    df["parsed"] = df["parsed"].astype("Int64")
    df = df.sort_values(["model", "variant", "condition", "sample"], kind="stable").reset_index(drop=True)
    Path(parquet).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet, index=False)
    Path(str(parquet) + ".sha256").write_text(hashlib.sha256(Path(parquet).read_bytes()).hexdigest() + "\n")
    return df, files


if __name__ == "__main__":
    df, files = combine(sys.argv[1], sys.argv[2])
    print(f"{len(files)} files, {len(df)} rows -> {sys.argv[2]}")
