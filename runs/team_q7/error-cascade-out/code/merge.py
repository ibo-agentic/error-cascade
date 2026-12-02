"""README A11.5: merge the team members' full-run output folders into ONE dataset, refusing any mismatch; and verify a merged
folder before analysis. Pure Python (no model). CLI: tools/merge_team.py."""
import hashlib, json, re, shutil
from pathlib import Path

from ec import histories as H
from ec.gpu import MODELS, N_INJECT, engine_kwargs

MANIFEST = "merge_manifest.json"
RUN_MANIFEST = "run_manifest.json"
FOREIGN_POOLS = Path(__file__).resolve().parents[1] / "data" / "foreign_pools_a11.json"
DATA_GLOBS = ("inject_*.jsonl", "freerun_*.jsonl", "pool_*.json", "engine_*.json", "meta_*.json")


class MergeError(Exception):
    pass


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _write_json(p, obj):
    Path(p).write_text(json.dumps(obj, indent=1, sort_keys=True), encoding="utf-8")
    Path(str(p) + ".sha256").write_text(sha(p) + "\n")


def _ok(p):
    s = Path(str(p) + ".sha256")
    return Path(p).exists() and s.exists() and s.read_text().split()[0] == sha(p)


def model_of(name):
    """Model tag of a data file name (inject_<m>_<cond>.jsonl, freerun_<m>.jsonl, pool_<m>.json, engine_<m>.json, meta_<m>.json)."""
    stem = name.split(".")[0]
    kind, rest = stem.split("_", 1)
    if kind == "inject":
        return next((m for m in sorted(MODELS, key=len, reverse=True) if rest.startswith(m + "_")), None)
    return rest if rest in MODELS else None


def required_engine(tag):
    return {"backend": "vllm", "engine_kwargs": engine_kwargs(MODELS[tag][2]), "tensor_parallel_size": MODELS[tag][2], "dtype": "float16"}


def write_merge_manifest(dest, info):
    """Write merge_manifest.json (+ sidecar) listing the SHA-256 of every data file now in dest. info: models, decision_sha256,
    build_id, sources, complete, ... (merge() fills it; the synthetic analysis tests stamp their folders with it)."""
    dest = Path(dest)
    files = {p.name: sha(p) for g in DATA_GLOBS for p in sorted(dest.glob(g))}
    _write_json(dest / MANIFEST, {**info, "files": files})


def verify_merged(out):
    """Called by analyze.py: the folder must be a COMPLETE merge whose data files are exactly the ones the manifest lists."""
    out = Path(out)
    m = out / MANIFEST
    if not m.exists():
        raise MergeError(f"{MANIFEST} missing: the analysis runs only on merged complete data (tools/merge_team.py, README A11.5)")
    if not _ok(m):
        raise MergeError(f"{MANIFEST} checksum mismatch")
    M = json.loads(m.read_text(encoding="utf-8"))
    if not M.get("complete"):
        raise MergeError(f"{MANIFEST} does not mark the data complete")
    dec = out / "headroom_decision.json"
    if dec.exists():
        if not _ok(dec):
            raise MergeError("headroom_decision.json checksum mismatch")
        if M.get("decision_sha256") and sha(dec) != M["decision_sha256"]:
            raise MergeError("headroom_decision.json is not the one recorded in the merge manifest")
    present = {p.name for g in DATA_GLOBS for p in out.glob(g)}
    listed = set(M["files"])
    if present != listed:
        raise MergeError(f"data files differ from the merge manifest: extra {sorted(present - listed)[:5]}, missing {sorted(listed - present)[:5]}")
    bad = [n for n in listed if sha(out / n) != M["files"][n]]
    if bad:
        raise MergeError(f"checksum mismatch vs merge manifest: {bad[:5]}")
    return M


def _records(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def check_folder(folder, decision_sha=None, foreign=None):
    """Checks one member folder; returns (info, problems)."""
    folder, P = Path(folder), []
    for side in folder.rglob("*.sha256"):
        f = Path(str(side)[:-7])
        if not f.exists() or side.read_text().split()[0] != sha(f):
            P.append(f"{folder.name}: checksum mismatch {f.relative_to(folder)}")
    rm = folder / RUN_MANIFEST
    if not _ok(rm):
        return None, P + [f"{folder.name}: {RUN_MANIFEST} missing or checksum mismatch"]
    R = json.loads(rm.read_text(encoding="utf-8"))
    dec = folder / "headroom_decision.json"
    if not _ok(dec):
        P.append(f"{folder.name}: headroom_decision.json missing or checksum mismatch")
    elif sha(dec) != R.get("decision_sha256"):
        P.append(f"{folder.name}: headroom_decision.json differs from the one in {RUN_MANIFEST}")
    models = list(R.get("models_run") or [])
    if not models:
        P.append(f"{folder.name}: no models recorded as run")
    for m, st in (R.get("status") or {}).items():
        if st != "complete":
            P.append(f"{folder.name}: {m} status is {st!r}, not complete")
    # files of models this folder did not run
    for g in DATA_GLOBS:
        for p in folder.glob(g):
            mt = model_of(p.name)
            if mt not in models:
                P.append(f"{folder.name}: {p.name} belongs to {mt}, which this folder did not run")
    conds = list(H.conditions())
    for m in models:
        eng_p = folder / f"engine_{m}.json"
        if not _ok(eng_p):
            P.append(f"{folder.name}: engine_{m}.json missing or checksum mismatch"); continue
        eng = json.loads(eng_p.read_text())
        if (R.get("engines") or {}).get(m) != eng:
            P.append(f"{folder.name}: {m} engine in {RUN_MANIFEST} differs from engine_{m}.json")
        req = required_engine(m)
        if any(eng.get(k) != v for k, v in req.items()):
            P.append(f"{folder.name}: {m} engine settings {({k: eng.get(k) for k in req})} differ from A11.1 {req}")
        for f in [folder / f"freerun_{m}.jsonl"] + [folder / f"inject_{m}_{c}.jsonl" for c in conds]:
            if not _ok(f):
                P.append(f"{folder.name}: {f.name} missing or checksum mismatch (incomplete)"); continue
            recs = _records(f)
            engs = {json.dumps(r.get("engine"), sort_keys=True) for r in recs}
            if engs != {json.dumps(eng, sort_keys=True)}:
                P.append(f"{folder.name}: {f.name} has records from {len(engs)} engine signature(s) not equal to engine_{m}.json (mixed settings)")
            if f.name.startswith("inject_"):
                samples = sorted(r["sample"] for r in recs)
                if samples != list(range(N_INJECT)):
                    P.append(f"{folder.name}: {f.name} samples are not 0..{N_INJECT - 1} exactly once ({len(samples)} records)")
                if foreign is not None and "_d_foreign_" in f.name:
                    pool = set(foreign["sources"].get(m, {}).get("deltas", []))
                    if not pool or any(d not in pool for r in recs for d in r["deltas"]):
                        P.append(f"{folder.name}: {f.name} uses foreign deltas outside the fixed A11.3 pool")
        if not _ok(folder / f"pool_{m}.json"):
            P.append(f"{folder.name}: pool_{m}.json missing or checksum mismatch")
    if decision_sha and R.get("decision_sha256") != decision_sha:
        P.append(f"{folder.name}: decision {str(R.get('decision_sha256'))[:16]} differs from the expected {decision_sha[:16]}")
    return R, P


def merge(folders, dest, foreign_path=None):
    """Merge member folders into dest. Raises MergeError listing EVERY problem; writes nothing to dest on failure."""
    foreign = json.loads(Path(foreign_path or FOREIGN_POOLS).read_text(encoding="utf-8"))
    infos, P = [], []
    for f in folders:
        R, p = check_folder(f, foreign["headroom_decision_sha256"], foreign)
        infos.append(R); P += p
    if P:
        raise MergeError("\n".join(P))
    names = [Path(f).name for f in folders]
    for key in ("build_id", "decision_sha256", "vllm_version", "gpu"):
        vals = {json.dumps(R.get(key), sort_keys=True) for R in infos}
        if len(vals) != 1:
            P.append(f"different {key} across folders: " + ", ".join(f"{n}={R.get(key)}" for n, R in zip(names, infos)))
    seen = {}
    for n, R in zip(names, infos):
        for m in R["models_run"]:
            if m in seen:
                P.append(f"{m} run in two folders ({seen[m]}, {n}): duplicate")
            seen[m] = n
    dec = json.loads((Path(folders[0]) / "headroom_decision.json").read_text())
    main = dec["main_models"]
    if sorted(seen) != sorted(main):
        P.append(f"models run {sorted(seen)} != main models {sorted(main)} in headroom_decision.json")
    if P:
        raise MergeError("\n".join(P))
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise MergeError(f"destination {dest} is not empty")
    dest.mkdir(parents=True, exist_ok=True)
    for f, R in zip(folders, infos):
        for g in DATA_GLOBS:
            for p in Path(f).glob(g):
                shutil.copy2(p, dest / p.name)
                if Path(str(p) + ".sha256").exists():
                    shutil.copy2(str(p) + ".sha256", str(dest / p.name) + ".sha256")
    for x in ("headroom_decision.json", "headroom_decision.json.sha256"):
        shutil.copy2(Path(folders[0]) / x, dest / x)
    for i, f in enumerate(folders):
        shutil.copy2(Path(f) / RUN_MANIFEST, dest / f"run_manifest_{i + 1}.json")
    info = {"complete": True, "models": main, "decision_sha256": infos[0]["decision_sha256"], "build_id": infos[0]["build_id"],
            "vllm_version": infos[0]["vllm_version"], "gpu": infos[0]["gpu"],
            "sources": [{"folder": str(f), "models": R["models_run"], "failures": R.get("failures", [])} for f, R in zip(folders, infos)],
            "foreign_pools_sha256": sha(foreign_path or FOREIGN_POOLS)}
    write_merge_manifest(dest, info)
    return verify_merged(dest)
