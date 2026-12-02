"""Stage 2 PILOT, step 1: which candidate models can be used? Looks up the current repos on the Hugging Face Hub (huggingface_hub),
decides gated / ungated, and checks whether the HF token (Kaggle Secrets or the environment) has access. CPU only.
Models the token cannot access are SKIPPED, loudly. The token is never printed or written anywhere (only 'token present: yes/no').
Selection rules (printed with the choice):
  OLMo    fixed default allenai/Olmo-3-7B-Instruct (dense transformer, Olmo3ForCausalLM; final Instruct stage, ungated). The newer
          hybrid-RNN allenai/Olmo-Hybrid-Instruct-DPO-7B is NOT the default; it is reachable only through the notebook's OVERRIDE_REPOS.
  Granite newest ibm-granite repo named granite-<version>-<7|8>b[-instruct] (so no base, quantized, MLX, 'switch' or preview repos;
          from Granite 4 on the post-trained model is simply 'granite-<version>-8b'), highest version.
  Llama   meta-llama/Llama-3.1-8B-Instruct (fixed by the pre-registration draft; gated, needs an accepted license)."""
import os, re
from datetime import datetime, timezone

from ec import gpu as G

LLAMA_REPO = "meta-llama/Llama-3.1-8B-Instruct"
REFERENCE = [("qw3_8b", "qwen3"), ("q7", "qwen25")]          # (ec.gpu.MODELS tag, family); repo + revision are pinned there
OLMO_REPO = "allenai/Olmo-3-7B-Instruct"                     # default OLMo candidate; Olmo-Hybrid-Instruct-DPO-7B only via OVERRIDE_REPOS
_GRANITE = re.compile(r"^ibm-granite/granite-(\d+(?:\.\d+)*)-(?:7|8)b(?:-instruct)?$", re.I)
SECRET_LABELS = ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_TOKEN", "hf_token")


def hf_token(environ=None):
    """The HF token from Kaggle Secrets (any of the usual labels), else the environment, else None."""
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
        for label in SECRET_LABELS:
            try:
                tok = client.get_secret(label)
                if tok:
                    return tok
            except Exception:                                   # noqa: BLE001  (secret not set / not attached)
                continue
    except Exception:                                           # noqa: BLE001  (not on Kaggle)
        pass
    env = os.environ if environ is None else environ
    return env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN") or None


def _hub_errors():
    try:
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    except ImportError:                                          # older huggingface_hub
        from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError
    return GatedRepoError, RepositoryNotFoundError


def _params_b(m):
    st = getattr(m, "safetensors", None)
    total = (st.get("total") if isinstance(st, dict) else getattr(st, "total", None)) if st else None
    return round(total / 1e9, 2) if total else None


_MIN = datetime.min.replace(tzinfo=timezone.utc)


def _created(m):
    c = getattr(m, "created_at", None)
    if not isinstance(c, datetime):
        return _MIN
    return c if c.tzinfo else c.replace(tzinfo=timezone.utc)


def _list(api, author, search, token):
    return list(api.list_models(author=author, search=search, expand=["safetensors", "createdAt", "gated", "sha"], limit=1000,
                                token=token))


def select_olmo(api=None, token=None):
    """The OLMo default is a fixed pin (no Hub listing); availability() resolves its sha and checks access."""
    return {"chosen": OLMO_REPO, "sha": None, "params_b": None,
            "why": f"fixed default {OLMO_REPO} (dense transformer, Olmo3ForCausalLM); the hybrid Olmo-Hybrid-Instruct-DPO-7B is used only "
                   f"via OVERRIDE_REPOS", "considered": []}


def select_granite(api, token=None):
    seen, cands = set(), []
    for q in ("8b", "7b"):
        for m in _list(api, "ibm-granite", q, token):
            mt = _GRANITE.match(m.id)
            if mt and m.id not in seen:
                seen.add(m.id)
                ver = tuple(int(x) for x in mt.group(1).split("."))
                cands.append({"repo": m.id, "version": ver, "params_b": _params_b(m), "created": _created(m), "sha": getattr(m, "sha", None)})
    if not cands:
        return {"chosen": None, "why": "no ibm-granite instruct model named granite-<version>-7b/8b found", "considered": []}
    cands.sort(key=lambda c: (c["version"], c["created"]), reverse=True)
    top = cands[0]
    return {"chosen": top["repo"], "sha": top["sha"], "params_b": top["params_b"],
            "why": f"highest-version ibm-granite repo named granite-<version>-7b/8b[-instruct] (not base, quantized, MLX, switch, "
                   f"preview): {top['repo']} ({top['params_b']} B, uploaded {top['created']:%Y-%m-%d})",
            "considered": [f"{c['repo']} ({c['params_b']} B, {c['created']:%Y-%m-%d})" for c in cands[:6]]}


def check_access(api, repo, token, revision=None):
    """Gated or not (public metadata, no token), and whether THIS token reaches the files. Never raises for Hub errors."""
    GatedRepoError, RepositoryNotFoundError = _hub_errors()
    r = {"repo": repo, "token_present": bool(token), "gated": None, "accessible": False, "reason": "", "sha": revision, "params_b": None}
    try:
        info = api.model_info(repo, revision=revision, expand=["gated", "sha", "safetensors"]) if revision else \
            api.model_info(repo, expand=["gated", "sha", "safetensors"])
        r["gated"] = getattr(info, "gated", None) or False
        r["sha"] = revision or getattr(info, "sha", None)
        r["params_b"] = _params_b(info)
    except GatedRepoError:
        r["gated"] = True
    except RepositoryNotFoundError:
        r["reason"] = "repo not found (or private)"
        return r
    except Exception as e:                                       # noqa: BLE001
        r["reason"] = f"Hub lookup failed: {type(e).__name__}: {str(e)[:120]}"
        return r
    if not r["gated"]:
        r["accessible"], r["reason"] = True, "ungated: no token needed"
        return r
    if not token:
        r["reason"] = f"gated ({r['gated']}) and there is no HF token (add one to Kaggle Secrets as HF_TOKEN)"
        return r
    try:
        api.auth_check(repo, token=token)
        r["accessible"], r["reason"] = True, f"gated ({r['gated']}); the token has access"
    except GatedRepoError:
        r["reason"] = f"gated ({r['gated']}) and the token has NOT accepted the license / has no access"
    except RepositoryNotFoundError:
        r["reason"] = "token cannot see the repo"
    except Exception as e:                                       # noqa: BLE001
        r["reason"] = f"access check failed: {type(e).__name__}: {str(e)[:120]}"
    return r


def availability(api, token, overrides=None, only=None, tp=2):
    """The whole step. Returns {'token_present', 'models': [...], 'run': [model dicts to run, references first], 'skipped': [...],
    'selection': {...}}. overrides = {'olmo': repo | None, 'granite': repo | None} replaces the automatic choice."""
    overrides = overrides or {}
    sel = {"olmo": select_olmo(api, token), "granite": select_granite(api, token)}
    plan = []
    for tag, fam in REFERENCE:
        repo, rev, _tp, _ = G.MODELS[tag]
        plan.append({"tag": tag, "family": fam, "role": "reference", "repo": repo, "revision": rev})
    plan.append({"tag": "llama31_8b", "family": "llama", "role": "candidate", "repo": LLAMA_REPO, "revision": None})
    for tag, fam in (("olmo", "olmo"), ("granite", "granite")):
        repo = overrides.get(tag) or sel[tag]["chosen"]
        if overrides.get(tag):
            sel[tag]["why"] = f"OVERRIDE by the notebook setting: {repo}"
        if repo is None:
            plan.append({"tag": tag, "family": fam, "role": "candidate", "repo": None, "revision": None, "reason": sel[tag]["why"]})
        else:
            plan.append({"tag": tag, "family": fam, "role": "candidate", "repo": repo, "revision": None})
    models, run, skipped = [], [], []
    for m in plan:
        if only and m["tag"] not in only:
            continue
        if m["repo"] is None:
            r = {**m, "accessible": False, "gated": None, "token_present": bool(token), "params_b": None}
        else:
            r = {**m, **{k: v for k, v in check_access(api, m["repo"], token, m["revision"]).items() if k not in ("repo",)}}
            r["revision"] = m["revision"] or r["sha"]
        r["tp"] = tp
        models.append(r)
        (run if r["accessible"] and r["revision"] else skipped).append(r)
    return {"token_present": bool(token), "models": models, "run": run, "skipped": skipped, "selection": sel}


def print_availability(av, p=print):
    p(f"HF token present: {'yes' if av['token_present'] else 'NO'} (the token itself is never printed or saved)")
    for k, s in av["selection"].items():
        p(f"[{k}] chosen: {s['chosen']}  why: {s['why']}")
        if s.get("considered"):
            p(f"      newest candidates considered: {'; '.join(s['considered'])}")
    p(f"{'tag':12s} {'role':10s} {'gated':8s} {'access':7s} repo / reason")
    for m in av["models"]:
        p(f"{m['tag']:12s} {m['role']:10s} {str(m['gated']):8s} {'YES' if m['accessible'] else 'NO':7s} {m['repo']} @ {(m.get('revision') or '-')[:10]}  [{m['reason']}]")
    for m in av["skipped"]:
        p("!" * 100)
        p(f"!!! SKIPPED {m['tag']} ({m['repo']}): {m['reason']}")
        p("!" * 100)
    p("will run: " + ", ".join(m["tag"] for m in av["run"]))
