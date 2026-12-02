"""Execute EVERY code cell of a Kaggle notebook, in order, in ONE fresh namespace (nothing injected), so a missing import or an
undefined name anywhere fails locally. Kaggle paths are redirected into a temp folder. The outside world is mocked:
  - urllib.request.urlopen: fake PyPI JSON (a vLLM release that pins the 'preinstalled' torch), or a network failure;
  - importlib.metadata.version: a Kaggle-like set of preinstalled packages;
  - subprocess.run: GPU query, pip dry run (writes a report), pip install, the vLLM import probe; anything else fails the test;
  - subprocess.Popen: a fake process that prints one line and exits with rc (records every command).
Used by tests/test_notebook_exec.py."""
import builtins, contextlib, importlib.metadata, io, json, os, re, subprocess, sys, types, urllib.request
from pathlib import Path

PREINSTALLED = {"torch": "2.11.0+cu130", "torchvision": "0.26.0+cu130", "torchaudio": "2.11.0+cu130", "triton": "3.5.0",
                "transformers": "5.20.2"}
PYPI = {"0.34.0": "torch==2.14.0", "0.26.0": "torch==2.11.0", "0.25.1": "torch==2.11.0", "0.24.0": "torch==2.10.0"}


class Calls(list):
    pass


def _fake_urlopen(network_ok):
    def urlopen(url, *a, **k):
        if not network_ok:
            raise OSError("network disabled in test")
        if url == "https://pypi.org/pypi/vllm/json":
            body = {"releases": {**{v: [{"filename": "x.whl"}] for v in PYPI}, "0.27.0rc1": [{"filename": "x"}], "0.1.0": []}}
        else:
            m = re.fullmatch(r"https://pypi\.org/pypi/vllm/([^/]+)/json", url)
            assert m, f"unexpected URL in a notebook cell: {url}"
            body = {"info": {"requires_dist": [PYPI[m.group(1)], "transformers>=4.56", 'numpy ; extra == "x"']}}
        return io.BytesIO(json.dumps(body).encode())
    return urlopen


def _fake_version(real):
    def version(name):
        if name in PREINSTALLED:
            return PREINSTALLED[name]
        if name == "vllm" and PREINSTALLED.get("_vllm_installed"):
            return "0.26.0"
        raise importlib.metadata.PackageNotFoundError(name)
    return version


def _fake_run(calls, probe_ok, real_run=None, passthrough=(), real_popen=None):
    def run(cmd, *a, **k):
        if real_run is not None and passthrough and str(cmd[0]) in passthrough:      # e.g. ("git",): a real, local command
            fake_popen, subprocess.Popen = subprocess.Popen, real_popen              # the real run() must use the real Popen
            try:
                return real_run(cmd, *a, **k)
            finally:
                subprocess.Popen = fake_popen
        calls.append(("run", list(map(str, cmd))))
        s = " ".join(map(str, cmd))
        ok = lambda out="": types.SimpleNamespace(returncode=0, stdout=out, stderr="")
        if "-c" in cmd and "torch.cuda.get_device_name" in s and "torch.version.cuda" in s:
            return ok("['Tesla T4', 'Tesla T4'] 13.0")
        if "-c" in cmd and "torch.cuda.get_device_name" in s:
            return ok("['Tesla T4', 'Tesla T4']")
        if "pip" in cmd and "--dry-run" in cmd:
            rep = Path(cmd[cmd.index("--report") + 1])
            rep.parent.mkdir(parents=True, exist_ok=True)
            rep.write_text(json.dumps({"install": [{"metadata": {"name": cmd[-1].split("==")[0], "version": "0.26.0"}}]}))
            return ok()
        if "pip" in cmd and "install" in cmd:
            PREINSTALLED["_vllm_installed"] = True
            return ok()
        if "-c" in cmd and "import vllm" in s:
            if probe_ok:
                return ok("0.26.0 2.11.0 5.20.2")
            return types.SimpleNamespace(returncode=1, stdout="", stderr="ImportError: libcudart.so.13: cannot open")
        raise AssertionError(f"unexpected subprocess.run in a notebook cell: {s[:200]}")
    return run


class _FakePopen:
    def __init__(self, calls, rc):
        self.calls, self.rc = calls, rc

    def __call__(self, cmd, *a, **k):
        self.calls.append(("popen", list(map(str, cmd)), k.get("cwd")))
        proc = types.SimpleNamespace(stdout=iter(["fake process output\n"]), wait=lambda: self.rc)
        return proc


def redirect(src, tmp):
    t = Path(tmp).as_posix()
    for a, b in (("/tmp/ec", f"{t}/tmp_ec"), ("/kaggle/working", f"{t}/working"), ("/kaggle/input", f"{t}/input"),
                 ("'/tmp/", f"'{t}/tmp/")):
        src = src.replace(a, b)
    return src


def execute(nb_path, tmp, settings=None, network_ok=True, probe_ok=True, popen_rc=0, fake_modules=None, stop_before=None,
            popen_factory=None, run_passthrough=()):
    """Runs the cells; settings = {NAME: python-literal-source} replace 'NAME = ...' lines in the cells. Returns (ns, calls, stdout).
    An exception in a cell is re-raised as RuntimeError naming the cell (the test decides whether it was expected).
    popen_factory(calls) -> a replacement for subprocess.Popen (default: the fake that prints one line); run_passthrough: command
    names (e.g. ("git",)) that subprocess.run really executes instead of failing the test."""
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    (Path(tmp) / "input").mkdir(parents=True, exist_ok=True); (Path(tmp) / "tmp").mkdir(parents=True, exist_ok=True)
    calls = Calls()
    ns = {"__name__": "__main__", "__builtins__": builtins}
    saved = (urllib.request.urlopen, importlib.metadata.version, subprocess.run, subprocess.Popen, dict(os.environ), list(sys.path),
             dict(sys.modules), os.getcwd())
    PREINSTALLED.pop("_vllm_installed", None)
    out = io.StringIO()
    urllib.request.urlopen = _fake_urlopen(network_ok)
    importlib.metadata.version = _fake_version(saved[1])
    subprocess.run = _fake_run(calls, probe_ok, saved[2], run_passthrough, saved[3])
    subprocess.Popen = popen_factory(calls) if popen_factory else _FakePopen(calls, popen_rc)
    sys.modules.update(fake_modules or {})
    try:
        with contextlib.redirect_stdout(out):
            for k, src in enumerate(cells):
                if stop_before and stop_before in src:
                    break
                for name, val in (settings or {}).items():
                    src = re.sub(rf"(?m)^{name} = [^#\n]*", f"{name} = {val}   ", src)
                src = redirect(src, tmp)
                try:
                    exec(compile(src, f"<{Path(nb_path).name} code cell {k}>", "exec"), ns)
                except Exception as e:                                     # noqa: BLE001
                    raise RuntimeError(f"code cell {k} ({src.splitlines()[0][:70]!r}) raised {type(e).__name__}: {e}") from e
    finally:
        urllib.request.urlopen, importlib.metadata.version, subprocess.run, subprocess.Popen = saved[:4]
        os.environ.clear(); os.environ.update(saved[4]); sys.path[:] = saved[5]; os.chdir(saved[7])     # a cell may chdir
        for m in list(sys.modules):
            if m not in saved[6]:
                del sys.modules[m]
        sys.modules.update(saved[6])
    return ns, calls, out.getvalue()
