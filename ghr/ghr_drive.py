#!/usr/bin/env python3
"""GitHub-hosted runner probe for Unsloth Studio's llama.cpp path.

Per model: (1) Studio Auto load through the real backend (routes._resolve_gguf_load_intent +
LlamaCppBackend.load_model, real llama-server, argv recorded at Popen), bench it; (2) a manual arm
sweep with the same llama-server binary (interleaved rounds, Auto twice for an A/A floor);
(3) the largest context that loads with Auto's other flags; (4) greedy text + chosen-token logprobs
of every arm vs a reference arm (f16 KV, FA off, CPU when Auto offloads).

usage: ghr_drive.py --studio <studio/backend> --out <dir> --model repo:VARIANT[:tier] ...
tier: s (small: full sweep), m (medium: fewer arms), l (large: 3 arms, short prompt)
"""
import argparse, json, os, platform, shutil, socket, subprocess, sys, time, traceback, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--studio", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", action="append", default=[])
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--max-ram-frac", type=float, default=0.9, help="skip a model whose file > frac x total RAM")
ap.add_argument("--keep-models", action="store_true")
ap.add_argument("--only", default=None, help="comma list of phases: auto,sweep,ctx")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
OUT = os.path.join(a.out, "rows.jsonl")
LOGDIR = os.path.join(a.out, "srvlogs")
os.makedirs(LOGDIR, exist_ok=True)
PHASES = set((a.only or "auto,sweep,ctx").split(","))
os.environ.setdefault("UNSLOTH_DISABLE_AUTO_UPDATES", "1")
WIN = sys.platform == "win32"


def emit(kind, **kw):
    row = dict(kind=kind, t=round(time.time(), 1), **kw)
    with open(OUT, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=str) + "\n")
    s = json.dumps(row, default=str)
    print(f"[{kind}] " + (s if len(s) < 1500 else s[:1500] + "..."), flush=True)


import psutil

PROMPT = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt.txt"), encoding="utf-8").read()


def sysinfo():
    vm = psutil.virtual_memory()
    d = dict(platform=platform.platform(), machine=platform.machine(), processor=platform.processor(),
             python=sys.version.split()[0], cpu_logical=psutil.cpu_count(True), cpu_physical=psutil.cpu_count(False),
             os_cpu_count=os.cpu_count(), ram_total_mib=vm.total >> 20, ram_avail_mib=vm.available >> 20,
             disk_free_gib=round(shutil.disk_usage(os.path.expanduser("~")).free / 2**30, 1))
    try:
        if sys.platform == "darwin":
            d["cpu_brand"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
            d["displays"] = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True, timeout=60).stdout[-2000:]
        elif sys.platform.startswith("linux"):
            txt = open("/proc/cpuinfo").read()
            d["cpu_brand"] = next((l.split(":", 1)[1].strip() for l in txt.splitlines() if l.startswith(("model name", "CPU part"))), None)
            fl = next((l for l in txt.splitlines() if l.startswith(("flags", "Features"))), "")
            d["cpu_flags"] = " ".join(f for f in fl.split() if f in ("avx2", "avx512f", "avx512_vnni", "avx_vnni", "amx_tile", "asimddp", "sve", "sve2", "i8mm", "bf16", "f16c", "fma"))
        elif WIN:
            d["cpu_brand"] = platform.processor()
            d["proc_arch"] = os.environ.get("PROCESSOR_ARCHITECTURE")
    except Exception as e:
        d["sysinfo_err"] = repr(e)
    return d


sys.path.insert(0, a.studio)
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                    handlers=[logging.FileHandler(os.path.join(a.out, "studio.log"), encoding="utf-8")])

emit("sysinfo", **sysinfo())

# ---- Studio detection --------------------------------------------------------------------
det = {}
try:
    from utils import hardware as H
    for fn in ("detect_hardware", "get_device", "is_apple_silicon"):
        try:
            det[fn] = str(getattr(H, fn)())
        except Exception as e:
            det[fn] = "ERR " + repr(e)[:200]
    for fn in ("get_gpu_summary", "get_apple_metal_inference_gpu_info", "get_backend_visible_gpu_info",
               "get_vulkan_inference_gpu_info", "get_physical_gpu_count", "get_visible_gpu_count"):
        try:
            det[fn] = getattr(H, fn)()
        except Exception as e:
            det[fn] = "ERR " + repr(e)[:200]
except Exception as e:
    det["import_err"] = traceback.format_exc()[-1500:]
emit("detection", **det)

from core.inference import llama_cpp as L

LS = os.environ.get("LLAMA_SERVER_PATH")
HAS_DEV = False
if not LS:
    home = os.path.expanduser("~/.unsloth/llama.cpp")
    for c in ("build/bin/Release/llama-server.exe", "build/bin/llama-server.exe", "llama-server.exe", "build/bin/llama-server", "llama-server"):
        if os.path.exists(os.path.join(home, c)):
            LS = os.path.join(home, c); break
emit("binary", path=LS)
try:
    v = subprocess.run([LS, "--version"], capture_output=True, text=True, timeout=120)
    dv = subprocess.run([LS, "--list-devices"], capture_output=True, text=True, timeout=120)
    emit("server_info", version=(v.stdout + v.stderr)[-800:], devices=(dv.stdout + dv.stderr)[-1500:])
    _d = (dv.stdout or "").split("Available devices:")[-1]
    HAS_DEV = any(l.strip() and "(none)" not in l and not l.strip().startswith("BLAS") for l in _d.splitlines())
except Exception as e:
    emit("server_info", err=repr(e))

# ---- record the launch argv while letting it run ------------------------------------------
import subprocess as _sp

caught = []
_Popen = _sp.Popen


class _Rec(_Popen):
    def __init__(self, args, *pa, **kw):
        if isinstance(args, (list, tuple)) and "llama-server" in os.path.basename(str(args[0])) and ("-m" in args or "--model" in args):
            caught.append(dict(argv=[str(x) for x in args],
                               env={k: v for k, v in (kw.get("env") or {}).items() if k.startswith(("LLAMA", "GGML", "CUDA", "OMP"))}))
        super().__init__(args, *pa, **kw)


_sp.Popen = _Rec
L.subprocess.Popen = _Rec


def http(url, body=None, key=None, timeout=1800):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "null")


def bench(base, key, n_prompt_chars, n_predict):
    """One greedy completion; returns timings, text, chosen-token logprobs."""
    body = dict(prompt=PROMPT[:n_prompt_chars], n_predict=n_predict, temperature=0, top_k=1, seed=1, cache_prompt=False,
                n_probs=1, ignore_eos=True, samplers=["top_k"], stream=False)
    t0 = time.time()
    r = http(base + "/completion", body, key)
    wall = time.time() - t0
    tm = r.get("timings") or {}
    lps = []
    for p in r.get("completion_probabilities") or []:
        lp = p.get("logprob")
        if lp is None and p.get("probs"):
            lp = p["probs"][0].get("prob")
        lps.append(lp)
    return dict(pp_tps=tm.get("prompt_per_second"), tg_tps=tm.get("predicted_per_second"), prompt_n=tm.get("prompt_n"),
                gen_n=tm.get("predicted_n"), wall=round(wall, 2), text=r.get("content", ""), lps=lps)


def rss_of(pid):
    try:
        p = psutil.Process(pid)
        return (p.memory_info().rss >> 20)
    except Exception:
        return None


TIER = {"s": dict(chars=2400, n=96, arms="full"), "m": dict(chars=2400, n=64, arms="mid"), "l": dict(chars=600, n=24, arms="min")}

# ---- flag editing ----------------------------------------------------------------------------
ALIASES = {
    "threads": ["-t", "--threads"], "tb": ["-tb", "--threads-batch"], "fa": ["-fa", "--flash-attn"],
    "ctk": ["-ctk", "--cache-type-k"], "ctv": ["-ctv", "--cache-type-v"], "ub": ["-ub", "--ubatch-size"],
    "b": ["-b", "--batch-size"], "c": ["-c", "--ctx-size"], "ngl": ["-ngl", "--gpu-layers", "--n-gpu-layers"],
    "np": ["-np", "--parallel"], "port": ["--port"], "host": ["--host"], "key": ["--api-key"], "keyfile": ["--api-key-file"],
    "device": ["-dev", "--device"], "fit": ["--fit", "-fit"], "load": ["--load-mode"],
}
BOOL = {"mmap": ["--mmap", "--no-mmap"], "mlock": ["--mlock"]}


def getf(argv, name):
    for i, x in enumerate(argv):
        if x in ALIASES[name] and i + 1 < len(argv):
            return argv[i + 1]
    return None


def setf(argv, name, val):
    out, i, done = [], 0, False
    while i < len(argv):
        if argv[i] in ALIASES[name]:
            if val is not None and not done:
                out += [ALIASES[name][0], str(val)]; done = True
            i += 2; continue
        out.append(argv[i]); i += 1
    if val is not None and not done:
        out += [ALIASES[name][0], str(val)]
    return out


def setmmap(argv, on):
    argv = [x for x in argv if x not in ("--mmap", "--no-mmap")]
    return argv + (["--mmap"] if on else ["--no-mmap"])


def launch(argv, tag, timeout=900):
    port = free_port()
    argv = setf(setf(setf(setf(list(argv), "port", port), "host", "127.0.0.1"), "key", None), "keyfile", None)
    logp = os.path.join(LOGDIR, f"{tag}.log")
    fh = open(logp, "w", encoding="utf-8", errors="replace")
    t0 = time.time()
    p = _Popen(argv, stdout=fh, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            fh.close()
            return None, dict(load_s=round(time.time() - t0, 1), rc=p.returncode, tail=open(logp, errors="replace").read()[-1500:])
        try:
            if http(base + "/health", timeout=5).get("status") == "ok":
                return (p, base, fh, logp), dict(load_s=round(time.time() - t0, 1))
        except Exception:
            pass
        time.sleep(0.5)
    p.kill(); fh.close()
    return None, dict(load_s=None, rc="timeout", tail=open(logp, errors="replace").read()[-1500:])


def stop(h):
    if not h:
        return
    p, _, fh, _ = h
    p.terminate()
    try:
        p.wait(30)
    except Exception:
        p.kill(); p.wait(10)
    fh.close()


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close(); return port


def props(base, key=None):
    out = {}
    try:
        pr = http(base + "/props", key=key, timeout=30)
        out["n_ctx"] = (pr.get("default_generation_settings") or {}).get("n_ctx")
        out["total_slots"] = pr.get("total_slots")
    except Exception as e:
        out["props_err"] = repr(e)[:200]
    try:
        m = http(base + "/v1/models", key=key, timeout=30)
        meta = (m.get("data") or [{}])[0].get("meta") or {}
        out["n_ctx_train"] = meta.get("n_ctx_train"); out["n_params"] = meta.get("n_params"); out["size"] = meta.get("size")
    except Exception as e:
        out["models_err"] = repr(e)[:200]
    return out


def compare(ref, x):
    """Greedy agreement: identical text?, common token prefix, mean |dlogprob| over the common prefix."""
    if not ref or not x:
        return {}
    same = ref["text"] == x["text"]
    n = 0
    for u, v in zip(ref["text"], x["text"]):
        if u != v:
            break
        n += 1
    k = min(len(ref["lps"]), len(x["lps"]))
    diffs = []
    for i in range(k):
        if ref["lps"][i] is None or x["lps"][i] is None:
            break
        diffs.append(abs(ref["lps"][i] - x["lps"][i]))
        if i < k and ref["text"] != x["text"] and len(diffs) * 3 > n + 3:
            pass
    return dict(text_equal=same, common_chars=n, ref_chars=len(ref["text"]),
                mean_abs_dlogp=round(sum(diffs) / len(diffs), 5) if diffs else None, max_abs_dlogp=round(max(diffs), 5) if diffs else None)


def studio_auto(repo, variant):
    from routes import inference as RI
    from models.inference import LoadRequest
    from utils.models.model_config import ModelConfig
    import inspect

    caught.clear()
    t0 = time.time()
    req = LoadRequest(model_path=repo, gguf_variant=variant, max_seq_length=0)
    config = ModelConfig.from_identifier(repo, gguf_variant=variant)

    class _Pl:
        resolved_gpu_ids = None; gpu_ids_are_vulkan_ordinals = None; diffusion_kind = False

    sig = inspect.signature(RI._resolve_gguf_load_intent).parameters
    kw = dict(native_grant_backed=False, chat_template_override=None, extra_args=None, placement=_Pl(), n_parallel=4)
    intent = RI._resolve_gguf_load_intent(config, req, **{k: v for k, v in kw.items() if k in sig})
    b = L.LlamaCppBackend()
    ok = b.load_model(intent)
    return b, ok, round(time.time() - t0, 1)


def gguf_path(argv):
    for i, x in enumerate(argv):
        if x in ("-m", "--model"):
            return argv[i + 1]


def run_model(spec):
    parts = spec.split(":")
    repo, variant, tier = parts[0], parts[1], (parts[2] if len(parts) > 2 else "s")
    T = TIER[tier]
    name = repo.split("/")[-1] + "-" + variant
    # ---- 1. Studio Auto ----
    b = None
    auto_argv = None
    try:
        b, ok, ls = studio_auto(repo, variant)
        rec = caught[-1] if caught else {}
        auto_argv = rec.get("argv")
        info = dict(model=name, ok=bool(ok), load_s=ls, argv=auto_argv, env=rec.get("env"), n_launches=len(caught),
                    warn=getattr(b, "last_load_warning", None), spec_reason=getattr(b, "spec_fallback_reason", None))
        if ok:
            key = getattr(b, "_api_key", None)
            info.update(props(b.base_url, key))
            info["rss_mib"] = rss_of(b._process.pid) if getattr(b, "_process", None) else None
            res = []
            bench(b.base_url, key, 200, 4)  # warm
            for r in range(a.rounds):
                res.append(bench(b.base_url, key, T["chars"], T["n"]))
            info["bench"] = [{k: v for k, v in x.items() if k not in ("lps",)} for x in res]
            info["text0"] = res[0]["text"][:300]
            info["rss_after_mib"] = rss_of(b._process.pid) if getattr(b, "_process", None) else None
        emit("studio_auto", **info)
    except Exception:
        emit("studio_auto", model=name, ok=False, err=traceback.format_exc()[-2500:], argv=(caught[-1]["argv"] if caught else None))
    finally:
        try:
            if b is not None:
                b.unload_model()
        except Exception:
            pass
    if not auto_argv:
        return
    gp = gguf_path(auto_argv)
    try:
        fsz = os.path.getsize(gp) >> 20
    except Exception:
        fsz = None
    base = list(auto_argv)
    # ---- 2. sweep ----
    if "sweep" in PHASES:
        arms = {"auto": base, "auto_b": base}
        thr = getf(base, "threads")
        nl, nph = psutil.cpu_count(True), psutil.cpu_count(False) or psutil.cpu_count(True)
        ngl = getf(base, "ngl")
        fa = getf(base, "fa")
        ctk = getf(base, "ctk") or "f16"
        ref = setf(setf(setf(base, "fa", "off"), "ctk", "f16"), "ctv", "f16")
        if ngl not in (None, "0") or getf(base, "device"):
            ref = setf(setf(ref, "ngl", 0), "device", "none")
        arms["ref"] = ref
        if T["arms"] in ("full", "mid"):
            for t in sorted({nl, nph, max(1, nl - 1)}):
                if str(t) != str(thr):
                    arms[f"t{t}"] = setf(setf(base, "threads", t), "tb", t)
            arms["fa_" + ("off" if fa == "on" else "on")] = setf(base, "fa", "off" if fa == "on" else "on")
            if ctk == "f16":
                arms["kv_q8"] = setf(setf(setf(base, "ctk", "q8_0"), "ctv", "q8_0"), "fa", "on")
            else:
                arms["kv_f16"] = setf(setf(base, "ctk", "f16"), "ctv", "f16")
            arms["load_" + ("mmap" if getf(base, "load") == "none" else "none")] = setf(base, "load", None if getf(base, "load") == "none" else "none")
            if ngl not in (None, "0") or getf(base, "device"):
                arms["cpu_only"] = setf(setf(base, "ngl", 0), "device", "none")
        if T["arms"] == "full":
            ub = getf(base, "ub") or "512"
            for u in ("128", "2048"):
                if u != ub:
                    arms[f"ub{u}"] = setf(setf(base, "ub", u), "b", max(int(u), int(getf(base, "b") or 2048)))
            arms["np1"] = setf(base, "np", 1)
        if getf(base, "device") == "none" and HAS_DEV:
            g = setf(setf(base, "device", None), "ngl", 99)
            arms["gpu_on"] = g
            arms["gpu_on_fit"] = setf(setf(setf(base, "device", None), "ngl", None), "fit", "on")
        if T["arms"] == "min":
            keep = {k: arms[k] for k in ("gpu_on", "gpu_on_fit") if k in arms}
            arms = {"auto": base, "auto_b": base, "ref": ref, **keep}
            if ngl not in (None, "0") or getf(base, "device"):
                arms["cpu_only"] = setf(setf(base, "ngl", 0), "device", "none")
            else:
                arms["fa_" + ("off" if fa == "on" else "on")] = setf(base, "fa", "off" if fa == "on" else "on")
        emit("arms", model=name, arms={k: v[1:] for k, v in arms.items()})
        refres = None
        for r in range(a.rounds):
            order = list(arms) if r % 2 == 0 else list(reversed(list(arms)))
            for arm in order:
                h, li = launch(arms[arm], f"{name}_{arm}_r{r}")
                row = dict(model=name, arm=arm, round=r, **li)
                if h:
                    try:
                        bench(h[1], None, 200, 4)
                        x = bench(h[1], None, T["chars"], T["n"])
                        row.update({k: v for k, v in x.items() if k not in ("lps", "text")})
                        row["rss_mib"] = rss_of(h[0].pid)
                        row["text"] = x["text"][:200]
                        if arm == "ref" and refres is None:
                            refres = x
                        row["_res"] = x
                    except Exception as e:
                        row["err"] = repr(e)[:300]
                    stop(h)
                res = row.pop("_res", None)
                if res is not None:
                    row["acc_vs_ref_pending"] = refres is None
                    row["acc"] = compare(refres, res) if refres else None
                    row["lps_head"] = [round(v, 4) if v is not None else None for v in res["lps"][:64]]
                emit("arm", **row)
    # ---- 3. max context ----
    if "ctx" in PHASES:
        # Never launch a context predicted past 85% of total RAM: an OOM on a Linux runner kills the runner agent.
        auto_c = int(getf(base, "c") or 0)
        total = psutil.virtual_memory().total >> 20
        def _probe(c, tag):
            h, li = launch(setf(base, "c", c), f"{name}_{tag}")
            rr = dict(c=c, **{k: v for k, v in li.items() if k != "tail"})
            ok = False
            if h:
                try:
                    pr = props(h[1])
                    x = bench(h[1], None, T["chars"], 16)
                    ok = True
                    rr.update(rss_mib=rss_of(h[0].pid), avail_mib=psutil.virtual_memory().available >> 20, tg_tps=x["tg_tps"],
                              pp_tps=x["pp_tps"], n_ctx=pr.get("n_ctx"), n_ctx_train=pr.get("n_ctx_train"))
                except Exception as e:
                    rr["err"] = repr(e)[:200]
                stop(h)
            else:
                rr["tail"] = li.get("tail", "")[-400:]
            rr["ok"] = ok
            emit("ctx_try", model=name, **rr)
            return rr
        lo = _probe(max(4096, auto_c // 2), "ctxlo") if auto_c else {}
        hi = _probe(auto_c, "ctxauto") if auto_c else {}
        train = hi.get("n_ctx_train") or lo.get("n_ctx_train")
        best = auto_c if hi.get("ok") else None
        if lo.get("ok") and hi.get("ok") and train and train > auto_c:
            per_tok = max(0.0, (hi["rss_mib"] - lo["rss_mib"]) / max(1, auto_c - lo["c"]))
            fit_c = int(auto_c + (0.85 * total - hi["rss_mib"]) / per_tok) if per_tok > 0 else train
            cand = min(train, fit_c)
            cand = cand - cand % 256
            emit("ctx_predict", model=name, per_tok_kib=round(per_tok * 1024, 2), total_mib=total, predicted_max=cand)
            if cand > auto_c:
                r = _probe(cand, "ctxmax")
                if r.get("ok"):
                    best = cand
        emit("ctx_max", model=name, auto_c=auto_c, n_ctx_train=train, max_loaded=best)
    if not a.keep_models:
        try:
            from huggingface_hub import scan_cache_dir
            for rp in scan_cache_dir().repos:
                if rp.repo_id == repo:
                    shutil.rmtree(rp.repo_path, ignore_errors=True)
        except Exception as e:
            emit("cleanup", err=repr(e))


for spec in a.model:
    t0 = time.time()
    try:
        run_model(spec)
    except Exception:
        emit("model_err", spec=spec, err=traceback.format_exc()[-2000:])
    emit("model_done", spec=spec, secs=round(time.time() - t0, 1))
print("=== DRIVER DONE ===", flush=True)
