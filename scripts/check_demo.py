"""Check that this machine can run the demo and reproduces the build-time predictions exactly.

Usage: python scripts/check_demo.py     (exit code 0 = all PASS)
Works offline. Never touches the test split.
"""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gradio
import sklearn
import torch
import transformers

from src.config import DEMO_ALL_KEYS, DEMO_MODELS_DIR
from src.demo_registry import explain_any, load_any, predict_any
from src.explain import segment_text

EXPLAIN_WARN_S = 30.0
rows: list[tuple[str, str, str]] = []  # (check, PASS/FAIL, detail)


def add(name: str, ok: bool, detail: str = "") -> bool:
    rows.append((name, "PASS" if ok else "FAIL", detail))
    return ok


def cpu_name() -> str:
    try:


        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"],
                             capture_output=True, text=True, timeout=20, check=False).stdout.strip()
        if out:
            return out
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "unknown"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    print(f"Python        {sys.version.split()[0]}")
    print(f"torch         {torch.__version__}  (CPU-only build: {'+cpu' in torch.__version__})")
    print(f"transformers  {transformers.__version__}")
    print(f"scikit-learn  {sklearn.__version__}")
    print(f"gradio        {gradio.__version__}")
    print(f"CPU           {cpu_name()}  ({os.cpu_count()} logical cores, torch threads {torch.get_num_threads()})")
    print(f"CUDA present  {torch.cuda.is_available()}  (not used: the demo always runs on CPU)")

    configs: dict[str, dict] = {}
    for key in DEMO_ALL_KEYS:
        folder = DEMO_MODELS_DIR / key
        cfg_path = folder / "demo_config.json"
        if not cfg_path.exists():
            add(f"{key}: folder", False, f"missing {folder}")
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        configs[key] = cfg
        bad = [n for n, want in cfg["weights_sha256"].items()
               if not (folder / n).exists() or sha256(folder / n) != want]
        add(f"{key}: files sha256", not bad, "ok" if not bad else f"mismatch: {bad}")
        if cfg.get("kind") == "classical":
            add(f"{key}: sklearn version", sklearn.__version__ == cfg["sklearn_version"],
                f"installed {sklearn.__version__}, needs {cfg['sklearn_version']}")

    examples = json.loads((ROOT / "app" / "examples.json").read_text(encoding="utf-8"))
    models = {}
    for key in configs:
        try:
            models[key] = load_any(key)
        except Exception as exc:  # noqa: BLE001
            add(f"{key}: load", False, f"{type(exc).__name__}: {exc}")
    timings: dict[str, tuple[float, float, int]] = {}
    for key, m in models.items():
        wrong = []
        for e in examples:
            got = predict_any(m, e["text"])["label"]
            if got != e["predictions_at_build"][key]:
                wrong.append(f"{e['id']}: {got} != {e['predictions_at_build'][key]}")
        add(f"{key}: 6 examples match build", not wrong, "ok" if not wrong else "; ".join(wrong))

        base = examples[0]["text"]
        lat = []
        for _ in range(5):
            lat.append(predict_any(m, base)["latency_ms"])
        limit = int(m.info["explain_max_words"])
        words, count = [], 0
        for seg, kind in segment_text(examples[-1]["text"]):
            if kind == "word":
                if count == limit:
                    break
                count += 1
            words.append(seg)
        t0 = time.perf_counter()
        explain_any(m, "".join(words).strip(), limit)
        timings[key] = (statistics.median(lat), time.perf_counter() - t0, limit)

    w = max(len(r[0]) for r in rows)
    print("\nChecks")
    for name, status, detail in rows:
        print(f"  {name:<{w}}  {status}  {detail}")
    print("\nTimings (this machine)")
    print(f"  {'model':<12}{'predict (median of 5)':>24}{'explain at word limit':>30}")
    for key, (p, e, limit) in timings.items():
        print(f"  {key:<12}{p:>21.0f} ms{e:>20.1f} s ({limit} words)")
        if key in ("bert", "distilbert") and e > EXPLAIN_WARN_S:
            print(f"  WARNING: {key} explanations take {e:.0f} s here; use DistilBERT or a TF-IDF model "
                  "for 'Explain words' during the presentation.")
    failed = [r for r in rows if r[1] == "FAIL"]
    print(f"\n{'ALL CHECKS PASSED' if not failed else f'{len(failed)} CHECK(S) FAILED - read the FAIL rows above'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
