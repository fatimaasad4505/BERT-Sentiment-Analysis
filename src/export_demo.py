"""Phase 5A: export the final transformers for the CPU demo, prove the copy is equivalent, time it.

    python -m src.export_demo export [--force]
    python -m src.export_demo verify
    python -m src.export_demo timing
    python -m src.export_demo export-baselines [--force]     (Phase 5B)
    python -m src.export_demo verify-baselines
    python -m src.export_demo timing-baselines

Nothing here trains, touches `models/bert/` (read-only) or reads the test split (validation only).
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    BASELINE_EXPLAIN_MAX_WORDS,
    BASELINES_MODELS_DIR,
    BASELINES_RESULTS_DIR,
    BERT_RUNS_DIR,
    DEMO_ALL_KEYS,
    DEMO_BASELINE_KEYS,
    DEMO_MODEL_KEYS,
    DEMO_MODELS_DIR,
    DEMO_RESULTS_DIR,
    EXPLAIN_CAP_CANDIDATES,
    EXPLAIN_RESULTS_DIR,
    EXPLAIN_TIME_LIMIT_S,
    HF_MODEL_NAMES,
    INFER_BATCH_CPU,
    LABEL_NAMES,
    MODEL_DISPLAY_NAMES,
    ROOT,
    SEED,
    TEST_DONE_MARKER,
    TEST_RESULTS_DIR,
    ensure_dirs,
)
from src.inference import resolve_run, sha256_file, weight_files

_resolve_run = resolve_run  # module-level alias so tests can monkeypatch
OMITTED_FILES = ["training_args.bin"]  # training-only pickle, not shipped with the demo model
TEST_METRIC_COLUMNS = (
    "accuracy", "accuracy_ci_low", "accuracy_ci_high", "precision", "recall",
    "f1", "f1_ci_low", "f1_ci_high", "roc_auc",
)
# equivalence tolerances (task 7); never loosen
TOL_EXPORT_VS_ORIGINAL = 1e-6
TOL_PREDICT_ONE_VS_BATCH = 1e-4
TOL_STORED_MEDIAN = 1e-3
MAX_STORED_PRED_DIFF = 1


def _write_json(path: Path, obj: Any) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def _read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _git_commit() -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, encoding="utf-8", check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                               text=True, encoding="utf-8", check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")


def _find_fingerprint(fps: dict[str, str], model_dir: Path, file: Path) -> str | None:
    """Fingerprint of `file` in a `{path: sha256}` dict, matched by normalised path or by file name."""
    wanted = {PurePosixPath((model_dir / file.name).as_posix()).as_posix(), file.name}
    for key, sha in fps.items():
        norm = PurePosixPath(str(key).replace("\\", "/")).as_posix()
        if norm in wanted or PurePosixPath(norm).name == file.name:
            return sha
    return None


def export_demo_model(model_key: str, force: bool = False) -> Path:
    """Copy `models/bert/<run_id>/` byte for byte to `DEMO_MODELS_DIR/<key>` and add `demo_config.json`."""
    import torch
    import transformers

    run = _resolve_run(model_key)
    run_id, src_dir = run["run_id"], Path(run["model_dir"])
    out_dir = DEMO_MODELS_DIR / model_key
    if out_dir.exists():
        if not force:
            raise FileExistsError(f"{out_dir} exists; pass force=True (--force) to replace it")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    for f in sorted(src_dir.iterdir()):
        if f.is_file() and f.name not in OMITTED_FILES:
            shutil.copy2(f, out_dir / f.name)

    # labels: rewrite the copy's config.json only if id2label / label2id differ from LABEL_NAMES
    cfg_path = out_dir / "config.json"
    cfg = _read_json(cfg_path)
    want_id2label = {str(k): v for k, v in LABEL_NAMES.items()}
    want_label2id = {v: k for k, v in LABEL_NAMES.items()}
    config_rewritten = cfg.get("id2label") != want_id2label or cfg.get("label2id") != want_label2id
    if config_rewritten:
        cfg["id2label"], cfg["label2id"] = want_id2label, want_label2id
        _write_json(cfg_path, cfg)
    print(f"[{model_key}] config.json {'rewritten (labels differed)' if config_rewritten else 'byte-identical to the original'}")

    # fingerprint check against the Phase 4 test-evaluation marker
    weights = weight_files(out_dir)
    if not weights:
        shutil.rmtree(out_dir)
        raise RuntimeError(f"No weight file was copied for {model_key!r}")
    fps = _read_json(TEST_DONE_MARKER)["model_fingerprints"][model_key]
    sha_by_file = {w.name: sha256_file(w) for w in weights}
    for w in weights:
        expected = _find_fingerprint(fps, src_dir, w)
        if expected is None:
            shutil.rmtree(out_dir)
            raise RuntimeError(f"fingerprint not found for {w.name} of {model_key!r} in {TEST_DONE_MARKER.name}")
        if sha_by_file[w.name] != expected:
            shutil.rmtree(out_dir)
            raise RuntimeError(f"sha256 mismatch for {w.name} of {model_key!r}: {sha_by_file[w.name]} != {expected}")

    run_cfg = _read_json(BERT_RUNS_DIR / run_id / "config.json")
    metrics = pd.read_csv(TEST_RESULTS_DIR / "test_metrics.csv", encoding="utf-8").set_index("model").loc[model_key]
    eff = pd.read_csv(TEST_RESULTS_DIR / "efficiency.csv", encoding="utf-8").set_index("model").loc[model_key]
    demo_cfg = {
        "model_key": model_key,
        "display_name": MODEL_DISPLAY_NAMES[model_key],
        "base_model": HF_MODEL_NAMES[model_key],
        "run_id": run_id,
        "max_len": int(run_cfg["max_len"]),
        "strategy": str(run_cfg["strategy"]),
        "label_names": {str(k): v for k, v in LABEL_NAMES.items()},
        "decision_rule": "positive if P(positive) >= 0.5",
        "test": {c: float(metrics[c]) for c in TEST_METRIC_COLUMNS},
        "val": {"accuracy": float(metrics["val_accuracy"]), "f1": float(metrics["val_f1"])},
        "cpu_ms_per_1k_phase4": float(eff["cpu_ms_per_1k"]),
        "model_size_mb": float(eff["model_size_mb"]),
        "weights_sha256": sha_by_file,
        "omitted_files": list(OMITTED_FILES),
        "explain_max_words": None,  # filled by `timing`
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    _write_json(out_dir / "demo_config.json", demo_cfg)
    return out_dir


# ======================================================================= verification
def _val_subset(n: int = 200) -> pd.DataFrame:
    from src.data import load_splits, make_debug_subset

    return make_debug_subset(load_splits(("val",))["val"], n, seed=SEED)


def verify_demo_export() -> dict[str, Any]:
    """Equivalence checks on 200 validation reviews (CPU, fp32). Writes results/demo/export_check.json."""
    from src.demo_model import load_demo_model, predict_one
    from src.inference import load_transformer, predict_transformer
    from src.robustness import robustness_frame

    sub = _val_subset(200)
    texts = list(sub["text_clean"])
    rob = robustness_frame()
    rob_saved = pd.read_csv(EXPLAIN_RESULTS_DIR / "robustness_predictions.csv", encoding="utf-8").set_index("item_id")
    report: dict[str, Any] = {
        "n_val_reviews": len(sub), "device": "cpu", "dtype": "float32", "seed": SEED, "models": {},
        "tolerances": {
            "export_vs_original_max_abs_dprob": TOL_EXPORT_VS_ORIGINAL,
            "stored_max_differing_predictions": MAX_STORED_PRED_DIFF,
            "stored_median_abs_dprob": TOL_STORED_MEDIAN,
            "predict_one_vs_batch_max_abs_dprob": TOL_PREDICT_ONE_VS_BATCH,
        },
    }
    all_pass = True
    for key in DEMO_MODEL_KEYS:
        model, tok, info = load_transformer(key, "cpu")
        dm = load_demo_model(key, DEMO_MODELS_DIR / key)
        p0, q0, _ = predict_transformer(model, tok, texts, info["max_len"], info["strategy"], INFER_BATCH_CPU, "cpu", False)
        p1, q1, _ = predict_transformer(dm.model, dm.tokenizer, texts, dm.max_len, dm.strategy, INFER_BATCH_CPU, "cpu", False)
        a = {"n_pred_differ": int((p0 != p1).sum()), "max_abs_dprob": float(np.abs(q0 - q1).max())}
        a["pass"] = a["n_pred_differ"] == 0 and a["max_abs_dprob"] <= TOL_EXPORT_VS_ORIGINAL

        stored = pd.read_parquet(BERT_RUNS_DIR / info["run_id"] / "val_predictions.parquet")
        mine = pd.DataFrame({"review_id": sub["review_id"], "pred": p1, "prob_pos": q1})
        j = mine.merge(stored[["review_id", "pred", "prob_pos"]], on="review_id", suffixes=("", "_stored"), validate="1:1")
        if len(j) != len(sub):
            raise RuntimeError(f"{key}: only {len(j)} of {len(sub)} reviews found in val_predictions.parquet")
        d = (j["prob_pos"] - j["prob_pos_stored"]).abs()
        b = {"n_pred_differ": int((j["pred"] != j["pred_stored"]).sum()), "median_abs_dprob": float(d.median()),
             "max_abs_dprob": float(d.max())}
        b["pass"] = b["n_pred_differ"] <= MAX_STORED_PRED_DIFF and b["median_abs_dprob"] <= TOL_STORED_MEDIAN

        one = [predict_one(dm, t) for t in sub["text"]]  # raw text: what the demo user types
        q_one = np.array([r["prob_pos"] for r in one])
        c = {"n_pred_differ": int((np.array([r["pred"] for r in one]) != p1).sum()),
             "max_abs_dprob": float(np.abs(q_one - q1).max())}
        c["pass"] = c["max_abs_dprob"] <= TOL_PREDICT_ONE_VS_BATCH

        rows = []
        for r in rob.itertuples():
            res = predict_one(dm, r.text)
            saved = rob_saved.loc[r.item_id]
            rows.append((res["pred"], int(saved[f"pred_{key}"]), abs(res["prob_pos"] - float(saved[f"score_{key}"]))))
        dd = {"n_sentences": len(rows), "n_pred_differ": sum(x != y for x, y, _ in rows),
              "max_abs_dprob_info": float(max(z for _, _, z in rows))}
        dd["pass"] = dd["n_pred_differ"] == 0

        report["models"][key] = {"run_id": info["run_id"], "a_export_vs_original": a, "b_export_vs_stored_phase3": b,
                                 "c_predict_one_vs_batch": c, "d_robustness_vs_phase4": dd}
        all_pass &= a["pass"] and b["pass"] and c["pass"] and dd["pass"]
    report["all_pass"] = bool(all_pass)
    DEMO_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(DEMO_RESULTS_DIR / "export_check.json", report)
    return report


# ======================================================================= timing
def _cpu_name() -> str:
    import platform

    name = platform.processor()
    try:  # friendlier name on Windows
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             check=False, capture_output=True, text=True, encoding="utf-8", timeout=20).stdout.strip()
        return f"{out} ({name})" if out else name
    except (OSError, subprocess.SubprocessError):
        return name


def _first_n_words(text: str, n: int) -> str:
    from src.explain import segment_text

    out, seen = [], 0
    for seg, kind in segment_text(text):
        if kind == "word":
            seen += 1
            if seen > n:
                break
        out.append(seg)
    return "".join(out).rstrip()


def time_demo() -> dict[str, Any]:
    """CPU-only latency and explanation timings; sets `explain_max_words` in each demo_config.json."""
    import torch

    from src.bert_data import encode_texts
    from src.data import load_splits
    from src.demo_model import load_demo_model, predict_one
    from src.explain import occlusion_highlights, segment_text

    val = load_splits(("val",))["val"].sort_values("review_id").reset_index(drop=True)
    dms = {k: load_demo_model(k, DEMO_MODELS_DIR / k) for k in DEMO_MODEL_KEYS}
    n_tok = np.array(encode_texts(list(val["text_clean"]), dms[DEMO_MODEL_KEYS[0]].tokenizer,
                                  dms[DEMO_MODEL_KEYS[0]].max_len, dms[DEMO_MODEL_KEYS[0]].strategy)["n_tokens"])
    near = int(np.argmin(np.abs(n_tok - 222)))  # first minimum = lowest review_id (val sorted)
    over = np.where(n_tok > 512)[0]
    long_i = int(over[np.argmin(n_tok[over])])
    inputs = {
        "short_sentence": ("The movie was good.", None),
        "n_tokens_closest_to_222": (val.loc[near, "text_clean"], val.loc[near, "review_id"]),
        "shortest_over_512_tokens": (val.loc[long_i, "text_clean"], val.loc[long_i, "review_id"]),
    }
    n_words = val["text_clean"].map(lambda t: sum(k == "word" for _, k in segment_text(t))).to_numpy()
    cand = np.where(n_words >= 150)[0]
    base_i = int(cand[np.argmin(n_words[cand])])
    base_text, base_id = val.loc[base_i, "text_clean"], val.loc[base_i, "review_id"]

    result: dict[str, Any] = {
        "cpu": _cpu_name(), "torch_threads": torch.get_num_threads(), "torch_version": torch.__version__,
        "explain_time_limit_s": EXPLAIN_TIME_LIMIT_S, "explain_base_review_id": base_id,
        "explain_base_review_words": int(n_words[base_i]), "predict": {}, "explain": {}, "explain_max_words": {},
    }
    for key, dm in dms.items():
        result["predict"][key] = {}
        for name, (text, rid) in inputs.items():
            for _ in range(2):
                predict_one(dm, text)
            lat = [predict_one(dm, text)["latency_ms"] for _ in range(20)]
            result["predict"][key][name] = {
                "review_id": rid, "n_tokens": predict_one(dm, text)["n_tokens"],
                "median_ms": statistics.median(lat), "min_ms": min(lat), "max_ms": max(lat),
            }
        result["explain"][key] = {}
        for n in EXPLAIN_CAP_CANDIDATES:
            text = _first_n_words(base_text, n)
            occlusion_highlights(text, dm.model, dm.tokenizer, dm.max_len, dm.strategy, "cpu", n)  # warm-up
            t0 = time.perf_counter()
            occlusion_highlights(text, dm.model, dm.tokenizer, dm.max_len, dm.strategy, "cpu", n)
            result["explain"][key][str(n)] = time.perf_counter() - t0
            print(f"[{key}] explain N={n}: {result['explain'][key][str(n)]:.2f} s", flush=True)
        ok = [n for n in EXPLAIN_CAP_CANDIDATES if result["explain"][key][str(n)] <= EXPLAIN_TIME_LIMIT_S]
        result["explain_max_words"][key] = max(ok) if ok else None
    DEMO_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(DEMO_RESULTS_DIR / "cpu_timing.json", result)
    missing = [k for k, v in result["explain_max_words"].items() if v is None]
    if missing:
        raise RuntimeError(f"No explanation cap in {EXPLAIN_CAP_CANDIDATES} is within "
                           f"{EXPLAIN_TIME_LIMIT_S}s for {missing}: stop and ask")
    for key, n in result["explain_max_words"].items():
        path = DEMO_MODELS_DIR / key / "demo_config.json"
        cfg = _read_json(path)
        cfg["explain_max_words"] = int(n)
        _write_json(path, cfg)
    return result


# ======================================================================= Phase 5B: classical baselines
PHASE5A_COMMIT = "b20d7b7"
TOL_B_EXPORT_VS_ORIGINAL = 1e-9
TOL_B_EXPORT_VS_STORED = 1e-6
TOL_B_ONE_VS_BATCH = 1e-9
BASELINE_SCORE_KIND = {"lr": "log_odds", "nb": "log_odds", "svm": "margin"}


def _pipeline_summary(pipeline: Any) -> dict[str, Any]:
    tf, clf = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    clf_params = {k: getattr(clf, k) for k in ("C", "alpha") if hasattr(clf, k)}
    return {
        "steps": list(pipeline.named_steps),
        "tfidf": {"ngram_range": list(tf.ngram_range), "max_features": tf.max_features,
                  "sublinear_tf": bool(tf.sublinear_tf)},
        "clf": {"class": type(clf).__name__, **{k: float(v) for k, v in clf_params.items()},
                "classes": [int(c) for c in clf.classes_]},
    }


def export_baseline_model(key: str, force: bool = False) -> Path:
    """Copy `models/baselines/<key>.joblib` byte for byte to `DEMO_MODELS_DIR/<key>/model.joblib` + demo_config.json."""
    import joblib
    import sklearn

    out_dir = DEMO_MODELS_DIR / key
    if out_dir.exists():
        if not force:
            raise FileExistsError(f"{out_dir} exists; pass force=True (--force) to replace it")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    src_file = BASELINES_MODELS_DIR / f"{key}.joblib"
    shutil.copy2(src_file, out_dir / "model.joblib")
    sha = sha256_file(out_dir / "model.joblib")
    fps = _read_json(TEST_DONE_MARKER)["model_fingerprints"][key]
    expected = _find_fingerprint(fps, BASELINES_MODELS_DIR, src_file)
    if expected is None or sha != expected:
        shutil.rmtree(out_dir)
        raise RuntimeError(f"sha256 mismatch for baseline {key!r}: {sha} != {expected}")
    pipeline = joblib.load(out_dir / "model.joblib")
    metrics = pd.read_csv(TEST_RESULTS_DIR / "test_metrics.csv", encoding="utf-8").set_index("model").loc[key]
    eff = pd.read_csv(TEST_RESULTS_DIR / "efficiency.csv", encoding="utf-8").set_index("model").loc[key]
    cfg = {
        "model_key": key,
        "display_name": MODEL_DISPLAY_NAMES[key],
        "kind": "classical",
        "input": "clean_classical(text)",
        "pipeline": _pipeline_summary(pipeline),
        "score_kind": BASELINE_SCORE_KIND[key],
        "decision_rule": "the model's own predict",
        "test": {c: float(metrics[c]) for c in TEST_METRIC_COLUMNS},
        "val": {"accuracy": float(metrics["val_accuracy"]), "f1": float(metrics["val_f1"])},
        "cpu_ms_per_1k_phase4": float(eff["cpu_ms_per_1k"]),
        "model_size_mb": float(eff["model_size_mb"]),
        "sklearn_version": sklearn.__version__,
        "weights_sha256": {"model.joblib": sha},
        "explain_max_words": BASELINE_EXPLAIN_MAX_WORDS,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
    }
    _write_json(out_dir / "demo_config.json", cfg)
    return out_dir


def patch_transformer_configs() -> None:
    """Add `kind`/`score_kind` and the 5A commit hash to the transformer demo configs (nothing else)."""
    for key in DEMO_MODEL_KEYS:
        path = DEMO_MODELS_DIR / key / "demo_config.json"
        cfg = _read_json(path)
        cfg["kind"] = "transformer"
        cfg["score_kind"] = "log_odds"
        cfg["git_commit"] = PHASE5A_COMMIT
        _write_json(path, cfg)


def _stack_val() -> pd.DataFrame:
    from src.data import load_splits

    return load_splits(("val",))["val"].sort_values("review_id").reset_index(drop=True)


def verify_baseline_export() -> dict[str, Any]:
    """Equivalence checks on validation (CPU). Writes results/demo/baseline_export_check.json."""
    import sklearn

    from src.data import make_debug_subset
    from src.demo_baselines import baseline_scores, load_demo_baseline, predict_one_baseline
    from src.demo_registry import RESULT_KEYS, compare_all, load_any
    from src.inference import load_baseline, predict_baseline
    from src.robustness import robustness_frame

    val = _stack_val()
    raw = list(val["text"])
    stored = pd.read_parquet(BASELINES_RESULTS_DIR / "val_predictions.parquet")
    sub = make_debug_subset(val, 200, seed=SEED)
    rob = robustness_frame()
    rob_saved = pd.read_csv(EXPLAIN_RESULTS_DIR / "robustness_predictions.csv", encoding="utf-8").set_index("item_id")
    report: dict[str, Any] = {
        "n_val_reviews": len(val), "sklearn_version": sklearn.__version__, "seed": SEED,
        "tolerances": {"a_max_abs_dscore": TOL_B_EXPORT_VS_ORIGINAL, "b_max_abs_dscore": TOL_B_EXPORT_VS_STORED,
                       "c_max_abs_dscore": TOL_B_ONE_VS_BATCH},
        "models": {},
    }
    all_pass = True
    for key in DEMO_BASELINE_KEYS:
        db = load_demo_baseline(key, DEMO_MODELS_DIR / key)
        pred_x, prob_x, score_x = baseline_scores(db, raw)
        cmp_x = prob_x if prob_x is not None else score_x  # what Phase 2 called `score`
        pred_o, score_o = predict_baseline(load_baseline(key), raw)
        a = {"n_pred_differ": int((pred_x != pred_o).sum()), "max_abs_dscore": float(np.abs(cmp_x - score_o).max())}
        a["pass"] = a["n_pred_differ"] == 0 and a["max_abs_dscore"] <= TOL_B_EXPORT_VS_ORIGINAL

        mine = pd.DataFrame({"review_id": val["review_id"], "pred": pred_x, "cmp": cmp_x})
        j = mine.merge(stored[["review_id", f"pred_{key}", f"score_{key}"]], on="review_id", validate="1:1")
        if len(j) != len(val):
            raise RuntimeError(f"{key}: only {len(j)} of {len(val)} validation reviews in val_predictions.parquet")
        b = {"n_pred_differ": int((j["pred"] != j[f"pred_{key}"]).sum()),
             "max_abs_dscore": float((j["cmp"] - j[f"score_{key}"]).abs().max())}
        b["pass"] = b["n_pred_differ"] == 0 and b["max_abs_dscore"] <= TOL_B_EXPORT_VS_STORED

        idx = val.reset_index().set_index("review_id").loc[sub["review_id"], "index"].to_numpy()
        one = [predict_one_baseline(db, t) for t in sub["text"]]
        c = {"n_pred_differ": int((np.array([r["pred"] for r in one]) != pred_x[idx]).sum()),
             "max_abs_dscore": float(np.abs(np.array([r["score"] for r in one]) - score_x[idx]).max()),
             "keys_match_contract": all(set(r) <= set(RESULT_KEYS) for r in one)}
        c["pass"] = c["n_pred_differ"] == 0 and c["max_abs_dscore"] <= TOL_B_ONE_VS_BATCH and c["keys_match_contract"]

        entry = {"a_export_vs_original": a, "b_export_vs_stored_phase2": b, "c_predict_one_vs_batch": c}
        all_pass &= a["pass"] and b["pass"] and c["pass"]
        if key == "svm":
            pr, _, _ = baseline_scores(db, list(rob["text"]))
            saved = rob_saved.loc[rob["item_id"], "pred_svm"].to_numpy()
            d = {"n_sentences": len(rob), "n_pred_differ": int((pr != saved).sum())}
            d["pass"] = d["n_pred_differ"] == 0
            entry["d_robustness_vs_phase4"] = d
            all_pass &= d["pass"]
        report["models"][key] = entry

    models = {k: load_any(k) for k in DEMO_ALL_KEYS}
    df = compare_all(models, "The movie was good.")
    nan_cols = [c for c in df.columns if df[c].isna().any()]
    e = {"n_rows": len(df), "models_in_order": list(df["Model"]), "missing_columns": nan_cols,
         "svm_confidence": str(df.loc[df["Model"] == MODEL_DISPLAY_NAMES["svm"], "Confidence"].iloc[0])}
    e["pass"] = (len(df) == 5 and list(df["Model"]) == [MODEL_DISPLAY_NAMES[k] for k in DEMO_ALL_KEYS]
                 and not nan_cols)
    report["e_compare_all"] = e
    all_pass &= e["pass"]
    report["all_pass"] = bool(all_pass)
    DEMO_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(DEMO_RESULTS_DIR / "baseline_export_check.json", report)
    return report


def time_baselines() -> dict[str, Any]:
    """CPU timings of predict_one_baseline (3 inputs) and one 300-word explanation per baseline."""
    from src.demo_baselines import explain_one_baseline, load_demo_baseline, predict_one_baseline
    from src.explain import segment_text

    timing_path = DEMO_RESULTS_DIR / "cpu_timing.json"
    timing = _read_json(timing_path)
    val = _stack_val().set_index("review_id", drop=False)
    spec = timing["predict"]["bert"]  # same inputs as 5A: review ids stored there
    inputs = {name: ("The movie was good." if v["review_id"] is None else val.loc[v["review_id"], "text_clean"])
              for name, v in spec.items()}
    n_words = val["text_clean"].map(lambda t: sum(k == "word" for _, k in segment_text(t)))
    cand = n_words[n_words >= BASELINE_EXPLAIN_MAX_WORDS]
    base_id = cand.idxmin()  # first minimum = lowest review_id (sorted)
    base_text = _first_n_words(val.loc[base_id, "text_clean"], BASELINE_EXPLAIN_MAX_WORDS)
    out: dict[str, Any] = {"explain_base_review_id": base_id, "explain_words": BASELINE_EXPLAIN_MAX_WORDS,
                           "explain_time_limit_s": EXPLAIN_TIME_LIMIT_S, "predict": {}, "explain_s": {}}
    for key in DEMO_BASELINE_KEYS:
        db = load_demo_baseline(key, DEMO_MODELS_DIR / key)
        out["predict"][key] = {}
        for name, text in inputs.items():
            for _ in range(2):
                predict_one_baseline(db, text)
            lat = [predict_one_baseline(db, text)["latency_ms"] for _ in range(20)]
            out["predict"][key][name] = {"median_ms": statistics.median(lat), "min_ms": min(lat), "max_ms": max(lat)}
        t0 = time.perf_counter()
        explain_one_baseline(db, base_text, BASELINE_EXPLAIN_MAX_WORDS)
        out["explain_s"][key] = time.perf_counter() - t0
        print(f"[{key}] explain N={BASELINE_EXPLAIN_MAX_WORDS}: {out['explain_s'][key]:.2f} s", flush=True)
    timing["baselines"] = out
    _write_json(timing_path, timing)
    slow = [k for k, v in out["explain_s"].items() if v > EXPLAIN_TIME_LIMIT_S]
    if slow:
        raise RuntimeError(f"Explanation of {BASELINE_EXPLAIN_MAX_WORDS} words exceeds {EXPLAIN_TIME_LIMIT_S}s for {slow}: stop and ask")
    return out


# ======================================================================= CLI
def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5A demo export, verification and CPU timing")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_exp = sub.add_parser("export", help="copy the final models to models/demo/")
    p_exp.add_argument("--force", action="store_true")
    p_bexp = sub.add_parser("export-baselines", help="copy NB/LR/SVM to models/demo/ (Phase 5B)")
    p_bexp.add_argument("--force", action="store_true")
    sub.add_parser("verify-baselines", help="baseline equivalence checks on validation")
    sub.add_parser("timing-baselines", help="baseline CPU latency and 300-word explanation time")
    sub.add_parser("verify", help="equivalence checks on 200 validation reviews")
    sub.add_parser("timing", help="CPU latency and explanation word limits")
    args = parser.parse_args()
    ensure_dirs()
    if args.cmd == "export":
        for key in DEMO_MODEL_KEYS:
            print(f"exported {key} -> {export_demo_model(key, force=args.force)}")
    elif args.cmd == "export-baselines":
        for key in DEMO_BASELINE_KEYS:
            print(f"exported {key} -> {export_baseline_model(key, force=args.force)}")
        patch_transformer_configs()
        print("transformer demo configs: added kind/score_kind, git_commit -> " + PHASE5A_COMMIT)
    elif args.cmd == "verify-baselines":
        rep = verify_baseline_export()
        print(json.dumps(rep, indent=2))
        if not rep["all_pass"]:
            raise SystemExit("verification FAILED: stop and ask")
    elif args.cmd == "timing-baselines":
        print(json.dumps(time_baselines(), indent=2))
    elif args.cmd == "verify":
        rep = verify_demo_export()
        print(json.dumps(rep, indent=2))
        if not rep["all_pass"]:
            raise SystemExit("verification FAILED: stop and ask")
    else:
        print(json.dumps(time_demo(), indent=2))


if __name__ == "__main__":
    main()
