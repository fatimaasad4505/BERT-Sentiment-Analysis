"""One BERT / DistilBERT fine-tuning run (resumable) plus the speed benchmark.

Runs only from the shell (``python -m src.train ...`` or via ``src.experiments``), never in a notebook.
Phase 3 rule: only the train and val splits are ever loaded here.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    BERT_RESULTS_DIR,
    HF_MODEL_NAMES,
    LABEL_NAMES,
    LEARNING_CURVE_SIZES,
    MAX_LEN,
    MIN_FREE_VRAM_GB,
    ROOT,
    SEED,
    TRAIN_DEFAULTS,
    TRUNCATION_STRATEGIES,
)
from src.data import load_splits, make_debug_subset
from src.evaluate import classification_metrics

SMOKE_ROWS = 200
SMOKE_STEPS = 10


# --------------------------------------------------------------------------- config / schedule
def format_lr(lr: float) -> str:
    """2e-5 -> '2e-5', 5e-5 -> '5e-5', 3e-4 -> '3e-4'."""
    mantissa, exp = f"{lr:.0e}".split("e")
    return f"{mantissa}e{int(exp)}"


@dataclass
class RunConfig:
    model_key: str
    strategy: str
    max_len: int = MAX_LEN
    lr: float = TRAIN_DEFAULTS["lr"]
    seed: int = SEED
    n_train: int | None = None
    save_model: bool = True

    @property
    def run_id(self) -> str:
        rid = f"p3_{self.model_key}_L{self.max_len}_{self.strategy}_lr{format_lr(self.lr)}_s{self.seed}"
        return rid if self.n_train is None else f"{rid}_n{self.n_train}"


def schedule(
    n_train: int,
    per_device_train: int,
    grad_accum: int,
    epochs: int,
    evals_per_epoch: int,
    warmup_fraction: float,
    max_logging_steps: int,
) -> dict[str, int]:
    steps_per_epoch = math.ceil(n_train / (per_device_train * grad_accum))
    total_steps = steps_per_epoch * epochs
    eval_steps = max(1, math.ceil(steps_per_epoch / evals_per_epoch))
    return {
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "warmup_steps": math.ceil(warmup_fraction * total_steps),
        "eval_steps": eval_steps,
        "logging_steps": min(max_logging_steps, eval_steps),
    }


def _default_schedule(n_train: int) -> dict[str, int]:
    d = TRAIN_DEFAULTS
    return schedule(
        n_train, d["per_device_train"], d["grad_accum"], d["epochs"], d["evals_per_epoch"],
        d["warmup_fraction"], d["max_logging_steps"],
    )


# --------------------------------------------------------------------------- environment
def _nvidia_smi_processes() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"],
            capture_output=True, text=True, encoding="utf-8", check=False,
        ).stdout.strip()
    except OSError:
        return "(nvidia-smi not available)"


def check_environment(min_free_gb: float = MIN_FREE_VRAM_GB) -> None:
    """Abort (SystemExit) if CUDA is missing or free VRAM is below `min_free_gb`. No CPU fallback."""
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Phase 3 never trains on CPU; aborting.")
    free, _total = torch.cuda.mem_get_info()
    free_gb = free / 1024**3
    if free_gb < min_free_gb:
        raise SystemExit(
            f"Only {free_gb:.2f} GB of VRAM is free (need >= {min_free_gb} GB). "
            f"Close Ollama / other GPU apps and retry.\nGPU processes:\n{_nvidia_smi_processes()}"
        )


def _git_commit() -> str:
    from src.baselines import _git_commit as g

    return g()


def _versions() -> dict[str, str]:
    import accelerate
    import datasets
    import torch
    import transformers

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "accelerate": accelerate.__version__,
    }


# --------------------------------------------------------------------------- metrics / logging
def compute_metrics(eval_pred: Any) -> dict[str, float]:
    """Trainer metric hook: softmax -> P(positive); scalar metrics only."""
    logits, labels = eval_pred[0], eval_pred[1]
    if isinstance(logits, tuple):
        logits = logits[0]
    logits = np.asarray(logits, dtype=np.float64)
    z = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    prob_pos = probs[:, 1]
    pred = probs.argmax(axis=1)
    m = classification_metrics(labels, pred, prob_pos)
    return {k: m[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}


def _make_log_callback(run_dir: Path):
    from transformers import TrainerCallback

    class JsonlLogCallback(TrainerCallback):
        """Append every Trainer log dict to <run_dir>/train_log.jsonl and echo a one-line summary."""

        def __init__(self, run_dir: Path) -> None:
            self.path = Path(run_dir) / "train_log.jsonl"

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            rec = {**logs, "step": state.global_step, "ts": datetime.now(timezone.utc).isoformat()}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            short = " ".join(
                f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                for k, v in logs.items() if k in ("loss", "eval_loss", "eval_f1", "eval_accuracy",
                                                  "learning_rate", "epoch")
            )
            print(f"[step {state.global_step}] {short}", flush=True)

    return JsonlLogCallback(run_dir)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _dir_size_mb(path: Path) -> float | None:
    if not path.exists():
        return None
    return round(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1024**2, 1)


def run_paths(cfg: RunConfig, out_root: Path) -> tuple[Path, Path, Path]:
    out_root = Path(out_root)
    return (
        out_root / "results" / "bert" / "runs" / cfg.run_id,
        out_root / "data" / "checkpoints" / cfg.run_id,
        out_root / "models" / "bert" / cfg.run_id,
    )


def _training_args(output_dir: Path, **overrides: Any):
    """TrainingArguments for the installed transformers (v5: `train_sampling_strategy` replaces
    `group_by_length`)."""
    from transformers import TrainingArguments

    d = TRAIN_DEFAULTS
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": d["per_device_train"],
        "per_device_eval_batch_size": d["per_device_eval"],
        "gradient_accumulation_steps": d["grad_accum"],
        "num_train_epochs": d["epochs"],
        "weight_decay": d["weight_decay"],
        "lr_scheduler_type": "linear",
        "fp16": d["fp16"],
        "train_sampling_strategy": "group_by_length",
        "dataloader_num_workers": 0,
        "dataloader_pin_memory": True,
        "report_to": "none",
        "disable_tqdm": True,
    }
    kwargs.update(overrides)
    return TrainingArguments(**kwargs)


def make_trainer(**kwargs: Any):
    """`Trainer` whose eval/predict loader is sequential (dataset order).

    transformers v5 applies `train_sampling_strategy="group_by_length"` to the eval sampler too,
    which shuffles predict() output relative to the dataset. Sequential eval keeps predictions
    aligned with review_id / label and gives realistic (unsorted) inference timing.
    """
    from torch.utils.data import SequentialSampler
    from transformers import Trainer

    class SequentialEvalTrainer(Trainer):
        def _get_eval_sampler(self, eval_dataset):  # type: ignore[override]
            return SequentialSampler(eval_dataset)

    return SequentialEvalTrainer(**kwargs)


def _free_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- one run
def train_run(
    cfg: RunConfig, out_root: Path = ROOT, smoke: bool = False, force: bool = False
) -> dict[str, Any]:
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint

    from src.bert_data import build_datasets, load_pretrained

    out_root = Path(out_root).resolve()
    run_dir, ckpt_dir, model_dir = run_paths(cfg, out_root)
    metrics_path = run_dir / "metrics_val.json"

    if metrics_path.exists() and not force:
        print(f"skip {cfg.run_id}: metrics_val.json exists", flush=True)
        with open(metrics_path, encoding="utf-8") as f:
            return json.load(f)
    if force:
        for d in (run_dir, ckpt_dir, model_dir):
            shutil.rmtree(d, ignore_errors=True)

    if smoke:
        check_environment(min_free_gb=0)  # still never train on CPU
    else:
        check_environment()
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)

    splits = load_splits(("train", "val"))
    train_df, val_df = splits["train"], splits["val"]
    if smoke:
        train_df = make_debug_subset(train_df, cfg.n_train or SMOKE_ROWS, seed=SEED)
        val_df = make_debug_subset(val_df, SMOKE_ROWS, seed=SEED)  # only case where val is subset
    elif cfg.n_train:
        train_df = make_debug_subset(train_df, cfg.n_train, seed=SEED)

    sched = _default_schedule(len(train_df))
    extra: dict[str, Any] = {}
    if smoke:
        sched.update(eval_steps=5, logging_steps=1)
        extra = {"max_steps": SMOKE_STEPS}
    d = TRAIN_DEFAULTS

    ds, tokenizer = build_datasets(cfg.model_key, cfg.max_len, cfg.strategy, train_df, val_df)
    hf_name = HF_MODEL_NAMES[cfg.model_key]
    model = load_pretrained(
        AutoModelForSequenceClassification, hf_name, num_labels=2, id2label=LABEL_NAMES, label2id={v: k for k, v in LABEL_NAMES.items()}
    )
    args = _training_args(
        ckpt_dir,
        learning_rate=cfg.lr,
        warmup_steps=sched["warmup_steps"],
        eval_strategy="steps",
        eval_steps=sched["eval_steps"],
        save_strategy="steps",
        save_steps=sched["eval_steps"],
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_strategy="steps",
        logging_steps=sched["logging_steps"],
        seed=cfg.seed,
        data_seed=cfg.seed,
        **extra,
    )
    trainer = make_trainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["val"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=d["early_stopping_patience"]),
            _make_log_callback(run_dir),
        ],
    )

    last_ckpt = get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.exists() else None
    torch.cuda.reset_peak_memory_stats()
    try:
        if last_ckpt:
            print(f"resuming from {last_ckpt}", flush=True)
            result = trainer.train(resume_from_checkpoint=True)
        else:
            result = trainer.train()
    except torch.cuda.OutOfMemoryError as e:
        _write_json(run_dir / "FAILED_OOM.json", {"run_id": cfg.run_id, "error": str(e)})
        raise
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 3)

    # Best checkpoint is loaded now. Time one GPU prediction pass over validation.
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pred_out = trainer.predict(ds["val"])
    torch.cuda.synchronize()
    pred_s = time.perf_counter() - t0
    n_val = len(ds["val"])

    logits = np.asarray(pred_out.predictions, dtype=np.float64)
    z = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    prob_pos = probs[:, 1]
    pred = probs.argmax(axis=1)
    y = np.asarray(ds["val"]["labels"])
    if not np.array_equal(np.asarray(pred_out.label_ids), y):
        raise RuntimeError("predict() output is not in validation dataset order")
    val_metrics = classification_metrics(y, pred, prob_pos)

    state = trainer.state
    best_step = None
    if state.best_model_checkpoint:
        best_step = int(Path(state.best_model_checkpoint).name.split("-")[-1])
    best_epoch = next(
        (h.get("epoch") for h in state.log_history if "eval_f1" in h and h.get("step") == best_step),
        None,
    )
    n_tokens = np.asarray(ds["val"]["n_tokens"])

    _write_json(run_dir / "config.json", {
        **asdict(cfg), "run_id": cfg.run_id, "schedule": sched, "hf_model_name": hf_name,
        "train_defaults": d, "versions": _versions(), "gpu": torch.cuda.get_device_name(0),
        "git_commit": _git_commit(), "smoke": smoke,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    })
    _write_json(run_dir / "log_history.json", state.log_history)
    pd.DataFrame({
        "review_id": ds["val"]["review_id"], "label": y, "pred": pred,
        "prob_pos": prob_pos, "n_tokens": n_tokens,
    }).to_parquet(run_dir / "val_predictions.parquet", index=False)

    if cfg.save_model:
        trainer.save_model(str(model_dir))
        tokenizer.save_pretrained(str(model_dir))

    metrics: dict[str, Any] = {
        **val_metrics,
        "best_step": best_step,
        "best_epoch": best_epoch,
        "stopped_early": bool(state.global_step < state.max_steps),
        "train_time_s": round(float(result.metrics["train_runtime"]), 1),
        "val_inference_ms_per_1k_gpu": round(pred_s / n_val * 1e6, 1),
        "peak_vram_gb": peak_vram_gb,
        "n_train": len(train_df),
        "n_val": n_val,
        "pct_val_truncated": round(float((n_tokens > cfg.max_len).mean() * 100), 2),
        "model_size_mb": _dir_size_mb(model_dir) if cfg.save_model else None,
    }
    _write_json(metrics_path, metrics)  # completion marker, written last

    if not smoke and out_root == ROOT:
        from src.baselines import log_experiment

        log_experiment({
            "run_id": cfg.run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "phase": "3",
            "model": cfg.model_key,
            "params_json": json.dumps({
                "hf_model": hf_name, "strategy": cfg.strategy, "max_len": cfg.max_len, "lr": cfg.lr,
                "epochs": d["epochs"], "batch": d["per_device_train"], "seed": cfg.seed,
                "n_train": len(train_df),
            }),
            "n_train": len(train_df),
            "n_val": n_val,
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "train_time_s": metrics["train_time_s"],
            "predict_ms_per_1k": metrics["val_inference_ms_per_1k_gpu"],
            "model_size_mb": metrics["model_size_mb"],
            "git_commit": _git_commit(),
            "notes": f"GPU fp16 inference; best checkpoint step {best_step}",
        })

    shutil.rmtree(ckpt_dir, ignore_errors=True)
    del trainer, model
    _free_gpu()
    return metrics


# --------------------------------------------------------------------------- benchmark
def run_benchmark() -> dict[str, Any]:
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        DataCollatorWithPadding,
        TrainerCallback,
        set_seed,
    )

    from src.bert_data import build_datasets, load_pretrained

    check_environment()
    splits = load_splits(("train", "val"))
    sub = make_debug_subset(splits["train"], 2000, seed=SEED)
    val_df = splits["val"]
    bench: dict[str, Any] = {}

    class StepTimer(TrainerCallback):
        def __init__(self) -> None:
            self.t: list[float] = []

        def on_step_end(self, args, state, control, **kw):
            torch.cuda.synchronize()
            self.t.append(time.perf_counter())

    for key in ("bert", "distilbert"):
        set_seed(SEED)
        ds, tok = build_datasets(key, MAX_LEN, "head", sub, val_df)
        model = load_pretrained(
            AutoModelForSequenceClassification, HF_MODEL_NAMES[key], num_labels=2, id2label=LABEL_NAMES,
            label2id={v: k for k, v in LABEL_NAMES.items()},
        )
        timer = StepTimer()
        args = _training_args(
            ROOT / "data" / "checkpoints" / f"_bench_{key}",
            learning_rate=TRAIN_DEFAULTS["lr"], max_steps=40, eval_strategy="no",
            save_strategy="no", logging_strategy="no", seed=SEED, data_seed=SEED,
        )
        trainer = make_trainer(
            model=model, args=args, train_dataset=ds["train"], processing_class=tok,
            data_collator=DataCollatorWithPadding(tok), callbacks=[timer],
        )
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        trainer.train()
        peak = torch.cuda.max_memory_allocated() / 1024**3
        steps = np.diff(timer.t)  # step i+1 duration; steps 11..40 -> last 30 intervals
        s_per_step = float(np.mean(steps[-30:]))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        trainer.predict(ds["val"])
        torch.cuda.synchronize()
        val_pass_s = time.perf_counter() - t0
        bench[key] = {"s_per_step": round(s_per_step, 4), "val_pass_s": round(val_pass_s, 2),
                      "peak_vram_gb": round(peak, 2)}
        print(f"{key}: {bench[key]}", flush=True)
        del trainer, model
        _free_gpu()
        shutil.rmtree(ROOT / "data" / "checkpoints" / f"_bench_{key}", ignore_errors=True)

    n_full = len(splits["train"])
    plan = [
        ("bert_head", "bert", n_full), ("bert_head_tail", "bert", n_full),
        ("distilbert", "distilbert", n_full),
        *[(f"bert_curve_n{n}", "bert", n) for n in LEARNING_CURVE_SIZES],
    ]
    projections: dict[str, float] = {}
    for name, key, n in plan:
        sched = _default_schedule(n)
        n_evals = sched["total_steps"] // sched["eval_steps"]
        secs = (sched["total_steps"] * bench[key]["s_per_step"]
                + (n_evals + 1) * bench[key]["val_pass_s"])
        projections[name] = round(secs, 1)
    total_all = round(sum(projections.values()), 1)
    total_no_curve = round(sum(v for k, v in projections.items() if "curve" not in k), 1)
    out = {
        "measured": bench,
        "projected_s": projections,
        "projected_total_s": total_all,
        "projected_total_h": round(total_all / 3600, 3),
        "projected_total_no_curve_s": total_no_curve,
        "projected_total_no_curve_h": round(total_no_curve / 3600, 3),
        "assumptions": "no early stopping; evals = total_steps // eval_steps plus one final "
                       "prediction pass; checkpoint-save overhead and model loading not included",
    }
    _write_json(BERT_RESULTS_DIR / "benchmark.json", out)
    print(f"{'run':<20}{'s/step':>9}{'projected (min)':>18}")
    for name, key, _n in plan:
        print(f"{name:<20}{bench[key]['s_per_step']:>9.3f}{projections[name] / 60:>18.1f}")
    print(f"TOTAL {total_all / 3600:.2f} h  (without learning curve: {total_no_curve / 3600:.2f} h)")
    return out


# --------------------------------------------------------------------------- CLI
def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune BERT/DistilBERT on IMDb (one run).")
    p.add_argument("--model", choices=sorted(HF_MODEL_NAMES))
    p.add_argument("--strategy", choices=TRUNCATION_STRATEGIES)
    p.add_argument("--n-train", type=int, default=None)
    p.add_argument("--no-save-model", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-root", type=Path, default=ROOT)
    p.add_argument("--force", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    a = p.parse_args()
    if a.benchmark:
        run_benchmark()
        return
    if not a.model or not a.strategy:
        p.error("--model and --strategy are required (or use --benchmark)")
    cfg = RunConfig(a.model, a.strategy, n_train=a.n_train, save_model=not a.no_save_model)
    m = train_run(cfg, out_root=a.out_root, smoke=a.smoke, force=a.force)
    print(json.dumps({k: m[k] for k in ("accuracy", "f1", "roc_auc", "train_time_s")}))


if __name__ == "__main__":
    main()
