"""Phase 3 run queue: 5 planned runs, selection of the best truncation strategy, status.

Selection uses validation F1 only. Only train/val are ever loaded (via src.train).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from src.config import (
    GPU_BUDGET_HOURS,
    LEARNING_CURVE_SIZES,
    PHASE3_LOG,
    ROOT,
    TRUNCATION_STRATEGIES,
)
from src.train import RunConfig, run_paths, train_run

SMOKE_CURVE_SIZES = (50, 100)
SELECTION_RULE = (
    "Best BERT truncation strategy = highest validation F1 (rounded to 4 decimals); ties -> higher "
    "validation accuracy (4 decimals) -> strategy 'head'. Validation data only."
)
log = logging.getLogger("phase3")


# --------------------------------------------------------------------------- selection
def select_best(rows: list[dict]) -> dict:
    """Highest round(f1, 4); ties -> higher round(accuracy, 4) -> strategy 'head'."""
    if not rows:
        raise ValueError("select_best needs at least one candidate row")
    return max(
        rows,
        key=lambda r: (round(r["f1"], 4), round(r["accuracy"], 4), r["strategy"] == "head"),
    )


def _metrics_path(cfg: RunConfig, out_root: Path) -> Path:
    return run_paths(cfg, out_root)[0] / "metrics_val.json"


def _read_metrics(cfg: RunConfig, out_root: Path) -> dict | None:
    p = _metrics_path(cfg, out_root)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _candidates(out_root: Path) -> list[dict] | None:
    """Rows for the two BERT strategy runs, or None if either is not finished."""
    rows = []
    for s in TRUNCATION_STRATEGIES:
        cfg = RunConfig("bert", s)
        m = _read_metrics(cfg, out_root)
        if m is None:
            return None
        rows.append({"run_id": cfg.run_id, "strategy": s, "f1": m["f1"], "accuracy": m["accuracy"]})
    return rows


def _slots(out_root: Path, include_curve: bool = True, smoke: bool = False) -> list[tuple[str, RunConfig | None]]:
    """The 5 planned slots in order; runs 3-5 are None (blocked) until runs 1-2 are done."""
    slots: list[tuple[str, RunConfig | None]] = [
        ("1 bert head", RunConfig("bert", "head")),
        ("2 bert head_tail", RunConfig("bert", "head_tail")),
    ]
    rows = _candidates(out_root)
    best = select_best(rows)["strategy"] if rows else None
    sizes = SMOKE_CURVE_SIZES if smoke else LEARNING_CURVE_SIZES
    slots.append(("3 distilbert best", RunConfig("distilbert", best) if best else None))
    if include_curve:
        for i, n in enumerate(sizes, start=4):
            slots.append(
                (f"{i} bert best n{n}", RunConfig("bert", best, n_train=n, save_model=False) if best else None)
            )
    return slots


def planned_runs(out_root: Path, include_curve: bool = True, smoke: bool = False) -> list[RunConfig]:
    """Resolved planned runs in order. Runs 3-5 are omitted while runs 1-2 lack metrics_val.json."""
    return [c for _name, c in _slots(Path(out_root), include_curve, smoke) if c is not None]


def _rel(path: Path, out_root: Path) -> str:
    return path.relative_to(out_root).as_posix()


def write_selection(out_root: Path, include_curve: bool = True, smoke: bool = False) -> dict | None:
    out_root = Path(out_root)
    rows = _candidates(out_root)
    if rows is None:
        return None
    best = select_best(rows)
    best_cfg = RunConfig("bert", best["strategy"])
    dil_cfg = RunConfig("distilbert", best["strategy"])
    dil_done = _read_metrics(dil_cfg, out_root) is not None
    sizes = SMOKE_CURVE_SIZES if smoke else LEARNING_CURVE_SIZES
    curve_done = all(
        _read_metrics(RunConfig("bert", best["strategy"], n_train=n, save_model=False), out_root)
        for n in sizes
    )
    sel = {
        "rule": SELECTION_RULE,
        "candidates": rows,
        "best_bert": {"run_id": best_cfg.run_id, "model_dir": _rel(run_paths(best_cfg, out_root)[2], out_root)},
        "distilbert": {"run_id": dil_cfg.run_id, "model_dir": _rel(run_paths(dil_cfg, out_root)[2], out_root),
                       "done": dil_done},
        "learning_curve_run": bool(include_curve and curve_done),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path = out_root / "results" / "bert" / "selection.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sel, f, indent=2)
    return sel


# --------------------------------------------------------------------------- status
def _state(cfg: RunConfig | None, out_root: Path) -> str:
    if cfg is None:
        return "blocked"
    run_dir, ckpt_dir, _ = run_paths(cfg, out_root)
    if (run_dir / "metrics_val.json").exists():
        return "done"
    if (run_dir / "FAILED_OOM.json").exists():
        return "failed"
    if ckpt_dir.exists() and any(ckpt_dir.glob("checkpoint-*")):
        return "partial"
    return "pending"


def total_train_seconds(out_root: Path) -> float:
    total = 0.0
    runs = Path(out_root) / "results" / "bert" / "runs"
    for p in runs.glob("*/metrics_val.json"):
        with open(p, encoding="utf-8") as f:
            total += float(json.load(f).get("train_time_s") or 0)
    return total


def status(out_root: Path = ROOT, include_curve: bool = True, smoke: bool = False) -> list[tuple[str, str]]:
    out_root = Path(out_root).resolve()
    out = []
    for name, cfg in _slots(out_root, include_curve, smoke):
        st = _state(cfg, out_root)
        extra = ""
        if st == "done":
            m = _read_metrics(cfg, out_root)
            extra = f"  val F1 {m['f1']:.4f}  train {m['train_time_s'] / 60:.1f} min"
        print(f"{name:<22}{st:<9}{(cfg.run_id if cfg else '-'):<46}{extra}")
        out.append((name, st))
    tot = total_train_seconds(out_root)
    print(f"Total GPU train time so far: {tot / 60:.1f} min of {GPU_BUDGET_HOURS * 60:.0f} min budget")
    return out


# --------------------------------------------------------------------------- run
def _setup_logging(out_root: Path, smoke: bool) -> None:
    log_path = out_root / "data" / "logs" / "phase3.log" if smoke else PHASE3_LOG
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


def run_queue(out_root: Path, include_curve: bool = True, smoke: bool = False) -> int:
    out_root = Path(out_root).resolve()
    _setup_logging(out_root, smoke)
    budget_s = GPU_BUDGET_HOURS * 3600
    done_ids: set[str] = set()
    step = 0
    while True:
        slots = _slots(out_root, include_curve, smoke)
        nxt = next(((n, c) for n, c in slots if c is not None and c.run_id not in done_ids), None)
        if nxt is None:
            break
        name, cfg = nxt
        done_ids.add(cfg.run_id)
        step += 1
        before = _state(cfg, out_root)
        log.info("START %s (%s) state=%s", name, cfg.run_id, before)
        t0 = time.perf_counter()
        try:
            m = train_run(cfg, out_root=out_root, smoke=smoke)
        except BaseException:  # noqa: BLE001 - log any failure (incl. SystemExit), then stop
            log.error("FAILED %s\n%s", cfg.run_id, traceback.format_exc())
            return 1
        log.info("END %s val_F1=%.4f val_acc=%.4f wall=%.1fs", cfg.run_id, m["f1"], m["accuracy"],
                 time.perf_counter() - t0)
        if cfg.model_key == "bert" and cfg.n_train is None:
            write_selection(out_root, include_curve, smoke)  # after runs 1 and 2 (and refreshed)
        if not smoke and total_train_seconds(out_root) >= budget_s:
            remaining = [c for _n, c in _slots(out_root, include_curve, smoke)
                         if c is not None and _state(c, out_root) != "done"]
            if remaining:
                log.warning("GPU budget %.1f h reached; stopping queue before: %s", GPU_BUDGET_HOURS,
                            [c.run_id for c in remaining])
                write_selection(out_root, include_curve, smoke)
                return 2
    write_selection(out_root, include_curve, smoke)
    log.info("QUEUE FINISHED")
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 3 run queue.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--no-curve", action="store_true")
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--out-root", type=Path, default=ROOT)
    s = sub.add_parser("status")
    s.add_argument("--no-curve", action="store_true")
    s.add_argument("--smoke", action="store_true")
    s.add_argument("--out-root", type=Path, default=ROOT)
    a = p.parse_args()
    if a.cmd == "run":
        sys.exit(run_queue(a.out_root, include_curve=not a.no_curve, smoke=a.smoke))
    status(a.out_root, include_curve=not a.no_curve, smoke=a.smoke)


if __name__ == "__main__":
    main()
