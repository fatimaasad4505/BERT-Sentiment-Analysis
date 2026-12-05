import json
from pathlib import Path

import numpy as np
import pytest

from src.bert_data import encode_texts, truncate_ids
from src.experiments import planned_runs, select_best, write_selection
from src.train import RunConfig, compute_metrics, format_lr, run_paths, schedule

SRC = Path(__file__).resolve().parent.parent / "src"


# ------------------------------------------------------------------ truncation
def test_truncate_head():
    out = truncate_ids(list(range(1000)), 256, "head")
    assert out == list(range(254))


def test_truncate_head_tail():
    out = truncate_ids(list(range(1000)), 256, "head_tail")
    assert out == list(range(64)) + list(range(810, 1000))
    assert len(out) == 254


@pytest.mark.parametrize("strategy", ["head", "head_tail"])
def test_truncate_short_unchanged(strategy):
    ids = list(range(100))
    assert truncate_ids(ids, 256, strategy) == ids
    ids = list(range(254))  # exactly the budget
    assert truncate_ids(ids, 256, strategy) == ids


def test_truncate_bad_inputs():
    with pytest.raises(ValueError):
        truncate_ids([1, 2, 3], 256, "middle")
    with pytest.raises(ValueError):
        truncate_ids([1, 2, 3], 7, "head")


@pytest.mark.slow
def test_encode_texts_real_tokenizer():
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)
    except OSError:
        pytest.skip("bert-base-uncased tokenizer not cached")
    long_text = "good movie " * 400
    for strategy in ("head", "head_tail"):
        enc = encode_texts([long_text, "short one"], tok, 256, strategy)
        for ids in enc["input_ids"]:
            assert len(ids) <= 256
            assert ids[0] == tok.cls_token_id and ids[-1] == tok.sep_token_id
        assert "token_type_ids" in enc
        assert enc["n_tokens"][0] > 256
        assert enc["n_tokens"][1] < 20
        assert len(enc["input_ids"][0]) == 256
    short = encode_texts(["A fine film, not bad at all."], tok, 256, "head")
    ref = tok("A fine film, not bad at all.")
    assert short["input_ids"][0] == ref["input_ids"]
    assert short["token_type_ids"][0] == ref["token_type_ids"]


# ------------------------------------------------------------------ train helpers
def test_format_lr():
    assert format_lr(2e-5) == "2e-5"
    assert format_lr(5e-5) == "5e-5"
    assert format_lr(3e-4) == "3e-4"


def test_run_id():
    assert RunConfig("bert", "head").run_id == "p3_bert_L256_head_lr2e-5_s42"
    assert (
        RunConfig("bert", "head_tail", n_train=1000).run_id == "p3_bert_L256_head_tail_lr2e-5_s42_n1000"
    )


def _sched(n):
    return schedule(n, 16, 1, 2, 4, 0.10, 50)


def test_schedule_full():
    s = _sched(22411)
    assert (s["steps_per_epoch"], s["total_steps"], s["warmup_steps"], s["eval_steps"],
            s["logging_steps"]) == (1401, 2802, 281, 351, 50)


def test_schedule_1000():
    s = _sched(1000)
    assert s["steps_per_epoch"] == 63
    assert s["total_steps"] == 126
    assert s["warmup_steps"] == 13
    assert s["eval_steps"] == 16
    assert s["logging_steps"] == 16


def test_compute_metrics_hand_made():
    logits = np.array([[2.0, -1.0], [0.0, 3.0], [-2.0, 1.0], [1.0, 0.5]])
    labels = np.array([0, 1, 1, 0])
    m = compute_metrics((logits, labels))
    assert set(m) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert m["accuracy"] == 1.0 and m["f1"] == 1.0 and m["roc_auc"] == 1.0
    m2 = compute_metrics((logits, np.array([0, 1, 0, 0])))
    assert m2["accuracy"] == 0.75
    assert m2["precision"] == 0.5 and m2["recall"] == 1.0


# ------------------------------------------------------------------ selection / queue
def _row(strategy, f1, acc):
    return {"run_id": f"r_{strategy}", "strategy": strategy, "f1": f1, "accuracy": acc}


def test_select_best_main_rule():
    assert select_best([_row("head", 0.91, 0.91), _row("head_tail", 0.92, 0.90)])["strategy"] == "head_tail"


def test_select_best_tiebreaks():
    # F1 equal after rounding -> higher accuracy wins
    r = select_best([_row("head", 0.91001, 0.90), _row("head_tail", 0.91004, 0.91)])
    assert r["strategy"] == "head_tail"
    # F1 and accuracy equal -> head
    assert select_best([_row("head_tail", 0.91, 0.91), _row("head", 0.91, 0.91)])["strategy"] == "head"
    with pytest.raises(ValueError):
        select_best([])


def _fake_metrics(out_root, cfg, f1, acc):
    run_dir = run_paths(cfg, out_root)[0]
    run_dir.mkdir(parents=True)
    (run_dir / "metrics_val.json").write_text(
        json.dumps({"f1": f1, "accuracy": acc, "train_time_s": 10.0}), encoding="utf-8"
    )


def test_planned_runs_blocking_and_resolution(tmp_path):
    runs = planned_runs(tmp_path)
    assert [r.run_id for r in runs] == [
        "p3_bert_L256_head_lr2e-5_s42",
        "p3_bert_L256_head_tail_lr2e-5_s42",
    ]
    _fake_metrics(tmp_path, RunConfig("bert", "head"), 0.91, 0.91)
    assert len(planned_runs(tmp_path)) == 2  # still blocked: head_tail missing
    _fake_metrics(tmp_path, RunConfig("bert", "head_tail"), 0.93, 0.93)
    runs = planned_runs(tmp_path)
    assert [(r.model_key, r.strategy, r.n_train, r.save_model) for r in runs] == [
        ("bert", "head", None, True),
        ("bert", "head_tail", None, True),
        ("distilbert", "head_tail", None, True),
        ("bert", "head_tail", 1000, False),
        ("bert", "head_tail", 5000, False),
    ]
    assert len(planned_runs(tmp_path, include_curve=False)) == 3
    assert [r.n_train for r in planned_runs(tmp_path, smoke=True)[3:]] == [50, 100]


def test_write_selection(tmp_path):
    _fake_metrics(tmp_path, RunConfig("bert", "head"), 0.94, 0.93)
    _fake_metrics(tmp_path, RunConfig("bert", "head_tail"), 0.93, 0.93)
    sel = write_selection(tmp_path)
    assert sel["best_bert"]["run_id"] == "p3_bert_L256_head_lr2e-5_s42"
    assert sel["distilbert"]["run_id"] == "p3_distilbert_L256_head_lr2e-5_s42"
    assert sel["learning_curve_run"] is False
    on_disk = json.loads((tmp_path / "results" / "bert" / "selection.json").read_text(encoding="utf-8"))
    assert on_disk["best_bert"] == sel["best_bert"]


# ------------------------------------------------------------------ phase-3 source hygiene
@pytest.mark.parametrize("fname", ["train.py", "bert_data.py", "experiments.py"])
def test_phase3_never_touches_test_split(fname):
    src = (SRC / fname).read_text(encoding="utf-8")
    assert "test.parquet" not in src
    import re

    for call in re.findall(r"load_splits\([^)]*\)[^)]*\)?", src):
        assert '"test"' not in call and "'test'" not in call
