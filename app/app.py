"""Gradio demo: IMDb sentiment, BERT vs classical models (CPU only).

Run from the repo root: `.venv/Scripts/python.exe app/app.py` (or `.venv-demo` on the demo laptop).
The same file is the entry point (`app.py`) of the Hugging Face Space folder.
"""

from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import argparse
import json
import logging
import sys
from functools import partial
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent


def _find_root() -> Path:
    for cand in (APP_DIR, APP_DIR.parent):
        if (cand / "src").is_dir():
            return cand
    raise RuntimeError("Cannot find the folder that contains src/")


ROOT = _find_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr

from src.config import DEMO_ALL_KEYS, DEMO_DEFAULT_MODEL, MODEL_DISPLAY_NAMES
from src.demo_app import (
    DEFAULT_REVIEW,
    HIGHLIGHT_COLOR_MAP,
    LEGEND_MD,
    PIPELINE_NAMES,
    WALK_COLOR_MAP,
    WALK_HINT,
    about_markdown,
    button_flags,
    compare_handler,
    dataset_prep_markdown,
    explain_handler,
    header_markdown,
    load_models,
    predict_handler,
    preprocess_all_api,
    preprocess_step_api,
    resolve_hub_user,
    step_button_labels,
    walkthrough_all,
    walkthrough_reset,
    walkthrough_step,
)

TITLE = "IMDb Sentiment — BERT vs classical models"
EXAMPLES_PATH = APP_DIR / "examples.json"


def load_examples(path: Path = EXAMPLES_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_walkthrough(models: dict, examples: list[dict]) -> None:
    """The "How we preprocess text" tab: one button per step; step k+1 unlocks after step k is shown."""
    gr.Markdown(
        "Pick a pipeline and click the steps in order. Every step is applied to the output of the previous one, "
        "and the last step gives exactly what the trained models receive."
    )
    with gr.Accordion("Before any text cleaning: how the dataset was prepared", open=False):
        gr.Markdown(dataset_prep_markdown())
    pipeline = gr.Radio(PIPELINE_NAMES, value=PIPELINE_NAMES[0], label="Pipeline")
    review = gr.Textbox(value=DEFAULT_REVIEW, label="Review", lines=4)
    gr.Examples(
        examples=[[e["text"]] for e in examples],
        inputs=[review],
        example_labels=[e["title"] for e in examples],
        cache_examples=False,
        run_on_click=False,
        label="Examples",
    )
    unlocked = gr.State(1)
    view = gr.State([])
    rows, buttons = [], []
    for i, name in enumerate(PIPELINE_NAMES):
        with gr.Row(visible=(i == 0)) as row:
            buttons.append([gr.Button(label, interactive=(j == 0), size="sm")
                            for j, label in enumerate(step_button_labels(name))])
        rows.append(row)
    flat = [b for group in buttons for b in group]
    with gr.Row():
        all_btn = gr.Button("Show all steps", variant="primary")
        reset_btn = gr.Button("Reset")

    def button_updates(name: str, n_unlocked: int) -> list:
        out = []
        for other in PIPELINE_NAMES:
            flags = button_flags(other, n_unlocked if other == name else 1)
            out.extend(gr.Button(interactive=f) for f in flags)
        return out

    def make_click(k: int):
        def click(name: str, text: str, n_unlocked: int):
            panels, new = walkthrough_step(models, name, text, k, n_unlocked)
            return [panels, new, *button_updates(name, new)]
        return click

    for group in buttons:
        for k, btn in enumerate(group, 1):
            btn.click(make_click(k), [pipeline, review, unlocked], [view, unlocked, *flat], api_name=False)

    def show_all(name: str, text: str):
        panels, new = walkthrough_all(models, name, text)
        return [panels, new, *button_updates(name, new)]

    def reset(name: str):
        panels, new = walkthrough_reset()
        return [panels, new, *button_updates(name, new)]

    def switch(name: str):
        return [*reset(name), *[gr.Row(visible=(n == name)) for n in PIPELINE_NAMES]]

    all_btn.click(show_all, [pipeline, review], [view, unlocked, *flat], api_name=False)
    reset_btn.click(reset, [pipeline], [view, unlocked, *flat], api_name=False)
    review.change(reset, [pipeline], [view, unlocked, *flat], api_name=False)
    pipeline.change(switch, [pipeline], [view, unlocked, *flat, *rows], api_name=False)

    @gr.render(inputs=[view])
    def show(panels: list):
        if not panels:
            gr.Markdown(WALK_HINT)
            return
        for p in panels:
            head = f"### Step {p['number']} of {p['total']}: {p['title']}"
            gr.Markdown("\n\n".join([head, p["explanation"], f"**{p['summary']}**"]))
            if p["display"]:
                gr.HighlightedText(value=p["display"], color_map=WALK_COLOR_MAP, show_legend=False,
                                   show_inline_category=False, label="Text after this step")
                if p["legend"]:
                    gr.Markdown(p["legend"])
            if p["table"] is not None:
                gr.Dataframe(value=p["table"], interactive=False, label=p["table_note"] or "Table")

    def preprocess_step(pipeline_name: str, text: str, step: int) -> dict:
        return preprocess_step_api(models, pipeline_name, text, step)

    def preprocess_all(pipeline_name: str, text: str) -> dict:
        return preprocess_all_api(models, pipeline_name, text)

    gr.api(preprocess_step, api_name="preprocess_step")
    gr.api(preprocess_all, api_name="preprocess_all")


def build_ui(models: dict, examples: list[dict]) -> gr.Blocks:
    names = [MODEL_DISPLAY_NAMES[k] for k in DEMO_ALL_KEYS if k in models]
    default = MODEL_DISPLAY_NAMES[DEMO_DEFAULT_MODEL]
    with gr.Blocks(title=TITLE) as demo:
        gr.Markdown(f"# {TITLE}")
        gr.Markdown(header_markdown(models))
        with gr.Tabs():
            with gr.Tab("Try the models"):
                with gr.Row():
                    with gr.Column():
                        model_dd = gr.Dropdown(names, value=default if default in names else names[0], label="Model")
                        text = gr.Textbox(label="Movie review", lines=8, placeholder="Paste or type a review in English…")
                        with gr.Row():
                            predict_btn = gr.Button("Predict", variant="primary")
                            explain_btn = gr.Button("Explain words")
                            compare_btn = gr.Button("Compare all models")
                            clear_btn = gr.Button("Clear")
                    with gr.Column():
                        label = gr.Label(label="Prediction")
                        details = gr.Markdown()
                        highlights = gr.HighlightedText(
                            label="Word influence", color_map=HIGHLIGHT_COLOR_MAP, show_legend=False
                        )
                        gr.Markdown(LEGEND_MD)
                table = gr.Dataframe(label="All models", interactive=False)
                agreement = gr.Markdown()
                gr.Examples(
                    examples=[[e["text"]] for e in examples],
                    inputs=[text],
                    example_labels=[e["title"] for e in examples],
                    cache_examples=False,
                    run_on_click=False,
                    label="Examples",
                )
                with gr.Accordion("About the models & limitations", open=False):
                    gr.Markdown(about_markdown(models))

                predict_btn.click(partial(predict_handler, models), [model_dd, text], [label, details, highlights],
                                  api_name="predict")
                explain_btn.click(partial(explain_handler, models), [model_dd, text], [highlights, details],
                                  api_name="explain", concurrency_limit=1)
                compare_btn.click(partial(compare_handler, models), [text], [table, agreement], api_name="compare")
                clear_btn.click(lambda: ("", None, "", [], None, ""), None,
                                [text, label, details, highlights, table, agreement], api_name=False)
            with gr.Tab("How we preprocess text"):
                build_walkthrough(models, examples)
    return demo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=TITLE)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--models", default=",".join(DEMO_ALL_KEYS), help="comma-separated model keys")
    p.add_argument("--hub-user", default=None)
    p.add_argument("--open", action="store_true", help="open the browser")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = [k for k in keys if k not in DEMO_ALL_KEYS]
    if unknown:
        raise SystemExit(f"Unknown model keys: {unknown}; choose from {list(DEMO_ALL_KEYS)}")
    models = load_models(keys, resolve_hub_user(args.hub_user, APP_DIR))
    demo = build_ui(models, load_examples())
    demo.queue()
    if os.environ.get("SPACE_ID"):
        demo.launch()
    else:
        demo.launch(server_name=args.host, server_port=args.port, share=False, inbrowser=args.open)


if __name__ == "__main__":
    main()
