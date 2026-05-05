"""
Simple Gradio UI for turtle re-identification.

1) Build the gallery once:  python build_gallery.py
2) Run the app:             python run_app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import gradio as gr

from turtle_app.coordinator import TurtleRecognitionCoordinator
from turtle_app.composition import default_coordinator
from turtle_app.config import AppPaths


def _format_report(top_id: str, score: float, ok: bool, alternatives: list[tuple[str, float]]) -> str:
    status = "Likely matches the gallery (turtle-like embedding similarity)" if ok else "Low similarity — may not be a turtle head from this dataset"
    lines = [
        f"**Predicted identity:** `{top_id}`",
        f"**Cosine similarity:** {score:.4f}",
        f"**Note:** {status}",
        "",
        "**Top matches:**",
    ]
    for rank, (ident, s) in enumerate(alternatives, start=1):
        lines.append(f"{rank}. `{ident}` — {s:.4f}")
    return "\n".join(lines)


def predict(coordinator: TurtleRecognitionCoordinator, image) -> str:
    if image is None:
        return "Upload an image."
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fh:
        tmp = Path(fh.name)
    try:
        image.save(tmp)
        report = coordinator.recognize(tmp, top_k=5)
        return _format_report(
            report.top_identity,
            report.top_score,
            report.is_turtle_like,
            list(report.alternatives),
        )
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    paths = AppPaths.default()
    coordinator = default_coordinator(paths)
    demo = gr.Interface(
        fn=lambda im: predict(coordinator, im),
        inputs=gr.Image(type="PIL", label="Turtle head photo"),
        outputs=gr.Markdown(label="Result"),
        title="Sea turtle re-identification",
        description=(
            "Uses MegaDescriptor-T-224 + k-NN on your training gallery. "
            "Run `python build_gallery.py` after placing images under `data/256x256_bbox`."
        ),
    )
    demo.launch()


if __name__ == "__main__":
    main()
