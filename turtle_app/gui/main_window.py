"""
CustomTkinter shell for Sea Turtle re-identification.

This module only handles layout, user events, and threading — never imports timm/torch —
so the UI stays testable and replaceable (Single Responsibility / DIP).
"""

from __future__ import annotations

import concurrent.futures
import traceback
from pathlib import Path

import customtkinter as ctk
from PIL import Image
from tkinter import filedialog, messagebox

from turtle_app.gui.formatting import cosine_similarity_to_confidence_percent
from turtle_app.protocols import TurtleRecognitionBackendProtocol
from turtle_app.types import RecognitionReport

_PREVIEW_MAX_EDGE_PIXELS = 520


class SeaTurtleIdApp(ctk.CTk):
    """
    Main window: upload preview, classify action, read-only prediction labels.

    Long-running prediction runs on a worker thread; Tk updates are marshalled with ``after``.
    """

    def __init__(
        self,
        recognition_backend: TurtleRecognitionBackendProtocol,
        *,
        executor: concurrent.futures.ThreadPoolExecutor | None = None,
    ) -> None:
        super().__init__()
        self._backend = recognition_backend
        self._owns_executor = executor is None
        self._executor = executor or concurrent.futures.ThreadPoolExecutor(max_workers=1)

        self._selected_image_path: Path | None = None
        self._preview_photo: ctk.CTkImage | None = None

        self.title("Sea Turtle ID")
        self.geometry("920x640")
        self.minsize(760, 560)

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self._build_widgets()

    def _build_widgets(self) -> None:
        """Lay out panels: controls (left), preview + results (right)."""
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        control_panel = ctk.CTkFrame(self, corner_radius=12)
        control_panel.grid(row=0, column=0, sticky="nsw", padx=(16, 8), pady=16)

        preview_panel = ctk.CTkFrame(self, corner_radius=12)
        preview_panel.grid(row=0, column=1, sticky="nsew", padx=(8, 16), pady=16)
        preview_panel.grid_columnconfigure(0, weight=1)
        preview_panel.grid_rowconfigure(1, weight=1)

        self._upload_button = ctk.CTkButton(
            control_panel,
            text="Upload image",
            command=self._on_upload_clicked,
            height=40,
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self._upload_button.pack(fill="x", padx=16, pady=(16, 10))

        self._classify_button = ctk.CTkButton(
            control_panel,
            text="Classify",
            command=self._on_classify_clicked,
            height=40,
            fg_color="#2fa572",
            hover_color="#248f61",
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self._classify_button.pack(fill="x", padx=16, pady=(0, 16))

        self._status_label = ctk.CTkLabel(
            control_panel,
            text="Load an image, then classify.",
            wraplength=200,
            justify="left",
        )
        self._status_label.pack(fill="x", padx=16, pady=(0, 16))

        title_label = ctk.CTkLabel(preview_panel, text="Preview", font=ctk.CTkFont(size=18, weight="bold"))
        title_label.grid(row=0, column=0, sticky="w", padx=16, pady=(16, 8))

        self._preview_label = ctk.CTkLabel(preview_panel, text="No image loaded")
        self._preview_label.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 16))

        results_title = ctk.CTkLabel(preview_panel, text="Prediction", font=ctk.CTkFont(size=18, weight="bold"))
        results_title.grid(row=2, column=0, sticky="w", padx=16, pady=(0, 8))

        self._turtle_id_label = ctk.CTkLabel(preview_panel, text="Turtle ID: —", anchor="w", justify="left")
        self._turtle_id_label.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 4))

        self._confidence_label = ctk.CTkLabel(preview_panel, text="Confidence: —", anchor="w", justify="left")
        self._confidence_label.grid(row=4, column=0, sticky="ew", padx=16, pady=(0, 4))

        self._raw_similarity_label = ctk.CTkLabel(
            preview_panel,
            text="Cosine similarity: —",
            anchor="w",
            justify="left",
            text_color="gray70",
        )
        self._raw_similarity_label.grid(row=5, column=0, sticky="ew", padx=16, pady=(0, 16))

    def _on_upload_clicked(self) -> None:
        """Open a native file picker and refresh the preview."""
        file_types = [
            ("Images", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
            ("All files", "*.*"),
        ]
        path_str = filedialog.askopenfilename(title="Select turtle image", filetypes=file_types)
        if not path_str:
            return

        image_path = Path(path_str)
        try:
            pil_image = Image.open(image_path).convert("RGB")
        except OSError as exc:
            messagebox.showerror("Unreadable image", str(exc))
            return

        self._selected_image_path = image_path.resolve()
        self._set_preview_image(pil_image)
        self._reset_prediction_labels()
        self._status_label.configure(text=f"Loaded:\n{image_path.name}")

    def _set_preview_image(self, rgb_image: Image.Image) -> None:
        """Fit the PIL image into the preview while preserving aspect ratio."""
        rgb_image.thumbnail((_PREVIEW_MAX_EDGE_PIXELS, _PREVIEW_MAX_EDGE_PIXELS), Image.Resampling.LANCZOS)
        self._preview_photo = ctk.CTkImage(light_image=rgb_image, dark_image=rgb_image, size=rgb_image.size)
        self._preview_label.configure(image=self._preview_photo, text="")

    def _reset_prediction_labels(self) -> None:
        """Clear textual outputs after a new upload."""
        self._turtle_id_label.configure(text="Turtle ID: —")
        self._confidence_label.configure(text="Confidence: —")
        self._raw_similarity_label.configure(text="Cosine similarity: —")

    def _on_classify_clicked(self) -> None:
        """Disable controls and delegate inference to the worker pool."""
        if self._selected_image_path is None:
            messagebox.showwarning("No image", "Upload an image before classifying.")
            return

        self._classify_button.configure(state="disabled")
        self._upload_button.configure(state="disabled")
        self._status_label.configure(text="Running inference…")

        image_path = self._selected_image_path

        def run_model() -> RecognitionReport:
            return self._backend.predict(image_path)

        future = self._executor.submit(run_model)

        def finish_callback(_f: concurrent.futures.Future[RecognitionReport]) -> None:
            try:
                report = _f.result()
                self._apply_recognition_report(report)
            except FileNotFoundError as missing:
                self._show_inference_error(
                    "Gallery or weights missing",
                    str(missing),
                )
            except Exception:
                self._show_inference_error(
                    "Inference failed",
                    traceback.format_exc(),
                )
            finally:
                self._upload_button.configure(state="normal")
                self._classify_button.configure(state="normal")
                self._status_label.configure(text="Ready.")

        future.add_done_callback(lambda f: self.after(0, lambda: finish_callback(f)))

    def _apply_recognition_report(self, report: RecognitionReport) -> None:
        """Paint prediction fields from a domain :class:`RecognitionReport`."""
        confidence_percent = cosine_similarity_to_confidence_percent(report.top_score)
        turtle_line = f"Turtle ID: {report.top_identity}"
        if not report.is_turtle_like:
            turtle_line += " (low similarity — verify manually)"

        self._turtle_id_label.configure(text=turtle_line)
        self._confidence_label.configure(text=f"Confidence: {confidence_percent:.1f}%")
        self._raw_similarity_label.configure(text=f"Cosine similarity (top-1): {report.top_score:.4f}")

    def _show_inference_error(self, title: str, detail: str) -> None:
        """Surface backend failures without crashing the event loop."""
        messagebox.showerror(title, detail[:4000])

    def destroy(self) -> None:
        """Release thread pool resources owned by this window."""
        super().destroy()
        if self._owns_executor:
            self._executor.shutdown(wait=False)
