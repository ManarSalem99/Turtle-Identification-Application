#!/usr/bin/env python3
"""
Sea Turtle ID — desktop GUI entry point.

Run from the homework folder (where ``sea_turtle_final_weights.pth`` lives):

    python run_sea_turtle_gui.py

Requires a pre-built gallery (``python build_gallery.py``) unless you change the pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_package_on_path() -> Path:
    """Allow running this script without installing the project as a package."""
    project_root = Path(__file__).resolve().parent
    sys.path.insert(0, str(project_root))
    return project_root


def main() -> int:
    """Bootstrap CustomTkinter and the recognition backend, then start the main loop."""
    project_root = _ensure_package_on_path()

    weights_path = project_root / "sea_turtle_final_weights.pth"
    if not weights_path.is_file():
        print(f"Note: '{weights_path.name}' not found yet — MegaDescriptor pretrained weights will be used.")

    from turtle_app.services.recognition_backend import create_default_recognition_backend
    from turtle_app.gui.main_window import SeaTurtleIdApp

    backend = create_default_recognition_backend()
    app = SeaTurtleIdApp(backend)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
