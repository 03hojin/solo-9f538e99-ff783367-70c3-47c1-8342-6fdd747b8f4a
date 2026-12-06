"""Flask application factory for the classification-head migration console."""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, request

from .store import JsonCheckpointStore
from .studio import Studio
from .inspection import InspectionService


def create_app(data_dir: str | os.PathLike[str] | None = None) -> Flask:
    base_dir = Path(__file__).resolve().parent.parent

    app = Flask(
        __name__,
        template_folder=str(Path(__file__).resolve().parent / "templates"),
        static_folder=str(Path(__file__).resolve().parent / "static"),
    )
    app.json.ensure_ascii = False

    data_path = data_dir or os.environ.get("QC_DATA_DIR", str(base_dir / "data"))
    checkpoint_path = os.environ.get(
        "QC_CHECKPOINT", str(Path(data_path) / "checkpoint.json")
    )
    inspection_path = os.environ.get(
        "QC_INSPECTION_STORE", str(Path(data_path) / "inspection.json")
    )

    store = JsonCheckpointStore(checkpoint_path)
    app.extensions["studio"] = Studio(store)
    app.extensions["inspection"] = InspectionService(
        JsonCheckpointStore(inspection_path), app.extensions["studio"]
    )

    from .routes import bp, register_error_handlers
    from .inspection_routes import bp as inspection_bp, register_inspection_error_handlers

    app.register_blueprint(bp)
    app.register_blueprint(inspection_bp)
    register_error_handlers(app)
    register_inspection_error_handlers(app)

    @app.after_request
    def _no_store_dynamic_responses(response):  # noqa: ANN001
        # The page and API carry version tokens; never let a browser cache a
        # stale shell that would replay an old training form after a head switch.
        if request.path in ("/", "/inspection") or request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    return app
