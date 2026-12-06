"""HTTP routes for the missing-reading triage console (缺测分流页)."""

from __future__ import annotations

from typing import Any

from flask import Blueprint, current_app, jsonify, render_template, request

from .inspection import InspectionError
from .samples import list_samples

bp = Blueprint("qc_inspection", __name__)


def inspection():
    return current_app.extensions["inspection"]


def studio():
    return current_app.extensions["studio"]


def json_body() -> dict[str, Any]:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        from .inspection import ValidationError

        raise ValidationError("请求体必须是 JSON 对象。")
    return data


@bp.get("/inspection")
def inspection_page():
    boot = {
        "samples": list_samples(),
        "cases": inspection().list_cases(),
        "live_head": _live_head_summary(),
        "feature_names": studio().snapshot()["feature_names"],
    }
    return render_template("inspection.html", boot=boot)


def _live_head_summary() -> dict[str, Any]:
    state = studio().snapshot()
    return {
        "revision": int(state["revision"]),
        "schema_version": int(state["schema_version"]),
        "step": int(state.get("step", 0)),
        "labels": [dict(label) for label in state["labels"]],
    }


@bp.get("/api/inspection/samples")
def get_samples():
    return jsonify({"ok": True, "samples": list_samples()})


@bp.get("/api/inspection/cases")
def get_cases():
    return jsonify(
        {
            "ok": True,
            "cases": inspection().list_cases(),
            "live_head": _live_head_summary(),
        }
    )


@bp.get("/api/inspection/cases/<case_id>")
def get_case(case_id: str):
    return jsonify(
        {
            "ok": True,
            "case": inspection().get_case(case_id),
            "live_head": _live_head_summary(),
        }
    )


@bp.post("/api/inspection/accept")
def accept_case():
    body = json_body()
    case = inspection().accept_case(
        sample_id=body.get("sample_id"),
        missing_channels=body.get("missing_channels"),
        retry_budget=body.get("retry_budget"),
        latency_ms=body.get("latency_ms"),
        fault_channels=body.get("fault_channels"),
    )
    return jsonify({"ok": True, "case": case, "live_head": _live_head_summary()})


@bp.post("/api/inspection/cases/<case_id>/retry")
def retry_case(case_id: str):
    body = request.get_json(silent=True) or {}
    max_calls = body.get("max_calls")
    if max_calls is not None:
        try:
            max_calls = int(max_calls)
        except (TypeError, ValueError):
            from .inspection import ValidationError

            raise ValidationError("max_calls 必须是整数。")
        if max_calls <= 0:
            from .inspection import ValidationError

            raise ValidationError("max_calls 必须为正整数。")
    case = inspection().run_retries(case_id, max_calls=max_calls)
    return jsonify({"ok": True, "case": case, "live_head": _live_head_summary()})


@bp.post("/api/inspection/reset")
def reset_inspection():
    inspection().reset()
    return jsonify({"ok": True, "cases": [], "live_head": _live_head_summary()})


def register_inspection_error_handlers(app) -> None:
    @app.errorhandler(InspectionError)
    def handle_inspection_error(error: InspectionError):
        return (
            jsonify({"ok": False, "error": {"code": error.code, "message": str(error)}}),
            error.status,
        )
