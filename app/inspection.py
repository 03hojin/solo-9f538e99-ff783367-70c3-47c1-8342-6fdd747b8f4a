"""Missing-reading triage engine (缺测分流) built on a booked classification head.

Domain rules implemented here
------------------------------

1. A case is accepted (受理) against the classification head booked at that
   moment.  The head snapshot — ordered label ids/names, weight matrix ``W``,
   ``revision`` and ``schema_version`` — is frozen onto the case.  Every later
   verdict uses this snapshot, even if the live checkpoint is trained or
   migrated while supplementary measurements are in flight ("这件工件仍用受理
   时的分类头").
2. A reading vector is classified by ``argmax(augment(x) @ W_snapshot)``;
   exact ties resolve to the label with the smallest column index
   ("同分取列序靠前的标签").
3. Missing channels carry a sample-provided interval of possible values.  The
   set of possible labels is the argmax result over the Cartesian product of
   the candidate grid across all still-missing channels.  If every possible
   reading yields the same label, the verdict is delivered immediately and no
   supplementary measurement is initiated.
4. Otherwise supplementary sensors are called within the configured budget:
   each channel at most once, the budget is debited when the call is
   INITIATED (发起即扣次数), and a failed channel stays missing.  Every valid
   reply triggers re-evaluation.  When no budget or missing channel remains
   and the label is still ambiguous, the case is routed to manual review
   (转人工).
5. The sensor true values live only in :class:`SensorService`; the interval
   grid never produces a "real" reading.

Cases are plain JSON-safe documents persisted via the same atomic store
mechanism as the training checkpoint; all mutations run under one lock.
"""

from __future__ import annotations

import copy
import itertools
import threading
import time
import uuid
from typing import Any

import numpy as np

from .classifier import augment_bias
from .samples import CANDIDATE_GRID, get_sample
from .seed import now_iso

MAX_RETRIES = 6
MAX_DELAY_MS = 10_000
MAX_CASE_EVENTS = 120


class InspectionError(Exception):
    """Expected API error mapped to a JSON response."""

    code = "inspection_error"
    status = 400

    def __init__(self, message: str = "", code: str | None = None, status: int | None = None):
        super().__init__(message)
        if code is not None:
            self.code = code
        if status is not None:
            self.status = status


class ValidationError(InspectionError):
    code = "validation_error"
    status = 400


class ConflictError(InspectionError):
    code = "conflict"
    status = 409


class SensorService:
    """Simulated local six-channel sensor with per-channel latency and fault.

    Configuration is fixed per acceptance run and stored on the case so later
    console changes cannot alter an in-flight case.  A reply for channel ``c``
    succeeds only when ``fault_channels`` does not contain ``c``; on success it
    returns the sample's ``true_values[c]``.  Latency is simulated with
    ``time.sleep`` and therefore also exercises the thread-safety boundary.
    """

    def __init__(self, config: dict[str, Any]):
        self.latency_ms: dict[int, int] = {
            int(c): int(v) for c, v in (config.get("latency_ms") or {}).items()
        }
        self.fault_channels: set[int] = {int(c) for c in (config.get("fault_channels") or [])}

    def call(self, channel: int, true_value: float) -> dict[str, Any]:
        started = time.perf_counter()
        delay_ms = max(0, int(self.latency_ms.get(channel, 0)))
        if delay_ms:
            time.sleep(delay_ms / 1000.0)
        if channel in self.fault_channels:
            return {
                "ok": False,
                "channel": channel,
                "latency_ms": delay_ms,
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
                "error": "sensor_fault",
                "message": f"{channel} 号传感器故障，回包失败，该通道仍算缺测。",
            }
        return {
            "ok": True,
            "channel": channel,
            "value": float(true_value),
            "latency_ms": delay_ms,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
        }


class InspectionService:
    """State machine for accepted triage cases, backed by a JSON document."""

    def __init__(self, store, studio):
        # ``store`` is a JsonCheckpointStore-like object pointing at the
        # inspection document; ``studio`` exposes the live training checkpoint
        # (used only at acceptance time to freeze a head snapshot).
        self.store = store
        self.studio = studio
        self._lock = threading.RLock()
        doc = store.load()
        if doc is None:
            doc = {"format": "qc-inspection/1", "case_seq": 0, "cases": {}}
            store.save(doc)
        self.doc: dict[str, Any] = doc

    # ------------------------------------------------------------- persistence
    def _save_locked(self) -> None:
        self.store.save(self.doc)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self.doc)

    def list_cases(self) -> list[dict[str, Any]]:
        with self._lock:
            cases = list(self.doc.get("cases", {}).values())
        cases.sort(key=lambda item: item.get("created_at", ""))
        return copy.deepcopy(cases)

    def get_case(self, case_id: str) -> dict[str, Any]:
        with self._lock:
            case = self.doc.get("cases", {}).get(case_id)
            if case is None:
                raise ValidationError(f"工件案件 {case_id!r} 不存在。", code="case_not_found", status=404)
            return copy.deepcopy(case)

    def _case_locked(self, case_id: str) -> dict[str, Any]:
        case = self.doc.get("cases", {}).get(case_id)
        if case is None:
            raise ValidationError(f"工件案件 {case_id!r} 不存在。", code="case_not_found", status=404)
        return case

    # ------------------------------------------------------------------ events
    def _event_locked(self, case: dict[str, Any], event_type: str, detail: dict[str, Any]) -> None:
        case["event_seq"] = int(case.get("event_seq", 0)) + 1
        case.setdefault("events", []).append(
            {"seq": case["event_seq"], "at": now_iso(), "type": event_type, "detail": detail}
        )
        if len(case["events"]) > MAX_CASE_EVENTS:
            del case["events"][:-MAX_CASE_EVENTS]

    # ------------------------------------------------------------- head frozen
    def _freeze_head(self) -> dict[str, Any]:
        """Snapshot the head currently booked in the training studio."""
        state = self.studio.snapshot()
        return {
            "revision": int(state["revision"]),
            "schema_version": int(state["schema_version"]),
            "step": int(state.get("step", 0)),
            "labels": [dict(label) for label in state["labels"]],
            "W": copy.deepcopy(state["W"]),
        }

    # ------------------------------------------------------------- math helpers
    @staticmethod
    def _classify_vector(head: dict[str, Any], x: list[float]) -> dict[str, Any]:
        w = np.asarray(head["W"], dtype=float)
        logits = (augment_bias(np.asarray([x], dtype=float)) @ w)[0]
        # argmax on a numpy array already picks the smallest index on a tie,
        # but make the "同分取列序靠前" rule explicit and testable.
        best = int(np.argmax(logits))
        best_score = float(logits[best])
        tied = [i for i, value in enumerate(logits) if float(value) == best_score]
        label = head["labels"][best]
        return {
            "label_index": best,
            "label_id": label["id"],
            "label_name": label["name"],
            "logits": [float(v) for v in logits],
            "tied_columns": tied,
        }

    @staticmethod
    def _grid_points(interval: dict[str, Any]) -> list[float]:
        lo, hi = float(interval["lo"]), float(interval["hi"])
        points = [v for v in CANDIDATE_GRID if lo - 1e-12 <= v <= hi + 1e-12]
        # Always include the interval bounds so the full possible range is
        # covered even if the fixed grid has no point inside it.
        for bound in (lo, hi):
            if all(abs(bound - v) > 1e-12 for v in points):
                points.append(bound)
        return sorted(points)

    def _possible_labels(self, case: dict[str, Any]) -> dict[str, Any]:
        """Enumerate argmax labels over every still-missing channel grid."""
        head = case["head_snapshot"]
        readings = list(case["readings"])
        missing = [c for c in case["missing_channels"] if c not in case["resolved_channels"]]
        intervals = {item["channel"]: item for item in case["missing_intervals"]}

        if not missing:
            verdict = self._classify_vector(head, readings)
            return {
                "missing_evaluated": [],
                "combinations": 1,
                "label_counts": {verdict["label_id"]: 1},
                "labels": [verdict["label_id"]],
                "verdict": verdict,
            }

        grids = [(channel, self._grid_points(intervals[channel])) for channel in missing]
        label_counts: dict[str, int] = {}
        combinations = 0
        first_verdict: dict[str, Any] | None = None
        for values in itertools.product(*(points for _, points in grids)):
            x = list(readings)
            for channel, value in zip((c for c, _ in grids), values):
                x[channel] = value
            verdict = self._classify_vector(head, x)
            if first_verdict is None:
                first_verdict = verdict
            label_counts[verdict["label_id"]] = label_counts.get(verdict["label_id"], 0) + 1
            combinations += 1
        return {
            "missing_evaluated": missing,
            "combinations": combinations,
            "label_counts": label_counts,
            "labels": sorted(label_counts.keys()),
            "verdict": first_verdict,
        }

    def _current_verdict(self, case: dict[str, Any]) -> dict[str, Any]:
        """Classify the vector formed by on-file readings plus resolved values."""
        x = list(case["readings"])
        for channel in case["resolved_channels"]:
            x[channel] = case["resolved_values"][str(channel)]
        return self._classify_vector(case["head_snapshot"], x)

    def _evaluate_locked(self, case: dict[str, Any], trigger: str) -> dict[str, Any]:
        """Re-evaluate a case; finalise it when possible. Caller holds the lock."""
        possibility = self._possible_labels(case)
        case["last_evaluation"] = {
            "at": now_iso(),
            "trigger": trigger,
            "combinations": possibility["combinations"],
            "missing_evaluated": possibility["missing_evaluated"],
            "label_counts": possibility["label_counts"],
            "possible_labels": possibility["labels"],
        }
        distinct = possibility["labels"]
        if len(distinct) == 1:
            # All possible readings agree: deliver the verdict immediately and
            # stop initiating any further supplementary measurement.  Build the
            # verdict from an enumerated grid vector (resolved channels keep
            # their real reply values), which is guaranteed to carry the unique
            # agreed label rather than trusting stale on-file placeholders.
            verdict = self._classify_vector(
                case["head_snapshot"],
                self._vector_with_grid(case, possibility),
            )
            self._finalize_locked(
                case,
                status="verdicted",
                verdict=verdict,
                reason="unambiguous" if not case["retry_records"] else "resolved_by_retry",
                note="区间内所有可能读数判中同一标签，立即判定并停止补测。"
                if not case["retry_records"]
                else "补测读数使剩余区间全部收敛到同一标签。",
            )
            return {"final": True, "possibility": possibility}

        still_missing = [
            c for c in case["missing_channels"] if c not in case["resolved_channels"]
        ]
        budget_left = int(case["retry_budget"]) - int(case["retry_used"])
        attempted = {int(record["channel"]) for record in case["retry_records"]}
        callable_channels = [c for c in still_missing if c not in attempted]
        if budget_left <= 0 or not callable_channels:
            # Ambiguity remains but no further measurement is possible.
            verdict = self._current_verdict(case)
            self._finalize_locked(
                case,
                status="manual",
                verdict=verdict,
                reason="budget_exhausted" if budget_left <= 0 else "all_channels_failed",
                note="补测结束仍判不出唯一标签，转人工复核。",
            )
            return {"final": True, "possibility": possibility}
        return {"final": False, "possibility": possibility}

    def _vector_with_grid(self, case: dict[str, Any], possibility: dict[str, Any]) -> list[float]:
        x = list(case["readings"])
        intervals = {item["channel"]: item for item in case["missing_intervals"]}
        for channel in possibility["missing_evaluated"]:
            x[channel] = self._grid_points(intervals[channel])[0]
        for channel in case["resolved_channels"]:
            x[channel] = case["resolved_values"][str(channel)]
        return x

    def _finalize_locked(
        self, case: dict[str, Any], status: str, verdict: dict[str, Any], reason: str, note: str
    ) -> None:
        case["status"] = status
        case["finished_at"] = now_iso()
        case["result"] = {
            "label_id": verdict["label_id"],
            "label_name": verdict["label_name"],
            "label_index": verdict["label_index"],
            "tied_columns": verdict["tied_columns"],
            "reason": reason,
            "note": note,
        }
        case["duration_ms"] = max(
            0,
            round((time.perf_counter() - float(case["accepted_perf"])) * 1000.0, 3),
        )
        self._event_locked(
            case,
            "case-finalized",
            {
                "status": status,
                "reason": reason,
                "label_id": verdict["label_id"],
                "label_name": verdict["label_name"],
                "note": note,
            },
        )

    # -------------------------------------------------------------- acceptance
    def accept_case(
        self,
        sample_id: Any,
        missing_channels: Any,
        retry_budget: Any,
        latency_ms: Any,
        fault_channels: Any,
    ) -> dict[str, Any]:
        sample = get_sample(str(sample_id)) if isinstance(sample_id, str) else None
        if sample is None:
            raise ValidationError(f"本地工件样例 {sample_id!r} 不存在。")

        eligible = [item["channel"] for item in sample["missing_intervals"]]
        if not isinstance(missing_channels, list) or not missing_channels:
            raise ValidationError("请至少勾选一个缺测项（缺测区间由样例提供）。")
        chosen: list[int] = []
        for raw in missing_channels:
            try:
                channel = int(raw)
            except (TypeError, ValueError) as exc:
                raise ValidationError(f"缺测通道编号无效：{raw!r}。") from exc
            if channel not in eligible:
                raise ValidationError(
                    f"通道 {channel} 不在样例 {sample['id']} 提供的缺测区间内（可选：{eligible}）。"
                )
            if channel not in chosen:
                chosen.append(channel)

        try:
            budget = int(retry_budget)
        except (TypeError, ValueError) as exc:
            raise ValidationError("补测次数上限必须是整数。") from exc
        if not (1 <= budget <= MAX_RETRIES):
            raise ValidationError(f"补测次数上限必须在 1..{MAX_RETRIES} 之间。")

        latency_map: dict[int, int] = {}
        if latency_ms is not None:
            if not isinstance(latency_ms, dict):
                raise ValidationError("传感器延迟配置必须是 {通道: 毫秒} 对象。")
            for raw_channel, raw_delay in latency_ms.items():
                try:
                    channel = int(raw_channel)
                    delay = int(raw_delay)
                except (TypeError, ValueError) as exc:
                    raise ValidationError("延迟配置的通道与毫秒数都必须是整数。") from exc
                if channel not in eligible:
                    raise ValidationError(f"只能对样例缺测通道设置延迟：收到通道 {channel}。")
                if not (0 <= delay <= MAX_DELAY_MS):
                    raise ValidationError(f"通道 {channel} 的延迟必须在 0..{MAX_DELAY_MS} 毫秒之间。")
                latency_map[channel] = delay

        faults: list[int] = []
        if fault_channels is not None:
            if not isinstance(fault_channels, list):
                raise ValidationError("故障通道必须是通道编号数组。")
            for raw in fault_channels:
                try:
                    channel = int(raw)
                except (TypeError, ValueError) as exc:
                    raise ValidationError(f"故障通道编号无效：{raw!r}。") from exc
                if channel not in eligible:
                    raise ValidationError(f"只能把样例缺测通道设为故障：收到通道 {channel}。")
                if channel not in faults:
                    faults.append(channel)

        with self._lock:
            self.doc["case_seq"] = int(self.doc.get("case_seq", 0)) + 1
            case_id = f"INSP-{self.doc['case_seq']:04d}-{uuid.uuid4().hex[:6]}"
            head = self._freeze_head()
            accepted_at = now_iso()
            accepted_perf = time.perf_counter()
            case = {
                "id": case_id,
                "status": "open",
                "sample_id": sample["id"],
                "sample_name": sample["name"],
                "created_at": accepted_at,
                "accepted_at": accepted_at,
                "accepted_perf": accepted_perf,
                "finished_at": None,
                "duration_ms": None,
                "readings": list(sample["readings"]),
                "feature_count": len(sample["readings"]),
                "missing_intervals": [dict(item) for item in sample["missing_intervals"]],
                "missing_channels": chosen,
                "resolved_channels": [],
                "resolved_values": {},
                "retry_budget": budget,
                "retry_used": 0,
                "retry_records": [],
                "sensor_config": {
                    "latency_ms": {str(c): latency_map[c] for c in sorted(latency_map)},
                    "fault_channels": sorted(faults),
                },
                # True values are deliberately NOT copied onto the case doc.
                "head_snapshot": head,
                "live_head_at_accept": {
                    "revision": head["revision"],
                    "schema_version": head["schema_version"],
                },
                "result": None,
                "last_evaluation": None,
                "event_seq": 0,
                "events": [],
            }
            self._event_locked(
                case,
                "case-accepted",
                {
                    "sample_id": sample["id"],
                    "missing_channels": chosen,
                    "retry_budget": budget,
                    "head_revision": head["revision"],
                    "head_schema_version": head["schema_version"],
                    "labels": [f"{l['id']} {l['name']}" for l in head["labels"]],
                    "fault_channels": sorted(faults),
                },
            )
            self.doc.setdefault("cases", {})[case_id] = case

            # First evaluation: possibly an immediate verdict, zero retries.
            evaluation = self._evaluate_locked(case, trigger="accept")
            self._save_locked()
            return copy.deepcopy(case)

    # ------------------------------------------------------------ retry loop
    def run_retries(self, case_id: str, max_calls: int | None = None) -> dict[str, Any]:
        """Initiate supplementary measurements until the case finalises.

        The loop is synchronous and holds the lock only while mutating state;
        the (simulated) sensor latency happens outside the critical section.
        Each channel is called at most once and the budget is debited when the
        call is initiated, so a failed reply still consumes one attempt.
        """
        with self._lock:
            case = self._case_locked(case_id)
            if case["status"] != "open":
                raise ConflictError(
                    f"案件 {case_id} 已结束（{case['status']}），不能再发起补测。",
                    code="case_closed",
                )
            sample = get_sample(case["sample_id"])
            if sample is None:  # defensive: catalog is static
                raise InspectionError("样例目录丢失，无法补测。", code="sample_missing", status=500)
            true_values = {int(c): float(v) for c, v in sample["true_values"].items()}
            sensor = SensorService(case["sensor_config"])
            planned: list[int] = []
            # Snapshot the plan under the lock, then call sensors outside it.
            attempted = {int(record["channel"]) for record in case["retry_records"]}
            still_missing = [
                c for c in case["missing_channels"] if c not in case["resolved_channels"]
            ]
            budget_left = int(case["retry_budget"]) - int(case["retry_used"])
            for channel in still_missing:
                if channel in attempted:
                    continue
                if budget_left <= 0:
                    break
                if max_calls is not None and len(planned) >= max_calls:
                    break
                planned.append(channel)
                budget_left -= 1

        initiated: list[dict[str, Any]] = []
        for channel in planned:
            # Debit first ("发起即扣次数"): persist the initiated record before
            # the potentially slow/faulty sensor call.
            with self._lock:
                case = self._case_locked(case_id)
                if case["status"] != "open":
                    break
                if channel in {int(r["channel"]) for r in case["retry_records"]}:
                    continue
                if int(case["retry_used"]) >= int(case["retry_budget"]):
                    break
                case["retry_used"] += 1
                record = {
                    "seq": len(case["retry_records"]) + 1,
                    "channel": channel,
                    "initiated_at": now_iso(),
                    "status": "pending",
                    "ok": None,
                    "value": None,
                    "latency_ms": int(case["sensor_config"]["latency_ms"].get(str(channel), 0)),
                    "elapsed_ms": None,
                    "error": None,
                }
                case["retry_records"].append(record)
                self._event_locked(
                    case,
                    "retry-initiated",
                    {
                        "channel": channel,
                        "retry_used": case["retry_used"],
                        "retry_budget": case["retry_budget"],
                        "note": "发起即扣次数",
                    },
                )
                self._save_locked()

            reply = sensor.call(channel, true_values[channel])

            with self._lock:
                case = self._case_locked(case_id)
                record = next(r for r in case["retry_records"] if int(r["channel"]) == channel and r["status"] == "pending")
                record["elapsed_ms"] = reply["elapsed_ms"]
                if reply["ok"]:
                    record["status"] = "ok"
                    record["ok"] = True
                    record["value"] = reply["value"]
                    case["resolved_channels"].append(channel)
                    case["resolved_channels"].sort()
                    case["resolved_values"][str(channel)] = reply["value"]
                    self._event_locked(
                        case,
                        "retry-succeeded",
                        {
                            "channel": channel,
                            "value": reply["value"],
                            "elapsed_ms": reply["elapsed_ms"],
                            "note": "收到有效读数，立即重判。",
                        },
                    )
                else:
                    record["status"] = "failed"
                    record["ok"] = False
                    record["error"] = reply["error"]
                    self._event_locked(
                        case,
                        "retry-failed",
                        {
                            "channel": channel,
                            "error": reply["error"],
                            "elapsed_ms": reply["elapsed_ms"],
                            "note": "失败的通道仍算缺测。",
                        },
                    )
                evaluation = self._evaluate_locked(case, trigger="retry_reply")
                self._save_locked()
                initiated.append(copy.deepcopy(record))
                if evaluation["final"]:
                    break

        with self._lock:
            return copy.deepcopy(self._case_locked(case_id))

    def reset(self) -> None:
        with self._lock:
            self.doc = {"format": "qc-inspection/1", "case_seq": 0, "cases": {}}
            self._save_locked()
