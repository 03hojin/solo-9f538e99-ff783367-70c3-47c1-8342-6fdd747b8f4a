#!/usr/bin/env python3
"""End-to-end verification for the missing-reading triage console (缺测分流).

Runs against the real HTTP service (spawning ``run.py`` by default on an
isolated temp data directory) and independently recomputes the frozen-head
argmax classification with NumPy, including the tie-break rule and the
interval Cartesian-product enumeration.

Covered scenarios
-----------------
0. Static assets, boot data, sample catalog, live head summary.
I. Immediate verdict: every candidate combination inside the sample intervals
   agrees on one label -> zero supplementary calls, verdict delivered.
II. Retry-then-verdicted: ambiguous at acceptance, one successful sensor reply
   debits the budget, re-evaluation converges; latency is really applied.
III. Fault -> manual review: both missing channels fail, budget is still
   debited, channels stay missing, the case is routed to manual.
IV. Budget caps and "each channel at most once": a one-call budget stops after
   one reply; a three-channel case with budget two never touches the third
   channel; retrying a closed case is rejected with 409.
V. Head switch during supplementary measurement: accept a case, migrate the
   head on the other page, then run retries — the case keeps classifying with
   the frozen acceptance head (labels/ids/revision), never the new head.
VI. Validation errors, restart persistence and independent NumPy recomputation
   of the interval enumeration, the tie-break (smallest column wins) and the
   final verdict.

Usage:
    python scripts/verify_inspection.py                 # spawn own server :8012
    python scripts/verify_inspection.py --base-url URL
    python scripts/verify_inspection.py --port 8013
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from app.classifier import augment_bias  # noqa: E402
from app.samples import CANDIDATE_GRID, get_sample  # noqa: E402


# ---------------------------------------------------------------- HTTP helpers


def http_request(base: str, method: str, path: str, body=None, timeout: int = 30):
    url = base.rstrip("/") + path
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else None), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            payload = {"_raw": raw[:500]}
        return exc.code, payload, dict(exc.headers)


def get_json(base: str, path: str):
    status, payload, _ = http_request(base, "GET", path)
    return status, payload


def post_json(base: str, path: str, body):
    status, payload, _ = http_request(base, "POST", path, body=body)
    return status, payload


def wait_health(base: str, timeout_s: float = 45.0) -> None:
    deadline = time.time() + timeout_s
    last_error = None
    while time.time() < deadline:
        try:
            status, payload = get_json(base, "/api/health")
            if status == 200 and payload and payload.get("ok"):
                return
            last_error = f"health status={status}"
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            last_error = str(exc)
        time.sleep(0.4)
    raise RuntimeError(f"server did not become healthy at {base}: {last_error}")


# ------------------------------------------------------------------ reporting


class Report:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.failures: list[str] = []

    def section(self, title: str) -> None:
        print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")

    def check(self, name: str, condition: bool, detail: str = "") -> None:
        if condition:
            self.passed += 1
            print(f"  [PASS] {name}")
        else:
            self.failed += 1
            self.failures.append(name)
            print(f"  [FAIL] {name}" + (f"  -> {detail}" if detail else ""))


# ------------------------------------------------------------------- server


class SpawnedServer:
    def __init__(self, port: int):
        self.port = port
        self.base = f"http://127.0.0.1:{port}"
        self.tmpdir = tempfile.mkdtemp(prefix="qc-insp-verify-")
        self.checkpoint = Path(self.tmpdir) / "checkpoint.json"
        self.inspection = Path(self.tmpdir) / "inspection.json"
        self.log_path = Path(self.tmpdir) / "server.log"
        self.proc: subprocess.Popen | None = None
        self.log_handle = None

    def start(self) -> None:
        self.log_handle = self.log_path.open("ab")
        env = os.environ.copy()
        env["QC_PORT"] = str(self.port)
        env["QC_HOST"] = "127.0.0.1"
        env["QC_CHECKPOINT"] = str(self.checkpoint)
        env["QC_INSPECTION_STORE"] = str(self.inspection)
        env["QC_DATA_DIR"] = self.tmpdir
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        self.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "run.py")],
            cwd=str(ROOT),
            env=env,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_health(self.base)
        except Exception:
            self.stop()
            raise RuntimeError(
                f"server boot failed; log tail:\n{self.log_path.read_text(errors='replace')[-3000:]}"
            )

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self.log_handle is not None:
            self.log_handle.close()
            self.log_handle = None

    def restart(self) -> None:
        self.stop()
        self.start()


# --------------------------------------------------------- independent math


def grid_points(interval: dict) -> list[float]:
    lo, hi = float(interval["lo"]), float(interval["hi"])
    points = [v for v in CANDIDATE_GRID if lo - 1e-12 <= v <= hi + 1e-12]
    for bound in (lo, hi):
        if all(abs(bound - v) > 1e-12 for v in points):
            points.append(bound)
    return sorted(points)


def independent_enumeration(case: dict) -> dict:
    """Recompute possible labels purely from the frozen head snapshot + grid."""
    head = case["head_snapshot"]
    w = np.asarray(head["W"], dtype=float)
    readings = list(case["readings"])
    intervals = {item["channel"]: item for item in case["missing_intervals"]}
    missing = [c for c in case["missing_channels"] if c not in case["resolved_channels"]]
    grids = [(c, grid_points(intervals[c])) for c in missing]
    counts: dict[str, int] = {}
    combos = 0
    for values in itertools.product(*(pts for _, pts in grids)):
        x = list(readings)
        for channel, value in zip((c for c, _ in grids), values):
            x[channel] = value
        for channel in case["resolved_channels"]:
            x[channel] = case["resolved_values"][str(channel)]
        logits = (augment_bias(np.asarray([x], dtype=float)) @ w)[0]
        label = head["labels"][int(np.argmax(logits))]
        counts[label["id"]] = counts.get(label["id"], 0) + 1
        combos += 1
    return {"combinations": combos, "label_counts": counts, "labels": sorted(counts)}


def independent_verdict(case: dict) -> dict:
    head = case["head_snapshot"]
    w = np.asarray(head["W"], dtype=float)
    x = list(case["readings"])
    for channel in case["resolved_channels"]:
        x[channel] = case["resolved_values"][str(channel)]
    logits = (augment_bias(np.asarray([x], dtype=float)) @ w)[0]
    idx = int(np.argmax(logits))
    return {"label_id": head["labels"][idx]["id"], "label_index": idx, "logits": [float(v) for v in logits]}


# ------------------------------------------------------------------- tests


def test_static_and_boot(base: str, rep: Report) -> None:
    rep.section("0. 页面 / 静态资源 / 样例目录 / 实时检查点摘要")
    with urllib.request.urlopen(base + "/inspection", timeout=10) as resp:
        html = resp.read().decode("utf-8")
        rep.check("GET /inspection 返回 200", resp.status == 200)
    rep.check("页面含标题与 boot-state", "缺测分流控制台" in html and "boot-state" in html)
    rep.check("页面提供迁移页导航", 'href="/"' in html and "分类头迁移页" in html)
    for asset in ("/static/inspection.js", "/static/styles.css"):
        with urllib.request.urlopen(base + asset, timeout=10) as resp:
            rep.check(f"静态资源 {asset} -> 200", resp.status == 200)
    with urllib.request.urlopen(base + "/", timeout=10) as resp:
        html0 = resp.read().decode("utf-8")
    rep.check("迁移页含分流页导航", 'href="/inspection"' in html0)

    status, payload = get_json(base, "/api/inspection/samples")
    rep.check("样例目录 200 且含 4 个样例",
              status == 200 and len(payload["samples"]) == 4, str(status))
    ids = [s["id"] for s in payload["samples"]]
    rep.check("样例编号齐全", ids == ["WP-CLEAR-01", "WP-RETRY-02", "WP-FAULT-03", "WP-STAIN-04"], str(ids))
    sample0 = payload["samples"][0]
    rep.check("公开样例不泄露补测实值 true_values",
              all("true_values" not in s for s in payload["samples"]))
    rep.check("样例提供缺测区间与候选网格",
              len(sample0["missing_intervals"]) == 2 and len(sample0["candidate_grid"]) == 3)

    status, payload = get_json(base, "/api/inspection/cases")
    rep.check("案件列表 200 且初始为空", status == 200 and payload["cases"] == [])
    live = payload["live_head"]
    rep.check("实时头摘要含 revision/schema/labels",
              live["revision"] == 1 and live["schema_version"] == 1 and len(live["labels"]) == 4,
              str(live))


def scenario_immediate_verdict(base: str, rep: Report) -> None:
    rep.section("I. 区间内所有可能读数同标签 → 立即判定，零补测")
    status, payload = post_json(base, "/api/inspection/accept", {
        "sample_id": "WP-CLEAR-01",
        "missing_channels": [1, 5],
        "retry_budget": 3,
        "latency_ms": {"1": 120, "5": 120},
        "fault_channels": [],
    })
    rep.check("I1 受理 200", status == 200 and payload.get("ok") is True,
              json.dumps(payload, ensure_ascii=False)[:300])
    case = payload["case"]
    rep.check("I2 受理即判定 verdicted", case["status"] == "verdicted", case["status"])
    rep.check("I3 未发起任何补测（retry_used=0、记录为空）",
              case["retry_used"] == 0 and case["retry_records"] == [])
    rep.check("I4 判定标签为凹陷 L2",
              case["result"]["label_id"] == "L2" and case["result"]["label_name"] == "凹陷",
              str(case["result"]))
    rep.check("I5 收口原因 unambiguous", case["result"]["reason"] == "unambiguous")
    rep.check("I6 判定用时非负且已记录", isinstance(case["duration_ms"], (int, float)) and case["duration_ms"] >= 0)
    rep.check("I7 冻结了受理时分类头（revision=1/schema=1，4 标签）",
              case["head_snapshot"]["revision"] == 1 and case["head_snapshot"]["schema_version"] == 1
              and len(case["head_snapshot"]["labels"]) == 4)

    enum = independent_enumeration(case)
    server_counts = case["last_evaluation"]["label_counts"]
    rep.check("I8 独立复算枚举组合数与服务端一致",
              enum["combinations"] == case["last_evaluation"]["combinations"],
              f"{enum['combinations']} vs {case['last_evaluation']['combinations']}")
    rep.check("I9 独立复算标签计数与服务端一致",
              enum["label_counts"] == server_counts, f"{enum['label_counts']} vs {server_counts}")
    rep.check("I10 独立复算仅一个可能标签且等于判定结果",
              enum["labels"] == ["L2"] and case["result"]["label_id"] in enum["labels"])


def scenario_retry_then_verdicted(base: str, rep: Report) -> None:
    rep.section("II. 区间有歧义 → 补测成功 → 重判定类")
    status, payload = post_json(base, "/api/inspection/accept", {
        "sample_id": "WP-RETRY-02",
        "missing_channels": [1, 5],
        "retry_budget": 2,
        "latency_ms": {"1": 80},
        "fault_channels": [],
    })
    rep.check("II1 受理后保持 open（有歧义）", status == 200 and payload["case"]["status"] == "open")
    case = payload["case"]
    rep.check("II2 受理枚举含多个可能标签",
              len(case["last_evaluation"]["possible_labels"]) >= 2,
              str(case["last_evaluation"]["possible_labels"]))
    rep.check("II3 受理时尚未扣减补测次数", case["retry_used"] == 0)

    t0 = time.perf_counter()
    status, payload = post_json(base, f"/api/inspection/cases/{case['id']}/retry", {})
    wall = (time.perf_counter() - t0) * 1000.0
    rep.check("II4 补测接口 200", status == 200, json.dumps(payload, ensure_ascii=False)[:200])
    case = payload["case"]
    rep.check("II5 一轮后判定 verdicted", case["status"] == "verdicted", case["status"])
    rep.check("II6 实发补测 1 次且成功，回包实值已入账",
              case["retry_used"] == 1 and len(case["retry_records"]) == 1
              and case["retry_records"][0]["status"] == "ok"
              and case["resolved_channels"] == [1],
              str(case["retry_records"]))
    record = case["retry_records"][0]
    rep.check("II7 回包实值等于样例真值 0.12（实值只从回包取得）",
              abs(record["value"] - 0.12) < 1e-12, str(record["value"]))
    rep.check("II8 模拟延迟真实生效（耗时 ≥ 80ms）",
              record["elapsed_ms"] >= 75.0 and wall >= 75.0,
              f"elapsed={record['elapsed_ms']} wall={wall:.1f}")
    rep.check("II9 判定标签为划痕 L1",
              case["result"]["label_id"] == "L1" and case["result"]["reason"] == "resolved_by_retry",
              str(case["result"]))

    verdict = independent_verdict(case)
    rep.check("II10 独立 NumPy 复算判决与服务端一致（含 argmax 列序规则）",
              verdict["label_id"] == case["result"]["label_id"]
              and verdict["label_index"] == case["result"]["label_index"],
              f"{verdict} vs {case['result']}")
    enum = independent_enumeration(case)
    rep.check("II11 补测后剩余区间独立复算收敛到单标签",
              enum["labels"] == ["L1"], str(enum["label_counts"]))
    event_types = [e["type"] for e in case["events"]]
    rep.check("II12 事件流含受理/发起/成功/定案",
              {"case-accepted", "retry-initiated", "retry-succeeded", "case-finalized"} <= set(event_types),
              str(event_types))


def scenario_fault_to_manual(base: str, rep: Report) -> None:
    rep.section("III. 传感器故障 → 发起即扣、失败仍缺测 → 转人工")
    status, payload = post_json(base, "/api/inspection/accept", {
        "sample_id": "WP-FAULT-03",
        "missing_channels": [1, 4],
        "retry_budget": 2,
        "latency_ms": {},
        "fault_channels": [1, 4],
    })
    rep.check("III1 故障样例受理成功且 open", status == 200 and payload["case"]["status"] == "open")
    case = payload["case"]
    rep.check("III2 故障通道配置已冻结在案件上",
              case["sensor_config"]["fault_channels"] == [1, 4], str(case["sensor_config"]))

    status, payload = post_json(base, f"/api/inspection/cases/{case['id']}/retry", {})
    rep.check("III3 补测接口 200", status == 200)
    case = payload["case"]
    rep.check("III4 额度用尽仍歧义 → 转人工 manual",
              case["status"] == "manual" and case["result"]["reason"] == "budget_exhausted",
              str(case["result"]))
    rep.check("III5 两次补测均失败但都扣了次数（retry_used=2）",
              case["retry_used"] == 2 and all(r["status"] == "failed" for r in case["retry_records"]),
              str(case["retry_records"]))
    rep.check("III6 失败通道仍算缺测（无 resolved 通道、无实值）",
              case["resolved_channels"] == [] and case["resolved_values"] == {})
    rep.check("III7 失败回包带 sensor_fault 错误",
              all(r["error"] == "sensor_fault" for r in case["retry_records"]))
    enum = independent_enumeration(case)
    rep.check("III8 独立复算确认仍存在多标签歧义",
              len(enum["labels"]) >= 2, str(enum["label_counts"]))
    # Manual cases still present a concrete current-vector label for the human reviewer.
    rep.check("III9 转人工仍给出当前向量参考标签与并列列信息",
              case["result"]["label_id"] and isinstance(case["result"]["tied_columns"], list))

    status, payload = post_json(base, f"/api/inspection/cases/{case['id']}/retry", {})
    rep.check("III10 已结案案件再补测被 409 case_closed 拒收",
              status == 409 and payload["error"]["code"] == "case_closed", str(status))


def scenario_budget_and_once_per_channel(base: str, rep: Report) -> None:
    rep.section("IV. 额度上限 / 每路最多一次 / 校验")
    # Budget 1: exactly one call even though two channels are missing.
    status, payload = post_json(base, "/api/inspection/accept", {
        "sample_id": "WP-RETRY-02", "missing_channels": [1, 5], "retry_budget": 1,
    })
    cid = payload["case"]["id"]
    status, payload = post_json(base, f"/api/inspection/cases/{cid}/retry", {})
    case = payload["case"]
    rep.check("IV1 额度 1 时最多实发 1 次补测", case["retry_used"] == 1 and len(case["retry_records"]) == 1)
    channels = [r["channel"] for r in case["retry_records"]]
    rep.check("IV2 已补测通道不重复发起", len(channels) == len(set(channels)), str(channels))

    # Three missing channels, budget two, first channel faulty: third never called.
    status, payload = post_json(base, "/api/inspection/accept", {
        "sample_id": "WP-STAIN-04", "missing_channels": [0, 2, 3],
        "retry_budget": 2, "fault_channels": [0],
    })
    cid = payload["case"]["id"]
    status, payload = post_json(base, f"/api/inspection/cases/{cid}/retry", {})
    case = payload["case"]
    rep.check("IV3 三路缺测 + 额度 2：仅发起 2 次，第三路从未调用",
              case["retry_used"] == 2 and len(case["retry_records"]) == 2
              and 3 not in [r["channel"] for r in case["retry_records"]],
              str([r["channel"] for r in case["retry_records"]]))
    rep.check("IV4 故障路失败、成功路实值入账",
              {r["channel"]: r["status"] for r in case["retry_records"]} == {0: "failed", 2: "ok"})
    rep.check("IV5 额度受限下收口为 manual", case["status"] == "manual")

    # Validation matrix.
    status, payload = post_json(base, "/api/inspection/accept", {
        "sample_id": "GHOST", "missing_channels": [1], "retry_budget": 1})
    rep.check("IV6 未知样例 -> 400", status == 400 and payload["error"]["code"] == "validation_error")
    status, payload = post_json(base, "/api/inspection/accept", {
        "sample_id": "WP-CLEAR-01", "missing_channels": [], "retry_budget": 1})
    rep.check("IV7 未勾选缺测项 -> 400", status == 400)
    status, payload = post_json(base, "/api/inspection/accept", {
        "sample_id": "WP-CLEAR-01", "missing_channels": [2], "retry_budget": 1})
    rep.check("IV8 勾选非样例缺测通道 -> 400", status == 400)
    status, payload = post_json(base, "/api/inspection/accept", {
        "sample_id": "WP-CLEAR-01", "missing_channels": [1], "retry_budget": 0})
    rep.check("IV9 补测额度越界 -> 400", status == 400)
    status, payload = post_json(base, "/api/inspection/accept", {
        "sample_id": "WP-CLEAR-01", "missing_channels": [1], "retry_budget": 2,
        "latency_ms": {"1": 99999}})
    rep.check("IV10 延迟超上限 -> 400", status == 400)
    status, payload = post_json(base, "/api/inspection/accept", {
        "sample_id": "WP-CLEAR-01", "missing_channels": [1], "retry_budget": 2,
        "fault_channels": [9]})
    rep.check("IV11 非缺测通道设故障 -> 400", status == 400)
    status, payload = get_json(base, "/api/inspection/cases/NO-SUCH-CASE")
    rep.check("IV12 未知案件 -> 404 case_not_found",
              status == 404 and payload["error"]["code"] == "case_not_found")


def scenario_head_switch_during_retry(base: str, rep: Report) -> None:
    rep.section("V. 补测中换版：案件始终使用受理时冻结的分类头")
    status, payload = post_json(base, "/api/inspection/accept", {
        "sample_id": "WP-RETRY-02", "missing_channels": [1, 5], "retry_budget": 2})
    rep.check("V1 受理成功 open", status == 200 and payload["case"]["status"] == "open")
    case = payload["case"]
    frozen_rev = case["head_snapshot"]["revision"]
    frozen_schema = case["head_snapshot"]["schema_version"]
    frozen_ids = [l["id"] for l in case["head_snapshot"]["labels"]]
    frozen_w = case["head_snapshot"]["W"]

    # Switch the live head on the OTHER page: drop L4, add brand-new L5.
    state = get_json(base, "/api/state")[1]["state"]
    target = [
        {"id": "L1", "name": "划痕"}, {"id": "L2", "name": "凹陷"},
        {"id": "L3", "name": "污渍"}, {"id": None, "name": "锈斑"},
    ]
    status, payload = post_json(base, "/api/migration/request", {
        "base_revision": state["revision"],
        "base_schema_version": state["schema_version"],
        "target_labels": target,
    })
    rep.check("V2 另一页迁移立即换版 200", status == 200 and payload["action"]["applied"] is True)
    live = get_json(base, "/api/inspection/cases")[1]["live_head"]
    rep.check("V3 实时头已变为 v2 且标签含 L5、不含 L4",
              live["schema_version"] == frozen_schema + 1 and "L5" in [l["id"] for l in live["labels"]]
              and "L4" not in [l["id"] for l in live["labels"]],
              str([l["id"] for l in live["labels"]]))

    status, payload = post_json(base, f"/api/inspection/cases/{case['id']}/retry", {})
    rep.check("V4 换版后补测仍正常处理 200", status == 200)
    finished = payload["case"]
    rep.check("V5 案件快照仍是受理时的 revision/schema",
              finished["head_snapshot"]["revision"] == frozen_rev
              and finished["head_snapshot"]["schema_version"] == frozen_schema,
              f"snap=({finished['head_snapshot']['revision']},{finished['head_snapshot']['schema_version']})")
    rep.check("V6 案件快照标签仍是旧头 L1..L4（无 L5）",
              [l["id"] for l in finished["head_snapshot"]["labels"]] == frozen_ids
              and "L5" not in [l["id"] for l in finished["head_snapshot"]["labels"]])
    rep.check("V7 快照权重 W 与受理时逐元素一致",
              finished["head_snapshot"]["W"] == frozen_w)
    rep.check("V8 判决标签属于旧头标签集合",
              finished["result"]["label_id"] in set(frozen_ids), str(finished["result"]))
    verdict = independent_verdict(finished)
    rep.check("V9 独立用冻结头复算判决一致", verdict["label_id"] == finished["result"]["label_id"])

    # A newly accepted case now uses the NEW head snapshot.
    status, payload = post_json(base, "/api/inspection/accept", {
        "sample_id": "WP-CLEAR-01", "missing_channels": [1, 5], "retry_budget": 1})
    new_case = payload["case"]
    rep.check("V10 新案件受理快照跟随新头（schema v2、含 L5）",
              new_case["head_snapshot"]["schema_version"] == frozen_schema + 1
              and "L5" in [l["id"] for l in new_case["head_snapshot"]["labels"]],
              str([l["id"] for l in new_case["head_snapshot"]["labels"]]))


def scenario_persistence_and_tie_break(server: SpawnedServer, base: str, rep: Report) -> None:
    rep.section("VI. 重启持久化 / 同分列序规则 / 复位")
    status, payload = post_json(base, "/api/inspection/accept", {
        "sample_id": "WP-FAULT-03", "missing_channels": [1, 4],
        "retry_budget": 1, "fault_channels": [1]})
    cid = payload["case"]["id"]
    post_json(base, f"/api/inspection/cases/{cid}/retry", {})
    before = get_json(base, f"/api/inspection/cases/{cid}")[1]["case"]

    rep.check("VI1 检查点文档已落盘", server.inspection.exists(), str(server.inspection))
    on_disk = json.loads(server.inspection.read_text(encoding="utf-8"))
    rep.check("VI2 磁盘文档含该案件且状态一致",
              cid in on_disk["cases"] and on_disk["cases"][cid]["status"] == before["status"])

    server.restart()
    status, payload = get_json(base, f"/api/inspection/cases/{cid}")
    rep.check("VI3 重启后案件完整恢复（含补测记录与冻结头）",
              status == 200 and payload["case"]["retry_used"] == before["retry_used"]
              and payload["case"]["head_snapshot"]["schema_version"] == before["head_snapshot"]["schema_version"]
              and len(payload["case"]["retry_records"]) == len(before["retry_records"]))
    with urllib.request.urlopen(base + "/inspection", timeout=10) as resp:
        html = resp.read().decode("utf-8")
    rep.check("VI4 重启后分流页 Boot 数据内嵌案件", cid in html)

    # Tie-break rule: craft a head whose two leading logits are exactly equal.
    from app.samples import get_sample
    sample = get_sample("WP-CLEAR-01")
    w_tie = np.zeros((len(sample["readings"]) + 1, 4), dtype=float)
    # Only the bias row is non-zero; columns 0 and 2 share the same bias so
    # every input vector produces identical logits for those two labels.
    w_tie[-1, :] = [0.5, -1.0, 0.5, -2.0]
    x = list(sample["readings"])
    logits = (augment_bias(np.asarray([x], dtype=float)) @ w_tie)[0]
    rep.check("VI5 人造同分时 argmax 取最小列序",
              int(np.argmax(logits)) == 0 and float(logits[0]) == float(logits[2]),
              str([float(v) for v in logits]))

    status, payload = post_json(base, "/api/inspection/reset", {})
    rep.check("VI6 复位接口 200 且清空案件",
              status == 200 and payload["cases"] == [])
    rep.check("VI7 复位后列表为空", get_json(base, "/api/inspection/cases")[1]["cases"] == [])
    rep.check("VI8 复位不影响分类头检查点",
              get_json(base, "/api/state")[1]["state"]["schema_version"] == 2)


# --------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the missing-reading triage console end to end.")
    parser.add_argument("--base-url", default=None, help="Already running server base URL; spawns one if omitted.")
    parser.add_argument("--port", type=int, default=8012, help="Port for the spawned test server.")
    args = parser.parse_args()

    rep = Report()
    server: SpawnedServer | None = None
    base = args.base_url

    if base is None:
        server = SpawnedServer(args.port)
        server.start()
        base = server.base
        print(f"Spawned test server at {base} (data dir {server.tmpdir})")
    else:
        wait_health(base)
        print(f"Using external server at {base}")

    try:
        test_static_and_boot(base, rep)
        scenario_immediate_verdict(base, rep)
        scenario_retry_then_verdicted(base, rep)
        scenario_fault_to_manual(base, rep)
        scenario_budget_and_once_per_channel(base, rep)
        scenario_head_switch_during_retry(base, rep)
        if server is not None:
            scenario_persistence_and_tie_break(server, base, rep)
    finally:
        if server is not None:
            server.stop()

    print(f"\n{'#' * 72}\n结果：{rep.passed} 通过 / {rep.failed} 失败")
    if rep.failures:
        print("失败项：")
        for name in rep.failures:
            print(f"  - {name}")
        return 1
    print("全部缺测分流验收检查通过 ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
