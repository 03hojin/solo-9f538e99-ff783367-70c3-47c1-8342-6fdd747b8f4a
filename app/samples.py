"""Deterministic local workpiece samples for the missing-reading triage console.

A sample describes one physical workpiece:

* ``readings``: the six on-file feature readings obtained at acceptance time.
* ``missing_intervals``: which sensor channels may be missing, each with the
  closed interval ``[lo, hi]`` of every value that channel could plausibly
  return.  The interval is supplied BY THE SAMPLE — operators only tick which
  of these eligible channels are actually missing for this run.
* ``true_values``: the value a local supplementary sensor (补测) would return
  for a missing channel.  Missing real values can ONLY come from a sensor
  reply packet, never from the interval grid, so this value is kept out of the
  candidate-enumeration logic and is revealed exclusively through
  :class:`~app.inspection.SensorService`.

All numbers are fixed so verification runs and demos are reproducible.  The
samples were tuned against the deterministic seed classification head so that
each required triage outcome (immediate verdict, retry-then-verdicted,
fault-to-manual, persistent ambiguity) is reachable; see ``scripts`` and
``DELIVERY.md`` for the measured scenarios.
"""

from __future__ import annotations

from typing import Any

# Candidate grid points probed inside every missing interval.  Kept coarse on
# purpose: the grid only bounds the possible-label set, it is not a reading.
CANDIDATE_GRID = (0.05, 0.50, 0.95)

SAMPLES: list[dict[str, Any]] = [
    {
        "id": "WP-CLEAR-01",
        "name": "壳体件 A（区间内判定一致，可立即分流）",
        "description": "强凹陷特征：即使两个缺测通道在各自区间内取任意值，所有组合都判中同一标签，无需补测即直接判定。",
        "readings": [0.20, 0.95, 0.30, 0.12, 0.10, 0.97],
        "missing_intervals": [
            {"channel": 1, "lo": 0.30, "hi": 0.95},
            {"channel": 5, "lo": 0.40, "hi": 0.97},
        ],
        "true_values": {1: 0.92, 5: 0.94},
    },
    {
        "id": "WP-RETRY-02",
        "name": "钣金件 B（区间有歧义，补测后定类）",
        "description": "强划痕特征：长宽比与圆度缺测时区间组合会在划痕/裂纹间摇摆；对长宽比补测成功后剩余区间即收敛到同一标签。",
        "readings": [0.95, 0.10, 0.60, 0.98, 0.92, 0.08],
        "missing_intervals": [
            {"channel": 1, "lo": 0.05, "hi": 0.95},
            {"channel": 5, "lo": 0.05, "hi": 0.50},
        ],
        "true_values": {1: 0.12, 5: 0.10},
    },
    {
        "id": "WP-FAULT-03",
        "name": "铸件 C（传感器故障，补测失败转人工）",
        "description": "中间特征工件，缺测区间存在歧义；把缺测通道在控制台设为故障后，补测回包失败且仍算缺测，额度用尽仍判不出则转人工。",
        "readings": [0.60, 0.60, 0.40, 0.60, 0.50, 0.40],
        "missing_intervals": [
            {"channel": 1, "lo": 0.05, "hi": 0.95},
            {"channel": 4, "lo": 0.05, "hi": 0.95},
        ],
        "true_values": {1: 0.55, 4: 0.48},
    },
    {
        "id": "WP-STAIN-04",
        "name": "面板件 D（三路缺测，补测额度受限）",
        "description": "污渍倾向工件，可勾选三路缺测；在较小补测额度下可观察“每路最多一次、发起即扣次数”与提前停止逻辑。",
        "readings": [0.88, 0.40, 0.05, 0.10, 0.85, 0.60],
        "missing_intervals": [
            {"channel": 0, "lo": 0.05, "hi": 0.95},
            {"channel": 2, "lo": 0.05, "hi": 0.95},
            {"channel": 3, "lo": 0.05, "hi": 0.60},
        ],
        "true_values": {0: 0.86, 2: 0.08, 3: 0.12},
    },
]


def list_samples() -> list[dict[str, Any]]:
    """Return a JSON-safe copy of the catalog without sensor true values."""
    public: list[dict[str, Any]] = []
    for sample in SAMPLES:
        public.append(
            {
                "id": sample["id"],
                "name": sample["name"],
                "description": sample["description"],
                "readings": list(sample["readings"]),
                "missing_intervals": [dict(item) for item in sample["missing_intervals"]],
                "candidate_grid": list(CANDIDATE_GRID),
                "eligible_channels": [item["channel"] for item in sample["missing_intervals"]],
            }
        )
    return public


def get_sample(sample_id: str) -> dict[str, Any] | None:
    for sample in SAMPLES:
        if sample["id"] == sample_id:
            return sample
    return None
