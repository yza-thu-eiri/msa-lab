from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
import time
from typing import Any


@dataclass
class StepMetric:
    global_step: int
    loss: float
    learning_rate: float
    step_time_ms: float
    tokens_seen: int
    tokens_per_sec: float
    run_phase: str
    resumed_from: str | None
    extras: dict[str, Any] = field(default_factory=dict)


class JsonlMetricWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, metric: StepMetric) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(metric), ensure_ascii=False) + "\n")


class StepTimer:
    def __enter__(self) -> "StepTimer":
        self.start = time.perf_counter()
        self.elapsed_ms = 0.0
        return self

    def __exit__(self, *args: object) -> None:
        self.elapsed_ms = (time.perf_counter() - self.start) * 1000.0
