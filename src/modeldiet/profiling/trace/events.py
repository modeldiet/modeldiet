from dataclasses import dataclass
from typing import Literal

EventType = Literal[
    "function",
    "model",
    "model_component",
    "aggregation",
    "custom"
]

@dataclass
class TraceEvent:
    event_id: str
    parent_id: int | None

    event_type: EventType
    name: str

    filename: str | None
    lineno: int | None
    module: str | None

    start_time: float 
    end_time : float | None = None

    thread_id : int | None = None

    @property
    def duration(self) -> float | None:
        if self.end_time is None:
            return None

        return self.end_time - self.start_time