from enum import Enum
from typing import List, Optional
from pydantic import BaseModel

class PIDAxis(str, Enum):
    PITCH = "pitch"
    ROLL = "roll"
    YAW = "yaw"

class PIDConfig(BaseModel):
    p_gain: float
    i_gain: float
    d_gain: float
    ff_gain: float
    d_cutoff_hz: Optional[float] = None
    gyro_cutoff_hz: Optional[float] = None

class LogSegment(BaseModel):
    start_time_micros: int
    end_time_micros: int
    num_samples: int
    axis: PIDAxis

class TimeDomainMetrics(BaseModel):
    rise_time_ms: Optional[float]
    settling_time_ms: Optional[float]
    overshoot_pct: float
    peak_time_ms: float

class TuningReport(BaseModel):
    axis: PIDAxis
    current_p: float
    current_d: float
    suggested_p: float
    suggested_d: float
    warnings: List[str]
    reduction_applied: bool
