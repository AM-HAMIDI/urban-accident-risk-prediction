"""Request and answer formats. FastAPI checks both against these classes and writes them into ``/docs``."""
from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Target = Literal["any", "injury"]
Level = Literal["Low", "Medium", "High", "Critical"]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "examples": [{"district": 8, "start_time": "2026-12-28T16:00", "horizon": 1, "target": "any"}]})
    district: int = Field(description="police district number")
    start_time: datetime | None = Field(None, description="start of the period; without offset it is Chicago time; "
                                                          "default: the current hour")
    horizon: Literal[1, 3] = Field(1, description="length of the period in hours")
    target: Target = Field("any", description="any crash, or crashes with injuries only")


class DataInfo(BaseModel):
    weather: Literal["observed", "forecast"]
    crash_data_until: str = Field(description="reports up to here are complete")
    crash_data_age_days: float = Field(description="age of the crash data at the start of the period")
    warnings: list[str]


class Answer(BaseModel):
    target: Target
    horizon_hours: int
    start_time: str = Field(description="start of the full hour, local time with offset")
    end_time: str
    model: str
    data: DataInfo


class Risk(BaseModel):
    risk_score: Annotated[float, Field(ge=0, le=1, description="probability of at least one crash in the period")]
    level: Level
    alert: bool = Field(description="score at or above the threshold with the best F1 in the validation year")


class Reason(BaseModel):
    factor: str
    effect: float = Field(description="share in the score, in log-odds; positive values raise the risk")
    direction: Literal["raises", "lowers"]


class Inputs(BaseModel):
    temperature_c: float | None
    precipitation_mm: float | None
    snowfall_cm: float | None
    wind_gusts_kmh: float | None
    usual_speed_mph: float | None
    usual_taxi_pickups: float | None
    crashes_per_day_last_known_week: float


class PredictResponse(Answer, Risk):
    district: int
    reasons: list[Reason]
    inputs: Inputs


class RankedDistrict(Risk):
    rank: int
    district: int


class RankingResponse(Answer):
    ranking: list[RankedDistrict]


class RiskFeature(BaseModel):
    type: Literal["Feature"]
    id: int
    geometry: dict[str, Any]
    properties: RankedDistrict


class RiskMapResponse(BaseModel):
    """GeoJSON."""
    type: Literal["FeatureCollection"]
    properties: Answer
    features: list[RiskFeature]


class TrendPoint(Risk):
    time: str
    observed_crashes: int | None = Field(description="crashes that started in this hour; null when not known yet")


class TrendResponse(Answer):
    district: int
    points: list[TrendPoint]


class ModelInfo(BaseModel):
    name: str
    target: Target
    horizon_hours: int
    stored_at: str
    weights_sha256: str
    trained_on: str
    test_pr_auc: float
    no_skill_pr_auc: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    problems: list[str]
    time: str
    started_at: str
    districts: int
    answers_from: str
    answers_until: str
    crash_data_until: str
    crash_data_age_days: float
    weather_observed_until: str
    weather_forecast_until: str | None
    models: list[ModelInfo]


class Problem(BaseModel):
    detail: str
