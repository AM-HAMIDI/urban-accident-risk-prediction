"""The REST API.

    accident-risk serve                     http://127.0.0.1:8000, interactive documentation under /docs
    uvicorn --factory accident_risk.api.app:create_app
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse

from ..common import load_config
from .schemas import (HealthResponse, PredictRequest, PredictResponse, Problem, RankingResponse, RiskMapResponse, Target,
                      TrendResponse)
from .service import DataUnavailable, OutOfRange, RiskService, UnknownDistrict

ERRORS = {422: {"description": "a value is not allowed, or the time is outside the range of `/health`"},
          503: {"model": Problem, "description": "the data for this hour are not available"}}
NO_DISTRICT = {404: {"model": Problem, "description": "no such district"}}


def _service(request: Request) -> RiskService:
    return request.app.state.service


class Period:
    """Query parameters shared by the GET endpoints."""

    def __init__(self, time: Annotated[datetime | None, Query(description="start of the period; without offset it is "
                                                                          "Chicago time; default: the current hour")] = None,
                 horizon: Annotated[Literal["1", "3"], Query(description="length of the period in hours")] = "1",
                 target: Annotated[Target, Query(description="any crash, or crashes with injuries only")] = "any"):
        self.time, self.horizon, self.target = time, int(horizon), target


Service = Annotated[RiskService, Depends(_service)]
PeriodQuery = Annotated[Period, Depends()]


def create_app(service: RiskService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or RiskService(load_config())
        yield

    app = FastAPI(title="Urban accident risk", version="1.0.0", lifespan=lifespan,
                  description="Probability of a traffic crash in each of Chicago's 22 police districts for the next 1 or "
                              "3 hours. Risk levels are relative to the validation year: the top 10 % of all "
                              "district-hours are Critical, the next 20 % High, the next 30 % Medium.")

    @app.exception_handler(OutOfRange)
    async def out_of_range(_, exc):
        return JSONResponse({"detail": str(exc)}, 422)

    @app.exception_handler(UnknownDistrict)
    async def unknown_district(request, exc):
        return JSONResponse({"detail": f"no district {exc.args[0]}; districts: {_service(request).districts}"}, 404)

    @app.exception_handler(DataUnavailable)
    async def unavailable(_, exc):
        return JSONResponse({"detail": str(exc)}, 503)

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/docs")

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(s: Service):
        """State of the models and data. `degraded` means that some hours are missing or use old data."""
        return s.health()

    @app.post("/predict", response_model=PredictResponse, responses={**ERRORS, **NO_DISTRICT}, tags=["risk"])
    def predict(q: PredictRequest, s: Service):
        """Risk of one district, with the main reasons."""
        return s.predict(q.district, s.to_hour(q.start_time), q.target, q.horizon)

    @app.get("/risk-map", response_model=RiskMapResponse, responses=ERRORS, tags=["risk"])
    def risk_map(q: PeriodQuery, s: Service):
        """All districts as GeoJSON."""
        return s.risk_map(s.to_hour(q.time), q.target, q.horizon)

    @app.get("/ranking", response_model=RankingResponse, responses=ERRORS, tags=["risk"])
    def ranking(q: PeriodQuery, s: Service,
                limit: Annotated[int | None, Query(ge=1, description="only the first districts")] = None):
        """Districts from the highest to the lowest risk."""
        return s.ranking(s.to_hour(q.time), q.target, q.horizon, limit)

    @app.get("/district/{district}/trend", response_model=TrendResponse, responses={**ERRORS, **NO_DISTRICT}, tags=["risk"])
    def trend(district: int, q: PeriodQuery, s: Service,
              hours_back: Annotated[int, Query(ge=0, le=168)] = 24, hours_ahead: Annotated[int, Query(ge=0, le=72)] = 24):
        """Hour by hour before and after a time, with the observed crashes where they are known."""
        return s.trend(district, s.to_hour(q.time), q.target, q.horizon, hours_back, hours_ahead)

    return app
