"""API HTTP local do Pit Wall."""

import logging
import os
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

os.environ.setdefault("OMP_NUM_THREADS", "1")

from .pitwall import PitWall
from .replay import ForecastUnavailable, MAX_STOPS, validate_plan

logger = logging.getLogger(__name__)
Compound = Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]


class Stop(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lap: Annotated[int, Field(strict=True, ge=1, le=150)]
    compound: Compound


class SimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stops: Annotated[list[Stop], Field(max_length=MAX_STOPS)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    horizon: Annotated[int, Field(strict=True, ge=1, le=20)]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pitwall = PitWall()
    yield


app = FastAPI(title="Pit Wall API", version="1.0", lifespan=lifespan)
origins = os.getenv(
    "PITWALL_CORS_ORIGINS",
    "http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:4173,http://localhost:4173",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in origins.split(",") if origin.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, error: RequestValidationError):
    return JSONResponse(status_code=422, content={
        "detail": "Revise os campos da requisição.",
        "errors": [{"field": list(item["loc"]), "type": item["type"]} for item in error.errors()],
    })


@app.exception_handler(ForecastUnavailable)
async def forecast_unavailable(_request: Request, error: ForecastUnavailable):
    return JSONResponse(status_code=422, content={"detail": str(error)})


@app.exception_handler(Exception)
async def internal_error(_request: Request, error: Exception):
    logger.error("Erro ao processar uma operação do Pit Wall.", exc_info=error)
    return JSONResponse(status_code=500, content={"detail": "O servidor não conseguiu calcular o resultado."})


def get_pitwall(request: Request) -> PitWall:
    return request.app.state.pitwall


Service = Annotated[PitWall, Depends(get_pitwall)]


def require_race(gp_id: str, service: Service):
    if gp_id not in service.catalog:
        raise HTTPException(status_code=404, detail="Grande Prêmio não encontrado.")
    if gp_id not in service.races:
        raise HTTPException(status_code=422, detail="Este GP não tem uma volta de decisão suportada.")
    return service.races[gp_id]


@app.get("/api/health")
def health(service: Service):
    return {"status": "ok", "model": service.run, "sha256": service.model_hash}


@app.get("/api/grands-prix")
def calendar(service: Service):
    return {"gps": list(service.catalog.values())}


@app.get("/api/grands-prix/{gp_id}")
def race_details(gp_id: str, service: Service):
    require_race(gp_id, service)
    return service.race_details(gp_id)


@app.post("/api/grands-prix/{gp_id}/simulations")
def run_simulation(gp_id: str, body: SimulationRequest, service: Service):
    race = require_race(gp_id, service)
    plan = tuple((stop.lap, stop.compound) for stop in body.stops)
    try:
        validate_plan(race, plan)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return service.run_simulation(gp_id, plan)


@app.post("/api/grands-prix/{gp_id}/predictions")
def predict(gp_id: str, body: PredictionRequest, service: Service):
    race = require_race(gp_id, service)
    max_horizon = race.data["limits"]["maxHorizon"]
    if body.horizon > max_horizon:
        raise HTTPException(status_code=422, detail=f"O horizonte neste GP é de até {max_horizon} voltas.")
    return service.predict(gp_id, body.horizon)
