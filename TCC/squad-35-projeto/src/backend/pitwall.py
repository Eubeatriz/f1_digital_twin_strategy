"""Artefato treinado, catálogo histórico e operações compartilhadas pela API."""

import hashlib
import importlib
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock

import joblib
import pandas as pd

from src.front.scripts.model.race_simulation import (
    COMPOUNDS, decision_requests, observed_laps, observed_stints, round_seconds,
)

from .replay import ForecastUnavailable, Race, pit_limits, presets, simulate

SRC = Path(__file__).resolve().parents[1]
MODEL_DIR = SRC / "notebook" / "modelo"
OBSERVATIONS_DIR = SRC / "front" / "scripts" / "model" / "run"


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class PitWall:
    def __init__(self):
        # O joblib referencia as classes pelo nome original do módulo no notebook.
        sys.path.insert(0, str(MODEL_DIR))
        try:
            self.engine = importlib.import_module("f1_strategy")
            if Path(self.engine.__file__).resolve() != MODEL_DIR / "f1_strategy.py":
                raise RuntimeError("O módulo do modelo não corresponde ao artefato do notebook.")
            self.bundle = joblib.load(MODEL_DIR / "modelo.joblib")
        finally:
            sys.path.pop(0)
        self.metadata = self.bundle["metadata"]
        self.model_hash = file_digest(MODEL_DIR / "modelo.joblib")
        self.run = {
            "runId": self.model_hash[:16],
            "trainingYears": self.metadata["years"],
            "engineSha": file_digest(MODEL_DIR / "f1_strategy.py"),
        }

        self.catalog, self.races = self._load_calendar()
        self.lock = Lock()
        self._simulation_cache = lru_cache(maxsize=128)(self._simulate)
        self._presets_cache = lru_cache(maxsize=24)(self._initial_results)

    def _load_calendar(self):
        observations = pd.read_pickle(OBSERVATIONS_DIR / "export_raw_comparison.pkl").sort_values("LapNumber")
        winners = pd.read_pickle(OBSERVATIONS_DIR / "export_winners.pkl").sort_values("RoundNumber")
        catalog, races = {}, {}
        for winner in winners.itertuples():
            round_number = int(winner.RoundNumber)
            gp_id = f"gp_{round_number:02d}"
            drivers = observations.loc[
                observations.Year.eq(winner.Year)
                & observations.RoundNumber.eq(round_number)
                & observations.DriverNumber.astype(str).eq(str(winner.DriverNumber))
            ]
            if drivers.empty or drivers.LapNumber.duplicated().any():
                raise RuntimeError(f"Histórico inconsistente para {gp_id}.")
            circuit = str(drivers.iloc[0].Circuit)
            total = int(drivers.LapNumber.max())
            name = f"GP {round_number:02d} · {circuit.replace('_', ' ')}"
            anchor = next(
                (
                    request for request in decision_requests(self.engine, drivers)
                    if request["current_lap"] < total and request["circuit"] in self.metadata["circuits"]
                ),
                None,
            )
            catalog[gp_id] = {
                "id": gp_id, "round": round_number, "name": name, "circuit": circuit, "totalLaps": total,
                "decisionLap": anchor["current_lap"] if anchor else None,
                "winner": str(winner.winner_driver), "available": anchor is not None,
            }
            if anchor:
                races[gp_id] = self._make_race(gp_id, catalog[gp_id], drivers, winner, anchor)
        return catalog, races

    def _make_race(self, gp_id, entry, drivers, winner, anchor):
        circuit = entry["circuit"]
        decision = anchor["current_lap"]
        observations = observed_laps(drivers)
        stints = observed_stints(drivers)
        prefix = [row["t"] for row in observations if row["lap"] <= decision]
        complete = len(prefix) == decision and all(time is not None for time in prefix)
        warnings = []
        if not complete:
            warnings.append("Há voltas sem tempo no histórico inicial. A comparação usa o tempo após a decisão.")
        if any(row["c"] is None or row["stint"] is None for row in observations):
            warnings.append("Há voltas históricas sem registro de composto ou stint.")
        if not anchor.get("telemetry"):
            warnings.append("O histórico local não inclui sinais de telemetria agregados.")
        fuel = self.metadata["fuel_proxy"]
        start = {
            "compound": anchor["compound"], "age": anchor["tyre_life"],
            "stint": anchor["stint"], "stintStart": anchor["current_stint_start_lap"],
        }
        return Race(data={
            "schema": "pitwall-live-1",
            "run": self.run,
            "meta": {
                "id": gp_id, "round": entry["round"], "year": int(winner.Year),
                "name": entry["name"], "circuit": circuit, "totalLaps": entry["totalLaps"],
                "winner": {
                    "code": str(winner.winner_driver), "name": str(winner.winner_name),
                    "team": str(winner.winner_team), "number": str(winner.DriverNumber),
                },
                "decisionLap": decision, "decisionReason": "first_supported_prefix_at_or_after_lap_10",
                "weather": anchor["weather"], "rainfall": anchor["weather"]["rainfall"],
                "fuelGain": float(fuel["by_circuit"].get(circuit, fuel["global_gain_s_per_lap"])),
                "warnings": warnings,
            },
            "observed": observations,
            "observedStints": stints,
            "prefixObservedSeconds": round_seconds(sum(prefix)) if complete else None,
            "start": start,
            "available": list(COMPOUNDS),
            "usedBefore": sorted({
                stint["compound"] for stint in stints
                if stint["end"] < start["stintStart"] and stint["compound"] in COMPOUNDS
            }),
            "limits": pit_limits(decision, entry["totalLaps"]),
        }, anchor=anchor)

    def _simulate(self, gp_id, plan):
        return simulate(self.engine, self.bundle, self.races[gp_id], plan)

    def _initial_results(self, gp_id):
        results = []
        for plan in presets(self.races[gp_id]):
            try:
                results.append(self._simulation_cache(gp_id, plan))
            except ForecastUnavailable:
                continue
        if not any(result["valid"] for result in results):
            raise ForecastUnavailable("Nenhum plano inicial com previsão completa neste GP.")
        return results

    def race_details(self, gp_id):
        with self.lock:
            results = self._presets_cache(gp_id)
        return {"race": self.races[gp_id].data, "initialResults": results}

    def run_simulation(self, gp_id, plan):
        # Os estimadores são compartilhados entre as requisições deste processo.
        with self.lock:
            return self._simulation_cache(gp_id, plan)

    def predict(self, gp_id, horizon):
        race = self.races[gp_id]
        request = dict(
            race.anchor, total_laps=race.data["meta"]["totalLaps"], horizon=horizon,
            pit_window_laps=0, available_compounds=[],
        )
        with self.lock:
            response = self.engine.predict_live(request, self.bundle)
        if response["status"] != "ok" or not response["forecast"]["laps"]:
            raise ForecastUnavailable("O modelo não retornou previsão para este contexto.")
        return {
            "gpId": gp_id, "modelId": self.run["runId"], "provenance": "model",
            "decisionLap": request["current_lap"], "horizon": horizon,
            "laps": response["forecast"]["laps"], "warnings": response["warnings"],
        }
