"""Encadeamento de ritmo e transições de box usado pelo exportador e pela API."""

import numpy as np
import pandas as pd

COMPOUNDS = ("HARD", "MEDIUM", "SOFT", "INTERMEDIATE", "WET")
MIN_STINT = 6
POST_LAPS = 5


def round_seconds(value):
    return round(float(value), 3) if value is not None and np.isfinite(value) else None


def observed_laps(race):
    return [
        {
            "lap": int(row.LapNumber),
            "t": round_seconds(row.LapTimeSeconds),
            "c": str(row.Compound) if pd.notna(row.Compound) and row.Compound in COMPOUNDS else None,
            "age": int(row.TyreLife) if pd.notna(row.TyreLife) else None,
            "stint": int(row.Stint) if pd.notna(row.Stint) else None,
            "pitIn": bool(row.PitIn) if pd.notna(row.PitIn) else False,
            "pitOut": bool(row.PitOut) if pd.notna(row.PitOut) else False,
            "elig": bool(row.eligible) if pd.notna(row.eligible) else False,
            "ts": str(row.TrackStatus) if pd.notna(row.TrackStatus) else None,
        }
        for row in race.itertuples()
    ]


def observed_stints(race):
    stints = []
    for stint, group in race.loc[race.Stint.notna()].groupby("Stint"):
        compounds = group.Compound.mode()
        if not compounds.empty:
            stints.append({
                "stint": int(stint), "compound": str(compounds.iloc[0]),
                "start": int(group.LapNumber.min()), "end": int(group.LapNumber.max()),
            })
    return sorted(stints, key=lambda stint: stint["start"])


def decision_requests(engine, race):
    for lap in race.loc[race.LapNumber.ge(10), "LapNumber"].unique():
        prefix = race.loc[race.LapNumber.le(lap)]
        try:
            request = engine.historical_request(prefix, int(lap), horizon=10)
        except ValueError:
            continue
        if (
            len(request["recent_laps"]) >= 3
            and str(prefix.iloc[-1].TrackStatus) == "1"
            and request["weather"].get("rainfall") is False
        ):
            yield request


def split_of(history):
    for lap in reversed(history):
        sectors = lap.get("sectors_seconds")
        if sectors and all(value is not None for value in sectors) and sum(sectors) > 0:
            return [float(value) / sum(sectors) for value in sectors]
    return None


def simulated_history_lap(lap, stint, time, split):
    record = {"lap": int(lap), "stint": int(stint), "lap_time_seconds": float(time)}
    # As proporções da âncora alimentam o próximo bloco, sem exibir setores sintéticos.
    if split:
        record["sectors_seconds"] = [round(time * share, 3) for share in split]
    return record


class Segment:
    def __init__(self, start):
        self.start = start
        self.times = []
        self.horizons = []
        self.ages = []
        self.kinds = []

    def add(self, time, age, kind, horizon=None):
        self.times.append(round_seconds(time))
        self.horizons.append(horizon)
        self.ages.append(int(age))
        self.kinds.append(kind)

    def compact(self):
        ages = self.ages
        if any(age != ages[i - 1] + 1 for i, age in enumerate(ages) if i >= 2):
            raise ValueError("Idade dos pneus não consecutiva no segmento.")
        return {
            "start": self.start,
            "t": self.times,
            "m": "".join(self.kinds),
            "z": "".join("-" if h is None else str(h % 10) for h in self.horizons),
            "a0": ages[0] if ages else 0,
            "a1": ages[1] if len(ages) > 1 else (ages[0] + 1 if ages else 1),
        }


class RaceSimulator:
    def __init__(self, engine, bundle, request):
        self.engine = engine
        self.bundle = bundle
        self.metadata = bundle["metadata"]
        self.base = {
            key: request[key]
            for key in ("circuit", "year", "weather", "telemetry", "position", "fresh_tyre")
            if key in request
        }
        self.initial_split = split_of(request["recent_laps"])
        self.rates = {}
        self.calls = 0

    def request_at(self, lap, stint, compound, age, start, history, horizon, compounds=()):
        return dict(
            self.base, current_lap=int(lap), stint=int(stint), compound=compound,
            tyre_life=float(age), current_stint_start_lap=int(start), recent_laps=history[-5:],
            horizon=horizon, pit_window_laps=0, available_compounds=list(compounds),
        )

    def state(self, lap, stint, compound, age, start, history, horizon):
        engine = self.engine
        request = self.request_at(lap, stint, compound, age, start, history, horizon)
        normalized = engine.normalize(request, self.metadata)
        normalized, _, _ = engine._validated_live_request(normalized)
        return engine.live_state(normalized, self.metadata)

    def forecast(self, lap, stint, compound, age, start, history, horizon):
        """Mesma política de continuidade de _forecast_scenarios, com inferência em lote."""
        self.calls += 1
        state = self.state(lap, stint, compound, age, start, history, horizon)
        if not state["history_count"]:
            raise ValueError(f"Histórico insuficiente no fim da volta {lap}.")
        gates = self.metadata.get("horizon_gates", {})
        rows = [
            dict(state, TargetLap=lap + h, TargetTyreLife=age + h, Horizon=h,
                 tyre_age_horizon_interaction=age * h)
            for h in range(1, horizon + 1)
        ]
        deltas = {}
        for branch in ("short", "long"):
            indexes = []
            for i, row in enumerate(rows):
                h = row["Horizon"]
                nearest = min((int(key) for key in gates), key=lambda key: abs(key - h)) if gates else h
                gate = gates.get(nearest, gates.get(str(nearest), {}))
                if self.engine.branch_for_h(h) == branch and gate.get("use_model", True):
                    indexes.append(i)
            if indexes:
                values = self.bundle["continuity"][branch].predict(pd.DataFrame([rows[i] for i in indexes]))
                deltas.update(zip(indexes, values))
        output = []
        for i, row in enumerate(rows):
            baseline = state["pace_anchor_adjusted"] - state["fuel_proxy_gain_s_per_lap"] * (row["TargetLap"] - 1)
            time = baseline + deltas.get(i, 0.0)
            band = self.metadata["diagnostic_bands_s"].get(i + 1)
            output.append({
                "lap": row["TargetLap"],
                "tyre_life": row["TargetTyreLife"],
                "lap_time_seconds": round_seconds(time),
                "prediction_interval_seconds": (
                    [round_seconds(time - band), round_seconds(time + band)]
                    if band is not None and np.isfinite(time) else None
                ),
                "method": "continuity" if i in deltas else "persistence_selected_on_2024",
            })
        return output

    def historical_rate(self, compound, age):
        key = (compound, int(age))
        if key not in self.rates:
            profile = self.bundle.get("historical_degradation")
            weather = self.base.get("weather") or {}
            temp = weather.get("track_temp_c")
            rain = weather.get("rainfall")
            state = {
                "Circuit": self.base["circuit"], "Compound": compound, "TyreLife": float(age),
                "TrackTemp": temp if temp is not None else np.nan,
                "Rainfall": float(rain) if isinstance(rain, bool) else np.nan,
            }
            self.rates[key] = profile.reference(state)["rate_s_per_lap"] if profile is not None else None
        return self.rates[key]

    def chain(self, segment, lap, stint, compound, age, start, history, end):
        """Encadeia blocos de até dez voltas, propagando apenas o histórico do próprio cenário."""
        history = list(history)
        split = split_of(history) or self.initial_split
        while lap < end:
            size = min(10, end - lap)
            rows = self.forecast(lap, stint, compound, age, start, history, size)
            for horizon, row in enumerate(rows, start=1):
                time = row["lap_time_seconds"]
                if time is None:
                    raise ValueError(f"Previsão indisponível para a volta {row['lap']}.")
                kind = "c" if row["method"] == "continuity" else "p"
                band_horizon = horizon if row["prediction_interval_seconds"] is not None else None
                self.historical_rate(compound, row["tyre_life"])
                segment.add(time, row["tyre_life"], kind, band_horizon)
                history.append(simulated_history_lap(row["lap"], stint, time, split))
            lap += size
            age += size
        return history

    def pit_info(self, lap, stint, compound, age, start, history):
        self.calls += 1
        request = self.request_at(lap, stint, compound, age, start, history, 10, COMPOUNDS)
        response = self.engine.predict_live(request, self.bundle)
        output = {}
        for scenario in response["strategy"]["scenarios"]:
            if scenario["pit_after_laps"] != 0:
                continue
            support = scenario.get("context_support") or {}
            parts = scenario.get("time_components_seconds") or {}
            output[scenario["compound"]] = {
                "penalty": scenario.get("pit_transition_penalty_seconds"),
                "inExcess": parts.get("entry_excess"), "outExcess": parts.get("exit_excess"),
                "totalBand": scenario.get("total_time_prediction_interval_seconds"),
                "trainingPairs": support.get("training_pairs"), "trainingGps": support.get("training_gps"),
                "family": support.get("transition_family"),
            }
        return output

    def pit_segment(self, lap_before, stint, compound, age, start, history, new_compound, end, info):
        """Aplica os componentes do pit imediato e o ritmo pós-pit do pacote treinado."""
        state = self.state(lap_before, stint, compound, age, start, history, 10)
        fuel = state["fuel_proxy_gain_s_per_lap"]
        entry = lap_before + 1
        exit_lap = entry + 1
        clean_laps = range(exit_lap + 1, exit_lap + POST_LAPS + 1)
        rows = pd.concat([
            self.engine.postpit_row_from_source(state, lap, new_compound, lap - exit_lap + 1, lap - lap_before)
            for lap in clean_laps
        ], ignore_index=True)
        values = self.bundle["pit_model"].predict(rows)
        adjusted = [float(v) + fuel * (lap - exit_lap) for lap, v in zip(clean_laps, values) if np.isfinite(v)]
        exit_reference = float(np.median(adjusted)) if len(adjusted) >= 2 else np.nan
        entry_reference = float(state["pace_anchor_adjusted"]) - fuel * (entry - 1)
        details = self.bundle["pit_transition_joint"].predict_details(
            self.engine.pit_transition_row(state, new_compound, 0)
        )
        entry_excess = float(details["component_in_s"][0])
        penalty = float(details["penalty_total_s"][0])
        exit_excess = penalty - entry_excess
        if new_compound not in info:
            info[new_compound] = {
                "penalty": round_seconds(penalty), "inExcess": round_seconds(entry_excess),
                "outExcess": round_seconds(exit_excess), "totalBand": None,
                "trainingPairs": None, "trainingGps": None, "family": None,
            }
        elif info[new_compound]["penalty"] is not None and abs(info[new_compound]["penalty"] - penalty) >= 0.01:
            raise ValueError(f"Penalidade de transição divergente para {new_compound}.")

        segment = Segment(entry)
        self.historical_rate(compound, age + 1)
        segment.add(entry_reference + entry_excess, age + 1, "i")
        new_history = []
        last = entry
        if exit_lap <= end:
            self.historical_rate(new_compound, 1)
            segment.add(exit_reference + exit_excess, 1, "o")
            last = min(end, exit_lap + POST_LAPS)
            split = split_of(history) or self.initial_split
            for lap, value in zip(clean_laps, values):
                if lap > last:
                    break
                new_age = lap - exit_lap + 1
                self.historical_rate(new_compound, new_age)
                segment.add(value, new_age, "n")
                new_history.append(simulated_history_lap(lap, stint + 1, value, split))
        return segment, new_history, last, max(1, last - exit_lap + 1)
