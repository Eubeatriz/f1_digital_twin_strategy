"""Projeção de uma corrida completa a partir da volta histórica de decisão."""

from dataclasses import dataclass
from statistics import mean, median

from src.front.scripts.model.race_simulation import MIN_STINT, RaceSimulator, Segment, round_seconds

DRY_COMPOUNDS = ("HARD", "MEDIUM", "SOFT")
MAX_STOPS = 3
KINDS = {"c": "continuity", "p": "persistence", "i": "in", "o": "out", "n": "postpit"}
COMPOUND_RULE = "Regulamento: em pista seca é obrigatório usar dois compostos secos diferentes."
Plan = tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class Race:
    data: dict
    anchor: dict


class ForecastUnavailable(RuntimeError):
    pass


def pit_limits(decision, total):
    first = decision + 2
    last = total - MIN_STINT + 1
    return {
        "firstPitLap": first,
        "lastPitLap": last,
        "minStint": MIN_STINT,
        "maxStops": max(0, min(MAX_STOPS, (last - first) // MIN_STINT + 1)),
        "maxHorizon": min(20, total - decision),
    }


def validate_plan(race, plan):
    limits = race.data["limits"]
    if len(plan) > limits["maxStops"]:
        raise ValueError(f"Este GP suporta até {limits['maxStops']} paradas após a decisão.")
    previous = limits["firstPitLap"] - MIN_STINT
    for lap, compound in plan:
        if compound not in race.data["available"]:
            raise ValueError("Composto indisponível neste GP.")
        if not limits["firstPitLap"] <= lap <= limits["lastPitLap"]:
            raise ValueError(
                f"As paradas devem ocorrer entre as voltas {limits['firstPitLap']} e {limits['lastPitLap']}."
            )
        if lap - previous < MIN_STINT:
            raise ValueError(f"Informe as paradas em ordem, com pelo menos {MIN_STINT} voltas entre elas.")
        previous = lap


def presets(race):
    """Planos iniciais distribuídos pela distância restante, em diferentes compostos secos."""
    yield ()
    data = race.data
    first = data["limits"]["firstPitLap"]
    last = data["limits"]["lastPitLap"]
    decision = data["meta"]["decisionLap"]
    total = data["meta"]["totalLaps"]
    for count in range(1, data["limits"]["maxStops"] + 1):
        laps = []
        for i in range(count):
            target = round(decision + (total - decision) * (i + 1) / (count + 1))
            low = laps[-1] + MIN_STINT if laps else first
            high = last - (count - i - 1) * MIN_STINT
            laps.append(max(low, min(target, high)))
        for offset, compound in enumerate(DRY_COMPOUNDS):
            if count == 1 and compound == data["start"]["compound"]:
                continue
            yield tuple((lap, DRY_COMPOUNDS[(offset + i) % len(DRY_COMPOUNDS)]) for i, lap in enumerate(laps))


def _append_segment(rows, simulator, segment, current_compound, stint, previous_compound=None):
    for i, (time, age, kind, h) in enumerate(
        zip(segment.times, segment.ages, segment.kinds, segment.horizons, strict=True)
    ):
        lap = segment.start + i
        if time is None or time <= 0:
            raise ForecastUnavailable(f"O modelo não forneceu um tempo para a volta {lap}.")
        compound = previous_compound if kind == "i" else current_compound
        rows.append({
            "lap": lap, "t": time, "band": round_seconds(simulator.metadata["diagnostic_bands_s"].get(h)),
            "compound": compound, "age": age, "stint": stint - 1 if kind == "i" else stint,
            "kind": KINDS[kind], "histRate": round_seconds(simulator.historical_rate(compound, age)),
        })


def _forecast_rows(engine, bundle, race, plan):
    simulator = RaceSimulator(engine, bundle, race.anchor)
    rows, stop_details = [], []
    state = race.data["start"]
    lap = race.anchor["current_lap"]
    stint, compound, age, start = (state[key] for key in ("stint", "compound", "age", "stintStart"))
    history = race.anchor["recent_laps"]
    total = race.data["meta"]["totalLaps"]

    for i, (entry, new_compound) in enumerate(plan):
        before = entry - 1
        segment = Segment(lap + 1)
        history = simulator.chain(segment, lap, stint, compound, age, start, history, before)
        _append_segment(rows, simulator, segment, compound, stint)
        age += before - lap

        end = plan[i + 1][0] - 1 if i + 1 < len(plan) else total
        info = {}
        segment, history, lap, age = simulator.pit_segment(
            before, stint, compound, age, start, history, new_compound, end, info,
        )
        stint += 1
        _append_segment(rows, simulator, segment, new_compound, stint, compound)
        stop_details.append(info[new_compound])
        compound, start = new_compound, entry + 1
        simulator.base["fresh_tyre"] = True

    segment = Segment(lap + 1)
    simulator.chain(segment, lap, stint, compound, age, start, history, total)
    _append_segment(rows, simulator, segment, compound, stint)
    return rows, stop_details


def _stint_summaries(rows, fuel_gain):
    groups = {}
    for row in rows:
        if row["stint"] is not None:
            groups.setdefault(row["stint"], []).append(row)

    summaries = []
    for stint, group in groups.items():
        clean = [
            row for row in group
            if row["t"] is not None and row["kind"] not in {"in", "out"} and row.get("clean", True)
        ]
        baseline = median(row["t"] + fuel_gain * (row["lap"] - 1) for row in clean[:3]) if clean else None
        for row in clean:
            row["degradation"] = round_seconds(row["t"] + fuel_gain * (row["lap"] - 1) - baseline)

        projected = [row for row in group if row["provenance"] != "observed"]
        pace = [row["t"] for row in clean if row["provenance"] != "observed"]
        rates = [row["histRate"] for row in projected if row["histRate"] is not None]
        summaries.append({
            "stint": stint, "compound": group[-1]["compound"],
            "startLap": group[0]["lap"], "endLap": group[-1]["lap"], "laps": len(group),
            "avgPace": round_seconds(mean(pace)) if pace else None,
            "degradationEnd": clean[-1]["degradation"] if clean else None,
            "histRateAvg": round_seconds(mean(rates)) if rates else None,
            "provenance": projected[0]["provenance"] if projected else "observed",
        })
    return summaries


def simulate(engine, bundle, race, plan):
    validate_plan(race, plan)
    data = race.data
    decision = data["meta"]["decisionLap"]
    observed = {row["lap"]: row for row in data["observed"] if row["lap"] <= decision}
    rows = []
    for lap in range(1, decision + 1):
        row = observed.get(lap, {})
        rows.append({
            "lap": lap, "t": row.get("t"), "compound": row.get("c"), "age": row.get("age"),
            "stint": row.get("stint"), "kind": "observed", "provenance": "observed", "band": None,
            "histRate": None, "clean": bool(row.get("elig") and row.get("c") and row.get("stint")),
        })
    predicted, stop_details = _forecast_rows(engine, bundle, race, plan)
    provenance = "hypothetical" if plan else "model"
    rows.extend(dict(row, provenance=provenance) for row in predicted)
    cumulative = 0.0
    for row in rows:
        cumulative = cumulative + row["t"] if cumulative is not None and row["t"] is not None else None
        row["cumulative"] = round_seconds(cumulative)
        row["degradation"] = None

    sequence = [data["start"]["compound"], *(compound for _, compound in plan)]
    used = set(data["usedBefore"] + sequence)
    valid = bool(used - set(DRY_COMPOUNDS)) or len(used) >= 2
    age_caps = bundle["metadata"]["age_caps"]
    ages_outside_support = sum(
        row["age"] > age_caps.get(f"{data['meta']['circuit']}|{row['compound']}", 0)
        for row in predicted
    )
    return {
        "strategy": {"stops": [{"lap": lap, "compound": compound} for lap, compound in plan]},
        "laps": rows,
        "stints": _stint_summaries(rows, data["meta"]["fuelGain"]),
        "totalSeconds": round_seconds(cumulative),
        "predictedSeconds": round_seconds(sum(row["t"] for row in predicted)),
        "sequence": sequence,
        "valid": valid,
        "invalidReason": None if valid else COMPOUND_RULE,
        "stopDetails": stop_details,
        "agesOutsideSupport": ages_outside_support,
    }
