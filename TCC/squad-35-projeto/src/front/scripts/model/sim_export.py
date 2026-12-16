"""Exporta, para cada GP de 2025 (vencedor), cenários de corrida completa calculados
encadeando o pacote treinado até 2024 (modelo.joblib + f1_strategy.py do notebook).
Nada aqui é ajustado em 2025: os dados de 2025 entram só como prefixo observado
até a volta de decisão e como referência real para comparação.

Uso: python sim_export.py RUN_DIR ROUNDS(1,2,..) OUT_DIR [STEP2]"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd, joblib
from pathlib import Path
from race_simulation import (
    COMPOUNDS as COMPS, MIN_STINT, RaceSimulator, Segment,
    decision_requests, observed_laps, observed_stints, round_seconds as r3,
)

RUN = Path(sys.argv[1]); ROUNDS = [int(x) for x in sys.argv[2].split(",")]
OUT = Path(sys.argv[3]); STEP2 = int(sys.argv[4]) if len(sys.argv) > 4 else 2
sys.path.insert(0, str(RUN / "modelo"))
import f1_strategy as eng
eng.CPU_THREADS = 1

# The trained estimators retain their training-time thread counts. Override
# prediction threads only, so parallel race exports don't oversubscribe CPUs.
_predict = eng.RegressorAdapter.predict
def predict_one_thread(self, frame):
    if self.algorithm == "lightgbm":
        return np.asarray(self.model.predict(self.transform(frame), num_threads=1), dtype=float)
    if self.algorithm == "catboost":
        return np.asarray(self.model.predict(self.transform(frame), thread_count=1), dtype=float)
    return _predict(self, frame)

eng.RegressorAdapter.predict = predict_one_thread
BUNDLE = joblib.load(RUN / "modelo" / "modelo.joblib")
META = BUNDLE["metadata"]
RAWC = pd.read_pickle(RUN / "export_raw_comparison.pkl")
WIN = pd.read_pickle(RUN / "export_winners.pkl")
STEP3 = int(os.environ.get("STEP3", "6"))


def first_decision(race):
    for request in decision_requests(eng, race):
        try:
            response = eng.predict_live(request, BUNDLE)
        except ValueError:
            continue
        if len(response["strategy"]["estimated_ranking"]["ordered_scenarios"]) >= 2:
            return request["current_lap"], request, response
    return None, None, None


def process(rnd):
    t0 = time.time()
    w = WIN.loc[WIN.RoundNumber.eq(rnd)].iloc[0].to_dict()
    race = RAWC.loc[RAWC.RoundNumber.eq(rnd)].sort_values("LapNumber").copy()
    N = int(race.LapNumber.max())
    obs = observed_laps(race)
    stints = observed_stints(race)
    circuit = str(race.Circuit.iloc[0])
    meta = {"id": f"gp_{rnd:02d}", "round": rnd, "year": 2025, "circuit": circuit,
        "name": f"GP {rnd:02d} · {circuit.replace('_', ' ')}",
        "winner": {"code": str(w.get("winner_driver") or ""), "name": str(w.get("winner_name") or ""),
                   "team": str(w.get("winner_team") or ""), "number": str(w.get("DriverNumber"))},
        "totalLaps": N, "decisionLap": None, "decisionReason": "first_supported_prefix_at_or_after_lap_10",
        "fuelGain": META["fuel_proxy"]["by_circuit"].get(circuit, META["fuel_proxy"]["global_gain_s_per_lap"]),
        "warnings": [], "calls": 0}
    D, req, resp = first_decision(race)
    missing = [o["lap"] for o in obs if o["c"] is None or o["stint"] is None]
    if missing:
        meta["dataGaps"] = missing
    if D is None:
        meta["decisionReason"] = "unavailable_no_supported_prefix"
        return {"schema": "pitwall-sim-1", "meta": meta, "observed": obs, "observedStints": stints, "unavailable": True}
    meta["decisionLap"] = D
    meta["weather"] = req["weather"]; meta["rainfall"] = req["weather"].get("rainfall")
    meta["warnings"] = list(resp["warnings"])
    if missing:
        meta["warnings"].append(f"Dados históricos sem composto/stint em {len(missing)} voltas ({missing[0]}–{missing[-1]}): a idade e o stint vêm da fonte como registrados.")
    simulator = RaceSimulator(eng, BUNDLE, req)
    s0, c0, a0, st0 = req["stint"], req["compound"], req["tyre_life"], req["current_stint_start_lap"]
    used_before = sorted({x["compound"] for x in stints if x["end"] < st0 and x["compound"] in COMPS})
    hist0 = req["recent_laps"]
    if simulator.initial_split is None:
        meta["warnings"].append("Sem tempos de setor no histórico da decisão: voltas encadeadas sem âncora de setor.")
    stay = Segment(D + 1)
    full1 = simulator.chain(stay, D, s0, c0, a0, st0, hist0, N)
    one, two, pit, stint2 = {}, {}, {}, {}
    grid_one = list(range(D + 2, N - MIN_STINT + 2))
    for p in grid_one:
        lb = p - 1
        h = [x for x in full1 if x["lap"] <= lb]
        info = simulator.pit_info(lb, s0, c0, a0 + (lb - D), st0, h)
        for X in COMPS:
            if X not in info: continue
            seg, newhist, last, age_now = simulator.pit_segment(lb, s0, c0, a0 + (lb - D), st0, h, X, N, info)
            hh = simulator.chain(seg, last, s0 + 1, X, age_now, p + 1, newhist, N) if last < N else newhist
            one.setdefault(str(p), {})[X] = seg
            stint2[(p, X)] = hh
            pit[f"{p}|{X}"] = info[X]
    p1s = [p for p in grid_one if p <= N - 2 * MIN_STINT + 1]
    p1s = [p for p in p1s if (p - p1s[0]) % STEP2 == 0] if p1s else []
    two_p2 = {}
    stint3 = {}
    for p1 in p1s:
        for X1 in COMPS:
            if (p1, X1) not in stint2: continue
            hh = stint2[(p1, X1)]
            for p2 in range(p1 + MIN_STINT, N - MIN_STINT + 2, STEP2):
                lb = p2 - 1; age2 = lb - p1
                h = [x for x in hh if x["lap"] <= lb]
                info = {}
                for X2 in COMPS:
                    seg, newhist, last, age_now = simulator.pit_segment(lb, s0 + 1, X1, age2, p1 + 1, h, X2, N, info)
                    hh2 = simulator.chain(seg, last, s0 + 2, X2, age_now, p2 + 1, newhist, N) if last < N else newhist
                    if (p1 - p1s[0]) % STEP3 == 0 and (p2 - p1) % STEP3 == 0:
                        stint3[(p1, X1, p2, X2)] = hh2
                    two.setdefault(f"{p1}|{X1}", {}).setdefault(str(p2), {})[X2] = seg
                    pit[f"{p1}|{X1}|{p2}|{X2}"] = info[X2]
                two_p2.setdefault(f"{p1}|{X1}", []).append(p2)
    three, three_p3 = {}, {}
    for (p1, X1, p2, X2), hh in stint3.items():
        for p3 in range(p2 + STEP3, N - MIN_STINT + 2, STEP3):
            lb = p3 - 1; age3 = lb - p2
            h = [x for x in hh if x["lap"] <= lb]
            info = {}
            k = f"{p1}|{X1}|{p2}|{X2}"
            for X3 in COMPS:
                seg, newhist, last, age_now = simulator.pit_segment(lb, s0 + 2, X2, age3, p2 + 1, h, X3, N, info)
                if last < N: simulator.chain(seg, last, s0 + 3, X3, age_now, p3 + 1, newhist, N)
                three.setdefault(k, {}).setdefault(str(p3), {})[X3] = seg
                pit[f"{k}|{p3}|{X3}"] = info[X3]
            three_p3.setdefault(k, []).append(p3)
    prefix = [o["t"] for o in obs if o["lap"] <= D]
    meta["calls"] = simulator.calls; meta["seconds"] = round(time.time() - t0, 1)
    return {"schema": "pitwall-sim-1", "meta": meta, "observed": obs, "observedStints": stints,
        "prefixObservedSeconds": r3(sum(prefix)) if all(v is not None for v in prefix) else None,
        "start": {"compound": c0, "age": a0, "stint": s0, "stintStart": st0},
        "available": COMPS, "usedBefore": used_before,
        "stay": stay.compact(), "one": {p: {c: s.compact() for c, s in d.items()} for p, d in one.items()},
        "two": {k: {p2: {c: s.compact() for c, s in d.items()} for p2, d in v.items()} for k, v in two.items()},
        "three": {k: {p3: {c: s.compact() for c, s in d.items()} for p3, d in v.items()} for k, v in three.items()},
        "pit": pit, "grid": {"one": grid_one, "twoP1": p1s, "twoP2": two_p2, "threeP3": three_p3, "step3": STEP3, "minStint": MIN_STINT},
        "bands": {str(k): r3(v) for k, v in META["diagnostic_bands_s"].items() if v is not None},
        "histRate": {c: {str(a): r3(v) for (cc, a), v in sorted(simulator.rates.items()) if cc == c and v is not None} for c in COMPS}}

def verify(rnd):
    race = RAWC.loc[RAWC.RoundNumber.eq(rnd)].sort_values("LapNumber")
    D, req, _ = first_decision(race)
    simulator = RaceSimulator(eng, BUNDLE, req)
    a = simulator.forecast(D, req["stint"], req["compound"], req["tyre_life"], req["current_stint_start_lap"], req["recent_laps"], 10)
    original = simulator.request_at(
        D, req["stint"], req["compound"], req["tyre_life"],
        req["current_stint_start_lap"], req["recent_laps"], 10,
    )
    b = eng.predict_live(original, BUNDLE)["forecast"]["laps"]
    for x, y in zip(a, b):
        assert x["lap"] == y["lap"] and abs(x["lap_time_seconds"] - y["lap_time_seconds"]) < 0.0015, (x, y)
        assert x["prediction_interval_seconds"] == y["prediction_interval_seconds"], (x, y)
    print("VERIFY ok", rnd, [x["lap_time_seconds"] for x in a][:3])

if os.environ.get("VERIFY"):
    for r in ROUNDS: verify(r)
    sys.exit(0)

OUT.mkdir(parents=True, exist_ok=True)
for rnd in ROUNDS:
    try:
        data = process(rnd)
    except Exception as exc:
        import traceback; traceback.print_exc()
        data = {"schema": "pitwall-sim-1", "meta": {"id": f"gp_{rnd:02d}", "round": rnd}, "unavailable": True, "error": str(exc)}
    (OUT / f"gp_{rnd:02d}.json").write_text(json.dumps(eng.json_clean(data), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    print("done", rnd, data.get("meta", {}).get("calls"), data.get("meta", {}).get("seconds"), flush=True)
