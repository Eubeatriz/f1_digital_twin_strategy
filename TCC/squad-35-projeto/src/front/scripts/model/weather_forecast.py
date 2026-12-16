"""Gera estimativa climática por circuito usando exclusivamente dados de 2022–2024 (DadosF1).

Nenhum dado de 2025 entra neste cálculo. A estimativa é independente do modelo de pneus
e serve para exibir uma previsão climática pré-corrida claramente separada do clima real observado em 2025.
"""
import glob
import json
import sys
from pathlib import Path

import pandas as pd

WEATHER_ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/f1/weather")
GP_DIR = Path("src/data/gp")
OUT = Path("src/data/weather-forecast.json")
TRAIN_YEARS = (2022, 2023, 2024)


def norm_key(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("é", "e")
        .replace("ã", "a")
    )


def load_historical_races() -> dict[str, list[dict]]:
    by_circuit: dict[str, list[dict]] = {}
    for wp in sorted(WEATHER_ROOT.rglob("weather.parquet")):
        year = int(wp.parts[-4])
        if year not in TRAIN_YEARS:
            continue
        folder = wp.parts[-3]
        df = pd.read_parquet(wp)
        if df.empty:
            continue
        rain_col = df["Rainfall"].astype(bool) if "Rainfall" in df.columns else pd.Series(False, index=df.index)
        rec = {
            "year": year,
            "trackTempC": float(df["TrackTemp"].dropna().median()) if "TrackTemp" in df and df["TrackTemp"].notna().any() else None,
            "airTempC": float(df["AirTemp"].dropna().median()) if "AirTemp" in df and df["AirTemp"].notna().any() else None,
            "humidityPct": float(df["Humidity"].dropna().median()) if "Humidity" in df and df["Humidity"].notna().any() else None,
            "windMps": float(df["WindSpeed"].dropna().median()) if "WindSpeed" in df and df["WindSpeed"].notna().any() else None,
            "hadRain": bool(rain_col.any()),
            "rainSharePct": round(float(rain_col.mean()) * 100.0, 1),
        }
        by_circuit.setdefault(norm_key(folder), []).append(rec)
    return by_circuit


def mean_round(vals: list[float], ndigits: int = 1) -> float | None:
    if not vals:
        return None
    return round(sum(vals) / len(vals), ndigits)


def build() -> dict:
    hist = load_historical_races()
    gps_out: dict[str, dict] = {}
    for path in sorted(glob.glob(str(GP_DIR / "gp_*.json"))):
        d = json.loads(Path(path).read_text())
        meta = d["meta"]
        gid = meta["id"]
        circuit = meta["circuit"]
        races = sorted(hist.get(norm_key(circuit), []), key=lambda r: r["year"])
        if not races:
            raise RuntimeError(f"Sem dados climáticos 2022–2024 para {gid} ({circuit})")
        tracks = [r["trackTempC"] for r in races if r["trackTempC"] is not None]
        airs = [r["airTempC"] for r in races if r["airTempC"] is not None]
        hums = [r["humidityPct"] for r in races if r["humidityPct"] is not None]
        winds = [r["windMps"] for r in races if r["windMps"] is not None]
        wet_races = sum(1 for r in races if r["hadRain"])
        rain_prob = round(wet_races / len(races) * 100)
        condition = "dry" if rain_prob == 0 else ("rain_likely" if rain_prob >= 50 else "rain_risk")
        gps_out[gid] = {
            "circuit": circuit,
            "seasons": [r["year"] for r in races],
            "trackTempC": mean_round(tracks, 1),
            "trackTempMinC": round(min(tracks), 1) if tracks else None,
            "trackTempMaxC": round(max(tracks), 1) if tracks else None,
            "airTempC": mean_round(airs, 1),
            "airTempMinC": round(min(airs), 1) if airs else None,
            "airTempMaxC": round(max(airs), 1) if airs else None,
            "humidityPct": round(sum(hums) / len(hums)) if hums else None,
            "windMps": mean_round(winds, 1),
            "rainProbPct": rain_prob,
            "wetRaces": wet_races,
            "totalRaces": len(races),
            "condition": condition,
        }
    return {
        "schema": "pitwall-weather-forecast-1",
        "trainingYears": list(TRAIN_YEARS),
        "uses2025Data": False,
        "method": "circuit_historical_mean_2022_2024",
        "gps": gps_out,
    }


if __name__ == "__main__":
    result = build()
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"Wrote {OUT} with {len(result['gps'])} circuits")