from __future__ import annotations
import json, math, os, re, unicodedata, warnings, hashlib, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping as lgb_early_stopping, log_evaluation
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

SEED = 42
HORIZONS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20)
MAX_H = 20
GROUPS = {
    "short": tuple((h for h in HORIZONS if h <= 5)),
    "long": tuple((h for h in HORIZONS if h > 5)),
}
TARGETS = ["LapTimeSeconds", "Sector1TimeSeconds", "Sector2TimeSeconds", "Sector3TimeSeconds"]
WCOLS = ["TrackTemp", "AirTemp", "Humidity", "Rainfall", "WindSpeed"]
TELCOLS = [
    "tel_speed_mean",
    "tel_speed_std",
    "tel_speed_max",
    "tel_throttle_mean",
    "tel_brake_ratio",
    "tel_rpm_mean",
    "tel_gear_changes",
    "tel_drs_ratio",
]
VALID_COMPOUNDS = {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}
ALIASES = {"miami gardens": "Miami", "miami": "Miami"}
KEY = ["Year", "RoundNumber", "DriverNumber"]
STINT_KEY = KEY + ["Stint"]
CAT = ["Circuit", "Compound"]
NUM = [
    "Year",
    "LapNumber",
    "TargetLap",
    "Horizon",
    "TyreLife",
    "TargetTyreLife",
    "FreshTyre",
    "Position",
    "Stint",
    "TrackTemp",
    "AirTemp",
    "Humidity",
    "Rainfall",
    "WindSpeed",
    "anchor_adjusted",
    "pace_anchor_adjusted",
    "pace_3_adjusted",
    "pace_5_adjusted",
    "pace_slope_3",
    "pace_delta_1",
    "pace_spread_5",
    "pace_acceleration_5",
    "tyre_age_horizon_interaction",
    "fuel_proxy_gain_s_per_lap",
    "sector1_anchor",
    "sector2_anchor",
    "sector3_anchor",
] + TELCOLS
FEATURES = CAT + NUM
PIT_CAT = ["Circuit", "Compound", "PreviousCompound"]
PIT_NUM = [
    "Year",
    "LapNumber",
    "TargetLap",
    "Horizon",
    "TyreLife",
    "TargetTyreLife",
    "FreshTyre",
    "Position",
    "TrackTemp",
    "AirTemp",
    "Humidity",
    "Rainfall",
    "WindSpeed",
    "pace_anchor_adjusted",
    "anchor_adjusted",
    "fuel_proxy_gain_s_per_lap",
] + TELCOLS
PIT_FEATURES = PIT_CAT + PIT_NUM


def canonical(x):
    s = str(x).strip()
    k = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().casefold()
    return ALIASES.get(k, s)


def num(x):
    return pd.to_numeric(x, errors="coerce")


def flag(x):
    return x.map({True: 1.0, False: 0.0, 1: 1.0, 0: 0.0, "True": 1.0, "False": 0.0}).astype(float)


def score(y, p):
    a = np.asarray(y, dtype=float)
    b = np.asarray(p, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return {"n": 0, "mae_s": None, "rmse_s": None}
    return {
        "n": int(ok.sum()),
        "mae_s": float(mean_absolute_error(a[ok], b[ok])),
        "rmse_s": float(np.sqrt(mean_squared_error(a[ok], b[ok]))),
    }


import uuid
from contextlib import contextmanager

SCHEMA_VERSION = "1.2"
CPU_THREADS = min(4, os.cpu_count() or 1)


def inspect_directory(root):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Pasta não encontrada: {root}")
    races = []
    for p in root.glob("20??/*/round*/laps.parquet"):
        y, c, r, _ = p.relative_to(root).parts
        m = re.fullmatch("round(\\d+)", r, re.I)
        if m:
            races.append(dict(year=int(y), round=int(m.group(1)), circuit_dir=c, base=p.parent))
    races.sort(key=lambda x: (x["year"], x["round"]))
    if not races:
        raise ValueError("Nenhum laps.parquet em YYYY/<local>/roundNN")
    if len({(x["year"], x["round"]) for x in races}) != len(races):
        raise ValueError("Eventos duplicados")
    return races


def read_event(base):
    base = Path(base)
    laps = pd.read_parquet(base / "laps.parquet")
    required = set(
        KEY + ["LapNumber", "Stint", "TyreLife", "Compound", "Circuit", "Team", "TimeSeconds"] + TARGETS
    )
    if required - set(laps):
        raise ValueError(f"{base}: faltam {required - set(laps)}")
    results = pd.read_parquet(base / "results.parquet", columns=["DriverNumber", "DriverId"])
    weather = pd.read_parquet(base / "weather.parquet")
    if "Time" not in weather:
        raise ValueError("weather.parquet sem Time: não é possível sincronizar o clima.")
    weather = weather.reindex(columns=["Time"] + WCOLS)
    laps["DriverNumber"] = laps["DriverNumber"].astype(str)
    results["DriverNumber"] = results["DriverNumber"].astype(str)
    if results.DriverNumber.duplicated().any():
        raise ValueError(f"Participante duplicado {base}")
    laps = laps.merge(results, how="left", on="DriverNumber", validate="many_to_one")
    weather["weather_t"] = pd.to_timedelta(weather["Time"], errors="coerce").dt.total_seconds()
    weather = (
        weather.drop(columns="Time")
        .dropna(subset="weather_t")
        .sort_values("weather_t")
        .drop_duplicates("weather_t", keep="last")
    )
    laps["TimeSeconds"] = num(laps["TimeSeconds"])
    laps["_sort"] = np.arange(len(laps))
    valid = laps.loc[laps.TimeSeconds.notna()].sort_values("TimeSeconds")
    invalid = laps.loc[laps.TimeSeconds.isna()].copy()
    if len(weather):
        valid = pd.merge_asof(
            valid,
            weather,
            left_on="TimeSeconds",
            right_on="weather_t",
            direction="backward",
            tolerance=480,
        )
    else:
        for c in WCOLS:
            valid[c] = np.nan
    for c in WCOLS:
        invalid[c] = np.nan
    return (
        pd.concat([valid, invalid], ignore_index=True)
        .sort_values("_sort")
        .drop(columns=["_sort", "weather_t"], errors="ignore")
        .reset_index(drop=True)
    )


def aggregate_telemetry(base, min_samples=25):
    """Memória O(tamanho do arquivo de um único piloto). Não mescla grades car/position.
    Depende de LapNumber atribuído pelo extrator; não usa telemetria de voltas futuras.
    """
    paths = sorted((Path(base) / "telemetry" / "car").glob("driver_*.parquet"))
    out = []
    cols = ["LapNumber", "Speed", "RPM", "Throttle", "Brake", "nGear", "DRS"]
    for p in paths:
        try:
            t = pd.read_parquet(p, columns=cols)
        except Exception as exc:
            warnings.warn(f"Falha na leitura de {p}: {exc}")
            continue
        if t.empty:
            continue
        t["LapNumber"] = num(t["LapNumber"])
        t = t.loc[t.LapNumber.notna()].copy()
        if t.empty:
            continue
        for c in ["Speed", "RPM", "Throttle", "nGear", "DRS"]:
            t[c] = num(t[c])
        t.loc[~t.Throttle.between(0, 100), "Throttle"] = np.nan
        t["Brake"] = flag(t["Brake"])
        t["drs_on"] = t["DRS"].isin([10, 12, 14]).astype(float)
        t["gear_change"] = t["nGear"].ne(t["nGear"].shift()).astype(float)
        t.loc[t["LapNumber"].ne(t["LapNumber"].shift()), "gear_change"] = 0
        agg = (
            t.groupby("LapNumber", sort=False)
            .agg(
                tel_samples=("Speed", "size"),
                tel_speed_mean=("Speed", "mean"),
                tel_speed_std=("Speed", "std"),
                tel_speed_max=("Speed", "max"),
                tel_throttle_mean=("Throttle", "mean"),
                tel_brake_ratio=("Brake", "mean"),
                tel_rpm_mean=("RPM", "mean"),
                tel_gear_changes=("gear_change", "sum"),
                tel_drs_ratio=("drs_on", "mean"),
            )
            .reset_index()
        )
        agg = agg.loc[agg.tel_samples >= min_samples]
        agg["DriverNumber"] = p.stem.removeprefix("driver_")
        out.append(agg)
    if not out:
        return pd.DataFrame(columns=["DriverNumber", "LapNumber", "tel_samples"] + TELCOLS)
    return pd.concat(out, ignore_index=True)


def clean(raw):
    d = raw.copy()
    for c in (
        KEY[0:2]
        + ["LapNumber", "Stint", "TyreLife", "Position", "TimeSeconds"]
        + TARGETS
        + WCOLS
        + TELCOLS
    ):
        if c not in d:
            d[c] = np.nan
        d[c] = num(d[c])
    for c in ["FreshTyre", "Rainfall"]:
        d[c] = flag(d[c])
    for c in ["DriverNumber", "Driver", "DriverId", "Circuit", "Team", "Compound"]:
        if c not in d:
            d[c] = "UNKNOWN"
        d[c] = d[c].astype("string").str.strip()
    d["DriverId"] = d["DriverId"].fillna("UNKNOWN")
    d["Circuit"] = d["Circuit"].map(canonical)
    d["Compound"] = d["Compound"].str.upper()
    d["CarSeason"] = d.Year.astype("Int64").astype("string") + "|" + d.Team.fillna("UNKNOWN")
    d = d.sort_values(KEY + ["LapNumber"]).copy()
    for c in ["IsAccurate", "PitIn", "PitOut", "FastF1Generated", "Deleted"]:
        if c not in d:
            d[c] = False
    d["eligible"] = (
        d.Compound.isin(VALID_COMPOUNDS)
        & d.TyreLife.between(0, 90)
        & d.LapNumber.between(2, 100)
        & d.LapTimeSeconds.between(45, 300)
        & d.TrackStatus.astype(str).eq("1")
        & d.IsAccurate.eq(True)
        & d.PitIn.eq(False)
        & d.PitOut.eq(False)
        & d.FastF1Generated.eq(False)
        & d.Deleted.eq(False)
    ).fillna(False)
    return d


def fit_fuel_proxy(train_raw, default_gain=0.035, max_gain=0.09):
    """Proxy de efeito combustível por volta: pares de stints consecutivos do MESMO
    piloto+evento, MESMO composto seco, idades similares 3–7, diferença de clima <4°C.
    Inclui evolução da pista, estratégia e condições: NÃO identifica massa real/efeito causal.
    Somente temporada passada ao ajuste; nunca usa teste 2025.
    """
    q = train_raw.loc[
        train_raw.eligible
        & train_raw.Compound.isin(["SOFT", "MEDIUM", "HARD"])
        & train_raw.TyreLife.between(3, 7)
    ].copy()
    med = (
        q.groupby(STINT_KEY + ["Circuit", "Compound"], dropna=False)
        .agg(
            pace=("LapTimeSeconds", "median"),
            lap=("LapNumber", "median"),
            temp=("TrackTemp", "median"),
            n=("LapNumber", "size"),
        )
        .reset_index()
    )
    med = med.loc[med.n >= 2].sort_values(KEY + ["Stint"])
    differences = []
    for _, g in med.groupby(KEY, sort=False):
        g = g.sort_values("Stint")
        for k in range(1, len(g)):
            a, b = (g.iloc[k - 1], g.iloc[k])
            delta = float(b.lap - a.lap)
            if a.Compound != b.Compound or not 6 <= delta <= 75:
                continue
            if np.isfinite(a.temp) and np.isfinite(b.temp) and (abs(float(a.temp - b.temp)) > 4):
                continue
            differences.append((str(a.Circuit), float((a.pace - b.pace) / delta)))
    df = pd.DataFrame(differences, columns=["Circuit", "gain"])
    df = df.loc[df.gain.between(-0.15, 0.25)] if len(df) else df
    g = float(np.clip(df.gain.median(), 0, max_gain)) if len(df) >= 10 else default_gain
    per = {}
    for circuit, sub in df.groupby("Circuit"):
        n = len(sub)
        v = float(np.clip(sub.gain.median(), 0, max_gain))
        per[circuit] = float((n * v + 25 * g) / (n + 25))
    return {
        "global_gain_s_per_lap": g,
        "by_circuit": per,
        "support_pairs": int(len(df)),
        "method": "matched_early_stints_proxy_not_fuel_measurement",
        "fallback_gain_s_per_lap": default_gain,
    }


def assign_fuel(d, fuel):
    d = d.copy()
    d["fuel_proxy_gain_s_per_lap"] = (
        d["Circuit"].map(fuel["by_circuit"]).fillna(fuel["global_gain_s_per_lap"]).astype(float)
    )
    d["adjusted_time"] = d.LapTimeSeconds + d.fuel_proxy_gain_s_per_lap * (d.LapNumber - 1)
    return d


def history(d):
    e = d.loc[d.eligible & d.Stint.notna()].copy().sort_values(STINT_KEY + ["LapNumber"])
    g = e.groupby(STINT_KEY, dropna=False, sort=False)
    e["anchor_adjusted"] = e.adjusted_time
    for k in range(1, 5):
        old = g["adjusted_time"].shift(k)
        prev_n = g["LapNumber"].shift(k)
        e[f"lag_{k}"] = old.where(e.LapNumber.sub(prev_n).eq(k))
    e["pace_3_adjusted"] = e[["adjusted_time", "lag_1", "lag_2"]].median(axis=1).where(e.lag_2.notna())
    e["pace_5_adjusted"] = (
        e[["adjusted_time"] + [f"lag_{k}" for k in range(1, 5)]].median(axis=1).where(e.lag_4.notna())
    )
    e["pace_anchor_adjusted"] = e.pace_3_adjusted.fillna(e.anchor_adjusted)
    e["pace_slope_3"] = ((e.adjusted_time - e.lag_2) / 2).where(e.lag_2.notna())
    e["pace_delta_1"] = e.adjusted_time - e.lag_1
    history5 = e[["adjusted_time", "lag_1", "lag_2", "lag_3", "lag_4"]]
    e["pace_spread_5"] = (history5.max(axis=1) - history5.min(axis=1)).where(e.lag_4.notna())
    e["pace_acceleration_5"] = (e.adjusted_time + e.lag_1 - (e.lag_3 + e.lag_4)) / 2
    e.loc[e.lag_4.isna(), "pace_acceleration_5"] = np.nan
    for j in (1, 2, 3):
        c = f"Sector{j}TimeSeconds"
        l1 = g[c].shift(1)
        l2 = g[c].shift(2)
        ok1 = e.LapNumber.sub(g.LapNumber.shift(1)).eq(1)
        ok2 = e.LapNumber.sub(g.LapNumber.shift(2)).eq(2)
        e[f"sector{j}_anchor"] = e[[c]].iloc[:, 0]
        e[f"sector{j}_anchor"] = (
            pd.concat([e[c], l1.where(ok1), l2.where(ok2)], axis=1)
            .median(axis=1)
            .where(ok2)
            .fillna(e[c])
        )
    return e


def make_pairs(e, horizons=HORIZONS):
    """Pares sem 13 cópias integrais de DataFrame: filtra antes de copiar."""
    e = e.sort_values(STINT_KEY + ["LapNumber"]).copy()
    g = e.groupby(STINT_KEY, dropna=False, sort=False)
    base_cols = [
        c
        for c in dict.fromkeys(FEATURES + KEY)
        if c not in ("TargetLap", "Horizon", "TargetTyreLife", "tyre_age_horizon_interaction")
    ]
    parts = []
    for h in horizons:
        future_lap = g.LapNumber.shift(-h)
        future_delta = g.adjusted_time.shift(-h) - e.pace_anchor_adjusted
        valid = future_lap.eq(e.LapNumber + h) & future_delta.notna()
        if not valid.any():
            continue
        row = e.loc[valid, base_cols].copy()
        row["TargetLap"] = e.loc[valid, "LapNumber"].to_numpy() + h
        row["Horizon"] = h
        row["TargetTyreLife"] = e.loc[valid, "TyreLife"].to_numpy() + h
        row["tyre_age_horizon_interaction"] = e.loc[valid, "TyreLife"].to_numpy() * h
        row["y_delta_adjusted"] = future_delta.loc[valid].to_numpy()
        for j in (1, 2, 3):
            row[f"y_sector{j}"] = g[f"Sector{j}TimeSeconds"].shift(-h).loc[valid].to_numpy()
        parts.append(row)
    if not parts:
        raise ValueError("Sem pares")
    return pd.concat(parts, ignore_index=True)


def prepare_with_fuel(raw, proxy):
    return history(assign_fuel(raw, proxy))


def input_catalog(root: Path, telemetry: bool, complete: bool = True) -> tuple[list, pd.DataFrame, str]:
    """Inventário dos únicos Parquets usados no treino. SHA-256 cobre seus bytes."""
    root = Path(root).resolve()
    races = [r for r in inspect_directory(root) if 2022 <= r["year"] <= 2025]
    observed = {(r["year"], r["round"]) for r in races}
    expected = {
        (y, k) for y, n in {2022: 22, 2023: 22, 2024: 24, 2025: 24}.items() for k in range(1, n + 1)
    }
    if complete and observed != expected:
        raise ValueError(
            f"Calendário incompleto ou inesperado. Ausentes {sorted(expected-observed)}. Extras {sorted(observed-expected)}."
        )
    if {r["year"] for r in races} != {2022, 2023, 2024, 2025}:
        raise ValueError("São necessárias as quatro temporadas de 2022 a 2025.")
    inventory = []
    for r in races:
        base = r["base"]
        paths = [base / f"{stem}.parquet" for stem in ("laps", "results", "weather")]
        if telemetry:
            paths.extend(sorted((base / "telemetry" / "car").glob("driver_*.parquet")))
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Arquivo de entrada ausente: {path}")
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            inventory.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": digest,
                }
            )
    sig = hashlib.sha256(json.dumps(inventory, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return races, pd.DataFrame(inventory), sig


def checked_load(races: list, telemetry: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    audit = []
    flags = ["IsAccurate", "PitIn", "PitOut", "Deleted", "FastF1Generated"]
    used = list(
        dict.fromkeys(
            KEY
            + [
                "LapNumber",
                "Stint",
                "TyreLife",
                "Position",
                "TimeSeconds",
                "FreshTyre",
                "Driver",
                "DriverId",
                "Circuit",
                "Team",
                "Compound",
                "TrackStatus",
            ]
            + TARGETS
            + flags
            + WCOLS
        )
    )
    for race in races:
        base = race["base"]
        table = read_event(base)
        missing = set(used) - set(table)
        if missing:
            raise ValueError(f"{base}: colunas ausentes {sorted(missing)}")
        table = table[used].copy()
        if table.duplicated(KEY + ["LapNumber"]).any():
            raise ValueError(f"{base}: chave de volta duplicada")
        if not (
            num(table.Year).eq(race["year"]).all() and num(table.RoundNumber).eq(race["round"]).all()
        ):
            raise ValueError(f"{base}: identidade divergente")
        table["LapNumber"] = num(table.LapNumber).astype(float)
        known_flags = table[flags].notna().all(axis=1)
        for field in flags:
            # Para os dois indicadores de exclusão, ausência bloqueia a transição.
            table[field] = (
                flag(table[field]).fillna(field in ("Deleted", "FastF1Generated")).astype(bool)
            )
        table["IsAccurate"] = table["IsAccurate"] & known_flags
        if telemetry:
            agg = aggregate_telemetry(base)
            if not agg.empty:
                agg["LapNumber"] = num(agg.LapNumber).astype(float)
                table = table.merge(
                    agg, on=["DriverNumber", "LapNumber"], how="left", validate="many_to_one"
                )
        for field in TELCOLS:
            if field not in table:
                table[field] = np.nan
        table = clean(table)
        # Má qualidade desconhecida não autoriza usar a volta em janelas de ritmo.
        table["eligible"] = table["eligible"] & table.DriverNumber.notna() & table.Stint.notna()
        frames.append(table)
        audit.append(
            {
                "year": race["year"],
                "round": race["round"],
                "circuit": race["circuit_dir"],
                "laps": len(table),
                "eligible": int(table.eligible.sum()),
                "telemetry_coverage": float(table.tel_speed_mean.notna().mean()),
                "weather_coverage": float(table.TrackTemp.notna().mean()),
            }
        )
    return pd.concat(frames, ignore_index=True), pd.DataFrame(audit)


@contextmanager
def atomic_output(path: Path):
    """Publica um arquivo por substituição, quando seu conteúdo estiver completo."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def dump_model(path: Path, obj) -> None:
    with atomic_output(path) as tmp:
        joblib.dump(obj, tmp, compress=2)


def checkpoint(directory: Path, name: str, config: dict, fn, force=False):
    tag = hashlib.sha256(
        json.dumps(json_clean(config), ensure_ascii=False, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]
    path = Path(directory) / f"{name}_{tag}.joblib"
    if not force and path.is_file():
        print(f"Retomando {name}")
        return joblib.load(path)
    value = fn()
    dump_model(path, value)
    print(f"Etapa concluída: {name}")
    return value


def write_json(path: Path, obj) -> None:
    with atomic_output(path) as tmp:
        tmp.write_text(
            json.dumps(json_clean(obj), ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
        )


def write_report(path: Path, obj) -> None:
    """CSV em formato longo para uma árvore analítica. Cada folha tem caminho e valor."""
    rows = []

    def walk(value, parts):
        if isinstance(value, dict):
            for key, child in value.items():
                walk(child, parts + [str(key)])
        elif isinstance(value, (tuple, list)):
            for ix, child in enumerate(value):
                walk(child, parts + [str(ix)])
        else:
            rows.append({"path": ".".join(parts), "value": value})

    walk(json_clean(obj), [])
    with atomic_output(Path(path).with_suffix(".csv")) as tmp:
        pd.DataFrame(rows, columns=["path", "value"]).to_csv(tmp, index=False)


def assert_pair_boundary(frame: pd.DataFrame) -> None:
    assert not (set(FEATURES) | set(PIT_FEATURES) | set(DIRECT_FEATURES)) & {
        "y_delta_adjusted",
        "y_sector1",
        "y_sector2",
        "y_sector3",
        "y_pit_lap",
        "y_true",
        "outlap_time_s",
        "inlap_time_s",
        "y_pit_penalty_s",
        "y_integrated_delta_s",
        "realized_regime",
    }
    assert frame.TargetLap.eq(frame.LapNumber + frame.Horizon).all()
    assert frame.TargetTyreLife.eq(frame.TyreLife + frame.Horizon).all()
    assert not frame.duplicated(STINT_KEY + ["LapNumber", "Horizon"]).any()


def device_configuration(mode="cpu", lightgbm_gpu=False):
    """todos os modelos são treinados em CPU; não há detecção CUDA."""
    if str(mode).lower() != "cpu" or lightgbm_gpu:
        raise ValueError('Este motor permite somente mode="cpu", sem GPU')
    return {
        "requested": "cpu",
        "gpu_enabled": False,
        "catboost": "cpu",
        "xgboost": "cpu",
        "lightgbm": "cpu",
        "hgb": "cpu",
    }


class RegressorAdapter:
    """Categorias congeladas, CPU/GPU com fallback explícito e observável."""

    def __init__(self, algorithm, features, categories, iterations=260, devices=None):
        self.feature_policy = 'without_car_season' if algorithm.endswith('_no_season') else 'full'
        base_algorithm = algorithm.removesuffix('_no_season')
        self.objective = 'regression_l1' if base_algorithm.endswith('_l1') else 'regression'
        self.algorithm = base_algorithm.removesuffix('_l1')
        self.features = [f for f in features if f != 'CarSeason' or self.feature_policy == 'full']
        assert_general_features(self.features)
        self.categories = [c for c in categories if c in self.features]
        self.iterations = int(iterations)
        self.known = {}
        self.devices = devices or device_configuration("cpu")
        self.training_device = "not_trained"
        self.fallback_reason = None
        self.best_iterations = self.iterations

    def transform(self, frame, fit=False):
        x = frame.reindex(columns=self.features).copy()
        for c in self.categories:
            s = x[c].astype("string").fillna("UNKNOWN").replace({"": "UNKNOWN"}).astype(str)
            if self.algorithm == "catboost":
                x[c] = s
            else:
                if fit:
                    self.known[c] = sorted(s.unique().tolist())
                x[c] = pd.Categorical(s, categories=self.known[c])
        for c in self.features:
            if c not in self.categories:
                x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
        return x

    def _build(self, device, has_validation):
        if device != "cpu":
            raise ValueError("Execução disponível em CPU")
        if self.algorithm == "catboost":
            return CatBoostRegressor(
                iterations=self.iterations,
                depth=6,
                learning_rate=0.045,
                l2_leaf_reg=8,
                random_seed=SEED,
                thread_count=CPU_THREADS,
                verbose=False,
                allow_writing_files=False,
                task_type="CPU",
                border_count=254,
            )
        if self.algorithm == "lightgbm":
            return LGBMRegressor(
                objective=self.objective,
                metric="l1",
                n_estimators=self.iterations,
                learning_rate=0.045,
                num_leaves=24,
                min_child_samples=60,
                reg_lambda=10,
                random_state=SEED,
                n_jobs=CPU_THREADS,
                verbosity=-1,
                device_type="cpu",
            )
        if self.algorithm == "hgb":
            return HistGradientBoostingRegressor(
                max_iter=self.iterations,
                learning_rate=0.055,
                max_leaf_nodes=25,
                l2_regularization=8,
                min_samples_leaf=45,
                random_state=SEED,
                categorical_features="from_dtype",
                max_bins=255,
                early_stopping=False,
            )
        if self.algorithm == "xgboost":
            return XGBRegressor(
                n_estimators=self.iterations,
                learning_rate=0.045,
                max_depth=6,
                min_child_weight=20,
                subsample=0.85,
                colsample_bytree=0.9,
                reg_lambda=10,
                random_state=SEED,
                n_jobs=CPU_THREADS,
                tree_method="hist",
                device="cpu",
                enable_categorical=True,
                eval_metric="mae",
                early_stopping_rounds=45 if has_validation else None,
            )
        raise ValueError(self.algorithm)

    def fit(self, df, target, weight=None, validation=None):
        assert_training_only(df, "regressor")
        if validation is not None:
            assert_training_only(validation, "validação de ajuste")
        X = self.transform(df, fit=True)
        y = np.asarray(df[target], dtype=float)
        ev = (
            (self.transform(validation), np.asarray(validation[target], dtype=float))
            if validation is not None and len(validation) >= 25
            else None
        )
        model = self._build("cpu", ev is not None)
        if self.algorithm == "catboost":
            kwargs = {"cat_features": self.categories, "sample_weight": weight}
            if ev is not None:
                kwargs.update(eval_set=ev, early_stopping_rounds=45, use_best_model=True)
            model.fit(X, y, **kwargs)
        elif self.algorithm == "lightgbm":
            kwargs = {"sample_weight": weight, "categorical_feature": self.categories}
            if ev is not None:
                kwargs.update(
                    eval_set=[ev],
                    eval_metric="l1",
                    callbacks=[lgb_early_stopping(45, verbose=False), log_evaluation(0)],
                )
            model.fit(X, y, **kwargs)
        elif self.algorithm == "xgboost":
            kwargs = {"sample_weight": weight, "verbose": False}
            if ev is not None:
                kwargs["eval_set"] = [ev]
            model.fit(X, y, **kwargs)
        else:
            model.fit(X, y, sample_weight=weight)
        self.model = model
        self.training_device = "cpu"
        b = getattr(model, "best_iteration_", None)
        if b is None and self.algorithm == "xgboost" and (ev is not None):
            try:
                b = model.best_iteration + 1
            except (AttributeError, ValueError):
                pass
        if b is None and self.algorithm == "catboost":
            try:
                raw_best = model.get_best_iteration()
                if raw_best is not None and raw_best >= 0:
                    b = raw_best + 1
            except (AttributeError, ValueError):
                pass
        if b is not None and int(b) > 0:
            self.best_iterations = min(self.iterations, max(1, int(b)))
        return self

    def predict(self, frame):
        return np.asarray(self.model.predict(self.transform(frame)), dtype=float)


def sample_rows(frame, cap=120000):
    if cap is None or cap <= 0 or len(frame) <= cap:
        return frame
    parts = []
    for _, g in frame.groupby(["Year", "Horizon"], sort=False):
        n = max(1, round(cap * len(g) / len(frame)))
        parts.append(g.sample(n=min(n, len(g)), random_state=SEED))
    return pd.concat(parts)


def train_branch(
    frame,
    algorithm="lightgbm",
    iterations=350,
    features=FEATURES,
    categories=CAT,
    target="y_delta_adjusted",
    cap=None,
    devices=None,
    validation=None,
):
    frame = frame.loc[frame[target].notna()]
    if len(frame) < 40:
        raise ValueError(f"Insuficiente para {target}: {len(frame)}")
    frame = sample_rows(frame, cap)
    counts = frame.groupby(["Year", "RoundNumber"]).size()
    weights = np.asarray(
        [1 / np.sqrt(counts.loc[r.Year, r.RoundNumber]) for r in frame.itertuples()], dtype=float
    )
    if validation is not None:
        validation = validation.loc[validation[target].notna()]
    return RegressorAdapter(algorithm, features, categories, iterations, devices).fit(
        frame, target, weights, validation
    )


def branch_for_h(h):
    return "short" if int(h) <= 5 else "long"


def compare_models(
    train,
    validation,
    iterations=350,
    cap=None,
    devices=None,
    algorithms=("lightgbm", "catboost", "xgboost", "hgb"),
):
    assert_selection_training(train)
    assert_selection_period(validation)
    assert_selection_period(validation)
    result = []
    fits = {}
    for branch, hs in GROUPS.items():
        tr = train.loc[train.Horizon.isin(hs)]
        va = validation.loc[validation.Horizon.isin(hs)]
        if len(tr) < 40 or len(va) < 20:
            continue
        for algorithm in algorithms:
            try:
                t = time.perf_counter()
                model = train_branch(
                    tr, algorithm, iterations=iterations, cap=cap, validation=va, devices=devices
                )
                prediction = (
                    va.pace_anchor_adjusted
                    + model.predict(va)
                    - va.fuel_proxy_gain_s_per_lap * (va.TargetLap - 1)
                )
                truth = (
                    va.y_delta_adjusted
                    + va.pace_anchor_adjusted
                    - va.fuel_proxy_gain_s_per_lap * (va.TargetLap - 1)
                )
                met = score(truth, prediction)
                baseline = score(
                    truth, va.pace_anchor_adjusted - va.fuel_proxy_gain_s_per_lap * (va.TargetLap - 1)
                )
                gp = va[['Year','RoundNumber']].copy()
                gp['ae'] = np.abs(np.asarray(truth)-np.asarray(prediction))
                gp['be'] = np.abs(va.y_delta_adjusted.to_numpy(float))
                gp = gp.groupby(['Year','RoundNumber'])[['ae','be']].mean()
                result.append(
                    dict(
                        branch=branch,
                        algorithm=algorithm,
                        **met,
                        baseline_mae_s=baseline["mae_s"],
                        baseline_rmse_s=baseline["rmse_s"],
                        mae_equal_gp_s=float(gp.ae.mean()),
                        n_gps=len(gp),
                        gp_win_fraction=float((gp.ae<gp.be).mean()),
                        train_seconds=round(time.perf_counter() - t, 1),
                        hardware=model.training_device,
                        best_iterations=model.best_iterations,
                        fallback_reason=model.fallback_reason,
                    )
                )
                fits[branch, algorithm] = model
                print(
                    f"{branch} / {algorithm}: MAE {met['mae_s']:.3f}s | {model.training_device} | {time.perf_counter() - t:.1f}s"
                )
            except Exception as ex:
                warnings.warn(f"{algorithm}/{branch} falhou: {ex}")
    return (pd.DataFrame(result), fits)


def select_champions(comparison):
    winners = {}
    for branch, g in comparison.groupby("branch"):
        guard = g.loc[(g.mae_s<=g.baseline_mae_s) & (g.rmse_s<=g.baseline_rmse_s) & (g.gp_win_fraction>=0.5)]
        candidates = guard if not guard.empty else g
        winners[branch] = str(candidates.sort_values(['mae_equal_gp_s','mae_s','algorithm']).iloc[0].algorithm)
    if set(winners) != set(GROUPS):
        raise ValueError(f"Não houve modelo para todos os grupos: {winners}")
    return winners


def horizon_gates(validation, models, min_gain_s=0.015, min_samples=100):
    """Decisão de adotar o modelo ou a persistência por horizonte usando APENAS seleção 2024."""
    assert_selection_period(validation)
    p = infer_pairs(validation, models)
    d = {}
    for h, sub in p.groupby("Horizon"):
        m = score(sub.y_true, sub.predicted)["mae_s"]
        b = score(sub.y_true, sub.persist)["mae_s"]
        rm = score(sub.y_true,sub.predicted)['rmse_s']
        rb = score(sub.y_true,sub.persist)['rmse_s']
        gp = sub.assign(ae=abs(sub.y_true-sub.predicted),be=abs(sub.y_true-sub.persist)).groupby(KEY[:2])[['ae','be']].mean()
        d[int(h)] = {
            "use_model": bool(len(sub)>=min_samples and len(gp)>=4 and m+min_gain_s<b and rm<=rb and (gp.ae<gp.be).mean()>=0.5),
            "model_mae_s": m,
            "persistence_mae_s": b,
            "n": len(sub), "n_gps":len(gp), "model_rmse_s":rm, "baseline_rmse_s":rb, "gp_win_fraction":float((gp.ae<gp.be).mean()),
        }
    return d


def train_champions(pairs, winners, iterations=650, cap=None, devices=None, iteration_limits=None):
    return {
        b: train_branch(
            pairs.loc[pairs.Horizon.isin(hs)],
            winners[b],
            iterations=(iteration_limits or {}).get(b, iterations),
            cap=cap,
            devices=devices,
        )
        for b, hs in GROUPS.items()
    }


def train_pit(pairs, algorithm="lightgbm", iterations=650, cap=None, devices=None, validation=None):
    return train_branch(
        pairs, algorithm, iterations, PIT_FEATURES, PIT_CAT, "y_pit_lap", cap, devices, validation
    )


def train_sector_models(pairs, algorithm="lightgbm", iterations=350, cap=None, devices=None):
    output = {}
    for j in range(1, 4):
        output[j] = train_branch(
            pairs, algorithm, iterations, FEATURES, CAT, f"y_sector{j}", cap, devices
        )
    return output


def evaluate_sectors(frame, models):
    out = []
    for j, m in models.items():
        sub = frame.loc[frame[f"y_sector{j}"].notna()]
        metrics = score(sub[f"y_sector{j}"], m.predict(sub))
        out.append({"sector": j, **metrics})
    return pd.DataFrame(out)


def infer_pairs(frame, models, gates=None):
    t = frame.copy()
    t["pred_delta_adjusted"] = np.nan
    for b, hs in GROUPS.items():
        idx = t.index[t.Horizon.isin(hs)]
        if len(idx):
            t.loc[idx, "pred_delta_adjusted"] = models[b].predict(t.loc[idx])
    t["y_true"] = (
        t.y_delta_adjusted + t.pace_anchor_adjusted - t.fuel_proxy_gain_s_per_lap * (t.TargetLap - 1)
    )
    t["predicted"] = (
        t.pred_delta_adjusted + t.pace_anchor_adjusted - t.fuel_proxy_gain_s_per_lap * (t.TargetLap - 1)
    )
    t["persist"] = t.pace_anchor_adjusted - t.fuel_proxy_gain_s_per_lap * (t.TargetLap - 1)
    if gates is not None:
        use = t.Horizon.map(lambda h: gates.get(int(h), {}).get("use_model", True))
        t.loc[~use, "predicted"] = t.loc[~use, "persist"]
    return t


def aggregate_scores(p, by=None):
    fields = by or []
    groups = p.groupby(fields, dropna=False, observed=True) if fields else [("total", p)]
    out = []
    for key, g in groups:
        base = dict(zip(fields, key if isinstance(key, tuple) else [key])) if fields else {}
        for name, column in [("model", "predicted"), ("persistence", "persist")]:
            out.append({**base, "method": name, **score(g.y_true, g[column])})
    return pd.DataFrame(out)


def grouped_bootstrap(p, by="event_id", B=1000):
    """CI da diferença de MAE (modelo - baseline), reamostrando corridas completas."""
    g = p.copy()
    if g.empty:
        return {"n_races": 0, "mae_diff_s": None, "ci95": None, "B": B}
    g["event_id"] = g.Year.astype(str) + "-" + g.RoundNumber.astype(str)
    g["model_loss"] = (g.y_true - g.predicted).abs()
    g["base_loss"] = (g.y_true - g.persist).abs()
    agg = g.groupby("event_id", observed=True).agg(
        n=("model_loss", "size"), loss_model=("model_loss", "sum"), loss_base=("base_loss", "sum")
    )
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(agg), size=(B, len(agg)))
    sample = agg[["n", "loss_model", "loss_base"]].to_numpy()[idx]
    diff = (sample[:, :, 1].sum(axis=1) - sample[:, :, 2].sum(axis=1)) / sample[:, :, 0].sum(axis=1)
    by_event = (agg.loss_model - agg.loss_base) / agg.n
    return {
        "n_races": int(len(agg)),
        "mae_diff_s": float((g.model_loss - g.base_loss).mean()),
        "ci95": list(np.quantile(diff, [0.025, 0.975]).astype(float)),
        "races_model_wins": int((by_event < 0).sum()),
        "races_model_loses": int((by_event > 0).sum()),
        "B": int(B),
    }


def calibrate_bands(calibration, confidence=0.9):
    """Bandas diagnósticas por horizonte, conservadoras ante heterogeneidade entre corridas.
    Usam SÓ a segunda metade de 2024; NÃO garantem cobertura conformal sob mudança temporal.
    """
    assert_calibration_period(calibration)
    q = {}
    calib = calibration.copy()
    calib["event_id"] = calib.Year.astype(str) + "-" + calib.RoundNumber.astype(str)
    for h, sub in calib.groupby("Horizon", observed=True):
        errors = np.abs(sub.y_true - sub.predicted).dropna()
        if len(errors) < 30:
            continue
        order = min(len(errors) - 1, int(np.ceil((len(errors) + 1) * confidence)) - 1)
        pooled = float(np.partition(errors.to_numpy(), order)[order])
        event_q = [
            np.quantile((g.y_true - g.predicted).abs(), confidence)
            for _, g in sub.groupby("event_id")
            if len(g) >= 20
        ]
        race_robust = float(np.quantile(event_q, 0.75)) if len(event_q) >= 5 else pooled
        q[int(h)] = float(max(pooled, race_robust))
    return q


def diagnostics(p, calibration_bands):
    x = p.copy()
    x["compound_bucket"] = x.Compound
    x["age_bucket"] = pd.cut(
        x.TargetTyreLife, bins=[-1, 5, 10, 20, 35, 100], labels=["0-5", "6-10", "11-20", "21-35", "36+"]
    )
    x["event_id"] = x.Year.astype(str) + "-" + x.RoundNumber.astype(str)
    x["inside_band"] = [
        bool(abs(a - b) <= calibration_bands.get(int(h), -1))
        for a, b, h in zip(x.y_true, x.predicted, x.Horizon)
    ]
    coverage = (
        x.groupby("Horizon", observed=True)
        .agg(n=("inside_band", "size"), coverage=("inside_band", "mean"))
        .reset_index()
    )
    coverage_event = (
        x.groupby(["event_id", "Horizon"], observed=True)
        .agg(n=("inside_band", "size"), coverage=("inside_band", "mean"))
        .reset_index()
    )
    return {
        "total": aggregate_scores(x),
        "horizon": aggregate_scores(x, ["Horizon"]),
        "circuit": aggregate_scores(x, ["Circuit"]),
        "compound": aggregate_scores(x, ["compound_bucket"]),
        "tyre_age": aggregate_scores(x, ["age_bucket"]),
        "by_event": aggregate_scores(x, ["event_id"]),
        "coverage": coverage,
        "coverage_by_event": coverage_event,
        "bootstrap": grouped_bootstrap(x),
    }


ABLATION_GROUPS = {
    "full": (),
    "sem_contexto_pneus": (
        "Compound",
        "TyreLife",
        "TargetTyreLife",
        "FreshTyre",
        "Stint",
        "tyre_age_horizon_interaction",
    ),
    "sem_clima": tuple(WCOLS),
    "sem_telemetria": tuple(TELCOLS),
    "sem_tendencias_ritmo": (
        "anchor_adjusted",
        "pace_anchor_adjusted",
        "pace_3_adjusted",
        "pace_5_adjusted",
        "pace_slope_3",
        "pace_delta_1",
        "pace_spread_5",
        "pace_acceleration_5",
        "sector1_anchor",
        "sector2_anchor",
        "sector3_anchor",
    ),
}


def feature_ablation(train, validation, winners, iterations=350, cap=None, devices=None):
    """Estudo CONTROLADO de ablação, 2022-23 -> 2024 H1.

    Mesmo conjunto de pares, horizonte e algoritmo selecionado para cada comparação;
    perde grupos de atributos apenas na entrada do estimador. A âncora histórica
    continua na transformação inversa da variável-alvo e na persistência.
    Não altera automaticamente os gates nem os pesos dos modelos finais.
    """
    assert_selection_training(train)
    assert_selection_period(validation)
    results = []
    for branch, horizons in GROUPS.items():
        tr = train.loc[train.Horizon.isin(horizons)]
        va = validation.loc[validation.Horizon.isin(horizons)]
        if len(tr) < 40 or len(va) < 20:
            raise ValueError(f"Ablação {branch}: amostras insuficientes")
        truth = (
            va.y_delta_adjusted
            + va.pace_anchor_adjusted
            - va.fuel_proxy_gain_s_per_lap * (va.TargetLap - 1)
        ).to_numpy(float)
        persistence = (
            va.pace_anchor_adjusted - va.fuel_proxy_gain_s_per_lap * (va.TargetLap - 1)
        ).to_numpy(float)
        for label, excluded in ABLATION_GROUPS.items():
            feats = [f for f in FEATURES if f not in excluded]
            categories = [c for c in CAT if c in feats]
            t0 = time.perf_counter()
            try:
                reg = train_branch(
                    tr,
                    winners[branch],
                    iterations,
                    feats,
                    categories,
                    cap=cap,
                    devices=devices,
                    validation=va,
                )
                pred = persistence + reg.predict(va)
                metrics = score(truth, pred)
                grouped = va[["Year", "RoundNumber"]].copy()
                grouped["err"] = np.abs(pred - truth)
                grouped["base_err"] = np.abs(persistence - truth)
                gp = grouped.groupby(["Year", "RoundNumber"])[["err", "base_err"]].mean()
                results.append(
                    {
                        "branch": branch,
                        "ablation": label,
                        "algorithm": winners[branch],
                        "n": metrics["n"],
                        "n_gps": len(gp),
                        "mae_s": metrics["mae_s"],
                        "rmse_s": metrics["rmse_s"],
                        "p95_abs_error_s": float(np.quantile(abs(pred - truth), 0.95)),
                        "mae_equal_gp_s": float(gp.err.mean()),
                        "gps_better_than_persistence": int((gp.err < gp.base_err).sum()),
                        "train_seconds": round(time.perf_counter() - t0, 2),
                        "n_features": len(reg.features),
                    }
                )
            except Exception as exc:
                raise RuntimeError(f"Falha ablação {branch}/{label}: {exc}") from exc
    report = pd.DataFrame(results)
    ref = report.loc[report.ablation.eq("full"), ["branch", "mae_s", "rmse_s"]].rename(
        columns={"mae_s": "mae_full_s", "rmse_s": "rmse_full_s"}
    )
    report = report.merge(ref, on="branch", validate="many_to_one")
    report["delta_mae_without_features_s"] = report.mae_s - report.mae_full_s
    report["delta_rmse_without_features_s"] = report.rmse_s - report.rmse_full_s
    return report


def calibrate_anomaly(calibration, quantile=0.99):
    """Limite de resíduo PREVISÃO (não sensor de desgaste), com 2024 H2.

    Para não subestimar o risco, usa maior valor entre quantil global e
    percentil mediano dos quantis por GP. Não é um teste médico/físico de pneus.
    """
    assert_calibration_period(calibration)
    g = calibration.loc[calibration.Horizon.eq(1)].copy()
    if len(g) < 40:
        return {"enabled": False, "reason": "insufficient_2024_calibration"}
    g["ae"] = (g.y_true - g.predicted).abs()
    g = g.loc[np.isfinite(g.ae)]
    if len(g) < 40:
        return {"enabled": False, "reason": "invalid_residuals"}
    per_gp = g.groupby(["Year", "RoundNumber"]).ae.quantile(quantile)
    global_q = float(g.ae.quantile(quantile))
    threshold = float(max(0.75, global_q, float(per_gp.median())))
    return {
        "enabled": True,
        "threshold_seconds": threshold,
        "quantile": quantile,
        "calibration_year": 2024,
        "n_gps": int(len(per_gp)),
        "n": len(g),
        "interpretation": "forecast_residual_not_tyre_fault",
    }


ABLATION_GROUPS.update(
    {
        "sem_idade_pneu": ("TyreLife", "TargetTyreLife", "tyre_age_horizon_interaction"),
        "sem_composto_pneu": ("Compound",),
        "sem_idade_e_composto": (
            "TyreLife",
            "TargetTyreLife",
            "tyre_age_horizon_interaction",
            "Compound",
            "FreshTyre",
            "Stint",
        ),
    }
)


def stint_trajectory(eligible, min_laps=5, min_age_span=4):
    """Descreve tendência *observada*, não desgaste físico nem efeito causal.
    Contrasta início/fim dentro do mesmo piloto, corrida e stint em voltas elegíveis.
    Usa proxy de combustível estimada apenas com o período de treino fornecido.
    """
    columns = [
        "Year",
        "RoundNumber",
        "DriverNumber",
        "Stint",
        "Circuit",
        "Compound",
        "Team",
        "DriverId",
        "TyreLife",
        "LapNumber",
        "LapTimeSeconds",
        "adjusted_time",
    ]
    missing = set(columns) - set(eligible.columns)
    if missing:
        raise ValueError(f"stint_trajectory sem colunas: {sorted(missing)}")
    clean = (
        eligible.loc[eligible.eligible, columns].copy()
        if "eligible" in eligible
        else eligible[columns].copy()
    )
    if clean.empty:
        return (pd.DataFrame(), pd.DataFrame())
    clean = clean.dropna(subset=["TyreLife", "adjusted_time", "LapTimeSeconds"])
    groups = []
    for key, g in clean.groupby(STINT_KEY, sort=False, dropna=False):
        g = g.sort_values(["TyreLife", "LapNumber"]).drop_duplicates("TyreLife", keep="first")
        if len(g) < min_laps or g.TyreLife.max() - g.TyreLife.min() < min_age_span:
            continue
        k = min(3, max(2, len(g) // 3))
        first, last = (g.head(k), g.tail(k))
        span = float(last.TyreLife.median() - first.TyreLife.median())
        if span < 2:
            continue
        adjusted_delta = float(last.adjusted_time.median() - first.adjusted_time.median())
        raw_delta = float(last.LapTimeSeconds.median() - first.LapTimeSeconds.median())
        groups.append(
            {
                "Year": int(g.Year.iloc[0]),
                "RoundNumber": int(g.RoundNumber.iloc[0]),
                "event_id": f"{int(g.Year.iloc[0])}-{int(g.RoundNumber.iloc[0])}",
                "DriverNumber": str(g.DriverNumber.iloc[0]),
                "DriverId": str(g.DriverId.iloc[0]),
                "Team": str(g.Team.iloc[0]),
                "Stint": int(g.Stint.iloc[0]),
                "Circuit": str(g.Circuit.iloc[0]),
                "Compound": str(g.Compound.iloc[0]),
                "n_clean_laps": int(len(g)),
                "initial_age": float(first.TyreLife.median()),
                "final_age": float(last.TyreLife.median()),
                "age_span": span,
                "observed_raw_s_per_tyre_lap": raw_delta / span,
                "adjusted_s_per_tyre_lap": adjusted_delta / span,
                "adjusted_slowing": bool(adjusted_delta > 0),
            }
        )
    per_stint = pd.DataFrame(groups)
    if per_stint.empty:
        return (per_stint, pd.DataFrame())
    aggregates = []
    for (compound, circuit), g in per_stint.groupby(["Compound", "Circuit"]):
        if len(g) < 3:
            continue
        events = g.groupby("event_id").adjusted_s_per_tyre_lap.median()
        aggregates.append(
            {
                "Compound": compound,
                "Circuit": circuit,
                "stints": int(len(g)),
                "events": int(len(events)),
                "median_adjusted_s_per_tyre_lap": float(g.adjusted_s_per_tyre_lap.median()),
                "mean_equal_gp_s_per_tyre_lap": float(events.mean()),
                "fraction_adjusted_slowing": float(g.adjusted_slowing.mean()),
                "q10_adjusted_s_per_tyre_lap": float(g.adjusted_s_per_tyre_lap.quantile(0.1)),
                "q90_adjusted_s_per_tyre_lap": float(g.adjusted_s_per_tyre_lap.quantile(0.9)),
            }
        )
    return (per_stint, pd.DataFrame(aggregates))


def tyre_horizon_diagnostics(predictions, min_pairs=40, min_gps=3):
    """Erros e direção do delta de ritmo futuro, estratificados SEM filtrar pelo futuro.
    Critério de elegibilidade foi definido antes de gerar os pares; este relatório é descritivo.
    """
    p = predictions.copy()
    if p.empty:
        return pd.DataFrame()
    p["age_bucket"] = pd.cut(
        p.TyreLife,
        [-0.001, 5, 10, 15, 20, 30, 50, 100],
        labels=["0-5", "6-10", "11-15", "16-20", "21-30", "31-50", "51+"],
        include_lowest=True,
    )
    p["horizon_bucket"] = np.where(p.Horizon <= 5, "1-5", "6-20")
    p["true_change_s"] = p.y_delta_adjusted
    p["model_change_s"] = p.pred_delta_adjusted
    p["absolute_err_s"] = (p.y_true - p.predicted).abs()
    p["persist_err_s"] = (p.y_true - p.persist).abs()
    p["signed_change_error_s"] = p.model_change_s - p.true_change_s
    p["same_direction"] = np.sign(p.true_change_s) == np.sign(p.model_change_s)
    rows = []
    for (c, age, h), g in p.groupby(["Compound", "age_bucket", "horizon_bucket"], observed=True):
        events = g.groupby(["Year", "RoundNumber"])
        if len(g) < min_pairs or events.ngroups < min_gps:
            continue
        race_errors = events[["absolute_err_s", "persist_err_s"]].mean()
        rows.append(
            {
                "Compound": str(c),
                "age_bucket": str(age),
                "horizon_bucket": str(h),
                "n_pairs": int(len(g)),
                "n_gps": int(events.ngroups),
                "model_mae_s": float(g.absolute_err_s.mean()),
                "persist_mae_s": float(g.persist_err_s.mean()),
                "delta_mae_s": float(g.absolute_err_s.mean() - g.persist_err_s.mean()),
                "mean_change_error_s": float(g.signed_change_error_s.mean()),
                "directional_agreement": float(g.same_direction.mean()),
                "model_equal_gp_mae_s": float(race_errors.absolute_err_s.mean()),
                "persist_equal_gp_mae_s": float(race_errors.persist_err_s.mean()),
            }
        )
    return pd.DataFrame(rows)


def tyre_age_sensitivity(pairs, models, gates=None, n_per_branch=350, increment=5):
    """Teste de sensibilidade da previsão à idade do pneu, NÃO uma estimativa causal.
    Mantém circuito, volta da corrida, clima, ritmo e piloto constantes; muda
    somente idade atual/futura e suas interações na entrada do modelo.
    """
    outputs = []
    for branch, hs in GROUPS.items():
        t = pairs.loc[pairs.Horizon.isin(hs) & pairs.TyreLife.notna() & pairs.TyreLife.le(85)].copy()
        if t.empty:
            continue
        t = t.sample(n=min(len(t), n_per_branch), random_state=SEED)
        base = models[branch].predict(t)
        change = t.copy()
        change["TyreLife"] = change["TyreLife"] + increment
        change["TargetTyreLife"] = change["TargetTyreLife"] + increment
        change["tyre_age_horizon_interaction"] = change["TyreLife"] * change["Horizon"]
        modified = models[branch].predict(change)
        for i, (_, r) in enumerate(t.iterrows()):
            outputs.append(
                {
                    "Year": int(r.Year),
                    "RoundNumber": int(r.RoundNumber),
                    "Circuit": str(r.Circuit),
                    "Compound": str(r.Compound),
                    "Horizon": int(r.Horizon),
                    "TyreLife": float(r.TyreLife),
                    "age_increment": increment,
                    "forecast_delta_s_if_older": float(modified[i] - base[i]),
                    "abs_sensitivity_s": float(abs(modified[i] - base[i])),
                    "description": "model_response_to_hypothetical_age_change_not_causal",
                }
            )
    return pd.DataFrame(outputs)


def validate_anomaly(predictions, calibration):
    """Taxa de alertas fora da amostra de calibração. Não existe rótulo de defeito de pneu."""
    info = calibration or {}
    if not info.get("enabled"):
        return ({"enabled": False, "reason": "calibration_missing"}, pd.DataFrame())
    p = predictions.loc[predictions.Horizon.eq(1)].copy()
    p = p.loc[np.isfinite(p.y_true) & np.isfinite(p.predicted)]
    if p.empty:
        return ({"enabled": False, "reason": "no_valid_predictions"}, pd.DataFrame())
    threshold = float(info["threshold_seconds"])
    p["residual_s"] = p.y_true - p.predicted
    p["alert"] = p.residual_s.abs() > threshold
    p["slow_alert"] = p.residual_s > threshold
    p["fast_alert"] = p.residual_s < -threshold
    by_gp = (
        p.groupby(["Year", "RoundNumber"])
        .agg(
            n=("alert", "size"),
            alert_rate=("alert", "mean"),
            slow_alert_rate=("slow_alert", "mean"),
            fast_alert_rate=("fast_alert", "mean"),
        )
        .reset_index()
    )
    out = {
        "enabled": True,
        "threshold_s": threshold,
        "calibrated_nominal_tail": float(1 - info.get("quantile", 0.99)),
        "observed_alert_rate": float(p.alert.mean()),
        "slow_alert_rate": float(p.slow_alert.mean()),
        "fast_alert_rate": float(p.fast_alert.mean()),
        "n": int(len(p)),
        "n_gps": int(len(by_gp)),
        "mean_equal_gp_alert_rate": float(by_gp.alert_rate.mean()),
        "warning": "Anomalias são erros de previsão, não rótulos de desgaste ou falha física de pneus.",
    }
    return (out, by_gp)


STINT_TREND_CAT = ["Circuit", "Compound"]
STINT_TREND_NUM = [
    "TyreLife",
    "TargetTyreLife",
    "Horizon",
    "tyre_age_horizon_interaction",
    "FreshTyre",
    "Position",
    "TrackTemp",
    "AirTemp",
    "Humidity",
    "Rainfall",
    "WindSpeed",
    "pace_slope_3",
    "pace_delta_1",
    "pace_spread_5",
    "pace_acceleration_5",
    "fuel_proxy_gain_s_per_lap",
    "age_log1p",
    "target_age_log1p",
    "age_sqrt_horizon",
]
STINT_TREND_FEATURES = STINT_TREND_CAT + STINT_TREND_NUM


def make_trend_features(data, training=False):
    """Somente condições observadas em L e idade PROJETADA por L+h.

    O alvo é (tempo da futura volta L+h menos ritmo ajustado atual) / h.
    A idade futura é determinística, NÃO usa a idade registrada após a parada.
    O treino usa apenas pares que permanecem no mesmo stint.
    """
    d = data.copy()
    for c in ["TyreLife", "TargetTyreLife", "Horizon"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["age_log1p"] = np.log1p(d.TyreLife.clip(lower=0))
    d["target_age_log1p"] = np.log1p(d.TargetTyreLife.clip(lower=0))
    d["age_sqrt_horizon"] = d.TyreLife * np.sqrt(d.Horizon.clip(lower=0))
    if training:
        d["trend_per_lap"] = pd.to_numeric(d.y_delta_adjusted, errors="coerce") / d.Horizon
    return d


class StintTrendPredictor:

    def __init__(self, algorithm="lightgbm", iterations=500):
        self.algorithm = algorithm
        self.iterations = int(iterations)
        self.model = None

    def fit(self, frame, validation=None, cap=None):
        tr = make_trend_features(frame, training=True)
        va = make_trend_features(validation, training=True) if validation is not None else None
        self.model = train_branch(
            tr,
            algorithm=self.algorithm,
            iterations=self.iterations,
            features=STINT_TREND_FEATURES,
            categories=STINT_TREND_CAT,
            target="trend_per_lap",
            cap=cap,
            validation=va,
        )
        return self

    def predict(self, frame):
        d = make_trend_features(frame)
        per_lap = self.model.predict(d)
        return np.asarray(per_lap, dtype=float) * pd.to_numeric(d.Horizon, errors="coerce").to_numpy(
            float
        )


class ContinuityBlend:
    """Adapta o modelo sem modificar a API da base (predict retorna delta)."""

    def __init__(self, baseline, trend, weight=0.0):
        self.baseline = baseline
        self.trend = trend
        self.weight = float(weight)
        if not 0 <= self.weight <= 1:
            raise ValueError("weight deve estar em [0,1]")

    def predict(self, frame):
        initial = np.asarray(self.baseline.predict(frame), dtype=float)
        if self.weight == 0 or self.trend is None:
            return initial
        alternative = np.asarray(self.trend.predict(frame), dtype=float)
        if len(initial) != len(alternative):
            raise ValueError("Predições com comprimentos distintos")
        return np.where(
            np.isfinite(alternative), (1 - self.weight) * initial + self.weight * alternative, initial
        )


def blend_continuity(base_models, trend_models, weights):
    return {
        branch: ContinuityBlend(base_models[branch], trend_models.get(branch), weights.get(branch, 0.0))
        for branch in GROUPS
    }


def _mae_per_event(p, y_pred, y_true):
    f = p[["Year", "RoundNumber"]].copy()
    f["error"] = np.abs(np.asarray(y_pred) - np.asarray(y_true))
    return f.groupby(["Year", "RoundNumber"], observed=True).error.mean()


def select_trend_blends(
    validation,
    baseline_models,
    trend_models,
    gates,
    alpha_grid=(0, 0.25, 0.5, 0.75, 1.0),
    min_mae_gain=0.012,
):
    """Compara na primeira metade de 2024, sem consultar 2025.

    Aceita o especialista apenas se melhorar MAE com tolerância de RMSE e P95,
    sem perder na maioria das corridas. A escolha é por ramo (curto/longo),
    nunca condicionada aos resultados do ano de teste.
    """
    assert_selection_period(validation)
    all_rows = []
    weights = {}
    for b, hs in GROUPS.items():
        frame = validation.loc[validation.Horizon.isin(hs)].copy()
        if frame.empty:
            weights[b] = 0.0
            continue
        anchor = np.asarray(frame.pace_anchor_adjusted, dtype=float)
        fuel = np.asarray(frame.fuel_proxy_gain_s_per_lap * (frame.TargetLap - 1), dtype=float)
        true = np.asarray(frame.y_delta_adjusted + frame.pace_anchor_adjusted - fuel, dtype=float)
        original = np.asarray(baseline_models[b].predict(frame), dtype=float)
        special = np.asarray(trend_models[b].predict(frame), dtype=float)
        keep_model = np.asarray(
            [bool(gates.get(int(h), {}).get("use_model", True)) for h in frame.Horizon], dtype=bool
        )

        def predict(alpha):
            d = original * (1 - alpha) + special * alpha
            d = np.where(keep_model, d, 0.0)
            return anchor + d - fuel

        baseline = predict(0)
        base_mae = float(np.abs(true - baseline).mean())
        base_rmse = float(np.sqrt(np.mean((true - baseline) ** 2)))
        base_p95 = float(np.quantile(np.abs(true - baseline), 0.95))
        base_gp = _mae_per_event(frame, baseline, true)
        accept = []
        for a in alpha_grid:
            prediction = predict(a)
            err = np.abs(true - prediction)
            mae = float(err.mean())
            rmse = float(np.sqrt(np.mean((true - prediction) ** 2)))
            p95 = float(np.quantile(err, 0.95))
            gp = _mae_per_event(frame, prediction, true)
            wins = int((gp < base_gp).sum())
            ngps = len(gp)
            eligible = bool(
                a == 0
                or (
                    ngps >= 4
                    and base_mae - mae >= min_mae_gain
                    and (rmse <= base_rmse + 0.025)
                    and (p95 <= base_p95 + 0.075)
                    and (wins >= np.ceil(0.5 * ngps))
                )
            )
            row = {
                "branch": b,
                "alpha": float(a),
                "n": int(len(frame)),
                "n_gps": int(ngps),
                "mae_s": mae,
                "rmse_s": rmse,
                "p95_abs_s": p95,
                "baseline_mae_s": base_mae,
                "baseline_rmse_s": base_rmse,
                "gp_wins_vs_base": wins,
                "accepted": eligible,
            }
            all_rows.append(row)
            if eligible:
                accept.append(row)
        best = min(accept, key=lambda z: (z["mae_s"], z["rmse_s"], z["alpha"]))
        weights[b] = float(best["alpha"])
    return (weights, pd.DataFrame(all_rows))


def trend_validation_report(frame, base_models, blended_models, gates):
    original = infer_pairs(frame, base_models, gates)
    blended = infer_pairs(frame, blended_models, gates)
    a = original[["Year", "RoundNumber", "Circuit", "Compound", "Horizon", "TyreLife", "y_true"]].copy()
    a["base_prediction"] = original.predicted.to_numpy()
    a["specialist_prediction"] = blended.predicted.to_numpy()
    a["persist"] = original.persist.to_numpy()
    a["old_abs_error"] = (a.y_true - a.base_prediction).abs()
    a["new_abs_error"] = (a.y_true - a.specialist_prediction).abs()
    age_bins = [-0.001, 5, 10, 15, 20, 30, 50, 1000]
    a["age_bucket"] = pd.cut(
        a.TyreLife, age_bins, labels=["0-5", "6-10", "11-15", "16-20", "21-30", "31-50", "51+"]
    )
    a["horizon_bucket"] = np.where(a.Horizon <= 5, "1-5", "6-20")
    details = []
    for field in ["Horizon", "Compound", "age_bucket", "Circuit", "horizon_bucket"]:
        for value, g in a.groupby(field, observed=True):
            details.append(
                {
                    "grouping": field,
                    "group": str(value),
                    "n": int(len(g)),
                    "mae_base_s": float(g.old_abs_error.mean()),
                    "mae_specialist_s": float(g.new_abs_error.mean()),
                    "delta_mae_s": float(g.new_abs_error.mean() - g.old_abs_error.mean()),
                    "n_gps": int(g.groupby(["Year", "RoundNumber"]).ngroups),
                }
            )
    metrics = {
        "base": score(a.y_true, a.base_prediction),
        "specialist": score(a.y_true, a.specialist_prediction),
        "persistence": score(a.y_true, a.persist),
        "source": "2025 retrospective; does not select models",
        "model_version_decision_from": "2024 first half",
    }
    bootstrap_frame = blended.copy()
    bootstrap_frame["persist"] = original.predicted.to_numpy()
    metrics["bootstrap_vs_base_by_gp"] = grouped_bootstrap(bootstrap_frame, B=700)
    return (metrics, pd.DataFrame(details), a)


def train_stint_trends(frame, iterations=500, cap=None, validation=None):
    """Dois modelos treinados em pares prospectivos do MESMO stint."""
    models = {}
    for branch, hs in GROUPS.items():
        tr = frame.loc[frame.Horizon.isin(hs)]
        va = validation.loc[validation.Horizon.isin(hs)] if validation is not None else None
        models[branch] = StintTrendPredictor(iterations=iterations).fit(tr, va, cap=cap)
    return models


def tyre_age_bin(age):
    a = pd.to_numeric(age, errors="coerce")
    return (
        pd.cut(
            a, [-0.001, 10, 20, 30, 1000], labels=["0-10", "11-20", "21-30", "31+"], include_lowest=True
        )
        .astype(str)
        .replace("nan", "unknown")
    )


def observed_local_slopes(
    eligible, window=3, max_track_temp_change=3.0, min_stint_windows=2, max_abs_slope=0.5
):
    """Medianas de diferenças entre L e L+window no MESMO stint.

    Apenas voltas limpas contíguas; filtragem de variação de temperatura nos
    extremos reduz confundimento observável, sem eliminar tráfego ou viés causal.
    Esta função retorna RÓTULOS para ajuste retrospectivo; nunca features futuras.
    """
    required = set(
        STINT_KEY
        + ["Circuit", "Compound", "LapNumber", "TyreLife", "TrackTemp", "adjusted_time", "eligible"]
    )
    absent = required - set(eligible.columns)
    if absent:
        raise ValueError(f"observed_local_slopes: faltam {sorted(absent)}")
    clean = eligible.loc[eligible.eligible].sort_values(STINT_KEY + ["LapNumber"]).copy()
    if clean.empty:
        return pd.DataFrame()
    g = clean.groupby(STINT_KEY, dropna=False, sort=False)
    next_lap = g.LapNumber.shift(-window)
    next_temp = g.TrackTemp.shift(-window)
    next_adj = g.adjusted_time.shift(-window)
    continuity = next_lap.eq(clean.LapNumber + window)
    for offset in range(1, window):
        continuity = continuity & g.LapNumber.shift(-offset).eq(clean.LapNumber + offset)
    temp_ok = (
        clean.TrackTemp.notna()
        & next_temp.notna()
        & (next_temp - clean.TrackTemp).abs().le(max_track_temp_change)
    )
    delta = (next_adj - clean.adjusted_time) / window
    valid = continuity & temp_ok & delta.notna() & delta.abs().le(max_abs_slope)
    out = clean.loc[
        valid, STINT_KEY + ["Circuit", "Compound", "LapNumber", "TyreLife", "TrackTemp"]
    ].copy()
    out["local_slope_s_per_age_lap"] = delta.loc[valid].to_numpy(float)
    out["age_bin"] = tyre_age_bin(out.TyreLife)
    out["temperature_bin"] = pd.cut(
        out.TrackTemp, [-100, 25, 35, 45, 150], labels=["<=25", "26-35", "36-45", ">45"]
    ).astype(str)
    out["event_id"] = out.Year.astype(int).astype(str) + "-" + out.RoundNumber.astype(int).astype(str)
    if out.empty:
        return out
    by_stint = (
        out.groupby(STINT_KEY + ["Circuit", "Compound", "age_bin"], dropna=False, observed=True)
        .agg(
            slope=("local_slope_s_per_age_lap", "median"),
            n_windows=("local_slope_s_per_age_lap", "size"),
            temperature=("TrackTemp", "median"),
        )
        .reset_index()
    )
    by_stint = by_stint.loc[by_stint.n_windows.ge(min_stint_windows)].copy()
    by_stint["event_id"] = (
        by_stint.Year.astype(int).astype(str) + "-" + by_stint.RoundNumber.astype(int).astype(str)
    )
    by_stint["temperature_bin"] = pd.cut(
        by_stint.temperature, [-100, 25, 35, 45, 150], labels=["<=25", "26-35", "36-45", ">45"]
    ).astype(str)
    return by_stint


class HistoricalTyreTrajectory:
    """Prior hierárquico observacional de slope; não é um sensor de desgaste.

    Usa SOMENTE safras anteriores à avaliação.  Previsão sem futuro conhecido,
    com fallback global e shrinkage quando há poucos stints ou poucos GPs.
    """

    levels = (
        ("Compound",),
        ("Compound", "age_bin"),
        ("Circuit", "Compound", "age_bin"),
        ("Circuit", "Compound", "age_bin", "temperature_bin"),
    )

    def __init__(self, window=3, prior_strength=20, min_events=2):
        self.window = int(window)
        self.prior_strength = float(prior_strength)
        self.min_events = int(min_events)
        self.levels_ = None
        self.global_slope_ = None
        self.support_ = None
        self.train_years_ = None

    def fit(self, historical, latest_year=None):
        if latest_year is not None and historical.Year.max() > latest_year:
            raise ValueError("Leakage temporal: há observações posteriores ao ano autorizado")
        windows = observed_local_slopes(historical, window=self.window)
        self.train_years_ = sorted((int(y) for y in historical.Year.dropna().unique()))
        if windows.empty:
            self.global_slope_ = 0.0
            self.support_ = {
                "stints_by_age_bin": 0,
                "events": 0,
                "global_slope_s_per_tyre_lap": 0.0,
                "train_years": self.train_years_,
                "warning": "no_supported_clean_matched_stints",
            }
            self.levels_ = [
                (keys, pd.DataFrame(columns=list(keys) + ["slope", "n", "events"]))
                for keys in self.levels
            ]
            return self
        self.global_slope_ = float(np.clip(windows.slope.median(), -0.3, 0.3))
        self.support_ = {
            "stints_by_age_bin": int(len(windows)),
            "events": int(windows.event_id.nunique()),
            "global_slope_s_per_tyre_lap": self.global_slope_,
            "train_years": self.train_years_,
        }
        self.levels_ = []
        for keys in self.levels:
            table = (
                windows.groupby(list(keys), observed=True, dropna=False)
                .agg(slope=("slope", "median"), n=("slope", "size"), events=("event_id", "nunique"))
                .reset_index()
            )
            self.levels_.append((keys, table))
        return self

    def _get_slope(self, frame):
        if self.levels_ is None:
            raise RuntimeError("Modelo de trajetória não treinado")
        x = frame[["Circuit", "Compound", "TyreLife", "TrackTemp"]].copy().reset_index(drop=True)
        x["age_bin"] = tyre_age_bin(x.TyreLife)
        x["temperature_bin"] = pd.cut(
            pd.to_numeric(x.TrackTemp, errors="coerce"),
            [-100, 25, 35, 45, 150],
            labels=["<=25", "26-35", "36-45", ">45"],
        ).astype(str)
        estimates = np.full(len(x), self.global_slope_, dtype=float)
        for keys, table in self.levels_:
            merged = x[list(keys)].merge(table, on=list(keys), how="left", sort=False)
            n = merged.n.fillna(0).to_numpy(float)
            events = merged.events.fillna(0).to_numpy(float)
            supported = np.where(events >= self.min_events, n, 0.0)
            weight = supported / (supported + self.prior_strength)
            group_slope = merged.slope.fillna(self.global_slope_).to_numpy(float)
            estimates = (1 - weight) * estimates + weight * group_slope
        return np.clip(estimates, -0.3, 0.3)

    def predict(self, frame):
        slope = self._get_slope(frame)
        h = pd.to_numeric(frame.Horizon, errors="coerce").to_numpy(float)
        return slope * h


def trajectory_slope_pairs(predictions, comparisons=((1, 5), (3, 8), (5, 10), (5, 15))):
    """Erro de tendência entre dois horizontes da MESMA decisão e do MESMO stint.

    Não compara stints ou pilotos diferentes, nem usa observação futura como input.
    Consecutividade e pertencimento ao stint foram fixados em make_pairs.
    """
    p = predictions.copy()
    needed = set(
        STINT_KEY
        + [
            "LapNumber",
            "Horizon",
            "y_delta_adjusted",
            "predicted",
            "persist",
            "TyreLife",
            "Circuit",
            "Compound",
        ]
    )
    missing = needed - set(p)
    if missing:
        raise ValueError(f"trajectory_slope_pairs: faltam {sorted(missing)}")
    p["model_delta_adjusted_effective"] = pd.to_numeric(p.predicted, errors="coerce") - pd.to_numeric(
        p.persist, errors="coerce"
    )
    keys = STINT_KEY + ["LapNumber"]
    if p.duplicated(keys + ["Horizon"]).any():
        raise ValueError("Pares de horizonte duplicados para a mesma decisão")
    rows = []
    for ha, hb in comparisons:
        cols = keys + [
            "Circuit",
            "Compound",
            "TyreLife",
            "y_delta_adjusted",
            "model_delta_adjusted_effective",
        ]
        a = p.loc[p.Horizon.eq(ha), cols].copy()
        b = p.loc[
            p.Horizon.eq(hb), keys + ["y_delta_adjusted", "model_delta_adjusted_effective"]
        ].copy()
        if a.empty or b.empty:
            continue
        m = a.merge(b, on=keys, how="inner", validate="one_to_one", suffixes=("_a", "_b"))
        if m.empty:
            continue
        span = hb - ha
        m["horizon_pair"] = f"{ha}-{hb}"
        m["true_slope_s_per_lap"] = (m.y_delta_adjusted_b - m.y_delta_adjusted_a) / span
        m["model_slope_s_per_lap"] = (
            m.model_delta_adjusted_effective_b - m.model_delta_adjusted_effective_a
        ) / span
        m["baseline_slope_s_per_lap"] = 0.0
        m["model_error_s_per_lap"] = m.model_slope_s_per_lap - m.true_slope_s_per_lap
        m["baseline_error_s_per_lap"] = -m.true_slope_s_per_lap
        m["age_bin"] = tyre_age_bin(m.TyreLife)
        m["event_id"] = m.Year.astype(str) + "-" + m.RoundNumber.astype(str)
        rows.append(
            m[
                keys
                + [
                    "Circuit",
                    "Compound",
                    "TyreLife",
                    "age_bin",
                    "horizon_pair",
                    "event_id",
                    "true_slope_s_per_lap",
                    "model_slope_s_per_lap",
                    "baseline_slope_s_per_lap",
                    "model_error_s_per_lap",
                    "baseline_error_s_per_lap",
                ]
            ]
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def trajectory_slope_report(slope_pairs, min_pairs=40, min_gps=3, near_zero=0.015):
    """MAE/RMSE/bias/direção das variações observadas de ritmo ajustado.

    As decisões compartilham voltas: amostras NÃO são independentes. Compara
    desempenho a uma tendência zero, sem afirmar causalidade sobre pneus.
    """
    if slope_pairs.empty:
        return ({"n_pairs": 0}, pd.DataFrame(), pd.DataFrame())
    p = slope_pairs.copy()
    groups = []
    for field in ["overall", "horizon_pair", "Compound", "age_bin", "Circuit"]:
        iterator = [("overall", p)] if field == "overall" else p.groupby(field, observed=True)
        for val, g in iterator:
            events = g.event_id.nunique()
            if field != "overall" and (len(g) < min_pairs or events < min_gps):
                continue
            residual = g.model_error_s_per_lap.to_numpy(float)
            base = g.baseline_error_s_per_lap.to_numpy(float)
            true = g.true_slope_s_per_lap.to_numpy(float)
            predicted = g.model_slope_s_per_lap.to_numpy(float)
            nonzero = np.abs(true) >= near_zero
            groups.append(
                {
                    "grouping": field,
                    "group": str(val),
                    "n": int(len(g)),
                    "n_gps": int(events),
                    "mae_model_s_per_lap": float(np.mean(np.abs(residual))),
                    "mae_flat_s_per_lap": float(np.mean(np.abs(base))),
                    "rmse_model_s_per_lap": float(np.sqrt(np.mean(residual**2))),
                    "rmse_flat_s_per_lap": float(np.sqrt(np.mean(base**2))),
                    "bias_s_per_lap": float(np.mean(residual)),
                    "direction_accuracy_nonflat": (
                        float(np.mean(np.sign(true[nonzero]) == np.sign(predicted[nonzero])))
                        if nonzero.any()
                        else None
                    ),
                    "n_direction_cases": int(nonzero.sum()),
                    "median_observed_slope_s_per_lap": float(np.median(true)),
                }
            )
    gp = (
        p.groupby("event_id")
        .agg(
            n=("model_error_s_per_lap", "size"),
            mae_model=("model_error_s_per_lap", lambda x: float(np.mean(np.abs(x)))),
            mae_flat=("baseline_error_s_per_lap", lambda x: float(np.mean(np.abs(x)))),
        )
        .reset_index()
    )
    overall = next((x for x in groups if x["grouping"] == "overall"))
    overall["mean_equal_gp_mae_model"] = float(gp.mae_model.mean())
    overall["mean_equal_gp_mae_flat"] = float(gp.mae_flat.mean())
    overall["gp_wins_vs_flat"] = int((gp.mae_model < gp.mae_flat).sum())
    overall["warning"] = (
        "Amostras sobrepostas, proxy de combustível, apenas voltas limpas: sem identificação causal da degradação."
    )
    return (overall, pd.DataFrame(groups), gp)


def trajectory_age_cohort_audit(prior):
    """Resumo sem informações de safras posteriores ao ajuste."""
    if prior.levels_ is None:
        raise RuntimeError("Prior ainda não treinado")
    frames = []
    for keys, table in prior.levels_:
        t = table.copy()
        t["level"] = "|".join(keys)
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def make_pit_pairs(e, max_pit_age=12):
    """Origem: última volta elegível ANTES da parada. Destino: volta limpa no stint
    seguinte. 'PreviousCompound' usa composto realmente conhecido na origem.
    Não há observações contrafactuais; modelo é descritivo condicionado à decisão real.
    """
    parts = []
    for _, g in e.groupby(KEY, sort=False):
        stints = sorted(g.Stint.dropna().unique())
        for st1, st2 in zip(stints[:-1], stints[1:]):
            if st2 != st1 + 1:
                continue
            prev = g.loc[g.Stint.eq(st1)].sort_values("LapNumber")
            nxt = g.loc[g.Stint.eq(st2)].sort_values("LapNumber")
            if prev.empty or nxt.empty:
                continue
            src = prev.iloc[-1]
            for dst in nxt.loc[nxt.TyreLife.between(2, max_pit_age)].itertuples():
                h = int(dst.LapNumber - src.LapNumber)
                if h < 3 or h > MAX_H or float(dst.TyreLife) != h - 1:
                    continue
                data = src.to_dict()
                data.update(
                    {
                        "PreviousCompound": str(src.Compound),
                        "Compound": str(dst.Compound),
                        "TargetLap": float(dst.LapNumber),
                        "TargetTyreLife": float(h - 1),
                        "Horizon": float(h),
                        "y_pit_lap": float(dst.LapTimeSeconds),
                        "y_sector1": getattr(dst, "Sector1TimeSeconds"),
                        "y_sector2": getattr(dst, "Sector2TimeSeconds"),
                        "y_sector3": getattr(dst, "Sector3TimeSeconds"),
                    }
                )
                parts.append(data)
    if not parts:
        return pd.DataFrame(
            columns=list(
                dict.fromkeys(PIT_FEATURES + KEY + ["y_pit_lap", "y_sector1", "y_sector2", "y_sector3"])
            )
        )
    return pd.DataFrame(parts)


def _pit_age_bucket(age):
    a = num(age) if isinstance(age, pd.Series) else pd.to_numeric(pd.Series(age), errors="coerce")
    return pd.cut(a, bins=[-1, 3, 6, 9, 12, 100], labels=["2-3", "4-6", "7-9", "10-12", "13+"]).astype(
        str
    )


class PitBaseline:
    """Mediana histórica shrinkada por circuito, composto e idade do pneu.
    Deve ser ajustada apenas nas temporadas de treino; não usa volta-alvo 2025.
    """

    def __init__(self, min_n=8, shrink=20):
        self.min_n = int(min_n)
        self.shrink = float(shrink)

    def fit(self, train):
        q = train.dropna(subset=["y_pit_lap"]).copy()
        if q.empty:
            raise ValueError("Sem voltas de treino pós-pit")
        q["age_bucket"] = _pit_age_bucket(q.TargetTyreLife).to_numpy()
        self.global_median = float(q.y_pit_lap.median())
        self.circuit = q.groupby("Circuit").y_pit_lap.agg(["median", "size"]).to_dict("index")
        self.cc = q.groupby(["Circuit", "Compound"]).y_pit_lap.agg(["median", "size"]).to_dict("index")
        self.cca = (
            q.groupby(["Circuit", "Compound", "age_bucket"])
            .y_pit_lap.agg(["median", "size"])
            .to_dict("index")
        )
        return self

    def _shrunk(self, source, key, parent):
        v = source.get(key)
        if v is None or v["size"] < self.min_n:
            return parent
        n = float(v["size"])
        return float((n * v["median"] + self.shrink * parent) / (n + self.shrink))

    def predict(self, frame):
        ages = _pit_age_bucket(frame.TargetTyreLife).to_numpy()
        result = []
        for c, comp, age in zip(frame.Circuit.astype(str), frame.Compound.astype(str), ages):
            b = self._shrunk(self.circuit, c, self.global_median)
            b = self._shrunk(self.cc, (c, comp), b)
            b = self._shrunk(self.cca, (c, comp, age), b)
            result.append(b)
        return np.asarray(result, dtype=float)


def make_pit_transition_pairs(raw, history_frame):
    """Observações de passagem nos boxes: L anterior limpa, L+1 com PitIn,
    L+2 com PitOut e troca de stint. A entrada de ML é exclusivamente L.
    Rejeita passagens inconclusivas / períodos de neutralização.
    Não usa tempo futuro em atributos explicativos.
    """
    source = history_frame.set_index(KEY + ["LapNumber"], drop=False)
    out = []
    audit = {"pit_in_rows": 0, "paired_outlaps": 0, "eligible_pairs": 0, "rejected": 0}
    for _, gp in raw.groupby(KEY, sort=False):
        g = gp.sort_values("LapNumber").copy()
        g["_ln"] = pd.to_numeric(g.LapNumber, errors="coerce")
        for _, entry in g.loc[g.PitIn.eq(True)].iterrows():
            audit["pit_in_rows"] += 1
            if not np.isfinite(entry["_ln"]):
                continue
            in_lap = int(entry["_ln"])
            rowout = g.loc[g._ln.eq(in_lap + 1) & g.PitOut.eq(True)]
            if len(rowout) != 1:
                audit["rejected"] += 1
                continue
            exit_lap = rowout.iloc[0]
            audit["paired_outlaps"] += 1
            if not (
                pd.notna(entry.Stint)
                and pd.notna(exit_lap.Stint)
                and (int(exit_lap.Stint) == int(entry.Stint) + 1)
                and (str(entry.TrackStatus) == "1")
                and (str(exit_lap.TrackStatus) == "1")
                and (not bool(entry.Deleted))
                and (not bool(exit_lap.Deleted))
                and (not bool(entry.FastF1Generated))
                and (not bool(exit_lap.FastF1Generated))
                and (
                    str(exit_lap.Compound) in VALID_COMPOUNDS
                    and pd.notna(exit_lap.TyreLife)
                    and exit_lap.TyreLife == 1
                )
            ):
                audit["rejected"] += 1
                continue
            if not (
                np.isfinite(entry.LapTimeSeconds)
                and np.isfinite(exit_lap.LapTimeSeconds)
                and (45 <= float(entry.LapTimeSeconds) <= 300)
                and (45 <= float(exit_lap.LapTimeSeconds) <= 300)
            ):
                audit["rejected"] += 1
                continue
            key = tuple((entry[c] for c in KEY)) + (float(in_lap - 1),)
            try:
                src = source.loc[key]
                if isinstance(src, pd.DataFrame):
                    src = src.iloc[0]
            except KeyError:
                audit["rejected"] += 1
                continue
            if int(src.Stint) != int(entry.Stint):
                audit["rejected"] += 1
                continue
            gain = float(src.fuel_proxy_gain_s_per_lap)
            clean1 = float(src.pace_anchor_adjusted) - gain * (in_lap - 1)
            clean2 = float(src.pace_anchor_adjusted) - gain * in_lap
            penalty = float(entry.LapTimeSeconds + exit_lap.LapTimeSeconds - clean1 - clean2)
            if not 4 <= penalty <= 160:
                audit["rejected"] += 1
                continue
            r = {c: src.get(c, np.nan) for c in PIT_FEATURES}
            r.update(
                {
                    "Year": int(src.Year),
                    "RoundNumber": int(src.RoundNumber),
                    "DriverNumber": str(src.DriverNumber),
                    "LapNumber": float(src.LapNumber),
                    "TargetLap": float(in_lap),
                    "Horizon": 1.0,
                    "PreviousCompound": str(src.Compound),
                    "Compound": str(exit_lap.Compound),
                    "TargetTyreLife": 1.0,
                    "y_pit_penalty_s": penalty,
                    "entry_lap": in_lap,
                    "exit_lap": in_lap + 1,
                    "inlap_time_s": float(entry.LapTimeSeconds),
                    "outlap_time_s": float(exit_lap.LapTimeSeconds),
                    "clean_reference_two_laps_s": float(clean1 + clean2),
                }
            )
            out.append(r)
            audit["eligible_pairs"] += 1
    frame = pd.DataFrame(out)
    if not len(frame):
        frame = pd.DataFrame(columns=list(dict.fromkeys(PIT_FEATURES + KEY + ["y_pit_penalty_s"])))
    return (frame, audit)


def pit_transition_row(state, compound, offset, projected_pre_pit_lap=None):
    r = dict(
        state,
        PreviousCompound=state["Compound"],
        Compound=str(compound).upper(),
        TargetLap=float(state["LapNumber"] + offset + 1),
        Horizon=1.0,
        TargetTyreLife=1.0,
        LapNumber=float(state["LapNumber"] + offset),
        TyreLife=float(state["TyreLife"] + offset),
    )
    if offset > 0 and projected_pre_pit_lap is not None and np.isfinite(projected_pre_pit_lap):
        anchored = float(projected_pre_pit_lap) + float(state["fuel_proxy_gain_s_per_lap"]) * (
            r["LapNumber"] - 1
        )
        r["pace_anchor_adjusted"] = anchored
        r["anchor_adjusted"] = anchored
    return pd.DataFrame([r])


class PitResidualBaseline:
    """Baseline do delta de ritmo pós-pit, relativo ao ritmo pré-pit conhecido.

    A referência é construída apenas com atributos no instante da decisão.
    Não consulta tempos futuros no predict().
    """

    def __init__(self, min_n=8, shrink=25):
        self.min_n = min_n
        self.shrink = shrink

    def fit(self, train):
        x = train.dropna(subset=["y_pit_delta_adjusted"]).copy()
        if x.empty:
            raise ValueError("Sem dados pós-pit para baseline residual")
        x["age_bucket"] = _pit_age_bucket(x.TargetTyreLife).to_numpy()
        self.global_median = float(x.y_pit_delta_adjusted.median())
        self.by_circuit = (
            x.groupby("Circuit").y_pit_delta_adjusted.agg(["median", "size"]).to_dict("index")
        )
        self.by_context = (
            x.groupby(["Circuit", "PreviousCompound", "Compound"])
            .y_pit_delta_adjusted.agg(["median", "size"])
            .to_dict("index")
        )
        self.by_age = (
            x.groupby(["Circuit", "Compound", "age_bucket"])
            .y_pit_delta_adjusted.agg(["median", "size"])
            .to_dict("index")
        )
        return self

    def predict(self, frame):
        values = []
        buckets = _pit_age_bucket(frame.TargetTyreLife).to_numpy()
        for (_, row), age in zip(frame.iterrows(), buckets):
            a = self.global_median
            for table, key in (
                (self.by_circuit, str(row.Circuit)),
                (self.by_context, (str(row.Circuit), str(row.PreviousCompound), str(row.Compound))),
                (self.by_age, (str(row.Circuit), str(row.Compound), str(age))),
            ):
                o = table.get(key)
                if o and o["size"] >= self.min_n:
                    z = float(o["size"])
                    a = (z * o["median"] + self.shrink * a) / (z + self.shrink)
            values.append(a)
        return np.asarray(values, dtype=float)


def pit_reference(frame):
    return (
        num(frame["pace_anchor_adjusted"])
        - num(frame["fuel_proxy_gain_s_per_lap"]) * (num(frame["TargetLap"]) - 1)
    ).to_numpy(dtype=float)


def label_postpit_pace(history_frame, max_pit_age=12):
    pairs = make_pit_pairs(history_frame, max_pit_age=max_pit_age)
    if len(pairs):
        pairs["reference_pre_pit_seconds"] = pit_reference(pairs)
        pairs["y_pit_delta_adjusted"] = pairs.y_pit_lap - pairs.reference_pre_pit_seconds
    return pairs


class PostPitPredictor:

    def __init__(
        self, baseline_abs, baseline_delta, baseline_kind, model=None, model_target="delta", alpha=0
    ):
        self.baseline_abs = baseline_abs
        self.baseline_delta = baseline_delta
        self.baseline_kind = baseline_kind
        self.model = model
        self.model_target = model_target
        self.alpha = float(alpha)
        self.baseline = _PostPitBaselineWrapper(self)
        if self.alpha and model is None:
            raise ValueError("Modelo ausente no pós-pit")

    def baseline_predict(self, frame):
        if self.baseline_kind == "absolute":
            return self.baseline_abs.predict(frame)
        return pit_reference(frame) + self.baseline_delta.predict(frame)

    def predict(self, frame):
        base = self.baseline_predict(frame)
        if self.model is None or self.alpha == 0:
            return base
        ml = self.model.predict(frame)
        if self.model_target == "delta":
            ml = pit_reference(frame) + ml
        return np.asarray((1 - self.alpha) * base + self.alpha * ml, dtype=float)


class _PostPitBaselineWrapper:

    def __init__(self, p):
        self.p = p

    def predict(self, frame):
        return self.p.baseline_predict(frame)


def select_postpit(train, valid, algorithms=('lightgbm','catboost','xgboost','hgb'),
        iterations=350, cap=None, devices=None, min_gain=.075, min_events=4):
    """Seleção por família: 2022–23 -> primeiras 12 corridas de 2024.

    Abaixo de quatro GPs de validação, usa referência absoluta do tipo de destino.
    Esse fallback é uma hipótese estrutural, não uma alegação de superioridade.
    """
    assert_selection_training(train); assert_selection_period(valid)
    assert_pit_domain(train); assert_pit_domain(valid)
    if len(valid)<20: raise ValueError('Validação pós-pit insuficiente')
    choices, comparisons = {}, []
    for family in PIT_FAMILIES:
        local,pool = _postpit_training_groups(train,family)
        val = valid.loc[transition_families(valid).eq(family)].copy()
        ngps = len(val[['Year','RoundNumber']].drop_duplicates())
        default = {'baseline_kind':'absolute','algorithm':'baseline','target':'none','alpha':0.,
            'best_iterations':0,'reference_kind':'absolute','n_validation':len(val),
            'validation_gps':ngps,'selection_year':2024,'selection_rounds':[1,12],
            'reason':'absolute_destination_reference_insufficient_validation_gps'}
        a = PitBaseline().fit(pool)
        basepred = {'absolute':a.predict(val)} if len(val) else {}
        # Delta necessita exemplos da mesma família; não empresta o delta seco à mudança de regime.
        if len(local)>=20 and len(val):
            d = PitResidualBaseline().fit(local)
            basepred['delta'] = pit_reference(val)+d.predict(val)
        candidates=[]
        def add(base_kind, algorithm, target, alpha, prediction, trees):
            met = score(val.y_pit_lap,prediction)
            by_gp=val.assign(ae=abs(val.y_pit_lap.to_numpy()-prediction)).groupby(['Year','RoundNumber']).ae.mean()
            candidates.append({'family':family,'baseline_kind':base_kind,'algorithm':algorithm,
                'target':target,'alpha':alpha,'best_iterations':trees,**met,
                'mae_equal_gp_s':float(by_gp.mean()),'n_gps':ngps,'_prediction':prediction})
        for kind,prediction in basepred.items():add(kind,'baseline','none',0.,prediction,0)
        if ngps>=min_events and len(local)>=40:
            for algorithm in algorithms:
                for target in ('delta','absolute'):
                    label='y_pit_delta_adjusted' if target=='delta' else 'y_pit_lap'
                    try:
                        model=train_branch(local,algorithm,iterations,PIT_FEATURES,PIT_CAT,label,cap,devices,validation=val)
                        prediction=model.predict(val)
                        if target=='delta':prediction=pit_reference(val)+prediction
                        for kind,base in basepred.items():
                            for alpha in (.25,.5,.75,1.):
                                add(kind,algorithm,target,alpha,(1-alpha)*base+alpha*prediction,model.best_iterations)
                    except Exception as exc:
                        warnings.warn(f'Pós-pit {family}/{algorithm}/{target}: {exc}')
        if ngps>=min_events and candidates:
            baseline=min((r for r in candidates if r['algorithm']=='baseline'),key=lambda r:(r['mae_equal_gp_s'],r['mae_s']))
            reference=baseline['_prediction']
            base_gp=val.assign(ae=abs(val.y_pit_lap.to_numpy()-reference)).groupby(['Year','RoundNumber']).ae.mean()
            accepted=[]
            for row in candidates:
                gp=val.assign(ae=abs(val.y_pit_lap.to_numpy()-row['_prediction'])).groupby(['Year','RoundNumber']).ae.mean()
                row['gp_win_fraction']=float((gp<base_gp).mean())
                row['accepted']=bool(row is baseline or (row['algorithm']!='baseline' and
                    row['mae_s']<=baseline['mae_s']-min_gain and row['rmse_s']<=baseline['rmse_s'] and
                    row['mae_equal_gp_s']<baseline['mae_equal_gp_s'] and row['gp_win_fraction']>=.5))
                if row['accepted']:accepted.append(row)
            winner=min(accepted,key=lambda r:(r['mae_equal_gp_s'],r['mae_s'],r['alpha']))
            default.update({k:winner[k] for k in ['baseline_kind','algorithm','target','alpha','best_iterations']})
            # Referência de comparação é escolhida independentemente da mistura ML.
            default.update(reference_kind=baseline['baseline_kind'],reason='2024_family_mae_rmse_gp_selection')
        choices[family]=default
        for row in candidates:
            row.pop('_prediction');row.setdefault('accepted',False)
            row['selection_status']=default['reason'];comparisons.append(row)
        if not candidates:
            comparisons.append({'family':family,'algorithm':'baseline','baseline_kind':'absolute',
                'n':0,'n_gps':ngps,'accepted':False,'selection_status':default['reason']})
    return {'method':'postpit_by_transition_family','by_family':choices,'min_validation_gps':min_events},pd.DataFrame(comparisons)


def train_postpit(train, choice, iterations=650, cap=None, devices=None):
    assert_pit_domain(train)
    models,references={},{}
    for family in PIT_FAMILIES:
        ch=choice['by_family'][family]
        local,pool=_postpit_training_groups(train,family)
        a=PitBaseline().fit(pool)
        d=PitResidualBaseline().fit(local if len(local) else pool)
        model=None
        if ch['alpha']>0:
            label='y_pit_delta_adjusted' if ch['target']=='delta' else 'y_pit_lap'
            model=train_branch(local,ch['algorithm'],int(ch['best_iterations'] or iterations),
                PIT_FEATURES,PIT_CAT,label,cap,devices)
        models[family]=PostPitPredictor(a,d,ch['baseline_kind'],model,ch['target'],ch['alpha'])
        references[family]=PostPitPredictor(a,d,ch['reference_kind'])
    return RegimePostPitPredictor(models,references,choice)


class PitComponentBaseline:
    """Baselines separados para excesso observado na entrada/saída.
    Contagem por evento preservada para mediana contextual com shrinkage.
    """

    def __init__(self, target, min_n=5, shrink=20):
        self.target = target
        self.min_n = min_n
        self.shrink = shrink

    def fit(self, frame):
        q = frame.dropna(subset=[self.target])
        if q.empty:
            raise ValueError(f"Não há {self.target}")
        self.global_median = float(q[self.target].median())
        self.circuit = q.groupby("Circuit")[self.target].agg(["median", "size"]).to_dict("index")
        self.context = (
            q.groupby(["Circuit", "PreviousCompound", "Compound"])[self.target]
            .agg(["median", "size"])
            .to_dict("index")
        )
        return self

    def predict(self, frame):
        out = []
        for _, r in frame.iterrows():
            value = self.global_median
            for table, key in (
                (self.circuit, str(r.Circuit)),
                (self.context, (str(r.Circuit), str(r.PreviousCompound), str(r.Compound))),
            ):
                s = table.get(key)
                if s is not None and s["size"] >= self.min_n:
                    z = float(s["size"])
                    value = (z * s["median"] + self.shrink * value) / (z + self.shrink)
            out.append(max(0.0, float(value)))
        return np.asarray(out, dtype=float)


class PitComponentPredictor:

    def __init__(self, baseline, model=None, alpha=0):
        self.baseline = baseline
        self.model = model
        self.alpha = float(alpha)

    @property
    def method(self):
        return "ml_blend" if self.alpha > 0 else "contextual_baseline"

    def predict(self, frame):
        p = self.baseline.predict(frame)
        if self.model is not None and self.alpha > 0:
            p = (1 - self.alpha) * p + self.alpha * self.model.predict(frame)
        return np.maximum(0.0, np.asarray(p, dtype=float))


def label_pit_components(raw, hist, min_clean_new_laps=2):
    """Y de entrada = tempo da in-lap menos ritmo pré-pit ajustado;
    Y de saída = tempo out-lap menos mediana das primeiras voltas LIMPAS
    do novo stint, retroprojetada pela proxy de combustível.

    A mediana futura ocorre SOMENTE no rótulo supervisionado, jamais nas features.
    O excesso de saída inclui aquecimento/efeitos não observados, não apenas pit lane.
    """
    base, audit = make_pit_transition_pairs(raw, hist)
    if base.empty:
        return (base, audit)
    raw_index = raw.set_index(KEY + ["LapNumber"])
    early = hist.loc[hist.TyreLife.between(2, 6)].copy()
    early["new_adjusted"] = early.LapTimeSeconds + early.fuel_proxy_gain_s_per_lap * (
        early.LapNumber - 1
    )
    grouped = early.groupby(STINT_KEY, sort=False).new_adjusted.agg(["median", "size"])
    keep = []
    inc = 0
    for _, r in base.iterrows():
        try:
            rr = raw_index.loc[r.Year, r.RoundNumber, r.DriverNumber, float(r.exit_lap)]
            if isinstance(rr, pd.DataFrame):
                rr = rr.iloc[0]
            k = (r.Year, r.RoundNumber, r.DriverNumber, rr.Stint)
            ref = grouped.loc[k]
            if int(ref["size"]) < min_clean_new_laps:
                inc += 1
                continue
            clean_out = float(ref["median"]) - float(r.fuel_proxy_gain_s_per_lap) * (
                float(r.exit_lap) - 1
            )
            entry_ref = float(r.clean_reference_two_laps_s) - (
                float(r.pace_anchor_adjusted)
                - float(r.fuel_proxy_gain_s_per_lap) * (float(r.exit_lap) - 1)
            )
            excess_in = float(r.inlap_time_s - entry_ref)
            excess_out = float(r.outlap_time_s - clean_out)
            if not (0 <= excess_in <= 100 and 0 <= excess_out <= 100):
                inc += 1
                continue
            r = r.copy()
            r["exit_stint"] = float(rr.Stint)
            r["y_pit_in_excess_s"] = excess_in
            r["y_pit_out_excess_s"] = excess_out
            r["clean_in_reference_s"] = entry_ref
            r["clean_new_out_reference_s"] = clean_out
            keep.append(r)
        except (KeyError, TypeError, ValueError):
            inc += 1
    audit = dict(audit, rejected_new_stint_reference=int(inc), eligible_components=int(len(keep)))
    if not keep:
        empty = base.iloc[:0].copy()
        for c in [
            "y_pit_in_excess_s",
            "y_pit_out_excess_s",
            "clean_in_reference_s",
            "clean_new_out_reference_s",
        ]:
            empty[c] = pd.Series(dtype=float)
        return (empty, audit)
    return (pd.DataFrame(keep).reset_index(drop=True), audit)


TRANS_IN_CAT = ["Circuit", "PreviousCompound"]
TRANS_IN_FEATURES = TRANS_IN_CAT + [c for c in PIT_NUM if c != "TargetTyreLife"]
TRANS_OUT_CAT = PIT_CAT
TRANS_OUT_FEATURES = PIT_FEATURES


def select_component(
    train,
    valid,
    target,
    features,
    categories,
    algorithms=("lightgbm", "catboost", "xgboost", "hgb"),
    iterations=350,
    cap=None,
    devices=None,
    min_gain=0.1,
):
    assert_selection_training(train)
    assert_selection_period(valid)
    if train.empty:
        raise ValueError(f"Sem treino para {target}")
    bas = PitComponentBaseline(target).fit(train)
    base = bas.predict(valid)
    met = score(valid[target], base)
    rows = [dict(algorithm="baseline", alpha=0.0, **met, best_iterations=0)]
    if len(train) >= 40 and len(valid) >= 20:
        for algo in algorithms:
            try:
                model = train_branch(
                    train,
                    algo,
                    iterations,
                    features,
                    categories,
                    target,
                    cap,
                    devices,
                    validation=valid,
                )
                ml = np.maximum(0.0, model.predict(valid))
                for alpha in (0.25, 0.5, 0.75, 1.0):
                    m = score(valid[target], (1 - alpha) * base + alpha * ml)
                    rows.append(
                        dict(algorithm=algo, alpha=alpha, **m, best_iterations=model.best_iterations)
                    )
            except Exception as exc:
                warnings.warn(f"Componente {target} {algo}: {exc}")
    tbl = pd.DataFrame(rows).sort_values(["mae_s", "alpha"]).reset_index(drop=True)
    ref = met["mae_s"]
    eligible = tbl.loc[(tbl.algorithm == "baseline") | (tbl.mae_s <= ref - min_gain)]
    winner = eligible.iloc[0]
    return (
        dict(
            algorithm=str(winner.algorithm),
            alpha=float(winner.alpha),
            best_iterations=int(winner.best_iterations),
            target=target,
            validation_baseline_mae_s=ref,
        ),
        tbl,
    )


def train_component(train, choice, features, categories, iterations=650, cap=None, devices=None):
    assert_pit_domain(train)
    bas = PitComponentBaseline(choice["target"]).fit(train)
    model = None
    if choice["alpha"] > 0:
        model = train_branch(
            train,
            choice["algorithm"],
            int(choice.get("best_iterations") or iterations),
            features,
            categories,
            choice["target"],
            cap,
            devices,
        )
    return PitComponentPredictor(bas, model, choice["alpha"])


def validate_transition(test, models):
    if test.empty:
        return {"n": 0, "note": "sem dados de transição em teste"}
    out = {"n": int(len(test)), "components": {}}
    actual = test.y_pit_in_excess_s + test.y_pit_out_excess_s
    modeled = np.zeros(len(test))
    baseline = np.zeros(len(test))
    for key, target in [("in", "y_pit_in_excess_s"), ("out", "y_pit_out_excess_s")]:
        model = models[key]
        p = model.predict(test)
        b = model.baseline.predict(test)
        modeled += p
        baseline += b
        out["components"][key] = {
            "method": model.method,
            "model": score(test[target], p),
            "baseline": score(test[target], b),
        }
    out["combined"] = {"model": score(actual, modeled), "baseline": score(actual, baseline)}
    q = test[["Year", "RoundNumber", "Circuit"]].copy()
    q["event_id"] = q.Year.astype(str) + "-" + q.RoundNumber.astype(str)
    q["y_true"] = actual
    q["predicted"] = modeled
    q["persist"] = baseline
    out["bootstrap_races"] = grouped_bootstrap(q)
    out["per_circuit"] = aggregate_scores(q, ["Circuit"]).to_dict("records")
    return out


def postpit_row_from_source(r, target_lap, compound, tyre_age, horizon):
    q = {c: r.get(c, np.nan) for c in PIT_FEATURES}
    q.update(
        {
            "PreviousCompound": str(r.get("PreviousCompound", r.get("Compound", "UNKNOWN"))),
            "Compound": str(compound),
            "TargetLap": float(target_lap),
            "TargetTyreLife": float(tyre_age),
            "Horizon": float(horizon),
        }
    )
    return pd.DataFrame([q])


def predicted_clean_out_reference(post_model, source, exit_lap, compound, max_age=6):
    """Faz a referência da out-lap na mesma escala do rótulo: mediana das
    primeiras voltas limpas (idades 2–6) trazida à volta de saída pela proxy.
    Todas as voltas desta referência são previsões, nunca observações futuras.
    """
    fuel = float(source["fuel_proxy_gain_s_per_lap"])
    pred = []
    for age in range(2, max_age + 1):
        future_lap = int(exit_lap) + age - 1
        horizon = future_lap - int(source["LapNumber"])
        row = postpit_row_from_source(source, future_lap, compound, age, horizon)
        value = float(post_model.predict(row)[0])
        if np.isfinite(value):
            pred.append(value + fuel * (future_lap - exit_lap))
    return float(np.median(pred)) if len(pred) >= 2 else np.nan


JOINT_FEATURES = PIT_FEATURES
JOINT_CAT = PIT_CAT


def add_total_target(frame):
    result = frame.copy()
    result["y_pit_total_excess_s"] = num(result["y_pit_in_excess_s"]) + num(
        result["y_pit_out_excess_s"]
    )
    return result


class JointPitPredictor:
    """Penalidade TOTAL prevista, consistente com os alvos da .

    'component_sum': soma das previsões de in/out (ou blend com seus baselines).
    'total_baseline': baseline treinado diretamente no alvo total.
    'total_ml': combinação de baseline total + regressor do alvo total.
    Os componentes individuais permanecem disponíveis para interpretação, mas
    somente a penalidade total é somada ao cenário.
    """

    def __init__(self, choice, total_baseline, components, direct_model=None):
        self.choice = dict(choice)
        self.total_baseline = total_baseline
        self.components = components
        self.direct_model = direct_model
        self.method = str(choice["method"])
        self.alpha = float(choice.get("alpha", 0.0))

    def predict_details(self, frame):
        b_in = self.components["in"].baseline.predict(frame)
        b_out = self.components["out"].baseline.predict(frame)
        p_in = self.components["in"].predict(frame)
        p_out = self.components["out"].predict(frame)
        base_comp = np.asarray(b_in + b_out, dtype=float)
        comp = np.asarray(p_in + p_out, dtype=float)
        b_total = self.total_baseline.predict(frame)
        if self.method == "component_baseline":
            total = base_comp
        elif self.method == "total_baseline":
            total = b_total
        elif self.method == "component_blend":
            total = (1 - self.alpha) * base_comp + self.alpha * comp
        elif self.method == "total_ml":
            if self.direct_model is None:
                raise RuntimeError("Regressor conjunto ausente")
            ml = np.maximum(0.0, self.direct_model.predict(frame))
            total = (1 - self.alpha) * b_total + self.alpha * ml
        else:
            raise ValueError(f"Método conjunto desconhecido: {self.method}")
        total = np.maximum(0.0, np.asarray(total, dtype=float))
        return {
            "penalty_total_s": total,
            "component_in_s": np.asarray(p_in, dtype=float),
            "component_out_s": np.asarray(p_out, dtype=float),
            "component_sum_s": comp,
            "component_baseline_s": base_comp,
            "total_baseline_s": b_total,
            "joint_correction_s": total - comp,
        }

    def predict(self, frame):
        return self.predict_details(frame)["penalty_total_s"]


def _event_consistency(y, pred, baseline, events):
    q = pd.DataFrame(
        {
            "event": np.asarray(events),
            "a": np.asarray(y, dtype=float),
            "p": np.asarray(pred, dtype=float),
            "b": np.asarray(baseline, dtype=float),
        }
    )
    q["merr"] = abs(q.a - q.p)
    q["berr"] = abs(q.a - q.b)
    per = q.groupby("event")[["merr", "berr"]].mean()
    return {
        "n_events": int(len(per)),
        "fraction_events_won": float((per.merr < per.berr).mean()) if len(per) else 0.0,
        "mean_event_mae_delta_s": float((per.merr - per.berr).mean()) if len(per) else None,
    }


def select_joint_pit(
    train,
    valid,
    component_choices,
    algorithms=("lightgbm", "catboost", "xgboost", "hgb"),
    iterations=350,
    cap=None,
    devices=None,
    min_gain_s=0.1,
    max_rmse_regression_s=0.15,
    min_fraction_events=0.45,
):
    """Escolhe pelo MAE da SOMA em 2024. Para proteger a cauda, restringe RMSE
    e resultados por evento em comparação com o melhor baseline conjunto.
    Modelos de componentes são ajustados somente no treino de <=2023.
    """
    assert_selection_training(train)
    assert_selection_period(valid)
    train = add_total_target(train)
    valid = add_total_target(valid)
    if len(train) < 40 or len(valid) < 20:
        raise ValueError("Transições insuficientes para selecionar penalidade conjunta")
    components = {}
    for part, (features, categories) in {
        "in": (TRANS_IN_FEATURES, TRANS_IN_CAT),
        "out": (TRANS_OUT_FEATURES, TRANS_OUT_CAT),
    }.items():
        components[part] = train_component(
            train,
            component_choices[part],
            features,
            categories,
            iterations=iterations,
            cap=cap,
            devices=devices,
        )
    total_baseline = PitComponentBaseline("y_pit_total_excess_s").fit(train)
    b_in = components["in"].baseline.predict(valid)
    b_out = components["out"].baseline.predict(valid)
    component_baseline = b_in + b_out
    component_sum = components["in"].predict(valid) + components["out"].predict(valid)
    direct_baseline = total_baseline.predict(valid)
    y = valid.y_pit_total_excess_s.to_numpy(dtype=float)
    events = valid.Year.astype(str) + "-" + valid.RoundNumber.astype(str)
    bases = [("component_baseline", component_baseline), ("total_baseline", direct_baseline)]
    reference_name, reference = min(bases, key=lambda v: score(y, v[1])["mae_s"])
    reference_metrics = score(y, reference)
    choices = []

    def consider(method, alpha, pred, algo="baseline", best_iterations=0):
        m = score(y, pred)
        consistency = _event_consistency(y, pred, reference, events)
        choices.append(
            dict(
                method=method,
                alpha=float(alpha),
                algorithm=algo,
                best_iterations=int(best_iterations),
                **m,
                **consistency,
            )
        )

    consider("component_baseline", 0, component_baseline)
    consider("total_baseline", 0, direct_baseline)
    for alpha in (0.25, 0.5, 0.75, 1.0):
        consider("component_blend", alpha, (1 - alpha) * component_baseline + alpha * component_sum)
    for algorithm in algorithms:
        try:
            model = train_branch(
                train,
                algorithm,
                iterations,
                JOINT_FEATURES,
                JOINT_CAT,
                "y_pit_total_excess_s",
                cap,
                devices,
                validation=valid,
            )
            ml = np.maximum(0.0, model.predict(valid))
            for alpha in (0.25, 0.5, 0.75, 1.0):
                consider(
                    "total_ml",
                    alpha,
                    (1 - alpha) * direct_baseline + alpha * ml,
                    algorithm,
                    model.best_iterations,
                )
        except Exception as exc:
            warnings.warn(f"Penalidade conjunta  {algorithm}: {exc}")
    candidates = pd.DataFrame(choices).sort_values(["mae_s", "rmse_s", "alpha"]).reset_index(drop=True)
    eligible = candidates.loc[
        (candidates.mae_s <= reference_metrics["mae_s"] - min_gain_s)
        & (candidates.rmse_s <= reference_metrics["rmse_s"] + max_rmse_regression_s)
        & (candidates.fraction_events_won >= min_fraction_events)
    ]
    if len(eligible):
        chosen = eligible.iloc[0]
        reject_reason = "candidate_accepted_with_validation_gates"
    else:
        chosen = candidates.loc[candidates.method.eq(reference_name)].iloc[0]
        reject_reason = "conservative_baseline_no_candidate_passed_gates"
    selection = {
        k: (
            int(chosen[k])
            if k in ("best_iterations",)
            else (
                float(chosen[k])
                if k in ("alpha", "mae_s", "rmse_s", "fraction_events_won")
                else str(chosen[k])
            )
        )
        for k in (
            "method",
            "alpha",
            "algorithm",
            "best_iterations",
            "mae_s",
            "rmse_s",
            "fraction_events_won",
        )
    }
    selection.update(
        {
            "reference_method": reference_name,
            "reference_mae_s": float(reference_metrics["mae_s"]),
            "reference_rmse_s": float(reference_metrics["rmse_s"]),
            "decision": reject_reason,
            "validation_year": 2024,
        }
    )
    return (selection, candidates)


def train_joint_pit(train, choice, components, iterations=650, cap=None, devices=None):
    assert_pit_domain(train)
    train = add_total_target(train)
    baseline = PitComponentBaseline("y_pit_total_excess_s").fit(train)
    model = None
    if choice["method"] == "total_ml":
        model = train_branch(
            train,
            choice["algorithm"],
            int(choice.get("best_iterations") or iterations),
            JOINT_FEATURES,
            JOINT_CAT,
            "y_pit_total_excess_s",
            cap,
            devices,
        )
    return JointPitPredictor(choice, baseline, components, model)


def validate_joint_pit(test, joint):
    if test.empty:
        return ({"n": 0}, pd.DataFrame())
    test = add_total_target(test)
    d = joint.predict_details(test)
    frame = test[["Year", "RoundNumber", "Circuit", "PreviousCompound", "Compound"]].copy()
    frame["event_id"] = frame.Year.astype(str) + "-" + frame.RoundNumber.astype(str)
    frame["y_true"] = test.y_pit_total_excess_s.to_numpy(dtype=float)
    frame["predicted"] = d["penalty_total_s"]
    frame["persist"] = d["component_baseline_s"]
    frame["total_baseline"] = d["total_baseline_s"]
    frame["component_sum"] = d["component_sum_s"]
    frame["abs_error_s"] = abs(frame.y_true - frame.predicted)
    frame["error_s"] = frame.predicted - frame.y_true
    report = {
        "n": len(frame),
        "events": int(frame.event_id.nunique()),
        "selected_method": joint.method,
        "selected": score(frame.y_true, frame.predicted),
        "baseline_components": score(frame.y_true, frame.persist),
        "baseline_total": score(frame.y_true, frame.total_baseline),
        "component_sum": score(frame.y_true, frame.component_sum),
        "bootstrap_by_race": grouped_bootstrap(frame),
        "by_circuit": aggregate_scores(frame, ["Circuit"]).to_dict("records"),
        "by_compound": aggregate_scores(frame, ["Compound"]).to_dict("records"),
        "residual_diagnostics": residual_diagnostics(frame),
    }
    return (report, frame)


def residual_diagnostics(frame):
    if frame.empty:
        return {"n": 0}
    diff = np.asarray(frame.predicted - frame.y_true, dtype=float)
    absdiff = np.abs(diff[np.isfinite(diff)])
    return {
        "n": int(len(absdiff)),
        "bias_seconds": float(np.mean(diff[np.isfinite(diff)])),
        "absolute_error_p50_s": float(np.quantile(absdiff, 0.5)),
        "absolute_error_p90_s": float(np.quantile(absdiff, 0.9)),
        "absolute_error_p95_s": float(np.quantile(absdiff, 0.95)),
        "absolute_error_max_s": float(np.max(absdiff)),
        "n_errors_above_15_s": int((absdiff > 15).sum()),
        "n_errors_above_30_s": int((absdiff > 30).sum()),
    }


def evaluate_observed_stops(
    transitions, clean_history, continuum, postpit, joint, horizon_gates, horizons=(5, 8, 10)
):
    """Avaliação de paradas reais, usando penalidade TOTAL selecionada e modelo pós-pit.
    Nenhuma observação de 2025 pode alterar modelos ou gates da seleção em 2024.
    """
    if transitions.empty:
        return ({"n": 0, "warning": "sem transições"}, pd.DataFrame())
    lookup = clean_history.set_index(KEY + ["LapNumber"], drop=False)
    records = []
    for _, src in transitions.iterrows():
        start = int(src.LapNumber)
        entry = int(src.entry_lap)
        exit_lap = int(src.exit_lap)
        if entry != start + 1 or exit_lap != start + 2:
            continue
        compound = str(src.Compound)
        in_ref = float(src.pace_anchor_adjusted) - float(src.fuel_proxy_gain_s_per_lap) * (entry - 1)
        row = pd.DataFrame([src])
        parts = joint.predict_details(row)
        penalty = float(parts["penalty_total_s"][0])
        baseline_penalty = float(parts["component_baseline_s"][0])
        outref = predicted_clean_out_reference(postpit, src, exit_lap, compound)
        outref_base = predicted_clean_out_reference(postpit.baseline, src, exit_lap, compound)
        if not np.isfinite([in_ref, outref, outref_base, penalty, baseline_penalty]).all():
            continue
        for horizon in horizons:
            observed = []
            clean_pred = []
            base_pred = []
            valid = True
            for step in range(3, horizon + 1):
                target_lap = float(start + step)
                try:
                    actual = lookup.loc[src.Year, src.RoundNumber, src.DriverNumber, target_lap]
                    if isinstance(actual, pd.DataFrame):
                        actual = actual.iloc[0]
                    if int(actual.Stint) != int(src.exit_stint):
                        valid = False
                        break
                    observed.append(float(actual.LapTimeSeconds))
                except (KeyError, TypeError, ValueError):
                    valid = False
                    break
                rr = postpit_row_from_source(src, start + step, compound, step - 1, step)
                clean_pred.append(float(postpit.predict(rr)[0]))
                base_pred.append(float(postpit.baseline.predict(rr)[0]))
            if not valid or not np.isfinite(observed + clean_pred + base_pred).all():
                continue
            true = float(src.inlap_time_s) + float(src.outlap_time_s) + float(sum(observed))
            pred = float(in_ref + outref + penalty + sum(clean_pred))
            bas = float(in_ref + outref_base + baseline_penalty + sum(base_pred))
            records.append(
                {
                    "Year": int(src.Year),
                    "RoundNumber": int(src.RoundNumber),
                    "Circuit": str(src.Circuit),
                    "PreviousCompound": str(src.PreviousCompound),
                    "Compound": compound,
                    "TyreLife": float(src.TyreLife),
                    "start_lap": int(start),
                    "anchor_track_temp_c": float(src.get("TrackTemp", np.nan)),
                    "anchor_rainfall": float(src.get("Rainfall", np.nan)),
                    "anchor_pace_spread_s": float(src.get("pace_spread_5", np.nan)),
                    "anchor_pace_slope": float(src.get("pace_slope_3", np.nan)),
                    "observed_transition_seconds": float(src.inlap_time_s + src.outlap_time_s),
                    "pred_transition_seconds": float(in_ref + outref + penalty),
                    "baseline_transition_seconds": float(in_ref + outref_base + baseline_penalty),
                    "observed_clean_seconds": float(sum(observed)),
                    "pred_clean_seconds": float(sum(clean_pred)),
                    "baseline_clean_seconds": float(sum(base_pred)),
                    "DriverNumber": str(src.DriverNumber),
                    "Horizon": int(horizon),
                    "event_id": f"{int(src.Year)}-{int(src.RoundNumber)}",
                    "y_true": true,
                    "predicted": pred,
                    "persist": bas,
                    "pit_penalty_s": penalty,
                    "pit_reference_in_s": in_ref,
                    "pit_reference_out_s": outref,
                    "post_clean_s": float(sum(clean_pred)),
                }
            )
    frame = pd.DataFrame(records)
    if frame.empty:
        return ({"n": 0, "warning": "sem paradas com horizonte válido"}, frame)
    frame["error_s"] = frame.predicted - frame.y_true
    frame["abs_error_s"] = abs(frame.error_s)
    frame["tyre_age_bucket"] = pd.cut(
        frame.TyreLife, [-1, 5, 12, 20, 100], labels=["0-5", "6-12", "13-20", "21+"]
    )
    by_h = aggregate_scores(frame, ["Horizon"])
    by_event = aggregate_scores(frame, ["event_id"])
    report = {
        "n": len(frame),
        "n_events": int(frame.event_id.nunique()),
        "model": score(frame.y_true, frame.predicted),
        "baseline": score(frame.y_true, frame.persist),
        "by_horizon": by_h.to_dict("records"),
        "by_event": by_event.to_dict("records"),
        "by_circuit": aggregate_scores(frame, ["Circuit"]).to_dict("records"),
        "by_compound": aggregate_scores(frame, ["Compound"]).to_dict("records"),
        "by_tyre_age": aggregate_scores(frame, ["tyre_age_bucket"]).to_dict("records"),
        "bootstrap_by_race": grouped_bootstrap(frame),
        "residual_diagnostics": residual_diagnostics(frame),
    }
    return (report, frame)


def calibrate_total_band(frame, coverage=.9):
    """Bandas diagnósticas por contexto; nenhum empréstimo silencioso de contexto seco."""
    assert_calibration_period(frame)
    if frame.empty:return {}
    d=frame.copy()
    rain=d.get('anchor_rainfall',d.get('Rainfall',pd.Series(np.nan,index=d.index)))
    d['_context']=[pit_band_key(a,b,r) for a,b,r in zip(d.PreviousCompound,d.Compound,rain)]
    out={}
    for h,g in d.groupby('Horizon'):
        contexts={}
        for context,z in g.groupby('_context'):
            errors=z.assign(ae=abs(z.predicted-z.y_true))
            gp=errors.groupby('event_id').ae.quantile(coverage).to_numpy()
            n=len(gp)
            rank=min(n-1,int(math.ceil((n+1)*coverage))-1)
            contexts[str(context)]={'margin_s':float(np.sort(gp)[rank]) if n>=3 else None,
                'coverage_target':coverage,'n_events':n,'n_predictions':len(z),'calibration_year':2024,
                'type':'context_gp_empirical_diagnostic_not_guaranteed' if n>=3 else 'unavailable_insufficient_context_gps'}
        out[int(h)]={'by_context':contexts,'calibration_year':2024,'coverage_target':coverage,
            'type':'context_gp_empirical_diagnostic_not_guaranteed','n_predictions':len(g)}
    return out


def validate_integrated_coverage(frame, bands):
    result=[]
    if frame.empty:return result
    for h,g in frame.groupby('Horizon'):
        # Bandas do experimento principal têm contextos; bandas da soma são diagnóstico separado.
        record=bands.get(int(h),bands.get(str(int(h)),{}))
        margin=pit_band_margins(g,bands) if 'by_context' in record else pd.Series(record.get('margin_s',np.nan),index=g.index,dtype=float)
        valid=margin.notna() & np.isfinite(margin)
        covered=abs(g.predicted-g.y_true)<=margin
        event_cov=g.loc[valid].assign(covered=covered[valid]).groupby('event_id').covered.mean()
        result.append({'horizon':int(h),'n':len(g),'n_events':int(g.event_id.nunique()),
            'n_with_band':int(valid.sum()),'n_without_band':int((~valid).sum()),
            'band_availability_rate':float(valid.mean()),
            'margin_s':float(margin[valid].mean()) if valid.any() else None,
            'coverage_2025':float(covered[valid].mean()) if valid.any() else None,
            'coverage_denominator':'only_predictions_with_calibrated_context_band',
            'average_coverage_by_race_2025':float(event_cov.mean()) if len(event_cov) else None})
    return result


def integrated_risk_at_decision(frame):
    """Classificação pela origem, preservando chuva desconhecida como categoria."""
    f = frame.copy()
    rain = f.get('anchor_rainfall',pd.Series(np.nan,index=f.index)).map(rainfall_state)
    spread = num(f.get('anchor_pace_spread_s',pd.Series(np.nan,index=f.index)))
    slope = num(f.get('anchor_pace_slope',pd.Series(np.nan,index=f.index)))
    volatile = spread.gt(.8) | slope.abs().gt(.35)
    f['decision_risk'] = np.select([rain.eq('observed_rain'),rain.eq('unknown'),volatile],
        ['rain_at_decision','rain_unknown','volatile_recent_pace'],default='no_observed_warning')
    return f


def annotate_realized_conditions(frame, raw):
    """Apenas ANÁLISE RETROSPECTIVA: futuro observado nunca é feature.

    Registra neutralização, chuva e variações meteorológicas nas voltas
    realizadas após o instante de decisão. Em datasets com seleção de apenas
    voltas elegíveis, esses diagnósticos podem ficar sub-representados.
    """
    f = integrated_risk_at_decision(frame)
    if f.empty:
        return f
    d = raw.copy()
    d["LapNumber"] = num(d.LapNumber)
    d["TrackTemp"] = num(d.TrackTemp) if "TrackTemp" in d else np.nan
    d["Rainfall"] = num(d.Rainfall) if "Rainfall" in d else np.nan
    groups = {k: g.sort_values("LapNumber") for k, g in d.groupby(KEY, sort=False)}
    statuses = []
    rains = []
    temps = []
    labels = []
    for row in f.itertuples(index=False):
        key = (row.Year, row.RoundNumber, row.DriverNumber)
        history = groups.get(key)
        if history is None:
            statuses.append(None)
            rains.append(None)
            temps.append(None)
            labels.append("unknown")
            continue
        window = history.loc[
            history.LapNumber.between(row.start_lap + 1, row.start_lap + int(row.Horizon))
        ]
        if len(window) != int(row.Horizon):
            statuses.append(None)
            rains.append(None)
            temps.append(None)
            labels.append("incomplete")
            continue
        status_changed = (
            bool(window.TrackStatus.astype(str).ne("1").any()) if "TrackStatus" in window else None
        )
        future_rain = bool(num(window.Rainfall).fillna(0).gt(0).any())
        temp = window.TrackTemp.dropna()
        temp_change = (
            float(temp.iloc[-1] - row.anchor_track_temp_c)
            if len(temp) and np.isfinite(row.anchor_track_temp_c)
            else None
        )
        statuses.append(status_changed)
        rains.append(future_rain)
        temps.append(temp_change)
        if status_changed:
            label = "future_non_green_observed"
        elif future_rain and (not bool(row.anchor_rainfall > 0)):
            label = "rain_observed_in_future"
        elif temp_change is not None and abs(temp_change) >= 4:
            label = "future_temp_shift_4C"
        else:
            label = "no_flag_observed"
        labels.append(label)
    f["realized_non_green"] = statuses
    f["realized_rain"] = rains
    f["realized_temp_delta_c"] = temps
    f["realized_regime"] = labels
    f["future_used_as_feature"] = False
    return f


def _grouped_metrics(frame, label="predicted"):
    if frame.empty:
        return {"n": 0}
    f = frame.copy()
    f["error_s"] = f[label] - f.y_true
    f["abs_error_s"] = f.error_s.abs()
    events = f.groupby("event_id", sort=False).agg(
        n=("abs_error_s", "size"),
        mae_s=("abs_error_s", "mean"),
        bias_s=("error_s", "mean"),
        rmse_s=("error_s", lambda x: float(np.sqrt(np.mean(np.asarray(x) ** 2)))),
    )
    return {
        "n": int(len(f)),
        "n_events": len(events),
        "model": score(f.y_true, f[label]),
        "p50_abs_error_s": float(f.abs_error_s.quantile(0.5)),
        "p90_abs_error_s": float(f.abs_error_s.quantile(0.9)),
        "p95_abs_error_s": float(f.abs_error_s.quantile(0.95)),
        "bias_s": float(f.error_s.mean()),
        "mae_equal_weight_by_event_s": float(events.mae_s.mean()),
        "rmse_equal_weight_by_event_s": float(events.rmse_s.mean()),
        "n_errors_above_15_s": int(f.abs_error_s.gt(15).sum()),
        "n_errors_above_30_s": int(f.abs_error_s.gt(30).sum()),
    }


def _shrunken_bias(rows, shrink_events=4.0, max_abs_bias=8.0):
    event_mean = rows.groupby("event_id").apply(
        lambda f: float((f.predicted - f.y_true).mean()), include_groups=False
    )
    if not len(event_mean):
        return 0.0
    mean = float(np.median(event_mean))
    return float(
        np.clip(mean * len(event_mean) / (len(event_mean) + shrink_events), -max_abs_bias, max_abs_bias)
    )


def select_bias_correction(calibration_frame, confidence=0.9, min_events=7):
    """Calibração sem usar 2025, com validação leave-one-GP-out em 2024.

    Ajusta viés por horizonte SOMENTE se reduzir MAE e RMSE em GPs retirados;
    usa quantis dos erros leave-one-GP-out para banda diagnóstica. Com cerca
    de 10 GPs, cobertura nominal em temporadas futuras NÃO é garantida.
    """
    assert_calibration_period(calibration_frame)
    choices = {}
    bands = {}
    checks = []
    if calibration_frame.empty:
        return (choices, bands, pd.DataFrame())
    for horizon, g in calibration_frame.groupby("Horizon"):
        h = int(horizon)
        groups = g.event_id.unique().tolist()
        n = len(groups)
        base_error = np.asarray(g.predicted - g.y_true, dtype=float)
        if n < min_events:
            choices[h] = {
                "enabled": False,
                "bias_s": 0.0,
                "n_events": n,
                "reason": "insufficient_calibration_races",
            }
            checks.append({"horizon": h, "n_events": n, "status": "insufficient_races"})
            continue
        cv_bias = np.zeros(len(g), dtype=float)
        for event in groups:
            train = g.loc[g.event_id.ne(event)]
            cv_bias[np.asarray(g.event_id.eq(event))] = _shrunken_bias(train)
        adjusted_error = base_error - cv_bias
        base_mae = float(np.mean(abs(base_error)))
        new_mae = float(np.mean(abs(adjusted_error)))
        base_rmse = float(np.sqrt(np.mean(base_error**2)))
        new_rmse = float(np.sqrt(np.mean(adjusted_error**2)))
        enabled = new_mae <= base_mae - 0.01 and new_rmse <= base_rmse - 0.01
        bias = _shrunken_bias(g) if enabled else 0.0
        choices[h] = {
            "enabled": bool(enabled),
            "bias_s": float(bias),
            "n_events": n,
            "method": "shrunken_event_median_bias_leave_one_race_out",
            "reason": "validated_gain_2024" if enabled else "no_joint_mae_rmse_gain_2024",
        }
        errors_cv = np.abs(adjusted_error if enabled else base_error)
        tmp = g[["event_id"]].copy()
        tmp["ae"] = errors_cv
        q_by_event = tmp.groupby("event_id").ae.quantile(0.95).to_numpy(dtype=float)
        margin = float(np.max(q_by_event)) if len(q_by_event) else np.nan
        bands[h] = {
            "margin_s": margin,
            "coverage_target": confidence,
            "n_events": n,
            "n_predictions": int(len(g)),
            "calibration_year": 2024,
            "type": "leave_one_gp_out_q95_max_diagnostic_not_guaranteed",
        }
        checks.append(
            {
                "horizon": h,
                "n_events": n,
                "status": "enabled" if enabled else "disabled",
                "bias_s": bias,
                "loo_mae_uncorrected_s": base_mae,
                "loo_mae_corrected_s": new_mae,
                "loo_rmse_uncorrected_s": base_rmse,
                "loo_rmse_corrected_s": new_rmse,
                "diagnostic_margin_s": margin,
            }
        )
    return (choices, bands, pd.DataFrame(checks))


def apply_bias_correction(frame, choices):
    f = frame.copy()
    if f.empty:
        return f
    f["predicted_uncorrected"] = f.predicted.copy()
    f["bias_removed_s"] = f.Horizon.map(
        {int(k): float(v.get("bias_s", 0)) if v.get("enabled") else 0.0 for k, v in choices.items()}
    ).fillna(0.0)
    f["predicted"] = f.predicted - f.bias_removed_s
    f["error_s"] = f.predicted - f.y_true
    f["abs_error_s"] = abs(f.error_s)
    return f


def summarize_pit_reliability(frame, raw=None):
    """Estatísticas separadas por contexto conhecido na decisão e eventos futuros
    identificados SOMENTE após a corrida, além de erros de cada subcomponente.
    """
    f = (
        annotate_realized_conditions(frame, raw)
        if raw is not None
        else integrated_risk_at_decision(frame)
    )
    if f.empty:
        return ({"n": 0}, f)
    r = {
        "calibrated": _grouped_metrics(f),
        "uncorrected": (
            _grouped_metrics(f, "predicted_uncorrected") if "predicted_uncorrected" in f else None
        ),
        "baseline": _grouped_metrics(f, "persist"),
        "by_horizon": aggregate_scores(f, ["Horizon"]).to_dict("records"),
        "by_circuit": aggregate_scores(f, ["Circuit"]).to_dict("records"),
        "by_compound": aggregate_scores(f, ["Compound"]).to_dict("records"),
        "by_decision_risk": aggregate_scores(f, ["decision_risk"]).to_dict("records"),
        "worst_30": int(min(len(f), 30)),
        "bootstrap_by_race": grouped_bootstrap(f),
    }
    if "realized_regime" in f:
        r["by_realized_future_regime_diagnostics_only"] = aggregate_scores(
            f, ["realized_regime"]
        ).to_dict("records")
    true_transition = f.observed_transition_seconds
    pred_transition = f.pred_transition_seconds
    true_clean = f.observed_clean_seconds
    pred_clean = f.pred_clean_seconds
    r["error_decomposition"] = {
        "pit_in_plus_out": score(true_transition, pred_transition),
        "subsequent_clean_laps_sum": score(true_clean, pred_clean),
        "transition_bias_s": float(np.mean(pred_transition - true_transition)),
        "clean_laps_bias_s": float(np.mean(pred_clean - true_clean)),
        "note": "Viés total pode ser compensado/cumulado; não corresponde a medição causal de desgaste",
    }
    return (json_clean(r), f)


DIRECT_HORIZONS = (5, 8, 10)
DIRECT_CAT = list(PIT_CAT)
DIRECT_FEATURES = list(
    dict.fromkeys(
        PIT_FEATURES
        + [
            "prepit_reference_sum_s",
            "prepit_reference_lap_s",
            "planned_pit_age",
            "total_clean_laps_after_pit",
        ]
    )
)
DIRECT_TARGET = "y_integrated_delta_s"


def cumulative_reference(anchor_adjusted, fuel_gain, anchor_lap, horizon):
    """Counterfactual no-stop pace baseline; uses only the decision state."""
    if not np.isfinite([anchor_adjusted, fuel_gain, anchor_lap, horizon]).all():
        return np.nan
    return float(
        sum(
            (
                anchor_adjusted - fuel_gain * (anchor_lap + step - 1)
                for step in range(1, int(horizon) + 1)
            )
        )
    )


def direct_row_from_source(source, horizon, compound=None):
    """All feature values known at the pit decision, no realized future pace."""
    s = source if isinstance(source, dict) else source.to_dict()
    age = float(s.get("TyreLife", np.nan))
    lap = float(s.get("LapNumber", np.nan))
    h = int(horizon)
    comp = str(compound or s.get("Compound", "UNKNOWN"))
    ref = cumulative_reference(
        float(s.get("pace_anchor_adjusted", np.nan)),
        float(s.get("fuel_proxy_gain_s_per_lap", np.nan)),
        lap,
        h,
    )
    q = {c: s.get(c, np.nan) for c in DIRECT_FEATURES}
    q.update(
        {
            "Compound": comp,
            "PreviousCompound": str(s.get("PreviousCompound", s.get("Compound", "UNKNOWN"))),
            "Horizon": float(h),
            "TargetLap": lap + h,
            "TargetTyreLife": float(max(1, h - 1)),
            "prepit_reference_sum_s": ref,
            "prepit_reference_lap_s": ref / h if np.isfinite(ref) else np.nan,
            "planned_pit_age": age + 1,
            "total_clean_laps_after_pit": max(0, h - 2),
        }
    )
    return q


def make_direct_cumulative_pairs(transitions, clean_history, horizons=DIRECT_HORIZONS):
    """Observed immediate pits with contiguous clean post-pit laps.

    Input at L is only the state at L. Future laps are used for the target.
    The same strict eligibility rules as evaluate_observed_stops apply.
    """
    cols = list(
        dict.fromkeys(
            DIRECT_FEATURES
            + [
                "Year",
                "RoundNumber",
                "DriverNumber",
                "start_lap",
                "event_id",
                "y_true",
                "y_integrated_delta_s",
                "pit_observed_transition_s",
                "observed_clean_s",
            ]
        )
    )
    if transitions.empty:
        return pd.DataFrame(columns=cols)
    lookup = clean_history.set_index(KEY + ["LapNumber"], drop=False)
    records = []
    for _, s in transitions.iterrows():
        start = int(s.LapNumber)
        if int(s.entry_lap) != start + 1 or int(s.exit_lap) != start + 2:
            continue
        for h in horizons:
            clean = []
            for step in range(3, h + 1):
                idx = (s.Year, s.RoundNumber, s.DriverNumber, float(start + step))
                try:
                    lap = lookup.loc[idx]
                    if isinstance(lap, pd.DataFrame):
                        lap = lap.iloc[0]
                    if int(lap.Stint) != int(s.exit_stint):
                        break
                    t = float(lap.LapTimeSeconds)
                    if not np.isfinite(t):
                        break
                    clean.append(t)
                except (KeyError, TypeError, ValueError):
                    break
            if len(clean) != h - 2:
                continue
            x = direct_row_from_source(s, h)
            reference = float(x["prepit_reference_sum_s"])
            if not np.isfinite(reference):
                continue
            total = float(s.inlap_time_s + s.outlap_time_s + sum(clean))
            if not h * 40 <= total <= h * 300:
                continue
            x.update(
                {
                    "Year": int(s.Year),
                    "RoundNumber": int(s.RoundNumber),
                    "DriverNumber": str(s.DriverNumber),
                    "start_lap": start,
                    "event_id": f"{int(s.Year)}-{int(s.RoundNumber)}",
                    "y_true": total,
                    "y_integrated_delta_s": total - reference,
                    "pit_observed_transition_s": float(s.inlap_time_s + s.outlap_time_s),
                    "observed_clean_s": float(sum(clean)),
                }
            )
            records.append(x)
    return pd.DataFrame(records, columns=cols)


def aligned_integrated(integrated, direct_pairs):
    keys = ["Year", "RoundNumber", "DriverNumber", "start_lap", "Horizon"]
    if integrated.empty or direct_pairs.empty:
        return (integrated.iloc[:0].copy(), direct_pairs.iloc[:0].copy())
    a = integrated.copy()
    b = direct_pairs.copy()
    a["DriverNumber"] = a.DriverNumber.astype(str)
    b["DriverNumber"] = b.DriverNumber.astype(str)
    a["Horizon"] = a.Horizon.astype(int)
    b["Horizon"] = b.Horizon.astype(int)
    a["start_lap"] = a.start_lap.astype(int)
    b["start_lap"] = b.start_lap.astype(int)
    if b.duplicated(keys).any() or a.duplicated(keys).any():
        raise ValueError("Chaves de paradas duplicadas")
    b = b.merge(a[keys + ["predicted", "persist"]], on=keys, how="inner", validate="one_to_one")
    if not len(b):
        return (a.iloc[:0].copy(), b)
    ab = a.merge(b[keys + ["y_true"]], on=keys, suffixes=("_sum", "_direct"), validate="one_to_one")
    if not np.allclose(ab.y_true_sum, ab.y_true_direct, atol=0.0001):
        raise AssertionError("Integrated and direct labels differ")
    return (a, b)


class CumulativeDirectPredictor:

    def __init__(self, model, algorithm="lightgbm"):
        self.model = model
        self.algorithm = algorithm

    def predict(self, rows):
        delta = np.asarray(self.model.predict(rows), dtype=float)
        base = num(rows["prepit_reference_sum_s"]).to_numpy(dtype=float)
        return np.maximum(0.0, base + delta)


def fit_cumulative_direct(train, algorithm="lightgbm", iterations=400):
    assert_pit_domain(train)
    if len(train) < 40:
        raise ValueError("Exemplos acumulados insuficientes")
    model = train_branch(
        train,
        algorithm,
        iterations,
        DIRECT_FEATURES,
        DIRECT_CAT,
        DIRECT_TARGET,
        cap=None,
        devices=device_configuration("cpu"),
    )
    return CumulativeDirectPredictor(model, algorithm)


def cumulative_tail(y, p):
    err = np.abs(np.asarray(p, float) - np.asarray(y, float))
    err = err[np.isfinite(err)]
    return float(np.quantile(err, 0.95)) if len(err) else np.nan


def select_cumulative_direct_result(early_integrated, early_direct, direct_model,
        min_gain_s=.15, max_rmse_regression=0., max_p95_regression=0.,min_events=4,min_event_win=.5):
    assert_selection_period(early_integrated);assert_selection_period(early_direct)
    _,matched=aligned_integrated(early_integrated,early_direct)
    if matched.empty:raise ValueError('Sem paradas comuns na seleção acumulada.')
    matched['direct_predicted']=direct_model.predict(matched)
    matched['family']=transition_families(matched)
    rows,choices=[],{}
    for h,all_h in matched.groupby('Horizon'):
        choices[int(h)]={'by_family':{}}
        for family in PIT_FAMILIES:
            g=all_h.loc[all_h.family.eq(family)]
            default={'method':'statistical_baseline','weight_direct':0.,'selection_year':2024,
                'stage':'first_half','n':len(g),'events':int(g.event_id.nunique()),
                'reason':'baseline_insufficient_family_validation_gps'}
            if g.empty:
                choices[int(h)]['by_family'][family]=default
                rows.append({'horizon':h,'family':family,**default});continue
            truth=g.y_true.to_numpy(float);reference=score(truth,g.persist)
            p95_ref=cumulative_tail(truth,g.persist)
            best=dict(default,mae_s=reference['mae_s'])
            rows.append({'horizon':h,'family':family,**default,**reference,'eligible':True})
            for a in (0.,.25,.5,.75,1.):
                p=(1-a)*g.predicted.to_numpy(float)+a*g.direct_predicted.to_numpy(float)
                m=score(truth,p);p95=cumulative_tail(truth,p)
                gp=g.assign(ae=abs(p-truth),be=abs(g.persist.to_numpy()-truth)).groupby('event_id')[['ae','be']].mean()
                ok=bool(len(gp)>=min_events and m['mae_s']<=reference['mae_s']-min_gain_s and
                    m['rmse_s']<=reference['rmse_s']+max_rmse_regression and
                    p95<=p95_ref+max_p95_regression and (gp.ae<gp.be).mean()>=min_event_win)
                row={'horizon':h,'family':family,'method':'ml_blend','weight_direct':a,
                    **m,'p95_abs_s':p95,'events':len(gp),'eligible':ok}
                rows.append(row)
                if ok and m['mae_s']<best['mae_s']:best=row
            choices[int(h)]['by_family'][family]={**default,
                'method':best['method'],'weight_direct':best['weight_direct'],
                'reason':'2024_family_mae_rmse_p95_gp_guard' if len(g.event_id.unique())>=min_events else default['reason']}
    return choices,pd.DataFrame(rows)


def apply_cumulative_direct_result(integrated, direct_pairs, direct_model, choices):
    _,d=aligned_integrated(integrated,direct_pairs)
    if d.empty:return d
    d['predicted_component_sum']=d.predicted.copy()
    d['predicted_direct']=direct_model.predict(d)
    families=transition_families(d)
    selected=[cumulative_choice(choices,int(h),str(f)) for h,f in zip(d.Horizon,families)]
    d['direct_weight']=[r['weight_direct'] for r in selected]
    d['selected_method']=[r['method'] for r in selected]
    d['transition_family']=families
    d['predicted']=np.where(d.selected_method.eq('statistical_baseline'),d.persist,
        d.predicted_component_sum*(1-d.direct_weight)+d.predicted_direct*d.direct_weight)
    d['error_s']=d.predicted-d.y_true;d['abs_error_s']=abs(d.error_s)
    return d


def report_cumulative_direct_result(frame):
    if frame.empty:
        return {"n": 0}
    r = {
        "n": int(len(frame)),
        "events": int(frame.event_id.nunique()),
        "by_horizon": [],
        "selected": score(frame.y_true, frame.predicted),
        "component_sum": score(frame.y_true, frame.predicted_component_sum),
        "direct": score(frame.y_true, frame.predicted_direct),
        "baseline": score(frame.y_true, frame.persist),
        "rmse_guard": "Models chosen on 2024 only, not a causal strategy comparison",
    }
    for h, g in frame.groupby("Horizon"):
        r["by_horizon"].append(
            {
                "horizon": int(h),
                "n": len(g),
                "events": int(g.event_id.nunique()),
                "selected": score(g.y_true, g.predicted),
                "component_sum": score(g.y_true, g.predicted_component_sum),
                "direct": score(g.y_true, g.predicted_direct),
                "p95_selected_s": cumulative_tail(g.y_true, g.predicted),
                "p95_sum_s": cumulative_tail(g.y_true, g.predicted_component_sum),
            }
        )
    r["bootstrap_by_race"] = grouped_bootstrap(frame)
    r["errors_gt30_selected"] = int(frame.abs_error_s.gt(30).sum())
    r["errors_gt30_sum"] = int((frame.predicted_component_sum - frame.y_true).abs().gt(30).sum())
    r["mean_bias_s"] = float(frame.error_s.mean())
    r["per_circuit"] = aggregate_scores(frame, ["Circuit"]).to_dict("records")
    r["per_compound"] = aggregate_scores(frame, ["Compound"]).to_dict("records")
    return json_clean(r)


def audit_raw_pit_regimes(raw, eligible_transition=None, year=None):
    """Selection funnel including excluded pit-in laps, no fabricated stability.

    Uses future data for retrospective audit ONLY, never to train or infer.
    """
    d = raw.loc[raw.Year.eq(year)].copy() if year is not None else raw.copy()
    d["LapNumber"] = num(d["LapNumber"])
    d["Rainfall"] = num(d["Rainfall"]) if "Rainfall" in d else np.nan
    pits = d.loc[d.PitIn.eq(True)].copy()
    green = []
    rain = []
    valid_follow = []
    grouped = {k: g.set_index("LapNumber") for k, g in d.groupby(KEY, sort=False)}
    for r in pits.itertuples(index=False):
        gp = grouped.get((r.Year, r.RoundNumber, r.DriverNumber))
        if gp is None:
            continue
        after = gp.loc[gp.index.isin([r.LapNumber, r.LapNumber + 1, r.LapNumber + 2, r.LapNumber + 3])]
        green.append(bool("TrackStatus" in after and after.TrackStatus.astype(str).ne("1").any()))
        rain.append(bool("Rainfall" in after and num(after.Rainfall).fillna(0).gt(0).any()))
        valid_follow.append(bool(len(after) == 4))
    return {
        "year": year,
        "raw_pit_in": int(len(pits)),
        "non_green_in_next_four_observed": int(sum(green)),
        "rain_in_next_four_observed": int(sum(rain)),
        "complete_next_four": int(sum(valid_follow)),
        "eligible_pit_pairs": (
            int(len(eligible_transition)) if eligible_transition is not None else None
        ),
        "future_variables_are_diagnostics_only": True,
        "warning": "Selected clean events systematically exclude many neutralizations; do not infer robustness in SC/VSC or rain.",
    }


def pit_validation(pit_test, predictor, baseline=None):
    v = pit_test.copy()
    if v.empty:
        return {"n": 0, "model_mae_s": None, "baseline_mae_s": None}
    v["pit_prediction"] = predictor.predict(v)
    base = baseline if baseline is not None else predictor.baseline
    v["pit_baseline"] = base.predict(v)
    v["y_true"] = v.y_pit_lap
    v["predicted"] = v.pit_prediction
    v["persist"] = v.pit_baseline
    boot = grouped_bootstrap(v, B=1000)
    early = v.loc[v.TargetTyreLife.between(2, 6)]
    return {
        "n": len(v),
        "model_mae_s": score(v.y_pit_lap, v.pit_prediction)["mae_s"],
        "baseline_mae_s": score(v.y_pit_lap, v.pit_baseline)["mae_s"],
        "early_age_2_6_model_mae_s": score(early.y_pit_lap, early.pit_prediction)["mae_s"],
        "early_age_2_6_baseline_mae_s": score(early.y_pit_lap, early.pit_baseline)["mae_s"],
        "bootstrap_race_cluster": boot,
        "by_compound": aggregate_scores(v, ["Compound"]).to_dict("records"),
        "by_circuit": aggregate_scores(v, ["Circuit"]).to_dict("records"),
        "by_event": aggregate_scores(
            v.assign(event_id=v.Year.astype(str) + "-" + v.RoundNumber.astype(str)), ["event_id"]
        ).to_dict("records"),
        "by_age": aggregate_scores(
            v.assign(age_bucket=_pit_age_bucket(v.TargetTyreLife).to_numpy()), ["age_bucket"]
        ).to_dict("records"),
    }


def trend_benchmarks(slopes: pd.DataFrame, trained_slope: float) -> pd.DataFrame:
    """Inclinações comparadas nas mesmas origens com reamostragem de GPs inteiros."""
    x = slopes.copy()
    x["y_true"] = x.true_slope_s_per_lap
    x["predicted"] = x.model_slope_s_per_lap
    rows = []
    for name, value in [("flat", 0.0), ("training_slope", trained_slope)]:
        x["persist"] = value
        ci = grouped_bootstrap(x, B=1000)
        s = score(x.y_true, x.predicted)
        baseline = score(x.y_true, x.persist)
        nonflat = x.y_true.abs() >= 0.015
        rows.append(
            {
                "reference": name,
                "n_pairs": len(x),
                "n_gps": ci["n_races"],
                "baseline_slope_s_per_lap": value,
                "model_mae_s_per_lap": s["mae_s"],
                "baseline_mae_s_per_lap": baseline["mae_s"],
                "model_rmse_s_per_lap": s["rmse_s"],
                "baseline_rmse_s_per_lap": baseline["rmse_s"],
                "mae_diff_s_per_lap": ci["mae_diff_s"],
                "ci95_low": ci["ci95"][0],
                "ci95_high": ci["ci95"][1],
                "wins": ci["races_model_wins"],
                "n_direction": int(nonflat.sum()),
                "model_direction_accuracy": (
                    np.sign(x.loc[nonflat, "predicted"]) == np.sign(x.loc[nonflat, "y_true"])
                ).mean(),
                "baseline_direction_accuracy": (
                    np.sign(value) == np.sign(x.loc[nonflat, "y_true"])
                ).mean(),
            }
        )
    return pd.DataFrame(rows)


def reconciled_sector_scores(pairs: pd.DataFrame, predicted: pd.Series, models: dict) -> pd.DataFrame:
    """Avalia em segundos as três previsões depois do mesmo ajuste aplicado no serviço."""
    raw = np.column_stack([models[i].predict(pairs) for i in (1, 2, 3)])
    ok = np.isfinite(raw).all(axis=1) & (raw > 0).all(axis=1)
    scaled = np.full_like(raw, np.nan)
    scaled[ok] = raw[ok] * np.asarray(predicted)[ok, None] / raw[ok].sum(axis=1, keepdims=True)
    rows = []
    for j in range(1, 4):
        for name, col in [("model", scaled[:, j - 1]), ("persistence", pairs[f"sector{j}_anchor"])]:
            rows.append({"sector": j, "method": name, **score(pairs[f"y_sector{j}"], col)})
    return pd.DataFrame(rows)


def artifact_metadata(eligible, pairs, proxy, validation_info, calib_bands):
    alias = {
        str(r.Driver).upper(): str(r.DriverId)
        for r in eligible[["Driver", "DriverId"]].drop_duplicates().itertuples(index=False)
        if pd.notna(r.Driver) and pd.notna(r.DriverId)
    }
    caps = eligible.groupby(["Circuit", "Compound"]).TyreLife.quantile(0.99).to_dict()
    return {
        "schema_version": SCHEMA_VERSION,
        "years": sorted(eligible.Year.dropna().astype(int).unique().tolist()),
        "circuits": sorted(eligible.Circuit.dropna().unique().tolist()),
        "compounds": sorted(eligible.Compound.dropna().unique().tolist()),
        "fuel_proxy": proxy,
        "driver_lookup": alias,
        "age_caps": {f"{k[0]}|{k[1]}": float(v) for k, v in caps.items()},
        "known_drivers": sorted(eligible.DriverId.dropna().astype(str).unique().tolist()),
        "known_team_entities": sorted(eligible.TeamEntity.dropna().astype(str).unique().tolist()),
        "known_teams": sorted(eligible.Team.dropna().astype(str).unique().tolist()),
        "known_car_seasons": sorted(eligible.CarSeason.dropna().astype(str).unique().tolist()),
        "known_driver_teams": eligible[['DriverId','Team']].drop_duplicates().astype(str).values.tolist(),
        "decision_protocol": "research_transition_context_calibration",
        "development_protocol": freeze_development_protocol(),
        "n_pairs": int(len(pairs)),
        "confidence": 0.9,
        "diagnostic_bands_s": calib_bands,
        "validation": validation_info,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def finite(value, field, minimum=None, maximum=None, optional=False):
    if value is None and optional:
        return np.nan
    try:
        v = float(value)
        if not math.isfinite(v):
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError(f"{field} deve ser número finito")
    if minimum is not None and v < minimum:
        raise ValueError(f"{field} < {minimum}")
    if maximum is not None and v > maximum:
        raise ValueError(f"{field} > {maximum}")
    return v


def live_state(request, metadata):
    if not isinstance(request, dict):
        raise ValueError("A entrada precisa ser um objeto JSON")
    circuit = canonical(request.get("circuit", ""))
    lookup = {x.casefold(): x for x in metadata["circuits"]}
    if circuit.casefold() not in lookup:
        raise ValueError("Circuito não visto no treinamento")
    circuit = lookup[circuit.casefold()]
    compound = str(request.get("compound", "")).upper().strip()
    if compound not in VALID_COMPOUNDS:
        raise ValueError("Composto inválido")
    year = int(finite(request.get("year"), "year", 2022, 2100))
    current = int(finite(request.get("current_lap"), "current_lap", 1, 120))
    total = request.get("total_laps")
    total = None if total is None else int(finite(total, "total_laps", current, 150))
    age = finite(request.get("tyre_life"), "tyre_life", 0, 100)
    team = str(request.get("team", "UNKNOWN")).strip() or "UNKNOWN"
    driver = str(
        request.get("driver_id")
        or metadata["driver_lookup"].get(str(request.get("driver", "")).upper(), "UNKNOWN")
    )
    weather = request.get("weather") or {}
    if not isinstance(weather, dict):
        raise ValueError("weather deve ser objeto")
    state = {
        "Circuit": circuit,
        "Compound": compound,
        "Year": year,
        "LapNumber": current,
        "TyreLife": age,
        "Team": team,
        "TeamEntity": team_entity(team,year) or "UNKNOWN",
        "DriverId": driver,
        "CarSeason": f"{year}|{team_entity(team,year) or 'UNKNOWN'}",
        "Stint": finite(request.get("stint"), "stint", 1, 30, optional=True),
        "FreshTyre": (
            float(bool(request["fresh_tyre"]))
            if isinstance(request.get("fresh_tyre"), bool)
            else np.nan
        ),
        "Position": finite(request.get("position"), "position", 1, 30, optional=True),
        "total": total,
        "horizon": int(finite(request.get("horizon", 10), "horizon", 1, MAX_H)),
        "pit_loss": finite(request.get("pit_loss_seconds"), "pit_loss_seconds", 0, 160, optional=True),
        "fuel_proxy_gain_s_per_lap": metadata["fuel_proxy"]["by_circuit"].get(
            circuit, metadata["fuel_proxy"]["global_gain_s_per_lap"]
        ),
    }
    mapping = {
        "TrackTemp": "track_temp_c",
        "AirTemp": "air_temp_c",
        "Humidity": "humidity_percent",
        "Rainfall": "rainfall",
        "WindSpeed": "wind_speed_mps",
    }
    for c, k in mapping.items():
        v = weather.get(k)
        if c == "Rainfall":
            state[c] = float(v) if isinstance(v, (bool, int)) and v in (0, 1, False, True) else np.nan
        else:
            state[c] = finite(v, k, optional=True)
    recent = request.get("recent_laps", [])
    if not isinstance(recent, list):
        raise ValueError("recent_laps deve ser lista")
    seen = set()
    rows = []
    for r in recent:
        if not isinstance(r, dict):
            raise ValueError("recent_laps[] deve ser objeto")
        n = int(finite(r.get("lap"), "recent_laps[].lap", 1, current))
        if n in seen:
            raise ValueError("Volta duplicada")
        seen.add(n)
        sec = r.get("sectors_seconds")
        if sec is not None and (not isinstance(sec, list) or len(sec) != 3):
            raise ValueError("3 setores necessários")
        t = finite(r.get("lap_time_seconds"), "lap_time_seconds", 45, 300)
        rows.append((n, t, sec, r.get("telemetry", {})))
    rows.sort(key=lambda v: v[0])
    suffix = []
    for r in reversed(rows):
        if r[0] == current - len(suffix):
            suffix.append(r)
        elif suffix:
            break
    suffix = suffix[::-1]
    gain = state["fuel_proxy_gain_s_per_lap"]
    ts = [t + gain * (lap - 1) for lap, t, _, _ in suffix]
    state["history_count"] = len(ts)
    state["anchor_adjusted"] = ts[-1] if ts else np.nan
    state["pace_3_adjusted"] = float(np.median(ts[-3:])) if len(ts) >= 3 else np.nan
    state["pace_5_adjusted"] = float(np.median(ts[-5:])) if len(ts) >= 5 else np.nan
    state["pace_anchor_adjusted"] = (
        state["pace_3_adjusted"] if len(ts) >= 3 else state["anchor_adjusted"]
    )
    state["pace_slope_3"] = (ts[-1] - ts[-3]) / 2 if len(ts) >= 3 else np.nan
    state["pace_delta_1"] = ts[-1] - ts[-2] if len(ts) >= 2 else np.nan
    state["pace_spread_5"] = max(ts[-5:]) - min(ts[-5:]) if len(ts) >= 5 else np.nan
    state["pace_acceleration_5"] = (ts[-1] + ts[-2] - (ts[-4] + ts[-5])) / 2 if len(ts) >= 5 else np.nan
    for j in range(1, 4):
        sec = [v[2][j - 1] if v[2] else np.nan for v in suffix[-3:]]
        state[f"sector{j}_anchor"] = (
            float(np.median(sec))
            if len(sec) == 3 and np.isfinite(sec).all()
            else float(sec[-1]) if len(sec) > 0 and np.isfinite(sec[-1]) else np.nan
        )
    tm = request.get("telemetry") or (suffix[-1][3] if suffix else {})
    if not isinstance(tm, dict):
        raise ValueError("telemetry deve ser objeto")
    for c in TELCOLS:
        state[c] = finite(tm.get(c), c, optional=True)
    return state


def json_clean(v):
    if isinstance(v, dict):
        return {str(k): json_clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [json_clean(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return json_clean(float(v))
    if isinstance(v, (float,)) and (not math.isfinite(v)):
        return None
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _forecast_scenarios(request, bundle):
    meta = bundle["metadata"]
    state = live_state(request, meta)
    remaining = state["total"] - state["LapNumber"] if state["total"] is not None else None
    n = min(state["horizon"], remaining) if remaining is not None else state["horizon"]
    warnings_list = []
    if state["history_count"] == 0:
        warnings_list.append("Sem últimas voltas consecutivas: continuidade indisponível.")
    if state["Year"] not in meta["years"]:
        warnings_list.append("Temporada fora do histórico; possível mudança regulatória.")
    if any((not np.isfinite(state[c]) for c in TELCOLS)):
        warnings_list.append("Alguns sinais agregados de telemetria não foram informados.")
    forecasts = []
    for h in range(1, n + 1):
        row = dict(
            state,
            TargetLap=state["LapNumber"] + h,
            TargetTyreLife=state["TyreLife"] + h,
            Horizon=h,
            tyre_age_horizon_interaction=state["TyreLife"] * h,
        )
        agecap = meta["age_caps"].get(f"{state['Circuit']}|{state['Compound']}")
        extrap = agecap is None or row["TargetTyreLife"] > agecap
        if state["history_count"]:
            gates = meta.get("horizon_gates", {})
            if gates:
                nearest = min((int(k) for k in gates), key=lambda k: abs(k - int(h)))
                gate = gates.get(nearest, gates.get(str(nearest), {"use_model": True}))
                if nearest != h and h == n:
                    warnings_list.append(
                        "Horizontes não validados individualmente usam gate do horizonte mais próximo."
                    )
            else:
                gate = {"use_model": True}
            if gate.get("use_model", True):
                prediction = (
                    state["pace_anchor_adjusted"]
                    + bundle["continuity"][branch_for_h(h)].predict(pd.DataFrame([row]))[0]
                    - state["fuel_proxy_gain_s_per_lap"] * (row["TargetLap"] - 1)
                )
                method = "continuity"
            else:
                prediction = state["pace_anchor_adjusted"] - state["fuel_proxy_gain_s_per_lap"] * (
                    row["TargetLap"] - 1
                )
                method = "persistence_selected_on_2024"
        else:
            prediction = np.nan
            method = "unavailable"
        band = meta["diagnostic_bands_s"].get(h)
        sectors = None
        sector_method = 'unavailable'
        if np.isfinite(prediction) and bundle.get('sector_models'):
            values, modes = selected_sector_values(pd.DataFrame([row]), np.array([prediction]),
                bundle['sector_models'], meta.get('sector_policy', {}))
            sector_method = modes[0]
            if np.isfinite(values[0]).all() and (values[0]>0).all():
                sectors = {f's{j}':round(float(values[0,j-1]),3) for j in (1,2,3)}
        forecasts.append(
            {
                "lap": int(row["TargetLap"]),
                "horizon": h,
                "compound": state["Compound"],
                "tyre_life": float(row["TargetTyreLife"]),
                "lap_time_seconds": round(float(prediction), 3) if np.isfinite(prediction) else None,
                "sectors_seconds": sectors,
                "sectors_method": sector_method,
                "sectors_reconciled": sector_method.endswith('_reconciled'),
                "prediction_interval_seconds": (
                    [round(float(prediction - band), 3), round(float(prediction + band), 3)]
                    if band is not None and np.isfinite(prediction)
                    else None
                ),
                "interval_type": "race_robust_diagnostic_90_percent_not_guaranteed",
                "age_extrapolation": bool(extrap),
                "model_branch": branch_for_h(h),
                "method": method,
            }
        )
    if any((p["age_extrapolation"] for p in forecasts)):
        warnings_list.append("Extrapolação de idade dos pneus em parte do horizonte.")
    scenarios = []
    allowed = request.get("available_compounds", [])
    if not isinstance(allowed, list):
        raise ValueError("available_compounds deve ser lista")
    choices = list(
        dict.fromkeys((str(x).upper() for x in allowed if str(x).upper() in VALID_COMPOUNDS))
    )
    full = remaining is not None and remaining == n
    stay_values = [p["lap_time_seconds"] for p in forecasts]
    stay_sum = float(sum(stay_values)) if n and all((v is not None for v in stay_values)) else None
    if stay_sum is not None:
        scenarios.append(
            {
                "id": "stay",
                "compound": state["Compound"],
                "pit_after_laps": None,
                "estimated_total_seconds": round(stay_sum, 3),
                "warnings": [],
                "time_components_seconds": {"continuity": round(stay_sum, 3)},
            }
        )
    requested_window = int(finite(request.get("pit_window_laps", 3), "pit_window_laps", 0, MAX_H))
    components = bundle.get("pit_transition_components")
    for k in range(0, min(requested_window, n - 2) + 1) if n >= 3 else []:
        for comp in choices:
            caveats = [
                "Cenário contrafactual exploratório, não validado causalmente.",
                "Sem modelagem de trânsito, Safety Car/VSC ou mudanças futuras do clima.",
            ]
            if stay_sum is None or not bundle.get("pit_model"):
                scenarios.append(
                    {
                        "id": f"pit_after_{k}_{comp}",
                        "compound": comp,
                        "pit_after_laps": k,
                        "estimated_total_seconds": None,
                        "warnings": caveats + ["Histórico de ritmo ou modelo pós-pit indisponível."],
                    }
                )
                continue
            base_state = dict(state)
            base_state["LapNumber"] = state["LapNumber"] + k
            base_state["TyreLife"] = state["TyreLife"] + k
            projected_before = forecasts[k - 1]["lap_time_seconds"] if k else None
            if k and projected_before is not None:
                adjusted = projected_before + state["fuel_proxy_gain_s_per_lap"] * (
                    base_state["LapNumber"] - 1
                )
                base_state["pace_anchor_adjusted"] = adjusted
                base_state["anchor_adjusted"] = adjusted
                caveats.append("Ritmo pré-pit futuro é projetado, não observado.")
            entry_lap = int(state["LapNumber"] + k + 1)
            out_lap = entry_lap + 1
            out_ref = predicted_clean_out_reference(bundle["pit_model"], base_state, out_lap, comp)
            before = stay_values[:k]
            in_ref = float(base_state["pace_anchor_adjusted"]) - float(
                state["fuel_proxy_gain_s_per_lap"]
            ) * (entry_lap - 1)
            tr_row = pit_transition_row(base_state, comp, 0)
            joint_adjustment = None
            if np.isfinite(state["pit_loss"]):
                in_extra = None
                out_extra = None
                penalty = float(state["pit_loss"])
                methods = {"in": "user_override_total", "out": "user_override_total"}
                source = "user_override_total"
            elif bundle.get("pit_transition_joint") is not None:
                joint = bundle["pit_transition_joint"]
                details = joint.predict_details(tr_row)
                in_extra = float(details["component_in_s"][0])
                out_extra = float(details["component_out_s"][0])
                penalty = float(details["penalty_total_s"][0])
                joint_adjustment = float(details["joint_correction_s"][0])
                methods = {name: components[name].method for name in ("in", "out")}
                source = "joint_" + joint.method
            elif (
                components and components.get("in") is not None and (components.get("out") is not None)
            ):
                in_extra = float(components["in"].predict(tr_row)[0])
                out_extra = float(components["out"].predict(tr_row)[0])
                penalty = in_extra + out_extra
                methods = {name: components[name].method for name in ("in", "out")}
                source = "component_models"
            else:
                in_extra = None
                out_extra = None
                penalty = np.nan
                methods = {"in": "unavailable", "out": "unavailable"}
                source = "unavailable"
            after = []
            valid = bool(np.isfinite(penalty) and np.isfinite(out_ref) and (in_ref is not None))
            for h in range(k + 3, n + 1):
                age = float(h - k - 1)
                if age > 12:
                    valid = False
                    caveats.append("Idade do pneu novo excede a validação (12 voltas).")
                    after.append(None)
                    continue
                rr = postpit_row_from_source(base_state, state["LapNumber"] + h, comp, age, h - k)
                value = float(bundle["pit_model"].predict(rr)[0])
                if not np.isfinite(value):
                    valid = False
                    after.append(None)
                else:
                    after.append(value)
                cap = meta["age_caps"].get(f"{state['Circuit']}|{comp}")
                if cap is None or age > cap:
                    caveats.append("Extrapolação da idade do composto novo.")
            subtotal_before = float(sum(before)) if all((v is not None for v in before)) else np.nan
            subtotal_after = float(sum(after)) if all((v is not None for v in after)) else np.nan
            if not (np.isfinite(subtotal_before) and np.isfinite(subtotal_after)):
                valid = False
            total = (
                subtotal_before + float(in_ref) + out_ref + penalty + subtotal_after
                if valid
                else np.nan
            )
            if source.startswith("joint_") or source == "component_models":
                caveats.append(
                    "A penalidade conjunta foi selecionada em validação; os componentes in/out são diagnósticos e não somados novamente."
                )
                caveats.append(
                    "Excessos relativos a referências estatísticas; não são medição física do tempo parado nos boxes."
                )
            caveats.append(
                "Referência de saída aproximada pela mediana prevista de voltas limpas do pneu novo (idades 2–6)."
            )
            scenarios.append(
                {
                    "id": f"pit_after_{k}_{comp}",
                    "compound": comp,
                    "pit_after_laps": k,
                    "estimated_total_seconds": round(float(total), 3) if np.isfinite(total) else None,
                    "pit_transition_penalty_seconds": (
                        round(penalty, 3) if np.isfinite(penalty) else None
                    ),
                    "pit_transition_penalty_method": source,
                    "pit_transition_component_methods": methods,
                    "pit_transition_diagnostic_margins_s": meta.get(
                        "pit_transition_component_margins_s"
                    ),
                    "total_time_prediction_interval_seconds": (
                        [
                            round(float(total - meta["integrated_pit_bands"][n]["margin_s"]), 3),
                            round(float(total + meta["integrated_pit_bands"][n]["margin_s"]), 3),
                        ]
                        if np.isfinite(total)
                        and k == 0
                        and (source != "user_override_total")
                        and (n in meta.get("integrated_pit_bands", {}))
                        else None
                    ),
                    "total_time_interval_type": (
                        "race_grouped_empirical_diagnostic_not_guaranteed"
                        if k == 0
                        and source != "user_override_total"
                        and (n in meta.get("integrated_pit_bands", {}))
                        else "unavailable_for_this_scenario"
                    ),
                    "time_components_seconds": {
                        "before_pit": (
                            round(subtotal_before, 3) if np.isfinite(subtotal_before) else None
                        ),
                        "clean_in_reference": round(float(in_ref), 3) if in_ref is not None else None,
                        "entry_excess": round(in_extra, 3) if in_extra is not None else None,
                        "clean_new_out_reference": round(out_ref, 3) if np.isfinite(out_ref) else None,
                        "exit_excess": round(out_extra, 3) if out_extra is not None else None,
                        "joint_correction": (
                            round(joint_adjustment, 3) if joint_adjustment is not None else None
                        ),
                        "user_extra_override": (
                            round(penalty, 3) if source == "user_override_total" else None
                        ),
                        "post_pit_clean": (
                            round(subtotal_after, 3) if np.isfinite(subtotal_after) else None
                        ),
                    },
                    "warnings": sorted(set(caveats)),
                }
            )
    if any((s.get("estimated_total_seconds") is None for s in scenarios)):
        warnings_list.append(
            "Parte dos cenários não possui cobertura completa; nenhum ranking foi autorizado."
        )
    if (
        not np.isfinite(state["pit_loss"])
        and components is None
        and (bundle.get("pit_transition_joint") is None)
    ):
        warnings_list.append("Modelo de transição ausente e pit_loss_seconds não informado.")
    strategy = {
        "status": "race_complete" if remaining == 0 else "exploratory_only",
        "preferred_scenario": None,
        "covers_full_remaining_race": bool(full),
        "comparison_horizon_laps": n,
        "scenarios": scenarios,
        "note": "Cenários completos quando há suporte, mas sem avaliação causal de estratégias. Não é recomendação de pit stop validada.",
    }
    previous = request.get("previous_forecast")
    anomaly = None
    if previous and state["history_count"]:
        expected = finite(
            previous.get("lap_time_seconds"), "previous_forecast.lap_time_seconds", optional=True
        )
        if int(previous.get("lap", -1)) == state["LapNumber"] and np.isfinite(expected):
            actual = state["anchor_adjusted"] - state["fuel_proxy_gain_s_per_lap"] * (
                state["LapNumber"] - 1
            )
            anomaly = {
                "residual_seconds": round(float(actual - expected), 3),
                "is_large_deviation": bool(abs(actual - expected) > 3),
                "note": "Desvio de previsão; não diagnostica defeito de pneus",
            }
    return json_clean(
        {
            "schema_version": SCHEMA_VERSION,
            "status": "ok",
            "context": {
                "circuit": state["Circuit"],
                "driver_id": state["DriverId"],
                "team": state["Team"],
                "compound": state["Compound"],
                "current_lap": state["LapNumber"],
                "tyre_life": state["TyreLife"],
            },
            "forecast": {
                "laps": forecasts,
                "fuel_gain_proxy_s_per_lap": state["fuel_proxy_gain_s_per_lap"],
            },
            "strategy": strategy,
            "anomaly": anomaly,
            "warnings": warnings_list,
            "metadata": {
                "horizon_max_supported": MAX_H,
                "training_years": meta["years"],
                "not_a_tyre_wear_sensor": True,
            },
        }
    )


def _apply_stop_calibration(request, bundle, response):
    """Aplica a correção de viés ao total validado em 2024 somente para pit imediato.

    Nunca aplica a correção nos cenários com parada adiada ou penalidade manual.
    Não altera o modelo de continuidade ou os componentes da transição.
    """

    metadata = bundle["metadata"]
    choices = metadata.get("integrated_bias_choices", {})
    bands = metadata.get("integrated_pit_bands", {})
    n = int(response["strategy"]["comparison_horizon_laps"])
    rule = choices.get(n, choices.get(str(n), {}))
    allowed = bool(rule.get("enabled")) and (not request.get("pit_loss_seconds") is not None)
    for scenario in response["strategy"]["scenarios"]:
        if scenario.get("pit_after_laps") != 0 or scenario.get("estimated_total_seconds") is None:
            continue
        if not str(scenario.get("pit_transition_penalty_method", "")).startswith("joint_"):
            continue
        adjustment = float(rule.get("bias_s", 0.0)) if allowed else 0.0
        old = float(scenario["estimated_total_seconds"])
        new = round(old - adjustment, 3)
        scenario["estimated_total_seconds"] = new
        scenario.setdefault("time_components_seconds", {})["integrated_bias_correction"] = -adjustment
        scenario["integrated_calibration_method"] = (
            "event_grouped_bias_2024" if allowed else "not_applied"
        )
        bound = bands.get(n, bands.get(str(n), {}))
        margin = bound.get("margin_s")
        if (
            margin is not None
            and np.isfinite(float(margin))
            and (request.get("pit_loss_seconds") is None)
        ):
            scenario["total_time_prediction_interval_seconds"] = [
                round(new - float(margin), 3),
                round(new + float(margin), 3),
            ]
            scenario["total_time_interval_type"] = "diagnostic_loo_gp_2024_not_guaranteed"
        else:
            scenario["total_time_prediction_interval_seconds"] = None
            scenario["total_time_interval_type"] = "unavailable"
    state = live_state(request, metadata)
    risk = (
        "rain_at_decision"
        if np.isfinite(state["Rainfall"]) and state["Rainfall"] > 0
        else "rain_unknown" if not np.isfinite(state["Rainfall"]) else (
            "volatile_recent_pace"
            if np.isfinite(state["pace_spread_5"]) and state["pace_spread_5"] > 0.8
            else "no_observed_warning"
        )
    )
    if risk != "no_observed_warning":
        response["warnings"].append(
            "Condições atuais instáveis: a calibração histórica pode não representar esta corrida."
        )
    response["strategy"]["decision_risk"] = risk
    response["strategy"]["bias_correction_limited_to_immediate_pit_and_calibrated_horizons"] = True
    response["metadata"]["calibration_source"] = "2024 only; no 2025-based adjustment"
    return json_clean(response)


def _apply_direct_estimate(request,bundle,response):
    metadata=bundle['metadata'];n=int(response['strategy']['comparison_horizon_laps'])
    choices=metadata.get('cumulative_choices',{})
    if not choices or n not in DIRECT_HORIZONS or request.get('pit_loss_seconds') is not None:
        return json_clean(response)
    state=live_state(request,metadata)
    if not state['history_count']:return json_clean(response)
    for scenario in response['strategy']['scenarios']:
        if scenario.get('pit_after_laps')!=0 or scenario.get('estimated_total_seconds') is None:continue
        if not str(scenario.get('pit_transition_penalty_method','')).startswith('joint_'):continue
        family=transition_family(state['Compound'],scenario['compound'])
        choice=cumulative_choice(choices,n,family)
        components=scenario.setdefault('time_components_seconds',{})
        correction=float(components.get('integrated_bias_correction') or 0.)
        component_total=float(scenario['estimated_total_seconds'])-correction
        method=choice['method'];weight=float(choice['weight_direct']);direct=None
        if method=='statistical_baseline':
            total=statistical_pit_total(state,scenario['compound'],n,bundle)
        else:
            total=component_total
            if weight>0:
                row=direct_row_from_source({**state,'PreviousCompound':state['Compound']},n,scenario['compound'])
                direct=float(bundle['cumulative_direct'].predict(pd.DataFrame([row]))[0])
                total=(1-weight)*component_total+weight*direct
        if not np.isfinite(total) or not 40*n<=total<=300*n:
            scenario['estimated_total_seconds']=None
            scenario['total_time_prediction_interval_seconds']=None
            scenario['warnings'].append('Estimativa acumulada inválida. Comparação indisponível.')
            continue
        components['integrated_bias_correction']=0.
        components['cumulative_direct_adjustment']=round(total-component_total,3)
        scenario['estimated_total_seconds']=round(total,3)
        scenario['cumulative_direct_result']={'direct_weight':weight,'direct_estimate_seconds':direct,
            'method':method,'selected_on':'2024_first_half'}
        band=resolve_pit_band(metadata.get('cumulative_bands',{}),n,state['Compound'],scenario['compound'],state['Rainfall'])
        margin=band.get('margin_s')
        scenario['total_time_interval_type']=band['type']
        scenario['total_time_prediction_interval_seconds']=[round(total-margin,3),round(total+margin,3)] if margin is not None else None
        scenario['warnings'].append('Método acumulado por família escolhido em 2024: '+method+'. Banda do total não é intervalo da vantagem sobre continuar.')
    return json_clean(response)


def _validated_live_request(request):
    """Filtra histórico cruzando stint, sem consultar nenhuma volta futura."""
    if not isinstance(request, dict):
        raise ValueError("request deve ser JSON objeto")
    x = dict(request)
    hist = x.get("recent_laps", [])
    if not isinstance(hist, list):
        raise ValueError("recent_laps deve ser lista")
    current_stint = x.get("stint")
    start = x.get("current_stint_start_lap")
    note = []
    verified = False
    if start is not None:
        start = int(finite(start, "current_stint_start_lap", 1, 150))
        if start > int(finite(x.get("current_lap"), "current_lap", 0, 150)):
            raise ValueError("current_stint_start_lap > current_lap")
        verified = True
    seen_tags = [r.get("stint") for r in hist if isinstance(r, dict) and r.get("stint") is not None]
    if seen_tags:
        if current_stint is None:
            raise ValueError("Informe stint quando recent_laps[] inclui stint")
        if any((not isinstance(r, dict) or r.get("stint") is None for r in hist)):
            raise ValueError("Use stint em TODAS as recent_laps[] ou não use tags")
        hist = [
            r
            for r in hist
            if int(finite(r["stint"], "recent_laps[].stint", 1, 30)) == int(current_stint)
        ]
        verified = True
    if start is not None:
        hist = [r for r in hist if int(finite(r.get("lap"), "recent_laps[].lap", 1, 150)) >= start]
    if not verified and hist:
        note.append(
            "Histórico sem identificação de stint; envie current_stint_start_lap ou stint em cada volta."
        )
    x["recent_laps"] = hist
    return (x, verified, note)


def _advance_validated(session, observation, bundle):
    """Recebe uma volta concluída, sem misturar stints nem aprender com pit-out/SC.
    Voltas de transição são armazenadas no log de observações, mas não como âncoras
    de ritmo limpo. Aceita históricos sem tags quando houver início
    do stint explicitamente informado.
    """
    if not isinstance(session, dict) or not isinstance(observation, dict):
        raise ValueError("session e observation precisam ser objetos JSON")
    x = dict(session)
    lap = int(finite(observation.get("lap"), "observation.lap", 1, 150))
    old_lap = int(finite(x.get("current_lap"), "current_lap", 0, 150))
    if lap != old_lap + 1:
        raise ValueError("As observações devem chegar em ordem, uma volta por vez")
    old_stint = int(finite(x.get("stint"), "stint", 1, 30))
    new_stint = int(finite(observation.get("stint", old_stint), "observation.stint", 1, 30))
    if new_stint not in (old_stint, old_stint + 1):
        raise ValueError("Transição de stint inválida")
    old_comp = str(x.get("compound", "")).upper()
    comp = str(observation.get("compound", old_comp)).upper()
    if comp not in VALID_COMPOUNDS:
        raise ValueError("Composto inválido")
    if comp != old_comp and new_stint == old_stint:
        raise ValueError("Troca de composto exige avanço de stint")
    new_stint_started = new_stint != old_stint
    transition = bool(observation.get("pit_in", False) or observation.get("pit_out", False))
    track_status = str(observation.get("track_status", "1")).strip()
    clean = (
        lap >= 2
        and bool(observation.get("is_clean_lap", True))
        and (not transition)
        and (track_status == "1")
        and bool(observation.get("is_accurate", True))
        and (not bool(observation.get("deleted", False)))
    )
    x["current_lap"] = lap
    x["stint"] = new_stint
    x["compound"] = comp
    x["tyre_life"] = float(
        finite(
            observation.get("tyre_life", 1 if new_stint_started else float(x.get("tyre_life", 0)) + 1),
            "observation.tyre_life",
            0,
            100,
        )
    )
    if new_stint_started:
        x["current_stint_start_lap"] = lap
        x["fresh_tyre"] = bool(observation.get("fresh_tyre", True))
    previous_rain = rainfall_state((x.get("weather") or {}).get("rainfall"))
    x["weather"] = observation.get("weather") or {}
    if previous_rain != rainfall_state(x["weather"].get("rainfall")):
        x.pop("_next_expected", None)
    x["telemetry"] = observation.get("telemetry", {}) if clean else {}
    if "position" in observation:
        x["position"] = observation["position"]
    past = []
    if not new_stint_started:
        start = x.get("current_stint_start_lap")
        for old in x.get("recent_laps", []):
            if not isinstance(old, dict):
                continue
            prev_stint = old.get("stint")
            n = old.get("lap")
            if n is None:
                continue
            if prev_stint is not None and int(prev_stint) != new_stint:
                continue
            if prev_stint is None and start is None:
                continue
            if start is not None and int(n) < int(start):
                continue
            if bool(old.get("pit_in", False) or old.get("pit_out", False)):
                continue
            past.append({**old, "stint": new_stint})
    if clean:
        observed_lap = float(
            finite(observation.get("lap_time_seconds"), "observation.lap_time_seconds", 45, 300)
        )
        sectors = observation.get("sectors_seconds")
        if sectors is not None and (not isinstance(sectors, list) or len(sectors) != 3):
            raise ValueError("Três setores devem ser informados ou omitidos")
        past.append(
            {
                "lap": lap,
                "stint": new_stint,
                "lap_time_seconds": observed_lap,
                "sectors_seconds": sectors,
            }
        )
    x["recent_laps"] = sorted(past, key=lambda a: int(a["lap"]))[-5:]
    x.setdefault("observation_log", [])
    x["observation_log"] = (
        x["observation_log"]
        + [
            {
                "lap": lap,
                "stint": new_stint,
                "clean_for_training": bool(clean),
                "pit_in": bool(observation.get("pit_in", False)),
                "pit_out": bool(observation.get("pit_out", False)),
                "track_status": track_status,
            }
        ]
    )[-50:]
    prior = x.pop("_next_expected", None)
    if (
        clean
        and isinstance(prior, dict)
        and (int(prior.get("lap", -1)) == lap)
        and (not new_stint_started)
    ):
        x["previous_forecast"] = prior
    else:
        x["previous_forecast"] = None
    if x.get("total_laps") and lap >= int(x["total_laps"]):
        x["_next_expected"] = None
        return x, predict_live({k: v for k, v in x.items() if k in REQUEST_KEYS}, bundle)
    result = predict_live({k: v for k, v in x.items() if k in REQUEST_KEYS}, bundle)
    if not clean:
        result.setdefault("warnings", []).append(
            "Última volta não elegível como referência de ritmo limpo."
        )
    forecast = result.get("forecast", {}).get("laps", [])
    x["_next_expected"] = (
        {"lap": forecast[0]["lap"], "lap_time_seconds": forecast[0]["lap_time_seconds"]}
        if forecast and forecast[0].get("lap_time_seconds") is not None
        else None
    )
    return (x, json_clean(result))


REQUEST_KEYS = {
    "circuit",
    "compound",
    "year",
    "current_lap",
    "total_laps",
    "tyre_life",
    "stint",
    "current_stint_start_lap",
    "position",
    "fresh_tyre",
    "driver",
    "driver_id",
    "team",
    "weather",
    "telemetry",
    "recent_laps",
    "available_compounds",
    "horizon",
    "pit_window_laps",
    "pit_loss_seconds",
    "previous_forecast",
}
WEATHER_KEYS = {"track_temp_c", "air_temp_c", "humidity_percent", "rainfall", "wind_speed_mps"}
OBS_KEYS = {
    "lap",
    "stint",
    "compound",
    "tyre_life",
    "fresh_tyre",
    "position",
    "weather",
    "telemetry",
    "lap_time_seconds",
    "sectors_seconds",
    "pit_in",
    "pit_out",
    "track_status",
    "is_clean_lap",
    "is_accurate",
    "deleted",
}
COMPONENT_KEYS = (
    "continuity",
    "before_pit",
    "clean_in_reference",
    "entry_excess",
    "clean_new_out_reference",
    "exit_excess",
    "joint_correction",
    "user_extra_override",
    "post_pit_clean",
    "integrated_bias_correction",
    "cumulative_direct_adjustment",
)


def object_keys(value, keys, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} deve ser um objeto")
    unknown = set(value) - set(keys)
    if unknown:
        raise ValueError(f"{field}: campos desconhecidos {sorted(unknown)}")


def number(value, field, low=None, high=None, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{field} deve ser numérico")
    v = finite(value, field, low, high)
    if integer and v != int(v):
        raise ValueError(f"{field} deve ser inteiro")
    return int(v) if integer else v


def validate_weather_telemetry(x):
    if x.get("weather") is not None:
        w = x["weather"]
        object_keys(w, WEATHER_KEYS, "weather")
        for key, v in w.items():
            if v is None:
                continue
            if key == "rainfall":
                if not isinstance(v, bool):
                    raise ValueError("rainfall deve ser booleano")
            else:
                number(
                    v,
                    key,
                    0 if key in {"humidity_percent", "wind_speed_mps"} else None,
                    100 if key == "humidity_percent" else None,
                )
    if x.get("telemetry") is not None:
        tm = x["telemetry"]
        object_keys(tm, TELCOLS, "telemetry")
        for key, v in tm.items():
            if v is not None:
                number(
                    v,
                    key,
                    0,
                    1 if key.endswith("_ratio") else 100 if key == "tel_throttle_mean" else None,
                )


def validate_lap_values(rec):
    if rec.get("lap_time_seconds") is not None:
        number(rec["lap_time_seconds"], "lap_time_seconds", 45, 300)
    if rec.get("sectors_seconds") is not None:
        sizes = rec["sectors_seconds"]
        if not isinstance(sizes, list) or len(sizes) != 3:
            raise ValueError("sectors_seconds deve conter S1, S2 e S3")
        for v in sizes:
            number(v, "setor", 0, 300)


def normalize(request: dict, meta: dict) -> dict:
    object_keys(request, REQUEST_KEYS, "request")
    x = dict(request)
    for key in ("circuit", "compound"):
        if not isinstance(x.get(key), str) or not x[key].strip():
            raise ValueError(f"{key} é obrigatório")
    for key in ("driver", "driver_id", "team"):
        if x.get(key) is not None and not isinstance(x[key], str):
            raise ValueError(f"{key} deve ser texto")
    circuits = {str(v).casefold(): v for v in meta["circuits"]}
    circuit = canonical(x["circuit"]).casefold()
    if circuit not in circuits:
        raise ValueError("Circuito sem suporte no treino")
    x["circuit"] = circuits[circuit]
    x["compound"] = x["compound"].strip().upper()
    if x["compound"] not in VALID_COMPOUNDS:
        raise ValueError("Composto inválido")
    x["year"] = number(x.get("year", max(meta["years"])), "year", 2022, 2100, True)
    x["current_lap"] = number(x.get("current_lap", 0), "current_lap", 0, 120, True)
    x["stint"] = number(x.get("stint", 1), "stint", 1, 30, True)
    for key, low, high in [
        ("horizon", 1, 20),
        ("pit_window_laps", 0, 20),
        ("position", 1, 30),
        ("total_laps", max(1, x["current_lap"]), 150),
        ("current_stint_start_lap", 1, x["current_lap"]),
    ]:
        if x.get(key) is not None:
            x[key] = number(x[key], key, low, high, True)
    x["horizon"] = x.get("horizon") or 10
    if x.get("pit_window_laps") is None:
        x["pit_window_laps"] = 3
    x["tyre_life"] = number(
        x.get("tyre_life", 0) if x["current_lap"] == 0 else x.get("tyre_life"), "tyre_life", 0, 90
    )
    if x.get("fresh_tyre") is not None and not isinstance(x["fresh_tyre"], bool):
        raise ValueError("fresh_tyre deve ser booleano")
    if x.get("pit_loss_seconds") is not None:
        number(x["pit_loss_seconds"], "pit_loss_seconds", 0, 160)
    validate_weather_telemetry(x)
    choices = x.get("available_compounds", [])
    if not isinstance(choices, list) or any(
        not isinstance(v, str) or v.strip().upper() not in VALID_COMPOUNDS for v in choices
    ):
        raise ValueError("available_compounds deve ser lista de compostos conhecidos")
    x["available_compounds"] = list(dict.fromkeys(v.strip().upper() for v in choices))
    hist = x.get("recent_laps", [])
    if not isinstance(hist, list):
        raise ValueError("recent_laps deve ser lista")
    cleaned = []
    seen = set()
    for rec in hist:
        object_keys(
            rec, {"lap", "stint", "lap_time_seconds", "sectors_seconds", "telemetry"}, "recent_laps[]"
        )
        lap = number(rec.get("lap"), "recent_laps[].lap", 1, x["current_lap"], True)
        if lap in seen:
            raise ValueError("Volta duplicada em recent_laps")
        seen.add(lap)
        number(rec.get("lap_time_seconds"), "lap_time_seconds", 45, 300)
        if rec.get("stint") is not None:
            number(rec["stint"], "recent_laps[].stint", 1, 30, True)
        validate_lap_values(rec)
        validate_weather_telemetry(rec)
        cleaned.append(dict(rec))
    if (
        cleaned
        and x.get("current_stint_start_lap") is None
        and not all(r.get("stint") is not None for r in cleaned)
    ):
        raise ValueError("Informe o início do stint ou identifique o stint em cada volta do histórico.")
    x["recent_laps"] = [r for r in cleaned if r["lap"] >= 2]
    p = x.get("previous_forecast")
    if p is not None:
        object_keys(p, {"lap", "lap_time_seconds"}, "previous_forecast")
        number(p.get("lap"), "previous_forecast.lap", 1, 150, True)
        number(p.get("lap_time_seconds"), "previous_forecast.lap_time_seconds", 0)
    if x.get("team") is None:
        x.pop("team", None)
    return x


def predict_live(request: dict, bundle: dict) -> dict:
    """Calcula a previsão ao fim da volta e devolve um objeto serializável em JSON estrito."""
    meta = bundle["metadata"]
    x = normalize(request, meta)
    x, verified, notes = _validated_live_request(x)
    driver = x.get("driver_id") or meta["driver_lookup"].get(
        str(x.get("driver", "")).upper(), "UNKNOWN"
    )
    ctx = {
        "circuit": x["circuit"],
        "year": x["year"],
        "current_lap": x["current_lap"],
        "stint": x["stint"],
        "compound": x["compound"],
        "tyre_life": x["tyre_life"],
    }
    response = {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "context": ctx,
        "forecast": {
            "laps": [],
            "fuel_gain_proxy_s_per_lap": meta["fuel_proxy"]["by_circuit"].get(
                x["circuit"], meta["fuel_proxy"]["global_gain_s_per_lap"]
            ),
        },
        "strategy": {
            "status": "exploratory_only",
            "preferred_scenario": None,
            "comparison_horizon_laps": 0,
            "covers_full_remaining_race": False,
            "scenarios": [],
        },
        "anomaly": None,
        "degradation": {"status": "unavailable", "historical_reference": None,
            "recent_observation": None, "forecast_trend": None,
            "physical_wear_measured": False, "added_to_lap_time_prediction": False},
        "quality": {
            "history_laps_used": 0,
            "history_stint_verified": bool(verified),
            "telemetry_fields_available": 0,
            "current_age_in_support": None,
        },
        "training_years": meta["years"],
        "model_scope": "general_without_driver_or_team_identity",
        "identity_used_by_model": False,
        "warnings": list(notes),
    }
    if x["current_lap"] == 0 or x.get("total_laps") == x["current_lap"]:
        response["status"] = "pre_race" if x["current_lap"] == 0 else "race_finished"
        response["strategy"]["status"] = "unavailable"
        return json_clean(response)
    state = live_state(x, meta)
    pit_reason = pit_support_reason(state['Compound'],state['Rainfall'])
    forecast_request = dict(x)
    compound_options = x.get('available_compounds',[])
    forecast_request['available_compounds'] = compound_options if pit_reason=='eligible' else []
    if pit_reason=='eligible' and not compound_options:
        pit_reason='no_available_compounds'
    raw = _forecast_scenarios(forecast_request, bundle)
    raw = _apply_stop_calibration(x, bundle, raw)
    raw = _apply_direct_estimate(x, bundle, raw)
    agecap = meta["age_caps"].get(f"{x['circuit']}|{x['compound']}")
    q = response["quality"]
    q.update(
        history_laps_used=state["history_count"],
        telemetry_fields_available=sum(np.isfinite(state[c]) for c in TELCOLS),
        current_age_in_support=None if agecap is None else x["tyre_life"] <= agecap,
    )
    if not state["history_count"]:
        response["status"] = "insufficient_history"
    for row in raw["forecast"]["laps"]:
        h = row["horizon"]
        value = row["lap_time_seconds"]
        adj = None
        if value is not None:
            adj = round(
                value
                + state["fuel_proxy_gain_s_per_lap"] * (row["lap"] - 1)
                - state["pace_anchor_adjusted"],
                3,
            )
        response["forecast"]["laps"].append(
            {
                **{
                    k: row[k]
                    for k in (
                        "lap",
                        "horizon",
                        "compound",
                        "tyre_life",
                        "lap_time_seconds",
                        "sectors_seconds",
                        "sectors_method",
                        "sectors_reconciled",
                        "prediction_interval_seconds",
                        "age_extrapolation",
                        "model_branch",
                    )
                },
                "method": {
                    "continuity": "model",
                    "persistence_selected_on_2024": "persistence",
                    "unavailable": "unavailable",
                }[row["method"]],
                "evaluated_horizon": h in HORIZONS,
                "adjusted_pace_delta_seconds": adj,
            }
        )
    response['quality']['context_support'] = general_context_support(x, meta)
    unseen = [key for key, value in response['quality']['context_support'].items() if not value]
    if unseen:
        response['warnings'].append('Contexto sem histórico de treino: ' + ', '.join(unseen) + '.')
    if any(r.get('sectors_method') == 'persistence' for r in response['forecast']['laps']):
        response['warnings'].append('Setores por persistência escolhida em 2024. A soma não é forçada ao tempo de volta previsto.')
    raw_strategy = raw["strategy"]
    st = response["strategy"]
    for k in ("comparison_horizon_laps", "covers_full_remaining_race"):
        st[k] = raw_strategy[k]
    if not state["history_count"]:
        st["status"] = "unavailable"
    stay = next(
        (s["estimated_total_seconds"] for s in raw_strategy["scenarios"] if s["id"] == "stay"), None
    )
    for s in raw_strategy["scenarios"]:
        total = s.get("estimated_total_seconds")
        parts = s.get("time_components_seconds", {})
        direct = s.get("cumulative_direct_result") or {}
        st["scenarios"].append(
            {
                **{k: s[k] for k in ("id", "compound", "pit_after_laps")},
                "estimated_total_seconds": total,
                "delta_vs_stay_seconds": (
                    round(total - stay, 3) if total is not None and stay is not None else None
                ),
                "pit_transition_penalty_seconds": s.get("pit_transition_penalty_seconds"),
                "penalty_method": s.get("pit_transition_penalty_method"),
                "total_time_interval_type":s.get("total_time_interval_type","unavailable"),
                "total_time_prediction_interval_seconds": s.get(
                    "total_time_prediction_interval_seconds"
                ),
                "time_components_seconds": {k: parts.get(k) for k in COMPONENT_KEYS},
                "cumulative_method": direct.get('method', 'component_sum_unselected'),
                "direct_weight": direct.get("direct_weight", 0.0),
                "direct_estimate_seconds": direct.get("direct_estimate_seconds"),
                "warnings": s.get("warnings", []),
            }
        )
    st['applicability'] = pit_reason if state['history_count'] else 'insufficient_history'
    if pit_reason!='eligible':
        st.update(status='unavailable',scenarios=[],preferred_scenario=None)
        response['warnings'].append('Comparação de pit fora do escopo: '+pit_reason+'.')
    annotate_pit_context(response,state,meta)
    calibration = meta.get("anomaly_calibration", {})
    anomaly = raw.get("anomaly")
    if anomaly and calibration.get("enabled"):
        err = anomaly["residual_seconds"]
        threshold = calibration["threshold_seconds"]
        response["anomaly"] = {
            "residual_seconds": err,
            "threshold_seconds": round(threshold, 4),
            "is_large_deviation": abs(err) > threshold,
            "direction": ("slower" if err > 0 else "faster" if err < 0 else "equal"),
        }
    response["warnings"].extend(raw.get("warnings", []))
    if state["history_count"] < 3:
        response["warnings"].append(
            "Menos de três voltas limpas consecutivas para estimar a tendência recente."
        )
    if any(not row["evaluated_horizon"] for row in response["forecast"]["laps"]):
        response["warnings"].append("Há horizontes intermediários sem avaliação individual.")
    response["degradation"] = degradation_response(x, state, response, bundle)
    response["comparison_year"] = meta.get("comparison_year", 2025)
    response["strategy"]["estimated_ranking"] = rank_estimates(response)
    response["warnings"] = list(dict.fromkeys(response["warnings"]))
    return json_clean(response)


def advance_session(session: dict, observation: dict, bundle: dict) -> tuple[dict, dict]:
    """Recebe uma única volta concluída e retorna estado persistível e resposta pública."""
    if not isinstance(session, dict):
        raise ValueError("session deve ser objeto")
    internal = {"_next_expected", "observation_log"}
    x = normalize({k: v for k, v in session.items() if k not in internal}, bundle["metadata"])
    for key in internal:
        if key in session:
            x[key] = session[key]
    object_keys(observation, OBS_KEYS, "observation")
    o = dict(observation)
    number(o.get("lap"), "observation.lap", 1, 120, True)
    if x.get("total_laps") is not None and o["lap"] > x["total_laps"]:
        raise ValueError("Corrida encerrada")
    for key in ("pit_in", "pit_out", "is_clean_lap", "is_accurate", "fresh_tyre", "deleted"):
        if key in o and not isinstance(o[key], bool):
            raise ValueError(f"{key} deve ser booleano")
    for key, low, high in [("stint", 1, 30), ("position", 1, 30)]:
        if key in o:
            number(o[key], key, low, high, True)
    if "tyre_life" in o:
        number(o["tyre_life"], "tyre_life", 0, 90)
    if "track_status" in o and not isinstance(o["track_status"], str):
        raise ValueError("track_status deve ser texto")
    validate_lap_values(o)
    validate_weather_telemetry(o)
    if "compound" in o and (
        not isinstance(o["compound"], str)
        or o["compound"].upper() not in bundle["metadata"]["compounds"]
    ):
        raise ValueError("Composto sem suporte no treino")
    return _advance_validated(x, o, bundle)

def assert_selection_period(frame: pd.DataFrame) -> None:
    if frame.empty or not (frame.Year.eq(2024) & frame.RoundNumber.lt(13)).all():
        raise ValueError('Seleção permitida somente nas rodadas 1–12 de 2024.')

def identity_token(value) -> str | None:
    """Ausências reais e textuais não identificam um piloto ou uma equipe."""
    if pd.isna(value):
        return None
    value = ' '.join(str(value).split())
    return None if value.casefold() in {'', 'unknown', 'nan', 'none', 'null', '<na>', 'nat'} else value

def resolve_driver_identity(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recupera IDs ausentes por ano+número+sigla em GPs estritamente anteriores.

    Somente IDs originais, únicos e confirmados alimentam o histórico. Não usa
    a equipe como identidade, nem mapas futuros, nem preenche de trás para frente.
    Conflitos permanecem UNKNOWN, com os valores originais preservados.
    """
    required = KEY + ['Driver', 'DriverId']
    if set(required) - set(raw):
        raise ValueError('Colunas ausentes para resolver a identidade: ' + str(sorted(set(required)-set(raw))))
    if raw[KEY].isna().any().any():
        raise ValueError('Ano, rodada e número do participante são obrigatórios.')
    d = raw.copy()
    if 'DriverIdOriginal' not in d:
        d['DriverIdOriginal'] = d.DriverId
    meta = d[KEY + ['Driver', 'DriverIdOriginal']].drop_duplicates().copy()
    history, records = {}, []
    for (year, rnd), event in meta.groupby(KEY[:2], sort=True, observed=True):
        event_records = []
        for number, participant in event.groupby('DriverNumber', sort=True, observed=True):
            ids = {identity_token(v) for v in participant.DriverIdOriginal}
            codes = {identity_token(v) for v in participant.Driver}
            code = next(iter(codes)) if len(codes)==1 and None not in codes else None
            code = code.upper() if code else None
            key = (year, str(number), code)
            known = history.get(key, {}) if code else {}
            driver, status, source_round = None, 'unresolved_missing', None
            if len(ids)==1 and None not in ids:
                driver, status = next(iter(ids)), 'source'
            elif ids != {None}:
                status = 'unresolved_conflict'
            elif len(known)==1:
                driver, source_round = next(iter(known.items()))
                status = 'historical_match'
            elif len(known)>1:
                status = 'unresolved_ambiguous_history'
            event_records.append({'Year':year, 'RoundNumber':rnd, 'DriverNumber':number,
                'Driver':code, 'DriverId':driver or 'UNKNOWN', 'identity_status':status,
                'identity_source_round':source_round,
                'original_driver_ids':json.dumps(sorted(str(v) for v in participant.DriverIdOriginal.unique()), ensure_ascii=False)})
        counts = pd.Series([r['DriverId'] for r in event_records]).value_counts()
        for row in event_records:
            driver = row['DriverId']
            if driver != 'UNKNOWN' and counts[driver]>1:
                row.update(DriverId='UNKNOWN', identity_status='unresolved_collision', identity_source_round=None)
        # Atualizações só depois de resolver todos os participantes do GP.
        for row in event_records:
            if row['identity_status']=='source' and row['Driver']:
                key = (year, str(row['DriverNumber']), row['Driver'])
                history.setdefault(key, {})[row['DriverId']] = rnd
        records.extend(event_records)
    audit = pd.DataFrame(records, columns=KEY + ['Driver','DriverId','identity_status','identity_source_round','original_driver_ids'])
    audit['identity_source_round'] = pd.array(audit.identity_source_round, dtype='Int64')
    lookup = audit.set_index(KEY)
    idx = pd.MultiIndex.from_frame(d[KEY])
    d['DriverId'] = pd.array(lookup.DriverId.reindex(idx).to_numpy(), dtype='string')
    d['identity_status'] = pd.array(lookup.identity_status.reindex(idx).to_numpy(), dtype='string')
    assert len(d)==len(raw) and not audit.duplicated(KEY).any()
    return d, audit

def driver_team_timeline(raw: pd.DataFrame) -> pd.DataFrame:
    """Uma participação por KEY; ambiguidades não são transferências confirmadas."""
    if raw[KEY].isna().any().any():
        raise ValueError('Chave do participante incompleta na auditoria de equipes.')
    records = []
    for key, g in raw[KEY + ['DriverId','Team']].drop_duplicates().groupby(KEY, sort=True, observed=True):
        ids = {identity_token(v) for v in g.DriverId}
        teams = {identity_token(v) for v in g.Team}
        driver = next(iter(ids)) if len(ids)==1 and None not in ids else None
        team = next(iter(teams)) if len(teams)==1 and None not in teams else None
        records.append({**dict(zip(KEY,key)), 'DriverId':driver, 'Team':team, 'TeamEntity':team_entity(team,key[0]),
            'audit_status':'confirmed' if driver and team else 'unresolved_identity' if not driver else 'unresolved_team',
            'team_values':json.dumps(sorted(str(v) for v in g.Team.unique()),ensure_ascii=False)})
    d = pd.DataFrame(records, columns=KEY + ['DriverId','Team','TeamEntity','audit_status','team_values'])
    collision = d.DriverId.notna() & d.duplicated(KEY[:2]+['DriverId'],keep=False)
    d.loc[collision,'audit_status'] = 'unresolved_identity_collision'
    driver_state, pair_counts, additions = {}, {}, []
    for _, event in d.groupby(KEY[:2], sort=True, observed=True):
        unresolved_event = event.audit_status.ne('confirmed').any()
        for r in event.itertuples(index=False):
            past = driver_state.get(r.DriverId)
            record = {'previous_team':past['team_name'] if past else None, 'team_changed':False, 'team_name_changed':False,
                'prior_starts_with_team':None, 'starts_since_assignment':None,
                'transfer_cohort':r.audit_status}
            if r.audit_status == 'confirmed':
                gap = past is not None and past['gap']
                changed = past is not None and not gap and past['team']!=r.TeamEntity
                starts = 0 if past is None or changed or gap else past['starts']+1
                transferring = changed or bool(past and not gap and past['transfer'])
                cohort = 'first_observed' if past is None else 'after_unresolved_event' if gap else 'after_transfer_first3' if transferring and starts<3 else 'established'
                pair = (r.DriverId,r.TeamEntity)
                record.update(team_changed=changed, team_name_changed=bool(past and not gap and not changed and past['team_name']!=r.Team), prior_starts_with_team=pair_counts.get(pair,0),
                    starts_since_assignment=starts, transfer_cohort=cohort)
                driver_state[r.DriverId] = {'team':r.TeamEntity,'team_name':r.Team,'starts':starts,'transfer':transferring,'gap':False}
                pair_counts[pair] = pair_counts.get(pair,0)+1
            additions.append(record)
        if unresolved_event:
            # Identidade desconhecida pode pertencer a qualquer histórico: reinício conservador.
            for state in driver_state.values():
                state['gap'] = True
    result = pd.concat([d.reset_index(drop=True),pd.DataFrame(additions)],axis=1)
    for c in ['prior_starts_with_team','starts_since_assignment']:
        result[c] = pd.array(result[c],dtype='Int64')
    result['team_changed'] = result.team_changed.astype(bool)
    return result

def transfer_validation(predictions: pd.DataFrame, timeline: pd.DataFrame) -> pd.DataFrame:
    merged = predictions.merge(timeline[KEY+['transfer_cohort']], on=KEY, how='left', validate='many_to_one')
    assert len(merged)==len(predictions), 'A auditoria alterou o número de previsões.'
    if merged.transfer_cohort.isna().any():
        raise ValueError('Predições sem correspondência na linha temporal de equipes.')
    rows = []
    for cohort, g in merged.groupby('transfer_cohort', observed=True):
        m, b = score(g.y_true,g.predicted), score(g.y_true,g.persist)
        ci = grouped_bootstrap(g)
        rows.append({'cohort':cohort, 'n':len(g), 'n_gps':ci['n_races'],
            'mae_s':m['mae_s'], 'rmse_s':m['rmse_s'], 'baseline_mae_s':b['mae_s'],
            'baseline_rmse_s':b['rmse_s'], 'ci95_low':ci['ci95'][0] if ci['n_races']>=2 else None,
            'ci95_high':ci['ci95'][1] if ci['n_races']>=2 else None, 'ci_supported':ci['n_races']>=2})
    return pd.DataFrame(rows)

def context_support(request: dict, metadata: dict) -> dict:
    driver = request.get('driver_id') or metadata['driver_lookup'].get(str(request.get('driver','')).upper(), 'UNKNOWN')
    team = str(request.get('team') or 'UNKNOWN').strip()
    year = int(request.get('year',max(metadata['years'])))
    return {'driver_seen':driver in metadata.get('known_drivers',[]),
        'team_seen':team in metadata.get('known_teams',[]),
        'driver_team_seen':[driver,team] in metadata.get('known_driver_teams',[]),
        'team_entity_seen':team_entity(team,year) in metadata.get('known_team_entities',[]),
        'car_season_seen':f'{year}|{team_entity(team,year) or "UNKNOWN"}' in metadata.get('known_car_seasons',[]),
        'season_seen':year in metadata['years'],
        'compound_seen':request.get('compound') in metadata['compounds']}

class ConstantSlopePredictor:
    def __init__(self, slope: float):
        self.slope = float(slope)
    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return frame.Horizon.to_numpy(float) * self.slope

def prior_models(prior, kinds: dict) -> dict:
    return {b:ConstantSlopePredictor(prior.global_slope_) if kinds[b]=='constant' else prior for b in GROUPS}

def select_trajectory_models(validation, base, prior, gates):
    """Seleção conjunta de erro de ritmo e tendência, sempre em 2024 H1."""
    assert_selection_period(validation)
    candidates = {'historical':prior, 'constant':ConstantSlopePredictor(prior.global_slope_)}
    rows, weights, kinds = [], {}, {}
    for b, horizons in GROUPS.items():
        f=validation.loc[validation.Horizon.isin(horizons)].copy()
        base_pred=infer_pairs(f,base,gates)
        bs=trajectory_slope_pairs(base_pred)
        if bs.empty:
            weights[b],kinds[b]=0.0,'historical'
            continue
        bm=score(base_pred.y_true,base_pred.predicted)
        slope_base=score(bs.true_slope_s_per_lap,bs.model_slope_s_per_lap)
        slope_flat=score(bs.true_slope_s_per_lap,np.zeros(len(bs)))
        slope_constant=score(bs.true_slope_s_per_lap,np.full(len(bs),prior.global_slope_))
        best=None
        for kind, candidate in candidates.items():
            for alpha in (0.0,0.25,0.5,0.75,1.0):
                models=blend_continuity(base,{b:candidate},{b:alpha})
                p=infer_pairs(f,models,gates)
                slopes=trajectory_slope_pairs(p)
                sm=score(slopes.true_slope_s_per_lap,slopes.model_slope_s_per_lap)
                m=score(p.y_true,p.predicted)
                gp=_mae_per_event(p,p.predicted,p.y_true)
                gb=_mae_per_event(base_pred,base_pred.predicted,base_pred.y_true)
                ok=(alpha>0 and len(gp)>=4 and m['mae_s']<=bm['mae_s'] and m['rmse_s']<=bm['rmse_s']+0.025
                    and sm['mae_s']<slope_base['mae_s']-0.001 and sm['rmse_s']<=slope_base['rmse_s']
                    and int((gp<gb).sum())>=np.ceil(len(gp)/2))
                row={'branch':b,'kind':kind,'alpha':alpha,'mae_s':m['mae_s'],'rmse_s':m['rmse_s'],
                    'slope_mae_s_per_lap':sm['mae_s'],'slope_rmse_s_per_lap':sm['rmse_s'],
                    'flat_slope_mae':slope_flat['mae_s'],'constant_slope_mae':slope_constant['mae_s'],
                    'n_gps':len(gp),'accepted':bool(ok)}
                rows.append(row)
                if ok and (best is None or (sm['mae_s'],m['mae_s'])<(best['slope_mae_s_per_lap'],best['mae_s'])):
                    best=row
        kinds[b]=best['kind'] if best else 'historical'
        weights[b]=best['alpha'] if best else 0.0
    return weights,kinds,pd.DataFrame(rows)

def sector_candidates(frame, predicted, models):
    persist=np.column_stack([frame[f'sector{j}_anchor'].to_numpy(float) for j in (1,2,3)])
    raw=np.column_stack([models[j].predict(frame) for j in (1,2,3)])
    output={'persistence':persist}
    for label, values in [('model_reconciled',raw),('persistence_reconciled',persist)]:
        good=np.isfinite(values).all(axis=1)&(values>0).all(axis=1)&np.isfinite(predicted)
        scaled=np.full(values.shape,np.nan)
        scaled[good]=values[good]*np.asarray(predicted)[good,None]/values[good].sum(axis=1,keepdims=True)
        output[label]=scaled
    return output

def select_sector_policy(validation, lap_predictions, models):
    assert_selection_period(validation)
    candidates=sector_candidates(validation,lap_predictions,models)
    truth=np.column_stack([validation[f'y_sector{j}'] for j in (1,2,3)])
    choices,rows={},[]
    for h in sorted(validation.Horizon.unique()):
        mask=validation.Horizon.eq(h).to_numpy()
        # A comparação usa exatamente as mesmas linhas nos três candidatos.
        mask &= np.isfinite(truth).all(axis=1)
        for v in candidates.values():mask &= np.isfinite(v).all(axis=1)
        y=truth[mask];f=validation.loc[mask]
        if not len(y):
            choices[int(h)]='persistence';continue
        baseline=candidates['persistence'][mask]
        ref=score(y.ravel(),baseline.ravel())
        ref_sector=[score(y[:,j],baseline[:,j]) for j in range(3)]
        best='persistence';best_mae=ref['mae_s']
        for label,values in candidates.items():
            z=values[mask];m=score(y.ravel(),z.ravel())
            per=[score(y[:,j],z[:,j]) for j in range(3)]
            gp=_mae_per_event(f,np.abs(z-y).mean(axis=1),np.zeros(len(y)))
            bp=_mae_per_event(f,np.abs(baseline-y).mean(axis=1),np.zeros(len(y)))
            ok=(len(gp)>=4 and m['mae_s']<ref['mae_s']-0.005 and m['rmse_s']<=ref['rmse_s']
                and all(per[j]['mae_s']<=ref_sector[j]['mae_s'] for j in range(3))
                and int((gp<bp).sum())>=np.ceil(len(gp)/2))
            rows.append({'horizon':int(h),'method':label,'n':len(y),'n_gps':len(gp),**m,'accepted':bool(ok or label=='persistence')})
            if ok and m['mae_s']<best_mae:best,best_mae=label,m['mae_s']
        choices[int(h)]=best
    return choices,pd.DataFrame(rows)

def selected_sector_values(frame, predicted, models, choices):
    candidates=sector_candidates(frame,predicted,models)
    selected=np.full((len(frame),3),np.nan)
    methods=[]
    for i,h in enumerate(frame.Horizon):
        mode=choices.get(int(h),choices.get(str(int(h)),'persistence'))
        selected[i]=candidates[mode][i];methods.append(mode)
    return selected,methods

def selected_sector_scores(frame, predicted, models, choices):
    selected,_=selected_sector_values(frame,predicted,models,choices)
    return pd.DataFrame([{'sector':j,'method':method,**score(frame[f'y_sector{j}'],values)}
        for j in (1,2,3) for method,values in [('selected',selected[:,j-1]),('persistence',frame[f'sector{j}_anchor'])]])

def statistical_pit_total(state, compound, horizon, bundle):
    start=int(state['LapNumber']);h=int(horizon)
    baseline=bundle['pit_model'].baseline
    row=pit_transition_row(state,compound,0)
    parts=bundle['pit_transition_joint'].predict_details(row)
    penalty=float(parts['component_baseline_s'][0])
    in_ref=float(state['pace_anchor_adjusted'])-float(state['fuel_proxy_gain_s_per_lap'])*start
    out=predicted_clean_out_reference(baseline,state,start+2,compound)
    rest=sum(float(baseline.predict(postpit_row_from_source(state,start+s,compound,s-1,s))[0]) for s in range(3,h+1))
    return float(in_ref+out+penalty+rest)

def team_entity(team, year: int) -> str | None:
    """Identidade organizacional; não implica o mesmo carro entre temporadas.

    Nomes conhecidos em 2022–25, com início de validade explícito. Fontes F1:
    AlphaTauri/RB (24/01/2024), RB/Racing Bulls (19/02/2025),
    Alfa Romeo/Kick Sauber (15/12/2023). Sem dados de desempenho externos.
    """
    name = identity_token(team)
    if name is None:
        return None
    key = name.casefold()
    aliases = {
        'alphatauri': (2022, 2023, 'faenza'),
        'rb': (2024, 2024, 'faenza'),
        'racing bulls': (2025, 2100, 'faenza'),
        'alfa romeo': (2022, 2023, 'sauber'),
        'kick sauber': (2024, 2025, 'sauber'),
    }
    rule = aliases.get(key)
    if rule and rule[0] <= int(year) <= rule[1]:
        return rule[2]
    return key


def add_team_context(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
    pairs = d[['Year','Team']].drop_duplicates()
    lookup = {(int(r.Year), r.Team):team_entity(r.Team,r.Year) for r in pairs.itertuples()}
    d['TeamEntity'] = pd.array([lookup.get((int(y),t)) for y,t in zip(d.Year,d.Team)], dtype='string')
    d['CarSeason'] = d.Year.astype('Int64').astype('string') + '|' + d.TeamEntity.fillna('UNKNOWN')
    return d


def pit_support_reason(current_compound, rainfall, planned_compound=None) -> str:
    """Somente chuva observada bloqueia por clima; todos os compostos são aceitos.

    Desconhecido não é seco. Estado da pista e qualidade da volta são tratados
    pela atualização da sessão/replay. A regra não lê alvos nem condições futuras.
    """
    if rainfall_state(rainfall) == 'observed_rain':
        return 'rain_detected'
    if str(current_compound).strip().upper() not in VALID_COMPOUNDS:
        return 'compound_unknown'
    if planned_compound is not None and str(planned_compound).strip().upper() not in VALID_COMPOUNDS:
        return 'planned_compound_unknown'
    return 'eligible'


def restrict_pit_domain(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mantém auditoria de TODAS as linhas; treino/avaliação principal no domínio da API.

    Nenhum tempo futuro, erro de previsão ou circuito participa da regra.
    O composto planejado corresponde à intervenção condicionada na avaliação factual.
    """
    required = {'PreviousCompound','Compound','Rainfall'}
    if required-set(frame):
        raise ValueError('Campos de domínio ausentes: '+str(sorted(required-set(frame))))
    d = frame.copy()
    d['pit_domain_reason'] = [pit_support_reason(a,r,b) for a,b,r in
        zip(d.PreviousCompound,d.Compound,d.Rainfall)]
    d['pit_supported'] = d.pit_domain_reason.eq('eligible')
    d['rainfall_state'] = d.Rainfall.map(rainfall_state)
    columns = [c for c in ['Year','RoundNumber','Circuit','DriverNumber','LapNumber',
        'Horizon','PreviousCompound','Compound','Rainfall','rainfall_state','pit_supported','pit_domain_reason'] if c in d]
    return d.loc[d.pit_supported].copy(), d[columns].copy()


def assert_pit_domain(frame: pd.DataFrame) -> None:
    eligible, _ = restrict_pit_domain(frame)
    if len(eligible)!=len(frame):
        raise ValueError('O modelo de pit aceita compostos válidos sem chuva observada na decisão; ausência de chuva informada é permitida. Consulte a auditoria de domínio.')


def pit_domain_summary(audit: pd.DataFrame) -> pd.DataFrame:
    keys = [c for c in ['Year','Circuit','PreviousCompound','Compound','rainfall_state','pit_domain_reason'] if c in audit]
    return audit.groupby(keys,dropna=False,observed=True).size().rename('n_pairs').reset_index()


def compare_refit_iterations(selection: dict) -> dict:
    """Congela o número efetivamente selecionado; sem multiplicação posterior não avaliada."""
    return {branch:int(model.best_iterations) for branch,model in selection.items()}


def selected_pit_coverage(frame: pd.DataFrame, bands: dict) -> list[dict]:
    result = validate_integrated_coverage(frame,bands)
    for r in result:
        r['policy'] = 'selected_cumulative'
        r['scope'] = 'all_valid_compounds_no_observed_rain'
    return result


def freeze_development_protocol() -> dict:
    return {'training_years':[2022,2023,2024],'export_includes_2025':False,'historical_degradation_fit_cutoff':{'year':2024,'round':12},'selection':{'years':[2024],'rounds':[1,12]},
        'calibration':{'years':[2024],'rounds':[13,24]},
        'retrospective_evaluation':[2025],
        'development_note':'2025 foi consultado para diagnóstico e correção de escopo; não é teste intocado.',
        'prospective_evaluation':'Corridas ainda não consultadas, com pacote congelado antes da avaliação.',
        'scope_change':'Regra operacional: aceitar todos os compostos válidos e chuva desconhecida; bloquear somente chuva observada e pista/voltas inelegíveis.',
        'research_note':'Arquitetura revisada após diagnóstico retrospectivo de 2025. Escolhas numéricas usam 2024; hipóteses não são pré-registradas e exigem confirmação em corridas ainda não consultadas.',
        'pit_domain':'all_valid_compounds_and_rainfall_not_observed_true',
        'future_inputs_allowed':False,
        'causal_strategy_claim':False}


def selection_pace_report(validation, models, gates=None):
    assert_selection_period(validation)
    p=infer_pairs(validation,models,gates)
    rows=[]
    for compound,g in p.groupby('Compound',observed=True):
        ci=grouped_bootstrap(g)
        rows.append({'compound':str(compound),'n':len(g),'n_gps':ci['n_races'],
            **score(g.y_true,g.predicted),
            'baseline_mae_s':score(g.y_true,g.persist)['mae_s'],
            'mae_diff_ci_low':ci['ci95'][0], 'mae_diff_ci_high':ci['ci95'][1]})
    return pd.DataFrame(rows)


def assert_selection_training(frame: pd.DataFrame) -> None:
    if frame.empty or not frame.Year.isin([2022,2023]).all():
        raise ValueError('Treino da seleção deve usar somente 2022–2023.')


def assert_calibration_period(frame: pd.DataFrame) -> None:
    if not frame.empty and not (frame.Year.eq(2024)&frame.RoundNumber.ge(13)&frame.RoundNumber.le(24)).all():
        raise ValueError('Calibração permitida somente nas rodadas 13–24 de 2024.')


def rainfall_state(value) -> str:
    """Estado observado; ausência permanece desconhecida, nunca vira False."""
    if pd.isna(value):
        return 'unknown'
    if value not in (0, 1, False, True):
        raise ValueError('Rainfall deve ser booleano, 0/1 ou ausente.')
    return 'observed_rain' if bool(value) else 'observed_no_rain'

def pit_context_counts(frame: pd.DataFrame) -> list[dict]:
    """Contagens descritivas do treino; não são limiares escolhidos no teste."""
    if frame.empty:
        return []
    d = frame.copy()
    d['rainfall_state'] = d.Rainfall.map(rainfall_state)
    d['event_id'] = d.Year.astype(str) + '-' + d.RoundNumber.astype(str)
    return d.groupby(['PreviousCompound', 'Compound', 'rainfall_state'], observed=True).agg(
        n_pairs=('event_id', 'size'), n_gps=('event_id', 'nunique')
    ).reset_index().to_dict('records')

def pit_context_report(frame: pd.DataFrame, bands: dict) -> pd.DataFrame:
    """MAE/RMSE, IC por GP e cobertura da política publicada por contexto atual."""
    columns = ['grouping','group','n_pairs','n_gps','mae_s','rmse_s',
        'baseline_mae_s','baseline_rmse_s','ci95_low','ci95_high','coverage',
        'n_with_band','n_without_band','mean_interval_width_s','interpretation']
    if frame.empty:
        return pd.DataFrame(columns=columns)
    d = frame.copy()
    rain = d.get('anchor_rainfall', d.get('Rainfall', pd.Series(np.nan, index=d.index)))
    d['rainfall_state'] = rain.map(rainfall_state)
    wet = {'INTERMEDIATE', 'WET'}
    previous = d.PreviousCompound.isin(wet)
    planned = d.Compound.isin(wet)
    d['transition_family'] = np.select([previous & planned, previous, planned],
        ['wet_to_wet','wet_to_slick','slick_to_wet'], default='slick_to_slick')
    d['compound_transition'] = d.PreviousCompound.astype(str) + '->' + d.Compound.astype(str)
    d['context'] = d.transition_family + '|' + d.rainfall_state
    rows = []
    for key in ('rainfall_state','transition_family','compound_transition','context'):
        for label, g in d.groupby(key, observed=True):
            m = score(g.y_true, g.predicted)
            b = score(g.y_true, g.persist)
            ngps = len(g[['Year','RoundNumber']].drop_duplicates())
            ci = grouped_bootstrap(g)['ci95'] if ngps >= 2 else (np.nan,np.nan)
            margin = pit_band_margins(g,bands)
            mask = margin.notna() & np.isfinite(margin) & margin.ge(0)
            rows.append({'grouping':key,'group':str(label),'n_pairs':len(g),'n_gps':ngps,
                'mae_s':m['mae_s'],'rmse_s':m['rmse_s'],
                'baseline_mae_s':b['mae_s'],'baseline_rmse_s':b['rmse_s'],
                'ci95_low':ci[0],'ci95_high':ci[1],
                'n_with_band':int(mask.sum()),'n_without_band':int((~mask).sum()),
                'coverage':float((abs(g.predicted-g.y_true)[mask]<=margin[mask]).mean()) if mask.any() else np.nan,
                'mean_interval_width_s':float(2*margin[mask].mean()) if mask.any() else np.nan,
                'interpretation':'diagnostic_only_overlapping_horizons; no_causal_strategy_claim'})
    return pd.DataFrame(rows,columns=columns)

def annotate_pit_context(response: dict, state: dict, metadata: dict) -> None:
    """Acrescenta contexto e suporte observado sem bloquear por composto/ausência."""
    status = rainfall_state(state['Rainfall'])
    response['quality']['rainfall_state'] = status
    response['quality']['rainfall_known'] = status != 'unknown'
    response['quality']['pit_domain'] = 'all_valid_compounds_no_observed_rain'
    response['quality']['current_compound_seen_in_training'] = state['Compound'] in metadata['compounds']
    if status == 'unknown':
        response['warnings'].append('Chuva não informada: comparação permitida com condição meteorológica desconhecida; ausência não significa pista seca.')
    if state['Compound'] in {'INTERMEDIATE','WET'}:
        response['warnings'].append('Pneu intermediário/de chuva não bloqueia a comparação. O ritmo recente pode refletir também mudanças da pista, não apenas degradação de desempenho.')
    for scenario in response['strategy']['scenarios']:
        if scenario.get('pit_after_laps') is None:
            continue
        planned = scenario['compound']
        counts = [r for r in metadata.get('pit_context_support',[]) if
            r['PreviousCompound']==state['Compound'] and r['Compound']==planned and r['rainfall_state']==status]
        support = {'previous_compound':state['Compound'],'planned_compound':planned,'rainfall_state':status,
            'training_pairs':sum(int(r['n_pairs']) for r in counts),
            'training_gps':max((int(r['n_gps']) for r in counts),default=0),
            'assessment':'observed_training_context' if counts else 'context_not_observed_in_training'}
        family=transition_family(state['Compound'],planned)
        support['transition_family']=family
        policy=metadata.get('pit_choice',{}).get('by_family',{}).get(family,{})
        support['postpit_method']=policy.get('algorithm','unknown')
        support['selection_reason']=policy.get('reason','not_recorded')
        scenario['context_support'] = support
        band=resolve_pit_band(metadata.get('cumulative_bands',{}),response['strategy']['comparison_horizon_laps'],state['Compound'],planned,state['Rainfall'])
        if scenario['pit_after_laps']!=0 or np.isfinite(state['pit_loss']):
            band={'context':band['context'],'margin_s':None,'n_events':0,'type':'unavailable_scenario_not_calibrated'}
        scenario['calibration_support']={k:band.get(k) for k in ['context','n_events','n_predictions','type']}
        if band.get('margin_s') is None:
            scenario['total_time_prediction_interval_seconds']=None
            scenario['total_time_interval_type']=band['type']
            scenario['warnings'].append('Estimativa pontual disponível; banda indisponível por falta de calibração para este contexto/cenário.')
        if not counts:
            scenario['warnings'].append('Combinação de compostos e informação de chuva sem exemplos elegíveis no treino; estimativa por generalização, sem validação específica.')
        if planned not in metadata['compounds']:
            scenario['warnings'].append('Composto planejado sem voltas elegíveis no treino; categoria desconhecida para o modelo.')
        if status=='unknown' or state['Compound'] in {'INTERMEDIATE','WET'} or planned in {'INTERMEDIATE','WET'}:
            scenario['warnings'].append('Disponibilidade do cenário não comprova adequação do composto à pista. Consulte o suporte de seleção e calibração.')
        scenario['warnings'] = list(dict.fromkeys(scenario['warnings']))


def select_pooled_postpit(
    train,
    valid,
    algorithms=("lightgbm", "catboost", "xgboost", "hgb"),
    iterations=350,
    cap=None,
    devices=None,
    min_gain=0.075,
):
    assert_selection_training(train)
    assert_selection_period(valid)
    if len(valid) < 20:
        raise ValueError("Validação pós-pit insuficiente")
    a = PitBaseline().fit(train)
    d = PitResidualBaseline().fit(train)
    basepred = {"absolute": a.predict(valid), "delta": pit_reference(valid) + d.predict(valid)}
    candidates = []
    for base_kind, base in basepred.items():
        met = score(valid.y_pit_lap, base)
        candidates.append(
            dict(
                baseline_kind=base_kind,
                algorithm="baseline",
                target="none",
                alpha=0.0,
                **met,
                best_iterations=0,
            )
        )
    for algorithm in algorithms:
        for target in ("delta", "absolute"):
            try:
                label = "y_pit_delta_adjusted" if target == "delta" else "y_pit_lap"
                mdl = train_branch(
                    train,
                    algorithm,
                    iterations,
                    PIT_FEATURES,
                    PIT_CAT,
                    label,
                    cap,
                    devices,
                    validation=valid,
                )
                ml = mdl.predict(valid)
                if target == "delta":
                    ml = pit_reference(valid) + ml
                for base_kind, base in basepred.items():
                    for alpha in (0.25, 0.5, 0.75, 1.0):
                        pred = (1 - alpha) * base + alpha * ml
                        met = score(valid.y_pit_lap, pred)
                        candidates.append(
                            dict(
                                baseline_kind=base_kind,
                                algorithm=algorithm,
                                target=target,
                                alpha=alpha,
                                **met,
                                best_iterations=mdl.best_iterations,
                            )
                        )
            except Exception as exc:
                warnings.warn(f"Pós-pit  {algorithm}/{target}: {exc}")
    results = pd.DataFrame(candidates).sort_values(["mae_s", "alpha"]).reset_index(drop=True)
    best_baseline = min((x["mae_s"] for x in candidates if x["algorithm"] == "baseline"))
    acceptable = results.loc[
        (results.algorithm == "baseline") | (results.mae_s <= best_baseline - min_gain)
    ]
    winner = acceptable.iloc[0]
    return (
        {
            "baseline_kind": str(winner.baseline_kind),
            "algorithm": str(winner.algorithm),
            "target": str(winner.target),
            "alpha": float(winner.alpha),
            "best_iterations": int(winner.best_iterations),
            "baseline_best_mae_s": float(best_baseline),
        },
        results,
    )


def train_pooled_postpit(train, choice, iterations=650, cap=None, devices=None):
    assert_pit_domain(train)
    a = PitBaseline().fit(train)
    d = PitResidualBaseline().fit(train)
    model = None
    target = str(choice["target"])
    alpha = float(choice["alpha"])
    if alpha > 0:
        label = "y_pit_delta_adjusted" if target == "delta" else "y_pit_lap"
        model = train_branch(
            train,
            choice["algorithm"],
            int(choice.get("best_iterations") or iterations),
            PIT_FEATURES,
            PIT_CAT,
            label,
            cap,
            devices,
        )
    pred = PostPitPredictor(a, d, str(choice["baseline_kind"]), model, target, alpha)
    return pred


PIT_FAMILIES = ('slick_to_slick','wet_to_slick','slick_to_wet','wet_to_wet')

def transition_family(previous: str, planned: str) -> str:
    wet = {'INTERMEDIATE','WET'}
    return ('wet' if previous in wet else 'slick') + '_to_' + ('wet' if planned in wet else 'slick')

def transition_families(frame: pd.DataFrame) -> pd.Series:
    return pd.Series([transition_family(str(a),str(b)) for a,b in
        zip(frame.PreviousCompound,frame.Compound)],index=frame.index,dtype='string')

class RegimePostPitPredictor:
    """Uma interface, políticas por transição fixadas na validação temporal."""
    def __init__(self, models: dict, references: dict, policy: dict):
        self.models = models
        self.references = references
        self.policy = policy
        self.baseline = _RegimePostPitBaseline(self)

    def _predict(self, frame, baseline=False):
        out = np.full(len(frame),np.nan)
        families = transition_families(frame).to_numpy()
        mapping = self.references if baseline else self.models
        for family in PIT_FAMILIES:
            positions = np.flatnonzero(families==family)
            if len(positions):
                out[positions] = mapping[family].predict(frame.iloc[positions])
        return out

    def predict(self, frame):
        return self._predict(frame)

class _RegimePostPitBaseline:
    def __init__(self, predictor):
        self.predictor = predictor

    def predict(self, frame):
        return self.predictor._predict(frame,baseline=True)

def _postpit_training_groups(train, family):
    """Referência absoluta compartilha apenas o tipo do pneu de destino.

    Evita propagar automaticamente o ritmo em intermediários para o cenário seco.
    Se não há exemplos do tipo de destino, o fallback global é marcado na política.
    """
    local = train.loc[transition_families(train).eq(family)].copy()
    target_wet = family.endswith('_wet')
    pool = train.loc[train.Compound.isin({'INTERMEDIATE','WET'}).eq(target_wet)].copy()
    return local, pool if len(pool) else train

def postpit_experiment_report(test, routed, pooled):
    """Comparação pareada entre famílias e modelo agrupado nas mesmas observações."""
    if test.empty:return pd.DataFrame()
    f=test[['Year','RoundNumber','PreviousCompound','Compound']].copy()
    f['y_true']=test.y_pit_lap.to_numpy()
    f['routed']=routed.predict(test);f['pooled']=pooled.predict(test)
    f['persist']=routed.baseline.predict(test)
    f['family']=transition_families(f)
    rows=[]
    for family,g in [('overall',f)]+list(f.groupby('family',observed=True)):
        ngps=len(g[['Year','RoundNumber']].drop_duplicates())
        for method in ['routed','pooled']:
            p=g.assign(predicted=g[method])
            ci=grouped_bootstrap(p)['ci95'] if ngps>=2 else [np.nan,np.nan]
            m=score(p.y_true,p.predicted);b=score(p.y_true,p.persist)
            rows.append({'family':family,'method':method,'n':len(g),'n_gps':ngps,**m,
                'baseline_mae_s':b['mae_s'],'baseline_rmse_s':b['rmse_s'],
                'ci95_vs_baseline_low':ci[0],'ci95_vs_baseline_high':ci[1]})
        paired=g.assign(predicted=g.routed,persist=g.pooled)
        ci=grouped_bootstrap(paired)['ci95'] if ngps>=2 else [np.nan,np.nan]
        for r in rows[-2:]:
            r['ci95_routed_minus_pooled_low']=ci[0];r['ci95_routed_minus_pooled_high']=ci[1]
    return pd.DataFrame(rows)

def cumulative_choice(choices: dict, horizon: int, family: str) -> dict:
    row=choices.get(int(horizon),choices.get(str(int(horizon)),{}))
    return row.get('by_family',{}).get(family,{'method':'statistical_baseline','weight_direct':0.,
        'reason':'family_without_selection_support'})

def pit_band_key(previous: str, planned: str, rainfall) -> str:
    return transition_family(previous,planned)+'|'+rainfall_state(rainfall)

def resolve_pit_band(bands: dict, horizon: int, previous: str, planned: str, rainfall) -> dict:
    key=pit_band_key(previous,planned,rainfall)
    row=bands.get(int(horizon),bands.get(str(int(horizon)),{}))
    return {'context':key,**row.get('by_context',{}).get(key,{'margin_s':None,
        'n_events':0,'n_predictions':0,'type':'unavailable_context_not_calibrated'})}

def pit_band_margins(frame: pd.DataFrame, bands: dict) -> pd.Series:
    rain=frame.get('anchor_rainfall',frame.get('Rainfall',pd.Series(np.nan,index=frame.index)))
    return pd.Series([resolve_pit_band(bands,int(h),str(a),str(b),r).get('margin_s')
        for h,a,b,r in zip(frame.Horizon,frame.PreviousCompound,frame.Compound,rain)],index=frame.index,dtype=float)


def assert_training_only(frame: pd.DataFrame, name: str = "treinamento") -> None:
    """2025 nunca participa de ajuste, vocabulários, referências ou normalização."""
    if frame.empty or not frame.Year.isin([2022, 2023, 2024]).all():
        raise ValueError(f"{name}: somente observações de 2022–2024 são autorizadas.")


def degradation_windows(eligible: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    """Alvo observacional: variação do ritmo ajustado em três voltas do mesmo stint.

    O futuro é usado exclusivamente no rótulo e na elegibilidade da avaliação.
    Idade, temperatura, composto e chuva das features pertencem à origem.
    Não exclui rótulos negativos e não seleciona amostras pelo erro do modelo.
    """
    required = STINT_KEY + ["Circuit", "Compound", "LapNumber", "TyreLife",
        "TrackTemp", "Rainfall", "adjusted_time", "eligible"]
    absent = set(required) - set(eligible)
    if absent:
        raise ValueError(f"degradation_windows: faltam {sorted(absent)}")
    d = eligible.loc[eligible.eligible, required].copy()
    d = d.sort_values(STINT_KEY + ["LapNumber"]).reset_index(drop=True)
    if d.duplicated(STINT_KEY + ["LapNumber"]).any():
        raise ValueError("Voltas duplicadas na construção de alvos de degradação.")
    d["rain_state"] = d.Rainfall.map(rainfall_state)
    g = d.groupby(STINT_KEY, observed=True, dropna=False, sort=False)
    valid = d.TrackTemp.notna() & d.adjusted_time.notna() & d.TyreLife.notna()
    for offset in range(1, window + 1):
        temperature = g.TrackTemp.shift(-offset)
        valid &= (g.LapNumber.shift(-offset).eq(d.LapNumber + offset)
            & g.TyreLife.shift(-offset).sub(d.TyreLife + offset).abs().lt(1e-6)
            & g.Compound.shift(-offset).eq(d.Compound)
            & g.rain_state.shift(-offset).eq(d.rain_state)
            & temperature.notna() & temperature.sub(d.TrackTemp).abs().le(3.0))
    target = (g.adjusted_time.shift(-window) - d.adjusted_time) / window
    d = d.loc[valid & np.isfinite(target)].copy()
    d["target_slope_s_per_lap"] = target.loc[d.index].to_numpy(float)
    d["age_bin"] = tyre_age_bin(d.TyreLife)
    d["temperature_bin"] = pd.cut(d.TrackTemp, [-100, 25, 35, 45, 150],
        labels=["<=25", "26-35", "36-45", ">45"]).astype(str)
    d["event_id"] = d.Year.astype(int).astype(str) + "-" + d.RoundNumber.astype(int).astype(str)
    return d.reset_index(drop=True)


class HistoricalDegradationProfile:
    """Referência histórica entre pilotos, estratificada por contexto observável.

    Cada GP contribui com uma mediana por grupo. Grupos específicos são
    aproximados dos mais amplos quando há pouco suporte (shrinkage).
    Não usa identidade de piloto/equipe como feature; as identidades apenas
    impedem misturar voltas na formação dos alvos de cada stint.
    """
    levels = (("Compound", "rain_state"),
        ("Compound", "rain_state", "age_bin"),
        ("Circuit", "Compound", "rain_state", "age_bin"),
        ("Circuit", "Compound", "rain_state", "age_bin", "temperature_bin"))

    def __init__(self, window: int = 3, min_events: int = 3,
                 min_stints: int = 5, prior_events: float = 3.0):
        self.window = int(window)
        self.min_events = int(min_events)
        self.min_stints = int(min_stints)
        self.prior_events = float(prior_events)
        self.tables_ = []
        self.calibration_ = {}
        self.fitted_ = False

    def fit(self, eligible: pd.DataFrame, fuel_proxy: dict):
        assert_training_only(eligible, "perfil histórico")
        if (eligible.Year.eq(2024) & eligible.RoundNumber.ge(13)).any():
            raise ValueError("Perfil histórico: 2024 rodadas 13–24 são reservadas à calibração.")
        self.fuel_proxy_ = json.loads(json.dumps(json_clean(fuel_proxy)))
        self.training_years_ = sorted(eligible.Year.astype(int).unique().tolist())
        self.training_events_ = sorted(set(zip(eligible.Year.astype(int), eligible.RoundNumber.astype(int))))
        samples = degradation_windows(eligible, self.window)
        self.tables_ = []
        self.calibration_ = {}
        self.global_slope_ = (float(samples.groupby("event_id").target_slope_s_per_lap.median().median())
            if len(samples) else 0.0)
        self.support_ = {"windows": len(samples), "events": int(samples.event_id.nunique()),
            "stints": len(samples[STINT_KEY].drop_duplicates()), "training_years": self.training_years_,
            "fit_cutoff": {"year": 2024, "round": 12}, "features": list(self.levels[-1]),
            "driver_specific": False, "team_specific": False, "window_laps": self.window}
        for keys in self.levels:
            table = {}
            for key, part in samples.groupby(list(keys), observed=True, dropna=False):
                stint = part.groupby(STINT_KEY, observed=True).target_slope_s_per_lap.median()
                event = stint.groupby(level=[0, 1]).median()
                table[tuple(key)] = {"slope": float(event.median()), "events": len(event),
                    "stints": len(stint), "windows": len(part),
                    "age_min": float(part.TyreLife.min()), "age_max": float(part.TyreLife.max())}
            self.tables_.append((keys, table))
        self.fitted_ = True
        return self

    def reference(self, state: dict) -> dict:
        if not self.fitted_:
            raise RuntimeError("Perfil histórico não ajustado.")
        age = float(state["TyreLife"])
        temp = state.get("TrackTemp", np.nan)
        temp = float(temp) if temp is not None else np.nan
        features = {"Circuit": state["Circuit"], "Compound": state["Compound"],
            "rain_state": rainfall_state(state.get("Rainfall", np.nan)),
            "age_bin": "0-10" if age <= 10 else "11-20" if age <= 20 else "21-30" if age <= 30 else "31+",
            "temperature_bin": "unknown" if not np.isfinite(temp) else
                "<=25" if temp <= 25 else "26-35" if temp <= 35 else "36-45" if temp <= 45 else ">45"}
        estimate = None
        matched = None
        used = []
        for keys, table in self.tables_:
            record = table.get(tuple(features[k] for k in keys))
            if not record or record["events"] < self.min_events or record["stints"] < self.min_stints:
                continue
            weight = record["events"] / (record["events"] + self.prior_events)
            estimate = record["slope"] if estimate is None else (1 - weight) * estimate + weight * record["slope"]
            matched = {**record, "level": list(keys)}
            used.append(list(keys))
        return {"rate_s_per_lap": estimate, "matched_context": features, "support": matched,
            "levels_used": used, "age_extrapolation": None if matched is None else
                not (matched["age_min"] <= age <= matched["age_max"])}

    def predict_samples(self, samples: pd.DataFrame) -> np.ndarray:
        # As features são SOMENTE da origem; nenhum atributo do destino é usado.
        return np.asarray([self.reference(row)["rate_s_per_lap"] for row in
            samples[["Circuit", "Compound", "TyreLife", "TrackTemp", "Rainfall"]].to_dict("records")], dtype=float)

    def calibrate(self, eligible: pd.DataFrame, confidence: float = 0.9):
        assert_calibration_period(eligible)
        samples = degradation_windows(eligible, self.window)
        samples["prediction"] = self.predict_samples(samples)
        samples = samples.loc[np.isfinite(samples.prediction)].copy()
        self.calibration_ = {}
        for (compound, rain), part in samples.groupby(["Compound", "rain_state"], observed=True):
            if len(part) < 60 or part.event_id.nunique() < 3:
                continue
            residual = (part.target_slope_s_per_lap - part.prediction).abs()
            level = min(1.0, np.ceil((len(part) + 1) * confidence) / len(part))
            self.calibration_[(compound, rain)] = {
                "margin_s_per_lap": float(np.quantile(residual, level, method="higher")),
                "nominal_coverage": confidence, "n": len(part), "events": int(part.event_id.nunique()),
                "source": "2024_rounds_13_24", "window_laps": self.window,
                "interpretation": "empirical_residual_band_not_formal_coverage_guarantee"}
        return self


def historical_degradation_report(eligible: pd.DataFrame, profile: HistoricalDegradationProfile,
                                  bootstrap_repetitions: int = 1000) -> dict:
    """Comparação externa ao ajuste; inclui cobertura e IC da diferença de MAE por GP."""
    if not eligible.empty and not eligible.Year.eq(2025).all():
        raise ValueError("A comparação final de degradação deve usar somente 2025.")
    samples = degradation_windows(eligible, profile.window)
    samples["prediction"] = profile.predict_samples(samples)
    samples["age_extrapolation"] = [profile.reference(row)["age_extrapolation"]
        for row in samples[["Circuit", "Compound", "TyreLife", "TrackTemp", "Rainfall"]].to_dict("records")]
    valid = samples.loc[np.isfinite(samples.prediction)].copy()
    summary = {"evaluation_year": 2025, "training": profile.support_,
        "evaluation_status": "retrospective_previously_consulted_not_untouched",
        "target": "adjusted_pace_change_over_three_clean_laps_not_physical_wear",
        "eligible_windows": len(samples), "supported_windows": len(valid),
        "availability": float(len(valid) / len(samples)) if len(samples) else None,
        "global_training_slope_s_per_lap": profile.global_slope_, "by_group": []}
    if valid.empty:
        summary["status"] = "insufficient_support"
        return json_clean(summary)
    valid["model_error"] = valid.prediction - valid.target_slope_s_per_lap
    valid["flat_error"] = -valid.target_slope_s_per_lap
    valid["constant_error"] = profile.global_slope_ - valid.target_slope_s_per_lap
    def metrics(part):
        return {name: {"mae_s_per_lap": float(part[col].abs().mean()),
            "rmse_s_per_lap": float(np.sqrt(np.mean(part[col] ** 2)))}
            for name, col in [("historical", "model_error"), ("flat", "flat_error"),
                              ("training_constant", "constant_error")]}
    summary.update(status="evaluated", n_gps=int(valid.event_id.nunique()), metrics=metrics(valid))
    for col in ["Circuit", "Compound", "age_bin", "rain_state"]:
        for value, part in valid.groupby(col, observed=True):
            summary["by_group"].append({"attribute": col, "value": str(value), "n": len(part),
                "n_gps": int(part.event_id.nunique()), "metrics": metrics(part)})
    rng = np.random.default_rng(SEED)
    summary["mae_difference_bootstrap_by_gp"] = {}
    for name, column in [("flat", "flat_error"), ("training_constant", "constant_error")]:
        delta = valid.model_error.abs() - valid[column].abs()
        by_gp = pd.DataFrame({"event_id": valid.event_id, "delta": delta}).groupby("event_id").delta.mean()
        values = by_gp.to_numpy(float)
        ci = None
        if len(values) >= 3:
            draws = rng.choice(values, size=(bootstrap_repetitions, len(values)), replace=True).mean(axis=1)
            ci = np.quantile(draws, [0.025, 0.975]).tolist()
        summary["mae_difference_bootstrap_by_gp"][name] = {
            "mean_equal_gp_s_per_lap": float(values.mean()), "ci95": ci,
            "gp_wins": int((values < 0).sum()), "gp_losses": int((values > 0).sum()),
            "n_gps": len(values), "bootstrap_repetitions": bootstrap_repetitions}
    summary["calibration_coverage_2025"] = []
    for (compound, rain), part in valid.groupby(["Compound", "rain_state"], observed=True):
        band = profile.calibration_.get((compound, rain))
        covered = part.loc[part.age_extrapolation.eq(False)] if band else part.iloc[:0]
        summary["calibration_coverage_2025"].append({"compound": compound, "rain_state": rain,
            "n": len(part), "n_gps": int(part.event_id.nunique()), "band_available": bool(len(covered)),
            "n_with_band": len(covered), "n_without_band": len(part) - len(covered),
            "coverage": float(covered.model_error.abs().le(band["margin_s_per_lap"]).mean()) if len(covered) else None,
            "width_s_per_lap": 2 * band["margin_s_per_lap"] if band else None})
    return json_clean(summary)


def degradation_response(request: dict, state: dict, response: dict, bundle: dict) -> dict:
    """Três evidências distintas; nenhuma é somada novamente ao tempo previsto."""
    profile = bundle.get("historical_degradation")
    result = {"status": "unavailable", "quantity": "performance_degradation_proxy",
        "physical_wear_measured": False, "causal_tyre_effect_identified": False,
        "historical_reference": None, "recent_observation": None, "forecast_trend": None,
        "added_to_lap_time_prediction": False,
        "warnings": ["Perda de ritmo pode refletir pneus, tráfego, pista, clima ou gerenciamento.",
            "O mesmo fabricante não implica degradação idêntica entre carros e condições."]}
    forecasts = [r for r in response["forecast"]["laps"] if r.get("adjusted_pace_delta_seconds") is not None]
    if len(forecasts) >= 2:
        first, last = forecasts[0], forecasts[-1]
        span = last["horizon"] - first["horizon"]
        result["forecast_trend"] = {"source": "pace_model", "from_horizon": first["horizon"],
            "to_horizon": last["horizon"], "adjusted_slope_s_per_lap":
                (last["adjusted_pace_delta_seconds"] - first["adjusted_pace_delta_seconds"]) / span,
            "raw_lap_time_change_seconds": last["lap_time_seconds"] - first["lap_time_seconds"]}
    if profile is None:
        result["warnings"].append("Pacote sem referência histórica de degradação.")
        return json_clean(result)
    reference = profile.reference(state)
    rate = reference["rate_s_per_lap"]
    rain = reference["matched_context"]["rain_state"]
    calibration = profile.calibration_.get((state["Compound"], rain))
    # A banda foi calibrada para a média de três voltas; não é uma banda da curva inteira.
    interval = None
    if rate is not None and calibration and not reference["age_extrapolation"] and pd.notna(state.get("TrackTemp")):
        margin = calibration["margin_s_per_lap"]
        interval = [rate - margin, rate + margin]
    curve = []
    accumulated = 0.0
    remaining = state["total"] - state["LapNumber"] if state["total"] is not None else state["horizon"]
    for h in range(1, min(state["horizon"], int(remaining)) + 1):
        local = profile.reference(dict(state, TyreLife=state["TyreLife"] + h - 1))
        value = local["rate_s_per_lap"]
        accumulated = accumulated + value if value is not None and accumulated is not None else None
        curve.append({"lap": int(state["LapNumber"] + h), "horizon": h,
            "tyre_life": float(state["TyreLife"] + h), "local_rate_s_per_lap": value,
            "adjusted_pace_change_seconds": accumulated, "age_extrapolation": local["age_extrapolation"]})
    result["historical_reference"] = {**reference, "training_years": profile.training_years_,
        "fit_cutoff": {"year": 2024, "round": 12}, "driver_specific": False, "team_specific": False,
        "rate_window_laps": profile.window, "rate_prediction_interval_s_per_lap": interval,
        "interval_calibration": calibration if interval is not None else None,
        "direction": None if rate is None else "slowing" if rate > 0 else "improving" if rate < 0 else "flat",
        "curve": curve, "curve_assumption": "historical_rates_integrated_at_fixed_observed_weather",
        "curve_validation_status": "illustrative_integration_not_validated_as_full_trajectory",
        "curve_prediction_interval": None, "used_as_extra_strategy_penalty": False}
    gain = profile.fuel_proxy_["by_circuit"].get(state["Circuit"], profile.fuel_proxy_["global_gain_s_per_lap"])
    history = sorted(request.get("recent_laps", []), key=lambda r: r["lap"])[-3:]
    if len(history) == 3 and [r["lap"] for r in history] == list(range(int(state["LapNumber"]) - 2, int(state["LapNumber"]) + 1)):
        raw = (history[-1]["lap_time_seconds"] - history[0]["lap_time_seconds"]) / 2
        result["recent_observation"] = {"n_laps": 3, "raw_slope_s_per_lap": raw,
            "adjusted_slope_s_per_lap": raw + gain, "fuel_gain_proxy_s_per_lap": gain,
            "interpretation": "recent_pace_signal_not_confirmation_of_tyre_degradation"}
    result["status"] = "available" if rate is not None else "insufficient_historical_support"
    if rate is None:
        result["warnings"].append("Sem suporte mínimo no mesmo composto e estado observado da chuva.")
    if any(p["age_extrapolation"] for p in curve):
        result["warnings"].append("Parte da curva ultrapassa idades representadas no grupo histórico.")
    result["warnings"].append("Curva histórica auxiliar: não é penalidade adicional, previsão causal ou limite físico de vida do pneu.")
    return json_clean(result)


# General model and winner-only retrospective evaluation.
IDENTITY_COLUMNS = frozenset({
    'Driver', 'DriverNumber', 'DriverId', 'Team', 'TeamEntity', 'CarSeason',
    'FinalPosition', 'ClassifiedPosition', 'GridPosition', 'Winner', 'is_winner',
    'winner_driver_number', 'FullName', 'TeamName',
})


def assert_general_features(features: list[str]) -> None:
    forbidden = IDENTITY_COLUMNS.intersection(features)
    if forbidden:
        raise ValueError(f'Identidade/resultado final não pode ser feature: {sorted(forbidden)}')


def general_feature_contract() -> dict:
    groups = {'pace': FEATURES, 'postpit': PIT_FEATURES, 'trend': STINT_TREND_FEATURES,
              'pit_in': TRANS_IN_FEATURES, 'pit_out': TRANS_OUT_FEATURES,
              'joint_pit': JOINT_FEATURES, 'cumulative': DIRECT_FEATURES}
    for features in groups.values():
        assert_general_features(features)
    return {'mode': 'general_without_driver_or_team_identity',
            'features_by_component': groups, 'identity_columns_excluded': sorted(IDENTITY_COLUMNS),
            'position_is_current_not_final': True,
            'recent_pace_and_telemetry_can_reflect_car_performance': True}


def driver_number_key(value) -> str:
    if pd.isna(value):
        raise ValueError('DriverNumber ausente.')
    value = str(value).strip()
    if re.fullmatch(r'\d+(?:\.0+)?', value):
        return str(int(float(value)))
    raise ValueError(f'DriverNumber inválido: {value!r}')


def winner_manifest(races: list[dict], year: int = 2025) -> pd.DataFrame:
    """Identifica o vencedor pela classificação FINAL, apenas para recortar a avaliação."""
    records = []
    for race in races:
        if int(race['year']) != year:
            continue
        result_path = Path(race['base']) / 'results.parquet'
        results = pd.read_parquet(result_path)
        if 'DriverNumber' not in results:
            raise ValueError(f'{result_path}: falta DriverNumber.')
        for col, expected in [('Year', year), ('RoundNumber', race['round'])]:
            if col in results and not num(results[col]).eq(expected).all():
                raise ValueError(f'{result_path}: {col} divergente.')
        rank_columns = [c for c in ('Position', 'ClassifiedPosition') if c in results]
        if not rank_columns:
            raise ValueError(f'{result_path}: falta classificação final Position/ClassifiedPosition.')
        candidate_sets = []
        for col in rank_columns:
            first = results.loc[num(results[col]).eq(1)]
            if len(first) != 1:
                raise ValueError(f'{result_path}: {col} não identifica exatamente um vencedor.')
            candidate_sets.append(driver_number_key(first.iloc[0].DriverNumber))
        if len(set(candidate_sets)) != 1:
            raise ValueError(f'{result_path}: classificações finais discordam sobre o vencedor.')
        nums = results.DriverNumber.map(driver_number_key)
        if nums.duplicated().any():
            raise ValueError(f'{result_path}: participante duplicado.')
        row = results.loc[nums.eq(candidate_sets[0])].iloc[0]
        def optional_text(column):
            val = row.get(column)
            return None if pd.isna(val) else str(val)
        records.append({'Year': year, 'RoundNumber': int(race['round']),
            'DriverNumber': candidate_sets[0], 'winner_driver': optional_text('Abbreviation'),
            'winner_name': optional_text('FullName'), 'winner_team': optional_text('TeamName'),
            'grid_position': None if pd.isna(row.get('GridPosition')) else float(row.GridPosition),
            'final_position': 1, 'circuit_dir': str(race['circuit_dir']),
            'source': str(result_path), 'selection': 'final_classification_evaluation_only'})
    manifest = pd.DataFrame(records)
    if manifest.empty or manifest.duplicated(['Year', 'RoundNumber']).any():
        raise ValueError('Manifesto de vencedores vazio ou com GP duplicado.')
    return manifest.sort_values(['Year', 'RoundNumber']).reset_index(drop=True)


def winners_only(frame: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Interseção exata por ano + GP + número. Não injeta rótulos de vencedor nas features."""
    if frame.empty:
        return frame.copy()
    if not set(KEY).issubset(frame):
        raise ValueError('Coorte sem chave Year/RoundNumber/DriverNumber.')
    keys = frame[KEY].copy()
    keys['DriverNumber'] = keys.DriverNumber.map(driver_number_key)
    allowed = pd.MultiIndex.from_frame(manifest[KEY])
    return frame.loc[pd.MultiIndex.from_frame(keys).isin(allowed)].copy()


def assert_winner_coverage(raw: pd.DataFrame, manifest: pd.DataFrame) -> None:
    observed = set(map(tuple, raw[KEY].drop_duplicates().to_numpy()))
    expected = set(map(tuple, manifest[KEY].to_numpy()))
    if observed != expected:
        raise ValueError(f'Voltas dos vencedores ausentes/inesperadas: {expected-observed}, {observed-expected}')


def general_context_support(request: dict, metadata: dict) -> dict:
    return {'circuit_seen': request.get('circuit') in metadata['circuits'],
            'season_seen': int(request.get('year', max(metadata['years']))) in metadata['years'],
            'compound_seen': request.get('compound') in metadata['compounds']}


def historical_request(raw: pd.DataFrame, decision_lap: int, *, horizon: int = 10,
                       compounds: tuple[str, ...] = ('HARD', 'MEDIUM', 'SOFT'),
                       pit_window_laps: int = 3) -> dict:
    """Entrada estritamente prefixal; chamadas com o futuro anexado produzem a mesma entrada."""
    prefix = raw.loc[num(raw.LapNumber).le(decision_lap)].sort_values('LapNumber').copy()
    if prefix.empty or len(prefix[KEY].drop_duplicates()) != 1:
        raise ValueError('Esperado o histórico de um participante em um único GP.')
    if prefix.LapNumber.duplicated().any():
        raise ValueError('Volta duplicada no histórico.')
    now = prefix.loc[prefix.LapNumber.eq(decision_lap)]
    if len(now) != 1 or not bool(now.iloc[0].eligible):
        raise ValueError('Volta de decisão ausente ou inelegível.')
    row = now.iloc[0]
    stint = prefix.loc[prefix.Stint.eq(row.Stint)]
    history_rows = []
    expected = decision_lap
    for rec in stint.sort_values('LapNumber', ascending=False).itertuples():
        if int(rec.LapNumber) != expected or not bool(rec.eligible):
            break
        item = {'lap': int(rec.LapNumber), 'stint': int(rec.Stint),
                'lap_time_seconds': float(rec.LapTimeSeconds)}
        sectors = [getattr(rec, f'Sector{i}TimeSeconds', np.nan) for i in (1, 2, 3)]
        if np.isfinite(sectors).all() and all(0 < s <= 300 for s in sectors):
            item['sectors_seconds'] = list(map(float, sectors))
        history_rows.append(item)
        expected -= 1
        if len(history_rows) == 5:
            break
    weather = {}
    mapping = {'TrackTemp': 'track_temp_c', 'AirTemp': 'air_temp_c',
               'Humidity': 'humidity_percent', 'WindSpeed': 'wind_speed_mps', 'Rainfall': 'rainfall'}
    for src, dst in mapping.items():
        val = row.get(src)
        weather[dst] = None if pd.isna(val) else bool(val) if src == 'Rainfall' else float(val)
    request = {'circuit': str(row.Circuit), 'year': int(row.Year), 'current_lap': decision_lap,
               'stint': int(row.Stint), 'compound': str(row.Compound), 'tyre_life': float(row.TyreLife),
               'current_stint_start_lap': int(stint.LapNumber.min()),
               'recent_laps': list(reversed(history_rows)), 'weather': weather,
               'horizon': horizon, 'pit_window_laps': pit_window_laps,
               'available_compounds': list(compounds),
               'telemetry': {c: float(row[c]) for c in TELCOLS if c in row and pd.notna(row[c])}}
    if pd.notna(row.get('Position')):
        request['position'] = int(row.Position)
    if pd.notna(row.get('FreshTyre')):
        request['fresh_tyre'] = bool(row.FreshTyre)
    # A distância efetiva da corrida e a classificação final não são obtidas do futuro.
    return request


def rank_estimates(response: dict) -> dict:
    """Ranking numérico, sem converter diferenças incertas em uma recomendação validada."""
    strategy = response.get('strategy', {})
    rows = [r for r in strategy.get('scenarios', [])
            if r.get('estimated_total_seconds') is not None
            and math.isfinite(float(r['estimated_total_seconds']))]
    rows = sorted(rows, key=lambda r: (r['estimated_total_seconds'], r['id']))
    return {'status': 'exploratory_estimates' if rows else 'unavailable',
            'lowest_estimated_scenario': rows[0]['id'] if rows else None,
            'gap_to_second_seconds': round(rows[1]['estimated_total_seconds'] - rows[0]['estimated_total_seconds'], 6)
                if len(rows) > 1 else None,
            'ordered_scenarios': [{k: r.get(k) for k in ('id', 'compound', 'pit_after_laps',
                'estimated_total_seconds', 'delta_vs_stay_seconds')} for r in rows],
            'validated_recommendation': False, 'causal_advantage_demonstrated': False,
            'preferred_scenario': None}


def paired_baseline_summary(predictions: pd.DataFrame, repetitions: int = 1000) -> dict:
    """MAE/RMSE e IC pareado de suas diferenças; cada sorteio inclui GPs inteiros."""
    p = predictions.copy()
    if p.empty:
        return {'metrics': [], 'bootstrap_by_gp': {}, 'n_events': 0}
    p['flat'] = p.pace_anchor_adjusted - p.fuel_proxy_gain_s_per_lap * (p.LapNumber - 1)
    ok = np.isfinite(p[['y_true', 'predicted', 'persist', 'flat']].to_numpy(float)).all(axis=1)
    p = p.loc[ok].copy()
    metrics = [{'method': name, **score(p.y_true, p[col])}
               for name, col in [('general_model', 'predicted'), ('fuel_adjusted_persistence', 'persist'),
                                 ('flat_recent_pace', 'flat')]]
    reports = {}
    for name, col in [('fuel_adjusted_persistence', 'persist'), ('flat_recent_pace', 'flat')]:
        errors = p[['Year', 'RoundNumber']].copy()
        err_m = p.y_true - p.predicted
        err_b = p.y_true - p[col]
        errors = errors.assign(n=1, ma=abs(err_m), ba=abs(err_b), ms=err_m**2, bs=err_b**2)
        gps = errors.groupby(['Year', 'RoundNumber'])[['n', 'ma', 'ba', 'ms', 'bs']].sum()
        if gps.empty:
            reports[name] = {'n_events': 0, 'mae_diff_s': None, 'rmse_diff_s': None,
                             'mae_ci95_s': None, 'rmse_ci95_s': None}
            continue
        a = gps.to_numpy(float)
        total = a.sum(axis=0)
        mae = (total[1] - total[2]) / total[0]
        rmse = np.sqrt(total[3] / total[0]) - np.sqrt(total[4] / total[0])
        ci_mae = ci_rmse = None
        if len(gps) >= 2:
            rng = np.random.default_rng(SEED)
            sampled = a[rng.integers(0, len(gps), size=(repetitions, len(gps)))].sum(axis=1)
            ci_mae = np.quantile((sampled[:, 1] - sampled[:, 2]) / sampled[:, 0], [.025, .975]).tolist()
            ci_rmse = np.quantile(np.sqrt(sampled[:, 3] / sampled[:, 0]) -
                                 np.sqrt(sampled[:, 4] / sampled[:, 0]), [.025, .975]).tolist()
        reports[name] = {'n_events': len(gps), 'mae_diff_s': float(mae), 'rmse_diff_s': float(rmse),
                         'mae_ci95_s': ci_mae, 'rmse_ci95_s': ci_rmse,
                         'repetitions': repetitions, 'resampling_unit': 'whole_gp',
                         'negative_difference_favors_model': True,
                         'scope': 'winner_only_retrospective',
                         'equal_gp_mae_diff_s': float(((gps.ma-gps.ba)/gps.n).mean())}
    return {'metrics': metrics, 'bootstrap_by_gp': reports,
            'n_events': int(p[['Year', 'RoundNumber']].drop_duplicates().shape[0])}


def winner_case_report(raw: pd.DataFrame, predictions: pd.DataFrame, winner: dict,
                       bundle: dict, decision_lap: int = 10, horizon: int = 10,
                       compounds: tuple[str, ...] = ('HARD', 'MEDIUM', 'SOFT')) -> dict:
    """Contexto completo observado separado de entradas disponíveis na decisão."""
    raw = raw.sort_values('LapNumber')
    if raw.empty or len(raw[KEY].drop_duplicates()) != 1:
        raise ValueError('Caso deve conter exatamente um vencedor/GP.')
    clean_laps = raw.loc[raw.eligible]
    fastest = None
    if not clean_laps.empty:
        lap = clean_laps.sort_values(['LapTimeSeconds', 'LapNumber']).iloc[0]
        target_lap = int(lap.LapNumber)
        match = predictions.loc[predictions.TargetLap.eq(target_lap) & predictions.Horizon.eq(1)]
        preceding = None
        reason = None
        try:
            preceding = historical_request(raw, target_lap - 1, horizon=1, compounds=())
        except ValueError as exc:
            reason = str(exc)
        fastest = {'lap': target_lap, 'observed_lap_time_seconds': float(lap.LapTimeSeconds),
            'definition': 'fastest_eligible_lap_of_race_winner_not_overall_fastest',
            'chosen_after_race_for_description_only': True,
            'observed_target_context_not_input': {
                k: None if pd.isna(lap.get(k)) else json_clean(lap.get(k))
                for k in ['Compound', 'TyreLife', 'Stint', 'Position'] + WCOLS + TARGETS[1:]},
            'decision_lap': target_lap - 1, 'input_before_fastest_lap': preceding,
            'prediction_available': len(match) == 1,
            'predicted_lap_time_seconds': float(match.iloc[0].predicted) if len(match) == 1 else None,
            'absolute_error_seconds': float(abs(match.iloc[0].predicted - lap.LapTimeSeconds)) if len(match) == 1 else None,
            'missing_prediction_reason': None if len(match) == 1 else reason or 'no_eligible_same_stint_pair'}
    stints = []
    for sid, g in raw.groupby('Stint', sort=True):
        cc = g.loc[g.eligible]
        stints.append({'stint': int(sid), 'start_lap': int(g.LapNumber.min()),
            'end_lap': int(g.LapNumber.max()), 'observed_laps': len(g),
            'compounds': sorted(g.Compound.dropna().unique().tolist()),
            'first_tyre_age': float(g.TyreLife.iloc[0]), 'last_tyre_age': float(g.TyreLife.iloc[-1]),
            'eligible_laps': len(cc), 'eligible_median_lap_time_seconds':
                float(cc.LapTimeSeconds.median()) if len(cc) else None})
    stops = []
    for lap in raw.loc[raw.PitIn.eq(True)].itertuples():
        later = raw.loc[raw.LapNumber.gt(lap.LapNumber) & raw.PitOut.eq(True)]
        out = later.iloc[0] if len(later) else None
        stops.append({'pit_in_lap': int(lap.LapNumber), 'previous_compound': lap.Compound,
                      'pit_out_lap': int(out.LapNumber) if out is not None else None,
                      'next_compound': str(out.Compound) if out is not None else None,
                      'observed_after_decision_not_model_input': True})
    strategy = {'decision_lap': decision_lap, 'status': 'unavailable', 'request': None,
                'response': None, 'ranking': None,
                'selection_rule': 'fixed_lap_configured_before_2025_comparison',
                'compound_inventory': 'hypothetical_options_not_actual_sets_or_regulatory_validation'}
    try:
        req = historical_request(raw, decision_lap, horizon=horizon, compounds=compounds)
        answer = predict_live(req, bundle)
        strategy.update(status=answer['strategy']['status'], request=req, response=answer,
                        ranking=rank_estimates(answer))
    except ValueError as exc:
        strategy['reason'] = str(exc)
    return json_clean({'event': {k: v for k, v in winner.items() if k != 'source'},
        'cohort': 'race_winner_only', 'observed_laps': len(raw), 'eligible_laps': len(clean_laps),
        'ineligible_laps': len(raw)-len(clean_laps), 'forecast_pairs': len(predictions),
        'race_metrics': paired_baseline_summary(predictions),
        'fastest_eligible_lap': fastest, 'observed_stints': stints, 'observed_pit_stops': stops,
        'observed_race_context': raw[[c for c in ['LapNumber', 'LapTimeSeconds', 'Position',
            'Compound', 'TyreLife', 'Stint', 'TrackStatus', 'PitIn', 'PitOut', 'eligible'] + WCOLS if c in raw]]
            .replace({np.nan: None}).to_dict('records'),
        'strategy_at_fixed_decision': strategy,
        'limitations': ['Winner selection is retrospective and introduces selection bias.',
            'Winner status does not prove an optimal strategy or a causal advantage.',
            'Identity is descriptive only; current pace/telemetry still reflect vehicle performance.',
            'No physical tyre wear measurement, opponent traffic simulation or future weather forecast.']})


def save_winner_plots(raw: pd.DataFrame, predictions: pd.DataFrame, case: dict,
                      bands: dict, directory: Path) -> list[str]:
    import matplotlib.pyplot as plt
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rnd = int(case['event']['RoundNumber'])
    driver = case['event'].get('winner_driver') or case['event']['DriverNumber']
    circuit = str(raw.Circuit.iloc[0])
    plt.rcParams.update({'font.size': 10})
    fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True, constrained_layout=True)
    one = predictions.loc[predictions.Horizon.eq(1)].sort_values('TargetLap')
    good = raw.loc[raw.eligible]
    axes[0].scatter(good.LapNumber, good.LapTimeSeconds, s=16, color='#0f172a', label='Observado elegível')
    # Não conectar lacunas de SC/pit como se houvesse previsão nelas.
    axes[0].scatter(one.TargetLap, one.predicted, s=11, color='#2563eb', label='Modelo geral · h=1')
    axes[0].scatter(one.TargetLap, one.persist, s=11, marker='x', color='#d97706', label='Persistência ajustada')
    if bands.get(1) is not None and len(one):
        axes[0].errorbar(one.TargetLap, one.predicted, yerr=float(bands[1]), fmt='none',
                         color='#2563eb', alpha=.15, label='Banda empírica 90% · transferida do ajuste de seleção')
    fast = case.get('fastest_eligible_lap')
    if fast:
        axes[0].scatter([fast['lap']], [fast['observed_lap_time_seconds']], marker='*', s=150,
                         color='#dc2626', zorder=6, label='Volta mais rápida elegível do vencedor')
    axes[0].set_ylabel('Tempo de volta (s)')
    axes[0].legend(loc='upper right', fontsize=8)
    axes[1].step(raw.LapNumber, raw.Position, where='post', color='#475569')
    from matplotlib.ticker import MaxNLocator
    axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].invert_yaxis(); axes[1].set_ylabel('Posição observada')
    colors = {'SOFT': '#dc2626', 'MEDIUM': '#ca8a04', 'HARD': '#64748b',
              'INTERMEDIATE': '#16a34a', 'WET': '#2563eb'}
    for compound, group in raw.groupby('Compound'):
        axes[2].scatter(group.LapNumber, group.TyreLife, color=colors.get(compound, '#475569'),
                         s=17, label=str(compound))
    axes[2].set_ylabel('Idade do pneu (voltas)'); axes[2].legend(ncol=5, fontsize=8)
    axes[3].plot(raw.LapNumber, raw.TrackTemp, color='#dc2626', label='Pista')
    axes[3].plot(raw.LapNumber, raw.AirTemp, color='#2563eb', label='Ar')
    rain_added = neutral_added = False
    for row in raw.itertuples():
        if pd.notna(row.Rainfall) and bool(row.Rainfall):
            axes[3].axvspan(row.LapNumber-.5, row.LapNumber+.5, alpha=.16, color='#0ea5e9',
                           label='Chuva observada' if not rain_added else None)
            rain_added = True
        if str(row.TrackStatus) != '1':
            axes[1].axvspan(row.LapNumber-.5, row.LapNumber+.5, alpha=.16, color='#eab308',
                           label='Volta com estado diferente de verde' if not neutral_added else None)
            neutral_added = True
    for stop in case['observed_pit_stops']:
        for ax in axes:
            ax.axvline(stop['pit_in_lap'], color='#7c3aed', alpha=.4, linestyle='--')
    axes[3].set_ylabel('Temperatura (°C)'); axes[3].set_xlabel('Volta concluída / volta alvo no painel de ritmo')
    axes[3].legend(fontsize=8)
    if neutral_added: axes[1].legend(fontsize=8)
    for ax in axes: ax.grid(alpha=.2)
    fig.suptitle(f'2025 · GP {rnd:02d} · {circuit} · vencedor {driver}\n'
                 'Comparação retrospectiva · linhas roxas: entrada nos boxes · somente previsões elegíveis')
    output = directory / f'gp_{rnd:02d}_contexto_vencedor.png'
    fig.savefig(output, dpi=150); plt.close(fig)
    files = [str(output)]
    ranking = case['strategy_at_fixed_decision'].get('ranking') or {}
    options = ranking.get('ordered_scenarios', [])
    if options:
        fig, ax = plt.subplots(figsize=(11, max(4, len(options)*.32)), constrained_layout=True)
        values = [o['estimated_total_seconds'] for o in options]
        deltas = np.array(values) - min(values)
        ax.barh([o['id'] for o in options], deltas, color='#2563eb')
        ax.invert_yaxis()
        for i, (v, delta) in enumerate(zip(values, deltas)):
            ax.text(delta + .05, i, f'{v:.3f} s total', va='center', fontsize=8)
        ax.set_xlim(0, max(1., float(max(deltas))) * 1.45)
        ax.set_xlabel('Diferença para o menor tempo estimado (s)')
        ax.set_title(f'GP {rnd:02d} · cenários após volta {case["strategy_at_fixed_decision"]["decision_lap"]}\n'
                     'Horizonte limitado · ranking exploratório, sem estratégia ótima demonstrada')
        ax.grid(axis='x', alpha=.2)
        output = directory / f'gp_{rnd:02d}_cenarios_estrategia.png'
        fig.savefig(output, dpi=150); plt.close(fig); files.append(str(output))
    return files


def export_winner_comparison(raw: pd.DataFrame, predictions: pd.DataFrame, manifest: pd.DataFrame,
                             bundle: dict, directory: Path, *, decision_lap: int = 10,
                             horizon: int = 10, compounds: tuple[str, ...] = ('HARD', 'MEDIUM', 'SOFT'),
                             make_plots: bool = True, observed_pit_predictions: pd.DataFrame | None = None) -> dict:
    raw = winners_only(raw, manifest)
    predictions = winners_only(predictions, manifest)
    assert_winner_coverage(raw, manifest)
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    actual_pit = winners_only(observed_pit_predictions, manifest) if observed_pit_predictions is not None else pd.DataFrame()
    cases, all_plots = [], []
    for winner in manifest.to_dict('records'):
        mask = raw.Year.eq(winner['Year']) & raw.RoundNumber.eq(winner['RoundNumber'])
        race = raw.loc[mask].copy()
        pred = predictions.loc[predictions.Year.eq(winner['Year']) & predictions.RoundNumber.eq(winner['RoundNumber'])]
        case = winner_case_report(race, pred, winner, bundle, decision_lap, horizon, compounds)
        pit_rows = actual_pit.loc[actual_pit.Year.eq(winner['Year']) & actual_pit.RoundNumber.eq(winner['RoundNumber'])] if not actual_pit.empty else pd.DataFrame()
        pit_fields = ['start_lap', 'Horizon', 'PreviousCompound', 'Compound', 'TyreLife',
                      'TrackTemp', 'Rainfall', 'y_true', 'predicted', 'persist', 'selected_method', 'abs_error_s']
        case['observed_pit_validation'] = {
            'scope': 'prediction_conditional_on_the_stop_and_compound_actually_observed',
            'future_action_is_candidate_not_known_race_outcome_feature': True,
            'alternative_strategy_has_no_observed_counterfactual': True,
            'eligible_rows': len(pit_rows),
            'model': score(pit_rows.y_true, pit_rows.predicted) if len(pit_rows) else None,
            'statistical_baseline': score(pit_rows.y_true, pit_rows.persist) if len(pit_rows) else None,
            'predictions': pit_rows[[c for c in pit_fields if c in pit_rows]].to_dict('records')}
        if make_plots:
            paths = save_winner_plots(race, pred, case, bundle['metadata'].get('diagnostic_bands_s', {}), directory/'graficos')
            case['plot_files'] = [str(Path(p).relative_to(directory)) for p in paths]
            all_plots.extend(paths)
            if len(pit_rows):
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
                labels = [f"L{int(r.start_lap)} · h={int(r.Horizon)} · {r.Compound}" for r in pit_rows.itertuples()]
                x = np.arange(len(labels))
                for col, label, color in [('y_true', 'Total observado', '#0f172a'),
                        ('predicted', 'Total previsto', '#2563eb'), ('persist', 'Referência estatística', '#d97706')]:
                    ax.scatter(x, pit_rows[col], label=label, color=color, s=35)
                ax.set_xticks(x, labels, rotation=35, ha='right'); ax.set_ylabel('Tempo acumulado (s)')
                ax.set_title(f"GP {int(winner['RoundNumber']):02d} · paradas efetivamente realizadas pelo vencedor\n"
                    'Previsão condicionada à ação observada · alternativas sem contrafactual real')
                ax.legend(fontsize=8); ax.grid(alpha=.2)
                path=directory/'graficos'/f"gp_{int(winner['RoundNumber']):02d}_paradas_observadas.png"
                fig.savefig(path,dpi=150);plt.close(fig)
                case['plot_files'].append(str(path.relative_to(directory)));all_plots.append(str(path))
        cases.append(case)
        write_json(directory/f'gp_{int(winner["RoundNumber"]):02d}_vencedor.json', case)
    cohort = paired_baseline_summary(predictions)
    summaries = {}
    for name, columns in [('by_circuit', ['Circuit']), ('by_compound', ['Compound']),
                          ('by_horizon', ['Horizon']), ('by_event', ['Year', 'RoundNumber'])]:
        summaries[name] = [{**dict(zip(columns, key if isinstance(key, tuple) else [key])),
                            **paired_baseline_summary(g)}
                           for key, g in predictions.groupby(columns, observed=True)]
    age = predictions.assign(age_bucket=pd.cut(predictions.TargetTyreLife,
        bins=[-1, 5, 10, 20, 35, 100], labels=['0-5', '6-10', '11-20', '21-35', '36+']))
    summaries['by_tyre_age'] = [{'age_bucket': str(key), **paired_baseline_summary(g)}
                               for key, g in age.groupby('age_bucket', observed=True)]
    if make_plots and not predictions.empty:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        for metric, ax in zip(('mae_s', 'rmse_s'), axes):
            for method in ('general_model', 'fuel_adjusted_persistence', 'flat_recent_pace'):
                xx, yy = [], []
                for item in summaries['by_horizon']:
                    result = next(m for m in item['metrics'] if m['method'] == method)
                    xx.append(item['Horizon']); yy.append(result[metric])
                ax.plot(xx, yy, marker='o', label=method)
            ax.set_ylabel(metric.upper().replace('_S', ' (s)')); ax.set_xlabel('Horizonte (voltas)'); ax.grid(alpha=.25)
        axes[0].legend(fontsize=8); fig.suptitle('Vencedores de 2025 · modelo geral e duas referências')
        path = directory/'graficos'/'metricas_por_horizonte.png'
        fig.savefig(path, dpi=150); plt.close(fig); all_plots.append(str(path))
    report = {'schema_version': SCHEMA_VERSION, 'scope': '2025_race_winners_only',
        'training_years': [2022, 2023, 2024], 'selection_year': 2024, 'comparison_year': 2025,
        'selection_rounds': [1, 12], 'calibration_rounds': [13, 24],
        'evaluation_status': 'retrospective_previously_consulted_not_untouched',
        'n_winners': len(cases), 'general_model': general_feature_contract(),
        'winner_labels_used_as_features': False, 'fastest_lap_used_for_model_selection': False,
        'summary': cohort, **summaries, 'cases': cases,
        'plot_files': [str(Path(p).relative_to(directory)) for p in all_plots],
        'warnings': ['Only winners are evaluated; conclusions do not extend to the entire grid.',
            'Fastest eligible winner lap is selected retrospectively and is not a causal benchmark.',
            'Within-GP overlapping horizons are preserved together by the bootstrap.',
            'Physical tyre wear and optimal race strategy are not measured.']}
    write_json(directory/'comparacao_vencedores_2025.json', report)
    strategies = {'schema_version': SCHEMA_VERSION, 'status': 'exploratory_only',
        'training_years': [2022, 2023, 2024], 'comparison_year': 2025,
        'decision_lap': decision_lap, 'horizon_laps': horizon, 'available_compounds': list(compounds),
        'selection_rule': 'fixed_decision_not_chosen_using_2025_errors_or_strategy_ranking',
        'preferred_scenario': None, 'validated_optimal_strategy': False,
        'cases': [{'event': c['event'], **c['strategy_at_fixed_decision'],
                   'observed_pit_validation': c['observed_pit_validation']} for c in cases]}
    write_json(directory/'resultado_estrategia.json', strategies)
    predictions.to_csv(directory/'previsoes_vencedores_2025.csv', index=False)
    manifest.to_csv(directory/'vencedores_2025.csv', index=False)
    return json_clean(report)
