"""Validação local, sem downloads nem alterações nos dados exportados.

O manifesto antigo é evidência auxiliar: a existência e a leitura integral de
cada arquivo, suas chaves, contexto e contagens determinam a recuperação.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

TABLES = {
    "laps": ("laps.parquet", "laps"),
    "results": ("results.parquet", "results"),
    "weather": ("weather.parquet", "weather_data"),
    "track_status": ("track_status.parquet", "track_status"),
    "session_status": ("session_status.parquet", "session_status"),
    "race_control_messages": ("race_control_messages.parquet", "race_control_messages"),
    "event": ("event.parquet", "event"),
}
CIRCUIT_SECTIONS = ("corners", "marshal_lights", "marshal_sectors")
LAP_DURATIONS = ("LapTime", "Sector1Time", "Sector2Time", "Sector3Time")
LAP_TIMESTAMPS = (
    "Time", "LapStartTime", "Sector1SessionTime", "Sector2SessionTime",
    "Sector3SessionTime", "PitInTime", "PitOutTime",
)
HEALTHY_STATES = {"complete", "recovered", "unavailable"}


def read_json(path: Path) -> dict:
    def reject_constant(token: str) -> None:
        raise ValueError(f"Constante JSON não finita: {token}")

    def unique_keys(pairs: list) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Chave JSON duplicada: {key}")
            result[key] = value
        return result

    value = json.loads(path.read_text(encoding="utf-8"),
                       parse_constant=reject_constant, object_pairs_hook=unique_keys)
    if not isinstance(value, dict):
        raise ValueError("O documento JSON deve ser um objeto")
    return value


def read_manifest(target: Path) -> tuple[dict, list[str]]:
    path = target / "manifest.json"
    if not path.exists():
        return {}, ["manifest.json ausente; estado reconstruído pelos arquivos"]
    try:
        value = read_json(path)
        if not isinstance(value.get("datasets", {}), dict):
            raise ValueError("datasets deve ser um objeto")
        if not isinstance(value.get("errors", []), list):
            raise ValueError("errors deve ser uma lista")
        for name, entry in value.get("datasets", {}).items():
            if not isinstance(entry, dict):
                raise ValueError(f"Entrada inválida em datasets: {name}")
            for field in ("rows", "expected_rows"):
                if field in entry and (type(entry[field]) is not int or entry[field] < 0):
                    raise ValueError(f"Contagem inválida: {name}.{field}")
            if "schema" in entry and not isinstance(entry["schema"], dict):
                raise ValueError(f"Schema inválido: {name}")
        return value, []
    except (OSError, ValueError) as exc:
        return {}, [f"manifest.json inválido; estado reconstruído pelos arquivos: {exc}"]


def required_columns(name: str, columns: Any = ()) -> set[str]:
    required = {"Year", "RoundNumber"}
    if name == "laps":
        required.update(("DriverNumber", "LapNumber", "LapStartTime", "Time",
                         "EventName", "Circuit", "TotalLapsScheduled", "MaxObservedLap"))
        required.update(f"{col}Seconds" for col in LAP_DURATIONS + LAP_TIMESTAMPS if col in columns)
        required.update(flag for flag, col in (("PitIn", "PitInTime"), ("PitOut", "PitOutTime"))
                        if col in columns)
    elif name.startswith("telemetry_"):
        required.update(("DriverNumber", "LapNumber", "SessionTime", "Date", "Time"))
        required.update(("Speed",) if name.startswith("telemetry_car_") else ("X", "Y", "Z"))
    elif name == "results":
        required.add("DriverNumber")
    elif name == "event":
        required.update(("Location", "EventName"))
    elif name.startswith("circuit_"):
        required.update(("Number", "Letter", "X", "Y"))
    else:
        required.add("Time")
    return required


def match_keys(name: str, columns: Any) -> list[str]:
    """Chaves de correspondência; nenhuma deduplicação destrutiva é aplicada."""
    if name == "laps":
        return ["DriverNumber", "LapNumber"]
    if name.startswith("telemetry_"):
        return ["DriverNumber", "Date"]
    if name == "results":
        return ["DriverNumber"]
    if name == "event":
        return ["Year", "RoundNumber"]
    if name == "schedule":
        return ["RoundNumber"]
    if name.startswith("circuit_"):
        return ["Number", "Letter"]
    if name == "race_control_messages":
        return [c for c in ("Time", "Category", "Message", "Status", "Flag", "Scope",
                             "Sector", "RacingNumber", "Lap") if c in columns]
    if name in {"session_status", "track_status"}:
        return ["Time", "Status"]
    return ["Time"]


def key_index(frame: pd.DataFrame, keys: list[str]) -> pd.MultiIndex:
    missing = set(keys) - set(frame.columns)
    if missing:
        raise ValueError(f"Sem chave estável de correspondência: {sorted(missing)}")
    data = frame[keys].copy()
    if "DriverNumber" in data:
        data["DriverNumber"] = data["DriverNumber"].astype("string")
    return pd.MultiIndex.from_frame(data)


def frame_issues(frame: pd.DataFrame, name: str, year: int, round_number: int,
                 previous: dict | None = None, driver: str | None = None,
                 *, allow_empty: bool = False) -> list[str]:
    previous = previous or {}
    issues = []
    required = required_columns(name, frame.columns) | set(previous.get("schema", {}))
    missing = sorted(required - set(frame.columns))
    if missing:
        issues.append(f"Colunas ausentes: {', '.join(missing)}")
    if frame.empty and not allow_empty:
        issues.append("Arquivo sem registros; disponibilidade da fonte precisa ser verificada")
    expected_rows = max(previous.get("rows", 0) or 0, previous.get("expected_rows", 0) or 0)
    if len(frame) < expected_rows:
        issues.append(f"Contagem inferior à registrada: {len(frame)} < {expected_rows}")
    for col, value in (("Year", year), ("RoundNumber", round_number)):
        if col in frame and (frame[col].isna().any() or not frame[col].eq(value).all()):
            issues.append(f"{col} incompatível com o evento {value}")
    if driver is not None and "DriverNumber" in frame:
        if frame["DriverNumber"].isna().any() or not frame["DriverNumber"].astype("string").eq(driver).all():
            issues.append(f"DriverNumber incompatível com o arquivo do piloto {driver}")
    if name == "laps" or name == "results" or name.startswith("telemetry_"):
        keys = match_keys(name, frame.columns)
        if set(keys).issubset(frame.columns):
            if frame[keys].isna().any().any():
                issues.append("Chave de registros contém valores ausentes")
            if key_index(frame, keys).has_duplicates:
                issues.append("Chave de registros duplicada; original preservado")
    temporal = []
    if name == "laps":
        temporal = [c for c in LAP_DURATIONS + LAP_TIMESTAMPS if c in frame]
    elif name.startswith("telemetry_"):
        temporal = [c for c in ("SessionTime", "Time") if c in frame]
    for col in temporal:
        if not pd.api.types.is_timedelta64_dtype(frame[col]):
            issues.append(f"{col}: duração nativa não está em timedelta")
    if name.startswith("telemetry_") and "Date" in frame:
        if not pd.api.types.is_datetime64_any_dtype(frame["Date"]):
            issues.append("Date: timestamp nativo não está em datetime")
    return issues


def json_issues(value: dict, name: str, year: int, round_number: int) -> list[str]:
    if name == "circuit_info":
        return [] if "rotation_degrees" in value else ["Campo rotation_degrees ausente"]
    required = {"Year", "RoundNumber", "SessionName", "TotalLapsScheduled", "SessionStartTime",
                "T0Date", "SessionDate", "FastF1Version", "Event"}
    issues = [f"Campos ausentes: {', '.join(sorted(required - value.keys()))}"] if required - value.keys() else []
    for col, expected in (("Year", year), ("RoundNumber", round_number)):
        if col in value and value[col] != expected:
            issues.append(f"{col} incompatível com o evento {expected}")
    if "Event" in value and not isinstance(value["Event"], dict):
        issues.append("Event deve ser um objeto")
    if value.get("SessionStartTime") is not None and not isinstance(value["SessionStartTime"], (int, float)):
        issues.append("SessionStartTime deve representar segundos numéricos")
    for col in ("T0Date", "SessionDate"):
        if value.get(col) is not None:
            try:
                if not isinstance(value[col], str) or pd.isna(pd.Timestamp(value[col])):
                    raise ValueError("timestamp ausente ou não textual")
            except (TypeError, ValueError):
                issues.append(f"{col} deve ser um timestamp ISO 8601")
    return issues


def inspect_dataset(target: Path, name: str, relative: str, year: int, round_number: int,
                    previous: dict | None = None, driver: str | None = None) -> dict:
    previous = previous if isinstance(previous, dict) else {}
    path = target / relative
    result = {"file": relative}
    if not path.exists():
        if (previous.get("status") == "unavailable" and previous.get("availability_verified") is True
                and name != "laps"):
            return {**previous, "file": relative, "state": "unavailable"}
        return {**result, "status": "missing", "state": "missing", "issues": ["Arquivo ausente"]}
    try:
        if path.suffix == ".json":
            issues = json_issues(read_json(path), name, year, round_number)
        else:
            parquet = pq.ParquetFile(path)
            # Lê todas as páginas, não apenas o footer; um arquivo por vez.
            frame = parquet.read().to_pandas()
            result.update(rows=len(frame), schema={f.name: str(f.type) for f in parquet.schema_arrow})
            issues = frame_issues(frame, name, year, round_number, previous, driver)
        if (path.suffix == ".parquet" and result.get("rows") == 0 and
                previous.get("status") == "unavailable" and previous.get("availability_verified") is True
                and not frame_issues(frame, name, year, round_number, previous, driver, allow_empty=True)):
            return {**previous, **result, "state": "unavailable"}
        if previous.get("needs_recovery") or previous.get("state") == "partial" or previous.get("status") == "partial":
            issues.append(previous.get("error", "Recuperação anterior ainda pendente"))
        result.update(status="partial" if issues else "exported", state="partial" if issues else "complete")
        if issues:
            result["issues"] = issues
        return result
    except (OSError, ValueError, TypeError) as exc:
        return {**result, "status": "failed", "state": "error", "issues": [f"Arquivo ilegível: {exc}"]}


def dataset_paths(drivers: list[str], include_telemetry: bool) -> dict[str, str]:
    paths = {name: spec[0] for name, spec in TABLES.items()}
    paths.update(session_metadata="session_metadata.json", circuit_info="circuit_info.json")
    paths.update({f"circuit_{section}": f"circuit/{section}.parquet" for section in CIRCUIT_SECTIONS})
    if include_telemetry:
        paths.update({f"telemetry_{kind}_{driver}": f"telemetry/{kind}/driver_{driver}.parquet"
                      for kind in ("car", "position") for driver in drivers})
    return paths


def inspect_export(target: Path, year: int, round_number: int, *,
                   include_telemetry: bool = True, previous: dict | None = None) -> dict:
    if previous is None:
        previous, warnings = read_manifest(target)
    else:
        warnings = []
    old_datasets = previous.get("datasets", {})
    drivers = set()
    laps_path = target / "laps.parquet"
    if laps_path.exists():
        try:
            table = pq.ParquetFile(laps_path).read(columns=["DriverNumber"])
            drivers.update(str(d) for d in table.to_pandas()["DriverNumber"].dropna().unique())
        except (OSError, ValueError, KeyError):
            pass  # Leitura completa abaixo registra o erro e mantém a recuperação pendente.
    for kind in ("car", "position"):
        drivers.update(p.stem.removeprefix("driver_") for p in (target / "telemetry" / kind).glob("driver_*.parquet"))
    # O inventário anterior também revela um piloto cujo único arquivo desapareceu.
    for name in old_datasets:
        if name.startswith(("telemetry_car_", "telemetry_position_")):
            drivers.add(name.split("_", 2)[2])
    drivers = sorted(drivers)
    paths = dataset_paths(drivers, include_telemetry)
    datasets = {}
    for name, relative in paths.items():
        driver = name.split("_", 2)[2] if name.startswith("telemetry_") else None
        datasets[name] = inspect_dataset(target, name, relative, year, round_number,
                                         old_datasets.get(name), driver)
    return {"datasets": datasets, "drivers": drivers, "warnings": warnings,
            "complete": bool(drivers) and all(e["state"] in HEALTHY_STATES for e in datasets.values())}


def merge_incremental(existing: pd.DataFrame, incoming: pd.DataFrame, name: str) -> pd.DataFrame:
    """Acrescenta linhas/campos e preenche ausências; conflitos abortam a escrita.

    A ordem e todos os valores não nulos do original são preservados. Casts que
    alterariam valores ou tipos de colunas existentes não são aceitos.
    """
    existing = existing.reset_index(drop=True)
    incoming = incoming.reset_index(drop=True)
    if existing.empty:
        return incoming
    keys = match_keys(name, set(existing) & set(incoming))
    old_index, new_index = key_index(existing, keys), key_index(incoming, keys)
    if old_index.has_duplicates or new_index.has_duplicates:
        raise ValueError("Correspondência ambígua: chaves duplicadas; reconstrução requer revisão")
    if existing[[k for k in keys if k != "Letter"]].isna().any().any():
        raise ValueError("Correspondência insegura: chave histórica ausente")
    positions = new_index.get_indexer(old_index)
    aligned = incoming.reindex(positions).reset_index(drop=True)
    result = existing.copy()
    # Esta contagem deriva do próprio conjunto: uma volta adicional comprova
    # que o máximo do arquivo parcial precisa acompanhar a extensão das linhas.
    extend_laps = (name == "laps" and "MaxObservedLap" in existing and
                   incoming["LapNumber"].max() > existing["LapNumber"].max())
    for col in incoming:
        if col not in existing:
            if (positions < 0).any():
                raise ValueError(f"Não é possível acrescentar {col}: registros históricos sem correspondência")
            result[col] = aligned[col]
            continue
        if extend_laps and col == "MaxObservedLap":
            continue
        both = existing[col].notna() & aligned[col].notna()
        if not existing.loc[both, col].eq(aligned.loc[both, col]).all():
            raise ValueError(f"Conflito em {col}; valores históricos preservados")
        fill = existing[col].isna() & aligned[col].notna()
        if fill.any():
            result.loc[fill, col] = aligned.loc[fill, col]
    new_rows = incoming.loc[~new_index.isin(old_index)]
    if not new_rows.empty:
        result = pd.concat([result, new_rows], ignore_index=True, sort=False)
    if extend_laps:
        result["MaxObservedLap"] = int(result["LapNumber"].max())
    for col, dtype in existing.dtypes.items():
        before = result[col]
        try:
            cast = before.astype(dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Atualização alteraria o tipo histórico de {col}: {dtype}") from exc
        present = before.notna()
        if not before[present].eq(cast[present]).all():
            raise ValueError(f"Conversão com perda em {col}; original preservado")
        result[col] = cast
    if key_index(result, keys).has_duplicates:
        raise ValueError("Atualização introduziria duplicatas")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).parent / "raw_detailed")
    parser.add_argument("--no-telemetry", action="store_true")
    args = parser.parse_args(argv)
    reports = []
    for target in sorted(args.root.glob("*/*/round*")):
        if target.is_dir() and target.name[5:].isdigit() and target.parent.parent.name.isdigit():
            result = inspect_export(target, int(target.parent.parent.name), int(target.name[5:]),
                                    include_telemetry=not args.no_telemetry)
            reports.append({"directory": str(target), **result})
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    return 0 if reports and all(r["complete"] for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
