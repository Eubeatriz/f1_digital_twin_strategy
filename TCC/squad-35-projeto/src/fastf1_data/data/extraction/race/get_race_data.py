"""Extração FastF1 por corrida, recuperável por dataset e por piloto.

Reexecute o mesmo comando para retomar falhas. Arquivos válidos são preservados;
datas JSON usam ISO 8601 e durações JSON usam segundos numéricos.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

if not __package__:
    # A execução direta inclui apenas race no sys.path; incluir a raiz do pacote.
    for package_dir in Path(__file__).resolve().parents:
        if package_dir.name == "fastf1_data":
            sys.path.insert(0, str(package_dir.parent))
            break

try:
    from fastf1_data.data.extraction import fastf1_client
    from fastf1_data.data.extraction.race import validate_export as validation
except ModuleNotFoundError as exc:
    # Permite executar o arquivo baixado isoladamente, ao lado do cliente.
    if exc.name not in {"fastf1_data", "fastf1_data.data", "fastf1_data.data.extraction"}:
        raise
    import fastf1_client  # type: ignore[no-redef]
    import validate_export as validation  # type: ignore[no-redef]

log = logging.getLogger("fastf1_export")
SCHEMA_VERSION = 2
DEFAULT_YEARS = (2022, 2023, 2024, 2025)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "raw_detailed"
DEFAULT_CACHE_DIR = fastf1_client.DEFAULT_CACHE_DIR


class ManifestWriteError(OSError):
    """Falha no índice de execução; não invalida um dataset já confirmado."""


# Conservar os timestamps originais em Timedelta/Datetime; versões em segundos
# são redundâncias de conveniência, NÃO novas estimativas de estratégia.
LAP_DURATIONS = validation.LAP_DURATIONS
LAP_TIMESTAMPS = validation.LAP_TIMESTAMPS


def safe_name(name: str) -> str:
    name = re.sub(r"[^\w\s-]", "", str(name), flags=re.UNICODE)
    return re.sub(r"\s+", "_", name.strip()) or "unknown"


def _json_default(value: Any) -> Any:
    return _clean_json(value)


def _clean_json(value: Any) -> Any:
    """Datas ISO 8601 (com fuso original), durações em segundos, ausências null.

    Os tipos temporais NumPy precisam preceder np.integer/np.generic: .item()
    pode retornar datetime.timedelta ou inteiros em nanossegundos. Arrays
    temporais também não podem passar por .tolist() pelo mesmo motivo.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.datetime64):
        return None if np.isnat(value) else str(np.datetime_as_string(value, unit="auto"))
    if isinstance(value, np.timedelta64):
        if np.isnat(value):
            return None
        try:
            return float(value / np.timedelta64(1, "s"))
        except TypeError as exc:
            raise TypeError("Duração NumPy em meses/anos não tem conversão fixa para segundos") from exc
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, pd.Timedelta):
        return float(value.asm8 / np.timedelta64(1, "s"))
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            key = str(key)
            if key in result:
                raise ValueError(f"Chaves JSON coincidem após conversão: {key}")
            result[key] = _clean_json(item)
        return result
    if isinstance(value, np.ndarray):
        return _clean_json(value[()]) if value.ndim == 0 else [_clean_json(v) for v in value]
    if isinstance(value, (list, tuple, pd.Index)):
        return [_clean_json(v) for v in value]
    if isinstance(value, pd.Series):
        return _clean_json(value.to_dict())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            return None
        converted = float(value)
        if not np.isfinite(converted):
            raise ValueError("Número válido excede a representação numérica JSON suportada")
        return converted
    if isinstance(value, str):
        return value
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Não serializável em JSON: {type(value).__name__}")


@contextmanager
def _temporary(destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(descriptor)
    temp = Path(name)
    try:
        yield temp
    finally:
        # Nunca remove .tmp deixados por outro processo/interrupção anterior.
        temp.unlink(missing_ok=True)


def _replace_validated(temp: Path, destination: Path, *, backup: bool) -> None:
    if backup and destination.exists():
        previous = destination.with_name(f"{destination.name}.bak.{uuid4().hex}")
        shutil.copy2(destination, previous)
        with previous.open("r+b") as stream:
            os.fsync(stream.fileno())
        log.info("Backup preservado: %s", previous)
    os.replace(temp, destination)


def atomic_json(value: dict, destination: Path, *, backup: bool = False) -> None:
    clean = _clean_json(value)
    with _temporary(destination) as temp:
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(clean, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        if validation.read_json(temp) != clean:
            raise ValueError("JSON gravado diverge do conteúdo preparado")
        _replace_validated(temp, destination, backup=backup)


def _parquet_ready(data: pd.DataFrame) -> pd.DataFrame:
    """Converte objetos aninhados para JSON sem alterar os canais temporais."""
    data = pd.DataFrame(data).copy().reset_index(drop=True)
    for col in data.select_dtypes(include=["object"]).columns:
        series = data[col]
        nested = series.map(lambda x: isinstance(x, (dict, list, tuple, set)))
        if nested.any():
            data[col] = series.map(
                lambda x: json.dumps(_clean_json(list(x) if isinstance(x, set) else x),
                                     ensure_ascii=False, allow_nan=False)
                if isinstance(x, (dict, list, tuple, set)) else x
            ).astype("string")
    return data


def atomic_parquet(frame: pd.DataFrame, destination: Path) -> int:
    ready = _parquet_ready(frame)
    with _temporary(destination) as temp:
        ready.to_parquet(temp, index=False, engine="pyarrow", compression="zstd")
        restored = pd.read_parquet(temp, engine="pyarrow")
        expected, actual = ready, restored
        timezone_columns = [col for col in ready if isinstance(ready[col].dtype, pd.DatetimeTZDtype)]
        if timezone_columns:
            expected, actual = ready.copy(), restored.copy()
            for col in timezone_columns:
                if (not isinstance(actual[col].dtype, pd.DatetimeTZDtype) or
                        expected[col].dtype.unit != actual[col].dtype.unit):
                    raise ValueError(f"Tipo ou precisão temporal alterados ao gravar {col}")
                before = [None if pd.isna(x) else x.isoformat() for x in expected[col]]
                after = [None if pd.isna(x) else x.isoformat() for x in actual[col]]
                if before != after:
                    raise ValueError(f"Horário local ou fuso alterado ao gravar {col}")
                # datetime.timezone e pytz.FixedOffset podem descrever o mesmo
                # offset. A comparação acima confirma a semântica local; UTC
                # uniformiza apenas as cópias usadas para validar o roundtrip.
                expected[col] = expected[col].dt.tz_convert("UTC")
                actual[col] = actual[col].dt.tz_convert("UTC")
        pd.testing.assert_frame_equal(expected, actual, check_exact=True)
        with temp.open("r+b") as stream:
            os.fsync(stream.fileno())
        _replace_validated(temp, destination, backup=True)
        return len(ready)


def _context_table(table: pd.DataFrame | None, year: int, round_number: int) -> pd.DataFrame:
    """Inclui chaves do evento em tabelas independentes."""
    df = pd.DataFrame() if table is None else pd.DataFrame(table).copy().reset_index(drop=True)
    if "RoundNumber" in df:
        df["RoundNumber"] = round_number
    else:
        df.insert(0, "RoundNumber", round_number)
    if "Year" in df:
        df["Year"] = year
    else:
        df.insert(0, "Year", year)
    return df


def _readable_number(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def prepare_laps(session: Any, year: int, round_number: int) -> pd.DataFrame:
    """Todas as colunas nativas de session.laps + identificadores e conversões simples.

    A granularidade é 1 piloto / volta. Não junta clima da volta futura,
    não calcula gaps, estimativas de combustível ou tendências de pneus.
    """
    laps = pd.DataFrame(session.laps).copy().reset_index(drop=True)
    if laps.empty:
        raise ValueError("session.laps vazio: a corrida não pode ser exportada.")
    for col in ("LapNumber", "DriverNumber", "LapStartTime", "Time"):
        if col not in laps.columns:
            raise ValueError(f"Coluna crítica ausente em session.laps: {col}")
    if laps[["DriverNumber", "LapNumber"]].isna().any().any():
        log.warning("Voltas com identificadores ausentes em %s/%s.", year, round_number)
    if laps.duplicated(["DriverNumber", "LapNumber"]).any():
        raise ValueError("Chave DriverNumber + LapNumber duplicada: exportação suspensa.")

    laps["DriverNumber"] = laps["DriverNumber"].astype("string")
    event = session.event
    laps.insert(0, "Circuit", str(event.get("Location", "")))
    laps.insert(0, "EventName", str(event.get("EventName", "")))
    laps.insert(0, "RoundNumber", round_number)
    laps.insert(0, "Year", year)
    laps["TotalLapsScheduled"] = _readable_number(getattr(session, "total_laps", None))
    laps["MaxObservedLap"] = _readable_number(laps["LapNumber"].max())

    for col in LAP_DURATIONS + LAP_TIMESTAMPS:
        if col in laps.columns:
            laps[f"{col}Seconds"] = pd.to_timedelta(laps[col], errors="coerce").dt.total_seconds()

    for col, source in (("PitIn", "PitInTime"), ("PitOut", "PitOutTime")):
        if source in laps:
            laps[col] = laps[source].notna()

    # Preservar a ordem temporal de cada piloto ao armazenar.
    return laps.sort_values(["DriverNumber", "LapNumber"], kind="stable", na_position="last").reset_index(drop=True)


def associate_samples_with_laps(samples: pd.DataFrame, laps: pd.DataFrame,
                                driver_number: str) -> pd.DataFrame:
    """Anexa LapNumber usando apenas timestamps e intervalos do mesmo piloto.

    Atribuição: LapStartTime < SessionTime <= Time. Amostras fora de uma volta
    identificável continuam no Parquet, com LapNumber nulo.
    Não interpola os sinais de car_data / pos_data.
    """
    data = pd.DataFrame(samples).copy().reset_index(drop=True)
    data["LapNumber"] = pd.Series(pd.NA, index=data.index, dtype="Int64")
    if data.empty or "SessionTime" not in data:
        return data
    wanted = {"DriverNumber", "LapNumber", "LapStartTime", "Time"}
    if not wanted.issubset(laps.columns):
        return data

    windows = laps.loc[laps["DriverNumber"].astype("string") == str(driver_number),
                       ["LapStartTime", "Time", "LapNumber"]].copy()
    windows["LapStartTime"] = pd.to_timedelta(windows["LapStartTime"], errors="coerce")
    windows["Time"] = pd.to_timedelta(windows["Time"], errors="coerce")
    windows = windows.dropna(subset=["LapStartTime", "Time", "LapNumber"])
    windows = windows.loc[windows["Time"].gt(windows["LapStartTime"])]
    if windows.empty:
        return data
    windows = windows.rename(columns={"Time": "LapEndTime"})
    windows = windows.sort_values("LapStartTime", kind="stable")

    times = pd.to_timedelta(data["SessionTime"], errors="coerce")
    left = pd.DataFrame({"SessionTime": times, "_row": np.arange(len(data))})
    left = left.dropna(subset=["SessionTime"]).sort_values("SessionTime", kind="stable")
    if left.empty:
        return data

    matched = pd.merge_asof(left, windows, left_on="SessionTime",
                            right_on="LapStartTime", direction="backward",
                            allow_exact_matches=False)
    belongs = matched["LapNumber"].notna() & matched["SessionTime"].le(matched["LapEndTime"])
    if belongs.any():
        idx = matched.loc[belongs, "_row"].to_numpy(dtype=int)
        vals = matched.loc[belongs, "LapNumber"].astype("int64").to_numpy()
        data.loc[idx, "LapNumber"] = vals
    return data


def prepare_telemetry(samples: Any, laps: pd.DataFrame, year: int,
                      round_number: int, driver_number: str) -> pd.DataFrame:
    """Preserva todos os canais originais da fonte + chaves do evento/volta."""
    data = associate_samples_with_laps(pd.DataFrame(samples), laps, str(driver_number))
    data.insert(0, "DriverNumber", str(driver_number))
    data.insert(0, "RoundNumber", round_number)
    data.insert(0, "Year", year)
    # Time é relativo ao recorte; SessionTime e Date são as referências
    # apropriadas para sincronizar dados entre fontes.
    return data


def _session_metadata(session: Any, year: int, round_number: int) -> dict:
    fields = {
        "Year": year,
        "RoundNumber": round_number,
        "SessionName": getattr(session, "name", "Race"),
        "TotalLapsScheduled": _readable_number(getattr(session, "total_laps", None)),
        "SessionStartTime": getattr(session, "session_start_time", None),
        "T0Date": getattr(session, "t0_date", None),
        "SessionDate": getattr(session, "date", None),
        "FastF1Version": getattr(__import__("fastf1"), "__version__", "unknown"),
        "Event": dict(session.event),
    }
    optional = getattr(session, "session_info", None)
    if isinstance(optional, dict):
        fields["SessionInfo"] = optional
    return fields


def _target_directory(root: Path, year: int, round_number: int, event: Any) -> Path:
    matches = sorted(p for p in (root / str(year)).glob(f"*/round{round_number:02d}") if p.is_dir())
    if len(matches) > 1:
        raise ValueError(f"Mais de um diretório para {year}/{round_number}: {matches}; preservados")
    if matches:
        return matches[0]  # Uma mudança de Location não cria uma segunda cópia.
    return root / str(year) / safe_name(str(event.get("Location", "unknown"))) / f"round{round_number:02d}"


@contextmanager
def _race_lock(target: Path):
    """Lock do SO: liberado automaticamente mesmo após interrupção do processo."""
    target.mkdir(parents=True, exist_ok=True)
    with (target / ".export.lock").open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _local_upgrade(frame: pd.DataFrame, name: str, year: int, round_number: int,
                   event: Any, target: Path, driver: str | None = None) -> pd.DataFrame:
    """Acrescenta somente campos ausentes dedutíveis dos registros locais."""
    frame = frame.copy()
    for col, value in (("Year", year), ("RoundNumber", round_number), ("DriverNumber", driver)):
        if col not in frame and value is not None:
            frame[col] = value
    if name == "laps":
        for col, value in (("Circuit", event.get("Location")), ("EventName", event.get("EventName"))):
            if col not in frame and value is not None:
                frame[col] = str(value)
        if "MaxObservedLap" not in frame and "LapNumber" in frame:
            frame["MaxObservedLap"] = _readable_number(frame["LapNumber"].max())
        if "TotalLapsScheduled" not in frame:
            try:
                metadata = validation.read_json(target / "session_metadata.json")
                if "TotalLapsScheduled" in metadata:
                    frame["TotalLapsScheduled"] = metadata["TotalLapsScheduled"]
            except (OSError, ValueError):
                pass
        for col in LAP_DURATIONS + LAP_TIMESTAMPS:
            if col in frame and f"{col}Seconds" not in frame:
                if pd.api.types.is_timedelta64_dtype(frame[col]):
                    frame[f"{col}Seconds"] = frame[col].dt.total_seconds()
        for flag, col in (("PitIn", "PitInTime"), ("PitOut", "PitOutTime")):
            if flag not in frame and col in frame:
                frame[flag] = frame[col].notna()
    elif name.startswith("telemetry_") and "LapNumber" not in frame:
        laps_path = target / "laps.parquet"
        if laps_path.exists() and driver is not None:
            frame = associate_samples_with_laps(frame, pd.read_parquet(laps_path), driver)
    return frame


def _merge_json(existing: dict, incoming: dict) -> dict:
    result = deepcopy(existing)
    for key, value in incoming.items():
        if key not in result or result[key] is None:
            result[key] = value
        elif isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _merge_json(result[key], value)
        elif value is not None and result[key] != value:
            raise ValueError(f"Conflito no campo JSON {key}; original preservado")
    return result


def _session_event(target: Path, year: int, round_number: int) -> dict | None:
    """Usa o evento individual: calendários Parquet uniformizam fusos por coluna.

    A data LOCAL determina o diretório da API FastF1, inclusive em corridas
    noturnas. Reusar a linha do calendário pode mudar o dia dessa sessão.
    Sem evento individual confiável, get_session consulta a fonte pelo cache.
    """
    path = target / "event.parquet"
    try:
        frame = pd.read_parquet(path)
        problems = validation.frame_issues(frame, "event", year, round_number)
        if len(frame) != 1 or problems:
            raise ValueError("Evento individual inválido: " + "; ".join(problems))
        event = frame.iloc[0].to_dict()
        required = {"EventDate", "F1ApiSupport"} | {f"Session{i}" for i in range(1, 6)}
        if not required.issubset(event):
            raise ValueError("Evento individual sem os campos de calendário do FastF1")
        races = [f"Session{i}" for i in range(1, 6) if event[f"Session{i}"] == "Race"]
        if len(races) != 1:
            raise ValueError("Evento individual sem identificação única da corrida")
        for key in ("EventDate", f"{races[0]}Date", f"{races[0]}DateUtc"):
            if not isinstance(event.get(key), (pd.Timestamp, datetime)) or pd.isna(event[key]):
                raise ValueError(f"Evento individual sem timestamp válido em {key}")
        log.info("%s / %s | Carregando sessão com datas e fuso de event.parquet.", year, round_number)
        return event
    except (OSError, ValueError, TypeError) as exc:
        log.info("%s / %s | Consultando evento da fonte com cache: %s", year, round_number, exc)
        return None


def export_race(session: Any, year: int, round_number: int, root: Path,
                *, include_telemetry: bool = True, force: bool = False,
                event: Any = None) -> dict:
    """Retoma por arquivo; session=None carrega a fonte somente se necessária.

    A assinatura anterior continua válida. O calendário local identifica a
    corrida sem carregar o FastF1; a sessão usa o evento individual com fuso local.
    """
    event = session.event if event is None and session is not None else event
    if event is None:
        raise ValueError("Uma sessão ou os dados do evento são necessários")
    target = _target_directory(Path(root), year, round_number, event)
    with _race_lock(target):
        return _recover_race(session, year, round_number, target, event, include_telemetry, force)


def _recover_race(session: Any, year: int, round_number: int, target: Path,
                  event: Any, include_telemetry: bool, force: bool) -> dict:
    manifest_file = target / "manifest.json"
    old, notes = validation.read_manifest(target)
    inventory = validation.inspect_export(target, year, round_number,
                                           include_telemetry=include_telemetry, previous=old)
    manifest = deepcopy(old)
    manifest.update(schema_version=old.get("schema_version", SCHEMA_VERSION), recovery_version=1,
                    year=year, round_number=round_number, event_name=str(event.get("EventName", "")),
                    include_telemetry=include_telemetry, datasets=deepcopy(old.get("datasets", {})))
    manifest["completion_policy"] = "all_requested_files_valid_or_source_unavailable_verified; laps_required"
    manifest["recovery_notes"] = list(dict.fromkeys(old.get("recovery_notes", []) + notes))
    last_saved = deepcopy(old)
    backup_manifest = manifest_file.exists() and not old
    drivers = inventory["drivers"]
    paths = validation.dataset_paths(drivers, include_telemetry)

    def record(name: str, entry: dict, action: str | None = None) -> None:
        prior = manifest["datasets"].get(name, {})
        prior = prior if isinstance(prior, dict) else {}
        result = {**prior, **entry}
        if entry["state"] == "complete":
            for key in ("issues", "error", "needs_recovery", "availability_verified", "reason", "expected_rows"):
                result.pop(key, None)
            result["state"] = "recovered" if (action and old) or prior.get("state") == "recovered" else "complete"
        elif entry["state"] == "unavailable":
            for key in ("issues", "error", "needs_recovery", "expected_rows"):
                result.pop(key, None)
        if entry["state"] not in validation.HEALTHY_STATES and (prior.get("rows", 0) or 0) > (entry.get("rows", prior.get("rows", 0)) or 0):
            result["expected_rows"] = max(prior["rows"], prior.get("expected_rows", 0) or 0)
        result["last_action"] = action or prior.get("last_action", "preserved" if entry["state"] == "complete" else "pending")
        before = {k: v for k, v in prior.items() if k != "updated_at"}
        after = {k: v for k, v in result.items() if k != "updated_at"}
        if before != after:
            result["updated_at"] = datetime.now(timezone.utc).isoformat()
        manifest["datasets"][name] = result

    def pending(name: str) -> bool:
        return force or manifest["datasets"].get(name, {}).get("state") not in validation.HEALTHY_STATES

    def checkpoint() -> None:
        nonlocal last_saved, backup_manifest
        errors, warnings = [], []
        for name in paths:
            entry = manifest["datasets"].get(name, {})
            if entry.get("state") not in validation.HEALTHY_STATES:
                reason = entry.get("error") or "; ".join(entry.get("issues", [])) or "Dataset pendente"
                errors.append(f"{name}: {reason}")
            elif entry.get("state") == "unavailable":
                warnings.append(f"{name}: {entry.get('reason', 'Fonte sem registros')}")
        if not drivers:
            errors.append("laps: nenhum piloto identificado")
        if last_saved.get("errors") and last_saved["errors"] != errors:
            history = manifest.setdefault("error_history", [])
            if not any(item.get("errors") == last_saved["errors"] for item in history):
                history.append({"recorded_at": last_saved.get("updated_at") or datetime.now(timezone.utc).isoformat(),
                                "errors": last_saved["errors"]})
        manifest.update(errors=errors, warnings=warnings, complete=not errors)
        if include_telemetry:
            summary = {}
            for kind in ("car", "position"):
                entries = {d: manifest["datasets"].get(f"telemetry_{kind}_{d}", {}) for d in drivers}
                summary[kind] = {
                    "expected_drivers": drivers,
                    "drivers_with_files": [d for d, e in entries.items() if e.get("state") in {"complete", "recovered"}],
                    "missing_drivers": [d for d, e in entries.items() if e.get("state") not in validation.HEALTHY_STATES],
                    "unavailable_drivers": [d for d, e in entries.items() if e.get("state") == "unavailable"],
                    "driver_count": sum(e.get("state") in {"complete", "recovered"} for e in entries.values()),
                }
            manifest["telemetry_summary"] = summary
            manifest["datasets"].pop("telemetry", None)
        else:
            manifest["datasets"]["telemetry"] = {"status": "skipped_by_request"}
        candidate = {k: v for k, v in manifest.items() if k != "updated_at"}
        before = {k: v for k, v in last_saved.items() if k != "updated_at"}
        if candidate != before:
            manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
            try:
                atomic_json(manifest, manifest_file, backup=backup_manifest)
            except Exception as exc:
                raise ManifestWriteError(f"Falha gravando {manifest_file}: {exc}") from exc
            last_saved = deepcopy(manifest)
            backup_manifest = False

    for name, observed in inventory["datasets"].items():
        record(name, observed)
        if observed["state"] == "complete":
            log.info("%s / %s | %s já existe e está válido. Preservado.", year, round_number, paths[name])
        elif observed["state"] != "unavailable":
            log.warning("%s / %s | %s: %s", year, round_number, paths[name], "; ".join(observed.get("issues", [])))
    checkpoint()

    def failure(name: str, exc: Exception) -> None:
        if isinstance(exc, ManifestWriteError):
            raise exc
        record(name, {"status": "failed", "state": "error", "file": paths[name],
                      "error": f"{type(exc).__name__}: {exc}", "needs_recovery": True}, "pending")
        log.error("%s / %s | %s | Erro pendente: %s", year, round_number, paths[name], exc)
        checkpoint()

    def unavailable(name: str) -> None:
        previous = manifest["datasets"].get(name, {})
        if name == "laps" or previous.get("rows", 0) or previous.get("expected_rows", 0):
            raise ValueError("Fonte não devolveu registros obrigatórios ou anteriormente exportados")
        record(name, {"status": "unavailable", "state": "unavailable", "file": paths[name], "rows": 0,
                      "availability_verified": True, "reason": "Consulta bem-sucedida; fonte sem registros"}, "source_unavailable")
        log.warning("%s / %s | %s indisponível na fonte.", year, round_number, paths[name])
        checkpoint()

    def emit_frame(name: str, frame: pd.DataFrame) -> None:
        nonlocal drivers
        if frame.empty:
            unavailable(name)
            return
        path = target / paths[name]
        prior = manifest["datasets"].get(name, {})
        driver = name.split("_", 2)[2] if name.startswith("telemetry_") else None
        action = "created"
        original = None
        changes = {}
        frame = _parquet_ready(frame)
        if path.exists():
            action = "rebuilt"
            if not force:
                try:
                    existing = pd.read_parquet(path)
                except (OSError, ValueError, TypeError):
                    existing = None
                if existing is not None:
                    original = existing
                    existing = _local_upgrade(existing, name, year, round_number, event, target, driver)
                    frame = validation.merge_incremental(existing, frame, name)
                    action = "complemented"
                    changes = {"rows_added": len(frame) - len(original),
                               "columns_added": sorted(set(frame) - set(original))}
                    if (name == "laps" and "MaxObservedLap" in original and
                            not original["MaxObservedLap"].equals(frame["MaxObservedLap"].iloc[:len(original)])):
                        changes["derived_update"] = "MaxObservedLap atualizado após acrescentar voltas observadas"
        problems = validation.frame_issues(frame, name, year, round_number, {} if force else prior, driver)
        if problems:
            raise ValueError("; ".join(problems))
        if original is not None and frame.equals(original):
            action = "preserved"
        else:
            atomic_parquet(frame, path)
        observed = validation.inspect_dataset(target, name, paths[name], year, round_number, driver=driver)
        if observed["state"] != "complete":
            raise ValueError("Validação posterior à escrita falhou")
        record(name, observed, action)
        if changes:
            manifest["datasets"][name]["incremental_update"] = changes
        if name == "laps":
            drivers = sorted(set(drivers) | set(frame["DriverNumber"].dropna().astype(str)))
            for key, relative in validation.dataset_paths(drivers, include_telemetry).items():
                if key not in paths:
                    paths[key] = relative
                    record(key, validation.inspect_dataset(target, key, relative, year, round_number,
                                                          driver=key.split("_", 2)[2]))
        labels = {"created": "Criado", "rebuilt": "Reconstruído", "complemented": "Complementado", "preserved": "Preservado"}
        log.info("%s / %s | %s | %s com sucesso (%s registros).", year, round_number, paths[name], labels[action], len(frame))
        checkpoint()

    def emit_json(name: str, value: dict) -> None:
        path = target / paths[name]
        value = _clean_json(value)
        action = "rebuilt" if path.exists() else "created"
        if path.exists() and not force:
            try:
                existing = validation.read_json(path)
            except (OSError, ValueError):
                existing = None
            if existing is not None:
                value = _merge_json(existing, value)
                action = "complemented"
        problems = validation.json_issues(value, name, year, round_number)
        if problems:
            raise ValueError("; ".join(problems))
        atomic_json(value, path, backup=path.exists())
        record(name, {"status": "exported", "state": "complete", "file": paths[name]}, action)
        labels = {"created": "Criado", "rebuilt": "Reconstruído", "complemented": "Complementado"}
        log.info("%s / %s | %s | %s com sucesso.", year, round_number, paths[name], labels[action])
        checkpoint()

    # Compatibilidade automática sem consultar a fonte quando a derivação local é suficiente.
    for name in list(paths):
        path = target / paths[name]
        if force or not pending(name) or path.suffix != ".parquet" or not path.exists():
            continue
        prior = manifest["datasets"][name]
        previous_entry = old.get("datasets", {}).get(name, {})
        if (prior.get("needs_recovery") or previous_entry.get("state") == "partial" or
                previous_entry.get("status") == "partial"):
            continue
        try:
            existing = pd.read_parquet(path)
            driver = name.split("_", 2)[2] if name.startswith("telemetry_") else None
            upgraded = _local_upgrade(existing, name, year, round_number, event, target, driver)
            if not validation.frame_issues(upgraded, name, year, round_number, prior, driver):
                emit_frame(name, upgraded)
        except ManifestWriteError:
            raise
        except (OSError, ValueError, TypeError):
            pass  # A tentativa com a fonte abaixo registra problemas não recuperáveis localmente.

    needed = [name for name in paths if pending(name)]
    if not needed:
        log.info("%s / %s | Corrida concluída; arquivos válidos preservados.", year, round_number)
        return manifest
    try:
        if session is None:
            telemetry_needed = any(n.startswith(("telemetry_", "circuit_")) or n in {"laps", "session_metadata"} for n in needed)
            session = fastf1_client.get_session(
                year, round_number, session="R", event=_session_event(target, year, round_number),
                laps=telemetry_needed or any(n in {"laps", "track_status", "session_status"} for n in needed),
                telemetry=telemetry_needed, weather="weather" in needed,
                messages="race_control_messages" in needed or "laps" in needed,
            )
    except Exception as exc:
        for name in needed:
            failure(name, exc)
        return manifest
    source_warnings = getattr(session, "export_load_warnings", [])
    if source_warnings:
        manifest["source_warning_history"] = list(dict.fromkeys(manifest.get("source_warning_history", []) + source_warnings))

    def source(attr: str) -> Any:
        errors = getattr(session, "export_load_errors", {})
        if errors.get(attr):
            raise RuntimeError("; ".join(errors[attr]))
        return getattr(session, attr)

    if pending("laps"):
        try:
            source("laps")
            emit_frame("laps", prepare_laps(session, year, round_number))
        except Exception as exc:
            failure("laps", exc)
    for name, (_, attr) in validation.TABLES.items():
        if name == "laps" or not pending(name):
            continue
        try:
            table = pd.DataFrame([dict(source("event"))]) if name == "event" else source(attr)
            emit_frame(name, _context_table(table, year, round_number))
        except Exception as exc:
            failure(name, exc)
    if pending("session_metadata"):
        try:
            if getattr(session, "export_load_errors", {}).get("session_metadata"):
                raise RuntimeError("; ".join(session.export_load_errors["session_metadata"]))
            emit_json("session_metadata", _session_metadata(session, year, round_number))
        except Exception as exc:
            failure("session_metadata", exc)

    circuit_names = ["circuit_info"] + [f"circuit_{s}" for s in validation.CIRCUIT_SECTIONS]
    needed_circuit = [n for n in circuit_names if pending(n)]
    if needed_circuit:
        try:
            with fastf1_client.prefer_cached_http(), fastf1_client.capture_failures() as failures:
                info = session.get_circuit_info()
            if failures:
                raise RuntimeError("; ".join(failures))
            for name in needed_circuit:
                try:
                    if info is None:
                        unavailable(name)
                    elif name == "circuit_info":
                        emit_json(name, {"rotation_degrees": info.rotation})
                    else:
                        emit_frame(name, _context_table(getattr(info, name.removeprefix("circuit_")), year, round_number))
                except Exception as exc:
                    failure(name, exc)
        except Exception as exc:
            for name in needed_circuit:
                failure(name, exc)

    if include_telemetry:
        try:
            if manifest["datasets"]["laps"]["state"] not in {"complete", "recovered"}:
                raise ValueError("Voltas pendentes; associação temporal não pode ser reconstruída com segurança")
            laps = pd.read_parquet(target / "laps.parquet")
            drivers = sorted(set(drivers) | set(laps["DriverNumber"].dropna().astype(str)))
            for name, relative in validation.dataset_paths(drivers, True).items():
                if name not in paths:
                    paths[name] = relative
                    record(name, validation.inspect_dataset(target, name, relative, year, round_number,
                                                           driver=name.split("_", 2)[2]))
            checkpoint()
            for kind, attr in (("car", "car_data"), ("position", "pos_data")):
                keys = [f"telemetry_{kind}_{d}" for d in drivers if pending(f"telemetry_{kind}_{d}")]
                if not keys:
                    continue
                try:
                    stream = source(attr)
                    if stream is None:
                        raise ValueError(f"{attr} não carregado; disponibilidade não confirmada")
                    for name in keys:
                        try:
                            driver = name.split("_", 2)[2]
                            samples = stream.get(driver)
                            if samples is None or pd.DataFrame(samples).empty:
                                unavailable(name)
                            else:
                                emit_frame(name, prepare_telemetry(samples, laps, year, round_number, driver))
                        except Exception as exc:
                            failure(name, exc)
                except Exception as exc:
                    for name in keys:
                        failure(name, exc)
        except Exception as exc:
            for name in paths:
                if name.startswith("telemetry_") and pending(name):
                    failure(name, exc)
    checkpoint()
    log.info("%s / %s | %s", year, round_number, "Corrida concluída." if manifest["complete"] else "Recuperação com pendências.")
    return manifest


def select_schedule(schedule: pd.DataFrame, rounds: list[int] | None) -> pd.DataFrame:
    schedule = pd.DataFrame(schedule).copy()
    schedule["RoundNumber"] = pd.to_numeric(schedule["RoundNumber"], errors="coerce")
    schedule = schedule.loc[schedule["RoundNumber"].gt(0)].copy()
    if rounds:
        nonexistent = sorted(set(rounds) - set(schedule["RoundNumber"].dropna().astype(int)))
        if nonexistent:
            raise ValueError(f"Rodadas não encontradas: {nonexistent}")
        schedule = schedule.loc[schedule["RoundNumber"].isin(rounds)]
    else:
        # Não tentar coletar corridas futuras.
        if "EventDate" in schedule:
            dates = pd.to_datetime(schedule["EventDate"], errors="coerce", utc=True)
            schedule = schedule.loc[dates.notna() & dates.le(pd.Timestamp.now(tz="UTC"))]
    return schedule.sort_values("RoundNumber", kind="stable")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, nargs="+", default=list(DEFAULT_YEARS),
                        help="Temporadas. Padrão: 2022 2023 2024 2025")
    parser.add_argument("--rounds", type=int, nargs="+", default=None,
                        help="Rodadas selecionadas (mesma seleção para todos os anos)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Saída detalhada; retoma pendências e preserva arquivos válidos")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--no-telemetry", action="store_true", help="Pula canais car/pos")
    parser.add_argument("--force", action="store_true", help="Recria a saída v2, sem tocar no raw antigo")
    return parser.parse_args(argv)


def _load_schedule(year: int, root: Path, force: bool) -> pd.DataFrame:
    path = root / str(year) / "schedule.parquet"
    required = {"RoundNumber", "Location", "EventName", "EventDate"}
    existing = None

    def restore_local_dates(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        for i in range(1, 6):
            local = f"Session{i}DateLocalISO"
            if local in frame:
                frame[f"Session{i}Date"] = frame[local].map(lambda x: pd.NaT if pd.isna(x) else pd.Timestamp(x))
        return frame

    def check(frame: pd.DataFrame) -> bool:
        return (not frame.empty and required.issubset(frame) and
                frame["RoundNumber"].notna().all() and not frame["RoundNumber"].duplicated().any() and
                frame["Location"].notna().all() and
                ("Year" not in frame or frame["Year"].eq(year).all()))

    if path.exists() and not force:
        try:
            existing = pd.read_parquet(path)
        except (OSError, ValueError, TypeError) as exc:
            log.warning("%s | Calendário ilegível; será reconstruído com backup: %s", year, exc)
        if existing is not None and check(existing):
            if "Year" not in existing:
                existing.insert(0, "Year", year)
                atomic_parquet(existing, path)
            log.info("%s | schedule.parquet válido. Preservado.", year)
            return restore_local_dates(existing)
    schedule = pd.DataFrame(fastf1_client.get_schedule(year)).copy()
    if "Year" not in schedule:
        schedule.insert(0, "Year", year)
    for i in range(1, 6):
        col = f"Session{i}Date"
        local = f"{col}LocalISO"
        if col in schedule and local not in schedule:
            schedule[local] = schedule[col].map(lambda x: None if pd.isna(x) else x.isoformat()).astype("string")
    if existing is not None and not force:
        schedule = validation.merge_incremental(existing, schedule, "schedule")
    if not check(schedule):
        raise ValueError("Calendário inválido ou sem correspondência segura; original preservado")
    stored = schedule.copy()
    for i in range(1, 6):
        col = f"Session{i}Date"
        if col in stored:
            # Arrow não guarda um fuso diferente em cada célula de um timestamp.
            # A coluna ISO adicional preserva o horário local original por GP;
            # a coluna temporal continua representando os mesmos instantes.
            stored[col] = pd.to_datetime(stored[col], utc=True)
    atomic_parquet(stored, path)
    return restore_local_dates(stored)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fastf1_client.init_cache(args.cache_dir)
    errors = []
    for year in args.years:
        try:
            schedule = _load_schedule(year, args.output_dir, args.force)
            selected = select_schedule(schedule, args.rounds)
            if selected.empty:
                raise RuntimeError("Nenhum GP selecionado")
        except Exception as exc:
            errors.append((year, "schedule", str(exc)))
            log.exception("Falha carregando calendário %s", year)
            continue
        for _, event in selected.iterrows():
            round_number = int(event["RoundNumber"])
            log.info("Verificando %s, rodada %02d: %s", year, round_number, event["EventName"])
            try:
                manifest = export_race(
                    None, year, round_number, args.output_dir, event=event,
                    include_telemetry=not args.no_telemetry, force=args.force,
                )
                if not manifest["complete"]:
                    errors.append((year, round_number, "; ".join(manifest["errors"])))
            except Exception as exc:
                errors.append((year, round_number, str(exc)))
                log.exception("Falha na corrida %s/%s", year, round_number)
    if errors:
        for year, round_number, msg in errors:
            log.error("INCOMPLETO %s / %s: %s", year, round_number, msg)
        return 1
    log.info("Extração concluída; confira os manifestos para fontes indisponíveis.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
