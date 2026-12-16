"""Cliente FastF1 utilizado pela extração de corridas (sessões R).

No repositório original, este arquivo fica em:
  fastf1_data/data/extraction/fastf1_client.py
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import fastf1
import pandas as pd
from fastf1.core import Session

log = logging.getLogger(__name__)

FASTF1_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = FASTF1_DIR / "cache"
SESSION_TYPES = {"R"}


@contextmanager
def capture_failures():
    """FastF1 captura algumas exceções internamente; não confundir com fonte vazia."""
    messages = []

    class Failures(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            if record.levelno >= logging.WARNING and "failed" in message.lower():
                messages.append(message)

    handler = Failures()
    logger = logging.getLogger("fastf1")
    logger.addHandler(handler)
    try:
        yield messages
    finally:
        logger.removeHandler(handler)


def _source_errors(messages: list[str]) -> dict[str, list[str]]:
    errors = {}
    patterns = {
        "session info": ("session_metadata", "circuit_info"),
        "telemetry": ("car_data", "pos_data", "session_metadata"),
        "car data": ("car_data",),
        "position": ("pos_data",),
        "weather": ("weather_data",),
        "race control": ("race_control_messages", "laps"),
        "timing data": ("laps",),
        "session status": ("session_status", "laps", "session_metadata"),
        "track status": ("track_status", "laps"),
        "load results data": ("results",),
        "load driver list and session results": ("results",),
    }
    for message in messages:
        for pattern, datasets in patterns.items():
            if pattern in message.lower():
                for dataset in datasets:
                    errors.setdefault(dataset, []).append(message)
    return errors


def init_cache(cache_dir: str | Path = DEFAULT_CACHE_DIR) -> Path:
    """Cria e ativa cache persistente; evita downloads repetidos."""
    path = Path(cache_dir).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    if hasattr(fastf1.Cache, "configure"):
        fastf1.Cache.configure(cache_dir=str(path))
    else:
        fastf1.Cache.enable_cache(str(path))
    return path


@contextmanager
def prefer_cached_http():
    """Reutiliza respostas históricas expiradas; rede apenas em cache miss.

    FastF1 não expõe um contexto público para cache-first sem desativar os
    pickles. A adaptação fica limitada ao método público request da sessão
    requests-cache configurada pelo FastF1 e é restaurada ao sair.
    """
    http = getattr(fastf1.Cache, "_requests_session_cached", None)
    if http is None:
        yield
        return
    original = http.request
    had_override = "request" in vars(http)
    previous_override = vars(http).get("request")
    previous_stale = http.settings.stale_if_error

    def request(method, url, **kwargs):
        if kwargs.get("only_if_cached") or getattr(http.settings, "only_if_cached", False):
            return original(method, url, **kwargs)
        cached = original(method, url, **{**kwargs, "only_if_cached": True})
        if cached.status_code != 504:
            return cached
        return original(method, url, **kwargs)

    http.request = request
    # only_if_cached aceita uma resposta expirada quando stale_if_error=True.
    http.settings.stale_if_error = True
    try:
        yield
    finally:
        http.settings.stale_if_error = previous_stale
        if had_override:
            http.request = previous_override
        else:
            del http.request


def get_schedule(year: int, include_testing: bool = False) -> pd.DataFrame:
    with prefer_cached_http():
        return fastf1.get_event_schedule(year, include_testing=include_testing)


def list_circuits(year: int) -> pd.DataFrame:
    cols = ["RoundNumber", "Location", "EventName", "Country", "EventDate"]
    schedule = get_schedule(year)
    return schedule[[col for col in cols if col in schedule.columns]]


def get_session(
    year: int,
    circuit: str | int,
    session: str = "R",
    *,
    laps: bool = True,
    telemetry: bool = True,
    weather: bool = True,
    messages: bool = True,
    event: dict | pd.Series | None = None,
) -> Session:
    """Carrega os canais necessários uma vez por evento."""
    if session not in SESSION_TYPES:
        raise ValueError(f"Sessão inválida: {session!r}; opções: {sorted(SESSION_TYPES)}")
    if telemetry and not laps:
        raise ValueError("telemetry=True exige laps=True.")
    # event deve vir de uma fonte que preserve o fuso LOCAL por evento, como
    # event.parquet. Um calendário Parquet com fusos mistos não é seguro aqui.
    with prefer_cached_http(), capture_failures() as failures:
        obj = (fastf1.events.Event(dict(event), year=year).get_session(session)
               if event is not None else fastf1.get_session(year, circuit, session))
        obj.load(laps=laps, telemetry=telemetry, weather=weather, messages=messages)
    obj.export_load_errors = _source_errors(failures)
    obj.export_load_warnings = failures
    return obj


def iter_sessions(
    year: int,
    circuits: str | int | list | None = None,
    session: str = "R",
    *,
    laps: bool = True,
    telemetry: bool = True,
    weather: bool = True,
    messages: bool = True,
    skip_errors: bool = True,
) -> Iterator[tuple[str, Session]]:
    """Compatibilidade com o iterador já usado pelo projeto."""
    if circuits is None:
        schedule = get_schedule(year)
        schedule = schedule[schedule["RoundNumber"] > 0]
        dates = pd.to_datetime(schedule["EventDate"], utc=True, errors="coerce")
        schedule = schedule[dates.notna() & dates.lt(pd.Timestamp.now(tz="UTC"))]
        selected = [(int(row.RoundNumber), str(row.EventName)) for row in schedule.itertuples()]
    else:
        circuits = [circuits] if isinstance(circuits, (int, str)) else list(circuits)
        selected = []
        for circuit in circuits:
            event = fastf1.get_event(year, circuit)
            selected.append((int(event["RoundNumber"]), str(event["EventName"])))
    for round_number, name in selected:
        try:
            loaded = get_session(year, round_number, session, laps=laps,
                                 telemetry=telemetry, weather=weather, messages=messages)
        except Exception as exc:
            if not skip_errors:
                raise
            log.warning("Pulando %s / %s: %s", year, round_number, exc)
            continue
        yield name, loaded
