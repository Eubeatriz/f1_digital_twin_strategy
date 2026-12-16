"""Monta src/data/index.json a partir dos JSONs exportados por sim_export.py."""
import json, sys, glob, hashlib
from datetime import datetime, timezone
from pathlib import Path
RUN = Path(sys.argv[1]); GP = Path(sys.argv[2]); OUT = Path(sys.argv[3])
cfg = json.loads((RUN / "execucao.json").read_text()) if (RUN / "execucao.json").exists() else {}
metrics = []
comp = RUN / "relatorios" / "comparacao_2025.json"
if comp.exists():
    c = json.loads(comp.read_text())
    metrics = [{k: m.get(k) for k in ("method", "n", "mae_s", "rmse_s")} for m in c.get("pace", {}).get("metrics", [])]
# Vencedor oficial (colunas winner_* do notebook) gravado em cada GP.
WIN = {}
try:
    import pandas as pd
    for w in pd.read_pickle(RUN / "export_winners.pkl").to_dict("records"):
        WIN[int(w["RoundNumber"])] = {"code": str(w["winner_driver"]), "name": str(w["winner_name"]),
                                      "team": str(w["winner_team"]), "number": str(w["DriverNumber"])}
except Exception as e:
    print("winners unavailable:", e)
gps = []
for f in sorted(GP.glob("gp_*.json")):
    d = json.loads(f.read_text()); m = d.get("meta", {})
    if m.get("round") in WIN and m.get("winner") != WIN[m["round"]]:
        m["winner"] = WIN[m["round"]]
        f.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")))
    ok = not d.get("unavailable") and bool(d.get("one"))
    gps.append({"id": m.get("id", f.stem), "round": m.get("round"), "name": m.get("name", f.stem), "circuit": m.get("circuit", ""),
                "totalLaps": m.get("totalLaps"), "decisionLap": m.get("decisionLap"), "winner": m.get("winner", {}).get("code", ""),
                "available": ok, **({} if ok else {"reason": d.get("error") or m.get("decisionReason")})})
eng = (RUN / "modelo" / "f1_strategy.py").read_bytes() if (RUN / "modelo" / "f1_strategy.py").exists() else b""
run_id = (RUN / "RUN_ID").read_text().strip() if (RUN / "RUN_ID").exists() else RUN.name
run = {"runId": run_id, "trainingYears": [2022, 2023, 2024], "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
       "telemetry": False, "engineSha": hashlib.sha256(eng).hexdigest()[:16], "metrics": metrics,
       "notes": ["Execução local do notebook sem telemetria, sem ablação e sem modelos de setor."]}
OUT.write_text(json.dumps({"run": run, "gps": gps}, ensure_ascii=False, indent=1))
print(len(gps), "gps;", sum(g["available"] for g in gps), "available")
