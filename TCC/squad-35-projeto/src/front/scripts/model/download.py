"""Baixa do Google Drive (pasta DadosF1 → raw_detailed) os Parquets que o notebook lê.
Telemetria não é baixada (USE_TELEMETRY=False nesta execução)."""
import os, sys, requests, concurrent.futures as cf
from pathlib import Path
G = "https://connector-gateway.lovable.dev/google_drive/drive/v3"
H = {"Authorization": f"Bearer {os.environ['LOVABLE_API_KEY']}", "X-Connection-Api-Key": os.environ["GOOGLE_DRIVE_API_KEY"]}
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/f1/raw")
YEARS = {"2022": "1-o80urGwYcWRRm2q42DToQt3L2k_BOsP", "2023": "1MEAwKtaKK3sAEQJ6UH8znkUwJy5hbXrh",
         "2024": "1oy4RSP-P8xGTyWfqpt_c-B-Wecc40B8I", "2025": "1gmC4Ie2jbUe7UpHPMLgZiQL1dXOCI3xI"}
WANT = {"laps.parquet", "results.parquet", "weather.parquet", "track_status.parquet", "session_metadata.json", "circuit_info.json"}

def ls(fid):
    out, tok = [], None
    while True:
        p = {"q": f"'{fid}' in parents and trashed=false", "fields": "nextPageToken,files(id,name,mimeType,size)", "pageSize": 1000}
        if tok: p["pageToken"] = tok
        r = requests.get(G + "/files", headers=H, params=p, timeout=60); r.raise_for_status(); j = r.json()
        out += j["files"]; tok = j.get("nextPageToken")
        if not tok: return out

jobs = []
for y, yid in YEARS.items():
    for c in ls(yid):
        if c["mimeType"] != "application/vnd.google-apps.folder":
            continue
        for r in ls(c["id"]):
            if r["mimeType"] != "application/vnd.google-apps.folder": continue
            for f in ls(r["id"]):
                if f["name"] in WANT: jobs.append((f["id"], ROOT / y / c["name"] / r["name"] / f["name"]))
print("files", len(jobs), flush=True)

def dl(job):
    fid, path = job
    if path.exists() and path.stat().st_size > 0: return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    err = None
    for _ in range(4):
        try:
            r = requests.get(f"{G}/files/{fid}", headers=H, params={"alt": "media"}, timeout=120); r.raise_for_status()
            path.write_bytes(r.content); return len(r.content)
        except Exception as e: err = e
    print("FAIL", path, err); return 0

with cf.ThreadPoolExecutor(8) as ex: tot = sum(ex.map(dl, jobs))
print("done bytes", tot)
