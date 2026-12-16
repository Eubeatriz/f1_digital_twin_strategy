"""Executa as células de código do notebook do TCC fora do Colab, na mesma ordem.
Uso: python run_cells.py NOTEBOOK DATA_ROOT OUTPUT_ROOT 4,34,36,...
Alterações em relação ao Colab: caminhos locais, USE_TELEMETRY=False,
ENABLE_FEATURE_ABLATION=False e ENABLE_SECTOR_MODELS=False (não alteram o tempo de volta previsto)."""
import json, sys, time, re, os, traceback
os.environ["MPLBACKEND"] = "Agg"
import matplotlib; matplotlib.use("Agg")
NB, DATA, OUT, ORDER = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
nb = json.load(open(NB))
cells = {i: ''.join(c['source']) for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code'}
PARTS = {}
for s in cells.values():
    if s.startswith('%%engine'):
        h, b = s.split('\n', 1); PARTS[h.split()[1]] = b
c4 = cells[4]
c4 = c4.replace("from google.colab import drive\n", "").replace("drive.mount('/content/drive')\n", "")
c4 = c4.replace("Path('/content/drive/MyDrive/raw_detailed')", f"Path('{DATA}')").replace("Path('/content/drive/MyDrive/TCC/modelo_geral_vencedores_final')", f"Path('{OUT}')")
c4 = c4.replace("USE_TELEMETRY = True", "USE_TELEMETRY = False").replace("ENABLE_FEATURE_ABLATION = True", "ENABLE_FEATURE_ABLATION = False").replace("ENABLE_SECTOR_MODELS = True", "ENABLE_SECTOR_MODELS = False")
c4 = c4.replace("from IPython.core.magic import register_cell_magic\n", "")
c4 = re.sub(r"@register_cell_magic\ndef engine\(line, body\):\n.*\n.*\n", "", c4)
c4 = c4.replace("PARTS = {}", "")

def display(*a, **k):
    for x in a:
        try: print(x.to_string(max_rows=40, max_cols=20) if hasattr(x, 'to_string') else x)
        except Exception: print(repr(x)[:2000])

EXTRA = {
    "threads": "eng.CPU_THREADS = os.cpu_count() or 4\nprint('CPU_THREADS', eng.CPU_THREADS)\n",
    "save": "RUN_DIR.mkdir(parents=True,exist_ok=True)\nRAW_COMPARISON.to_pickle(RUN_DIR/'export_raw_comparison.pkl')\nRACE_WINNERS_25.to_pickle(RUN_DIR/'export_winners.pkl')\nprint('RUN_DIR',RUN_DIR)\n",
}
ns = {'PARTS': PARTS, '__name__': '__main__'}
for tok in ORDER.split(','):
    src = EXTRA[tok] if tok in EXTRA else (c4 if tok == '4' else cells[int(tok)])
    src = '\n'.join(l for l in src.split('\n') if not l.lstrip().startswith('%') and 'google.colab' not in l and "drive.mount" not in l)
    src = src.replace("from IPython.display import display", "").replace("from IPython.display import Image, display", "from IPython.display import Image")
    t = time.time(); print(f"\n######## CELL {tok} start", flush=True)
    ns['display'] = display
    try:
        exec(compile(src, f"cell{tok}", "exec"), ns)
    except Exception:
        traceback.print_exc(); print(f"######## CELL {tok} FAILED", flush=True); sys.exit(1)
    print(f"######## CELL {tok} done in {time.time()-t:.1f}s", flush=True)
