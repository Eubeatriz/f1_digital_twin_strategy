#!/bin/sh
# Pipeline: dados → treino (células do notebook) → cenários → JSON do app.
# Se scripts/model/run (pacote treinado versionado) existir, pula download e treino.
set -e
W=${W:-/tmp/f1}; P=/dev-server; NB=/mnt/user-uploads/TCC_F1_Modelo_Geral_Vencedores_2025_Final.ipynb
mkdir -p $W && cd $W
[ -x venv/bin/python ] && venv/bin/python -c "import lightgbm,catboost,xgboost" 2>/dev/null || {
  python3 -m venv venv && ./venv/bin/pip -q install "catboost==1.2.10" "joblib==1.6.0" "lightgbm==4.6.0" numpy "pandas==2.2.3" pyarrow "scikit-learn==1.6.1" scipy threadpoolctl "xgboost-cpu==3.4.1" matplotlib ipython; }
if [ -f $P/scripts/model/run/modelo/modelo.joblib ]; then
  RUN=$P/scripts/model/run
else
  [ -f raw/.done ] || { python3 $P/scripts/model/download.py $W/raw && touch raw/.done; }
  RUN=$(ls -d $W/out/*/modelo/modelo.joblib 2>/dev/null | head -1 | xargs -r dirname | xargs -r dirname)
  if [ -z "$RUN" ]; then
    ./venv/bin/python $P/scripts/model/run_cells.py $NB $W/raw $W/out 4,34,threads,36,save,38,40,42,44,46,48,50,52,53,55,57,59,61
    RUN=$(ls -d $W/out/*/modelo/modelo.joblib | head -1 | xargs dirname | xargs dirname)
  fi
fi
echo "RUN $RUN"
mkdir -p $W/gp
ROUNDS=${ROUNDS:-$(seq 1 24)}
for r in $ROUNDS; do
  [ -f $W/gp/gp_$(printf %02d $r).json ] && continue
  echo $r
done > $W/todo.txt
cat $W/todo.txt | xargs -P ${JOBS:-16} -I{} sh -c "OMP_NUM_THREADS=1 ./venv/bin/python $P/scripts/model/sim_export.py $RUN {} $W/gp ${STEP2:-3} >> $W/export.log 2>&1 && cp $W/gp/gp_\$(printf %02d {}).json $P/src/data/gp/"
./venv/bin/python $P/scripts/model/build_index.py $RUN $P/src/data/gp $P/src/data/index.json
echo PIPELINE_DONE
