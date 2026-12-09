#!/bin/bash
# Magnetic-field pipeline (configs/bfield/): stage 1 -> 2 -> 3 -> 4 -> 4c, then val16 evaluation of stages 3, 4, 4c.
# Stage 1 runs on 6 cores (32-37) while the FFF runs hold 0-31; later stages on 16-31 once F3 has finished.
cd "$(dirname "$0")"
PY=/home/ilion/0/sjafaritabar/software/miniforge3/envs/cINN_py39/bin/python
O=output/bfield; mkdir -p $O
st=$O/pipeline.status
run() { # cores threads log cmd...
  local c=$1 t=$2 log=$3; shift 3
  echo "$(date -u +%FT%TZ) start $*" >> $st
  OMP_NUM_THREADS=$t nice -n 10 taskset -c $c $PY -u "$@" > $log 2>&1
  local e=$?; echo "$(date -u +%FT%TZ) end exit $e $*" >> $st; return $e
}
run 32-37 6 $O/stage1.log stage1_slos.py -c configs/bfield/slos.py || exit 1
run 32-37 6 $O/selection.log tools/make_bfield_selection.py || exit 1
while kill -0 1403927 2>/dev/null; do sleep 60; done           # FFF F3 (cores 16-31) must be finished
run 16-31 16 $O/stage2.log stage2_regression.py -c configs/bfield/regression.py || exit 1
run 16-31 16 $O/stage3.log stage3_residual.py -c configs/bfield/residual.py || exit 1
run 16-31 16 $O/stage4.log stage3_residual.py -c configs/bfield/finetune.py || exit 1
run 16-31 16 $O/stage4c.log stage3_residual.py -c configs/bfield/finetune_fastema.py || exit 1
for s in stage3_residual stage4_finetune stage4_fastema; do
  run 16-31 16 $O/eval_$s.log evaluate.py $O/$s --config configs/bfield/bbase.py
done
echo "$(date -u +%FT%TZ) pipeline done" >> $st
