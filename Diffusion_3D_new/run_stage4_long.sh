#!/bin/bash
# Stage 4 continued (configs/finetune_long.py) -> sampling on the 16 comparison maps, physics diagnostic, comparison.
# Waits for run_pipeline.sh (PID given as $1) to free the GPU first.
# Launch: setsid nohup ./run_stage4_long.sh <pipeline pid> > output/run_stage4_long.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
PY=/home/ilion/0/sjafaritabar/software/miniforge3/envs/cINN_py39/bin/python
OUT=output
OLD=/home/ilion/0/sjafaritabar/STARFORGE/Diffusion_3D/output/spatial_allbands
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
run() { nice -n 10 taskset -c 0-15 $PY "$@"; }
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 60; done
echo "stage4_long started $(date)"
run stage3_residual.py -c configs/finetune_long.py > $OUT/train_stage4_long.log 2>&1 || { echo "stage4_long FAILED $(date)"; exit 1; }
echo "stage4_long finished $(date)"
run evaluate.py $OUT/stage4_long > $OUT/eval_val16_stage4_long.log 2>&1 || { echo "evaluation FAILED"; exit 1; }
run physics_diagnostic.py $OUT/stage4_long/eval_val16 > $OUT/physics_diagnostic_stage4_long.log 2>&1
run compare_val16.py I=$OLD/I_F_energy_score/eval_val16 old_ResES3D_tot=$OLD/ResES3D_tot/eval_val16 \
    old_ResES3D_tot_long=$OLD/ResES3D_tot_long/eval_val16 new_stage4=$OUT/stage4_finetune/eval_val16 \
    new_stage4_long=$OUT/stage4_long/eval_val16 -o $OUT/compare_val16_long > $OUT/compare_val16_long.log 2>&1
cat $OUT/compare_val16_long/summary.txt
grep -E "spatial one draw" $OUT/stage4_finetune/physics_diagnostic/summary.txt $OUT/stage4_long/physics_diagnostic/summary.txt
echo "STAGE4_LONG DONE $(date)"
