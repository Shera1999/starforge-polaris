#!/bin/bash
# Full pipeline, one stage after the other (16 cores, nice 10; a stage skips itself if its final checkpoint exists):
#   stage 1 SLoS -> stage 2 regression mu -> stage 3 residual diffusion -> stage 4 ES + totals fine-tune
#   -> sampling on the 16 comparison maps, physics diagnostic, comparison + plots (with Diffusion_3D's I and
#   ResES3D_tot as references, read-only) -> sampling of stage 3 as well.
# Launch: setsid nohup ./run_pipeline.sh > output/run_pipeline.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
PY=/home/ilion/0/sjafaritabar/software/miniforge3/envs/cINN_py39/bin/python
OUT=output
OLD=/home/ilion/0/sjafaritabar/STARFORGE/Diffusion_3D/output/spatial_allbands
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
run() { nice -n 10 taskset -c 0-15 $PY "$@"; }
stage() {  # name final_checkpoint script config
  if [ -f "$OUT/$1/$2" ]; then echo "$1: $2 exists, skipped"; return 0; fi
  echo "$1 started $(date)"
  run $3 -c configs/$4 > $OUT/train_$1.log 2>&1 || { echo "$1 FAILED $(date)"; exit 1; }
  echo "$1 finished $(date)"
}
mkdir -p $OUT
stage stage1_slos model_EDM_final.pt stage1_slos.py slos.py
stage stage2_regression model_regression_final.pt stage2_regression.py regression.py
cat $OUT/stage2_regression/val16_score.txt
stage stage3_residual model_residual_final.pt stage3_residual.py residual.py
stage stage4_finetune model_residual_final.pt stage3_residual.py finetune.py
run evaluate.py $OUT/stage4_finetune > $OUT/eval_val16_stage4.log 2>&1 || { echo "evaluation FAILED"; exit 1; }
run physics_diagnostic.py $OUT/stage4_finetune/eval_val16 > $OUT/physics_diagnostic_stage4.log 2>&1
run compare_val16.py I=$OLD/I_F_energy_score/eval_val16 old_ResES3D_tot=$OLD/ResES3D_tot/eval_val16 \
    new_stage4=$OUT/stage4_finetune/eval_val16 -o $OUT/compare_val16 > $OUT/compare_val16.log 2>&1
run plot_val16_models.py --ref $OLD/I_F_energy_score/eval_val16 I=$OLD/I_F_energy_score/eval_val16 \
    old_ResES3D_tot=$OLD/ResES3D_tot/eval_val16 new_stage4=$OUT/stage4_finetune/eval_val16 \
    -o $OUT/plots_val16 > $OUT/plots_val16.log 2>&1
cat $OUT/compare_val16/summary.txt; grep -E "spatial one draw" $OUT/stage4_finetune/physics_diagnostic/summary.txt
echo "PIPELINE MAIN DONE $(date)"
# stage 3 alone (before the fine-tune), for the record
run evaluate.py $OUT/stage3_residual > $OUT/eval_val16_stage3.log 2>&1 && \
run compare_val16.py I=$OLD/I_F_energy_score/eval_val16 old_Res3D=$OLD/Res3D/eval_val16 \
    old_ResES3D_tot=$OLD/ResES3D_tot/eval_val16 new_stage3=$OUT/stage3_residual/eval_val16 \
    new_stage4=$OUT/stage4_finetune/eval_val16 -o $OUT/compare_val16_all > $OUT/compare_val16_all.log 2>&1
echo "PIPELINE DONE $(date)"
