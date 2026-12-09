#!/bin/bash
# Final test evaluation of stage4_fastema vs I (Diffusion_3D, read-only except its new eval_test28_fresh dir):
#   test16 = test families 9-24 (I's honest evaluation maps, used once, never for selection)
#   test28 = test families 25-52 (never used); I is sampled there first, then the new model on the same pixels.
# s is fitted on each model's val16 only; test maps are scored once (test_eval.py). One GPU job at a time.
# Launch: setsid nohup ./run_test_eval.sh > output/run_test_eval.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
PY=/home/ilion/0/sjafaritabar/software/miniforge3/envs/cINN_py39/bin/python
OUT=output
NEW=$OUT/stage4_fastema
OLDR=/home/ilion/0/sjafaritabar/STARFORGE/Diffusion_3D
I=$OLDR/output/spatial_allbands/I_F_energy_score
T=$OUT/test_eval
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
run() { nice -n 10 taskset -c 0-15 $PY "$@"; }
mkdir -p $T
echo "new model on test16 $(date)"
run evaluate.py $NEW --selection reference/test16_selection.npz --out-name eval_test16 > $T/eval_test16_new.log 2>&1 || { echo FAILED; exit 1; }
echo "I on test28 $(date)"
( cd $OLDR && run spatial_eval_starforge.py -c experiments/spatial_allbands/I_F_energy_score.py \
    --checkpoint model_spatial_EDM_final.pt --n-resamp 128 --split test --map-offset 24 -n 28 --no-slos \
    --out-name eval_test28_fresh ) > $T/eval_test28_I.log 2>&1 || { echo FAILED; exit 1; }
run make_selection.py $I/eval_test28_fresh/spatial/eval/posterior_summary.npz reference/test28_selection.npz
echo "new model on test28 $(date)"
run evaluate.py $NEW --selection reference/test28_selection.npz --out-name eval_test28 > $T/eval_test28_new.log 2>&1 || { echo FAILED; exit 1; }
echo "diagnostics $(date)"
for s in 16 28; do
  run physics_diagnostic.py $NEW/eval_test$s -o $T/physics_new_test$s > $T/physics_new_test$s.log 2>&1
  run physics_diagnostic.py $I/eval_test${s}_fresh -o $T/physics_I_test$s > $T/physics_I_test$s.log 2>&1
  run compare_val16.py I=$I/eval_test${s}_fresh new_stage4_fastema=$NEW/eval_test$s -o $T/compare_test$s > $T/compare_test$s.log 2>&1
done
run test_eval.py I=$I/eval_val16,$I/eval_test16_fresh+$I/eval_test28_fresh \
    new_stage4_fastema=$NEW/eval_val16,$NEW/eval_test16+$NEW/eval_test28 -o $T/all44 > $T/all44.log 2>&1
for s in 16 28; do
  run test_eval.py I=$I/eval_val16,$I/eval_test${s}_fresh new_stage4_fastema=$NEW/eval_val16,$NEW/eval_test$s \
      -o $T/test$s > $T/test$s.log 2>&1
done
cat $T/all44/summary.txt
for s in 16 28; do echo "--- test$s"; grep -A3 "RMSE change" $T/test$s/summary.txt; grep "texture" $T/compare_test$s/summary.txt | sed 's/.*texture/texture/'; grep "spatial one draw\|truth  " $T/physics_I_test$s/summary.txt $T/physics_new_test$s/summary.txt; done
echo "TEST EVAL DONE $(date)"
