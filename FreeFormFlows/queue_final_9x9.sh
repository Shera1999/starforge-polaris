#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
out=output/fff_polaris_final_9x9
exec 9>"$out/queue.lock"
flock -n 9 || exit 1
exec >>"$out/run.log" 2>&1
trap 'echo "FAILED (exit $?)" > "$out/status"' ERR
echo WAITING > "$out/status"
while pgrep -u "$(id -u)" -f '^(/bin/|/usr/bin/)?bash ./experiments/spatial_allbands/run_(resume_34|study5|study6)\.sh( |$)' >/dev/null; do
    sleep 60
done
echo RUNNING > "$out/status"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ARROW_NUM_THREADS=2
nice -n 10 taskset -c 0,1 /home/ilion/0/sjafaritabar/software/miniforge3/envs/cINN_py39/bin/python -u final_9x9.py
echo COMPLETE > "$out/status"
