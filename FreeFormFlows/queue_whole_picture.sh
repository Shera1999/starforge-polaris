#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
out=output/fff_polaris_whole_picture
exec 9>"$out/queue.lock"
flock -n 9 || exit 1
exec >>"$out/run.log" 2>&1
trap 'echo FAILED > "$out/status"' ERR
echo WAITING > "$out/status"
while true; do
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    test -z "$pids" && break
    sleep 60
done
echo RUNNING > "$out/status"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
nice -n 10 taskset -c 0,1 /home/ilion/0/sjafaritabar/software/miniforge3/envs/cINN_py39/bin/python -u whole_picture.py
echo COMPLETE > "$out/status"
