#!/bin/bash
# Run one fff3d stage on a CPU core range: ./run.sh configs/X.py CORES   (log -> output/<name>.log)
cd "$(dirname "$0")"
name=$(basename "$1" .py)
mkdir -p output
OMP_NUM_THREADS=16 nice -n 10 taskset -c "$2" /home/ilion/0/sjafaritabar/software/miniforge3/envs/cINN_py39/bin/python -u train.py -c "$1" > "output/$name.log" 2>&1
