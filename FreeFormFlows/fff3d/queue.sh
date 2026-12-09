#!/bin/bash
# Sequential job queue on one CPU core range:  ./queue.sh NAME CORES WAIT_PID item [item ...]
#   item = train:configs/X.py  (log output/X.log)   |   eval:output/RUN  (writes RUN/eval_val16, log RUN/eval_val16.log)
#          | eval:output/RUN@configs/X.py  (evaluation with another data config, e.g. the B field)
#          | evalT:output/RUN:T  (sampling temperature T; writes RUN/eval_val16_T<T>, log RUN/eval_val16_T<T>.log)
# Waits for WAIT_PID (0 = none) to exit first. A failed item is logged and the queue continues.
cd "$(dirname "$0")"
name=$1; cores=$2; wait_pid=$3; shift 3
PY=/home/ilion/0/sjafaritabar/software/miniforge3/envs/cINN_py39/bin/python
status=output/queue_$name.status
mkdir -p output
while [ "$wait_pid" != 0 ] && kill -0 "$wait_pid" 2>/dev/null; do sleep 60; done
for item in "$@"; do
  kind=${item%%:*}; arg=${item#*:}
  echo "$(date -u +%FT%TZ) start $item" >> "$status"
  if [ "$kind" = train ]; then
    OMP_NUM_THREADS=16 nice -n 10 taskset -c "$cores" $PY -u train.py -c "$arg" > "output/$(echo "${arg#configs/}" | sed 's|/|_|g; s|\.py$||').log" 2>&1
  elif [ "$kind" = evalT ]; then
    run=${arg%%:*}; T=${arg#*:}
    OMP_NUM_THREADS=16 nice -n 10 taskset -c "$cores" $PY -u evaluate_fff.py "$run" --temperature "$T" \
      --out-name "eval_val16_T$T" > "$run/eval_val16_T$T.log" 2>&1
  else
    run=${arg%%@*}; cfgopt=()
    [ "$run" != "$arg" ] && cfgopt=(--config "${arg#*@}")
    OMP_NUM_THREADS=16 nice -n 10 taskset -c "$cores" $PY -u evaluate_fff.py "$run" "${cfgopt[@]}" > "$run/eval_val16.log" 2>&1
  fi
  echo "$(date -u +%FT%TZ) end $item exit $?" >> "$status"
done
echo "$(date -u +%FT%TZ) queue done" >> "$status"
