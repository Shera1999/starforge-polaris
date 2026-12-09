#!/usr/bin/env bash
set -euo pipefail

cd /home/ilion/0/sjafaritabar/projects/FreeFormFlows
exec /home/ilion/0/sjafaritabar/software/miniforge3/envs/cINN_py39/bin/python \
    -u train.py -c config_polaris_slos_crossattn.py \
    >> output/fff_polaris_slos_crossattn_run01/train.log 2>&1
