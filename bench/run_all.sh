#!/usr/bin/env bash
# tunes the baseline, then writes the table; NAVFUSE_DATA is the folder that holds nclt/
# fetches robot_localization's sources first (1.5 MB, once); with "--core planar" our rewrite of them is enough
set -e
cd "$(dirname "$0")/.."
python=${PY:-python}
[[ "$*" == *planar* ]] || "$python" bench/baselines/fetch_rl.py
"$python" bench/tune_baseline.py "$@"
"$python" bench/nclt.py "$@"
