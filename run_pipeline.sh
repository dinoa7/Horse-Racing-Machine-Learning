#!/usr/bin/env bash
# Full pipeline: train -> build simulator -> simulate -> evaluate.
# Usage: ./run_pipeline.sh [extra args for neural_net_regression.py, e.g. --epochs 50]
set -euo pipefail
cd "$(dirname "$0")"

export MPLBACKEND="${MPLBACKEND:-Agg}"
python neural_network/neural_net_regression.py --no-show "$@"

cmake -S cpp_simulation -B cpp_simulation/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp_simulation/build -j --config Release
BIN=cpp_simulation/build/monte_carlo
[ -x "$BIN" ] || BIN=cpp_simulation/build/Release/monte_carlo.exe

"$BIN" --input general_dataset/sim_input.csv \
       --output general_dataset/sim_output.csv \
       --sigma-file general_dataset/residual_sigma.txt

python scripts/evaluate.py --report-dir reports
