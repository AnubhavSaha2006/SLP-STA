#!/bin/bash
# Run one of the flow's Python scripts inside OpenROAD's Python:  bash src/run_or.sh <script.py> [args...]
export LD_PRELOAD=${LD_PRELOAD:-/usr/lib/x86_64-linux-gnu/libgomp.so.1}
OPENROAD=${OPENROAD:-/app/MLCAD25-Contest-Scripts-Benchmarks/OpenROAD/build/src/openroad}
cd "$(dirname "$(readlink -f "$0")")"
exec "$OPENROAD" -python -q "$@"
