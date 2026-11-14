#!/bin/bash
# Build the five C/C++ extension modules next to the Python sources (run inside the Docker image).
# The floating-point flags matter: the modules reproduce OpenSTA / Python arithmetic bit for bit
# (OpenSTA itself is built with -ffp-contract=off).
set -e
cd "$(dirname "$(readlink -f "$0")")"
O=${OPENROAD_SRC:-/app/MLCAD25-Contest-Scripts-Benchmarks/OpenROAD}
PY=$(python3 -c "import sysconfig; print(sysconfig.get_paths()['include'])")
EXT=$(python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
STA="-I$O/src/sta/include -I$O/src/sta/include/sta -I$O/build/src/sta/include/sta -I$O/build/src/sta/include -I$O/src/sta"
echo "OpenROAD source: $O   Python: $PY   suffix: $EXT"
gcc -O2 -fopenmp -fPIC -shared -ffp-contract=off -fno-fast-math -fno-unsafe-math-optimizations -I$PY fastlut.c -o _fastlut$EXT
gcc -O2 -fPIC -shared -ffp-contract=off -fno-fast-math -I$PY fastprop.c -o _fastprop$EXT
g++ -O2 -fPIC -shared -I$PY rszinc.cpp -o _rszinc$EXT
g++ -O2 -fPIC -shared -std=c++17 $STA -I$O/src/dbSta/include -I$O/src/odb/include -I$O/src/utl/include -I$O/include \
    -I$PY rsdrv.cpp -o _rsdrv$EXT
g++ -O2 -fopenmp -ffp-contract=off -fPIC -shared -std=c++17 $STA -I/usr/local/include -I$PY rsgraph.cpp -o _rsgraph$EXT
ls -la _*$EXT
echo "built 5 modules"
