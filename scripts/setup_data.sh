#!/bin/bash
# Unpack the ICCAD'25 CAD Contest Problem C package into data/:
#   bash scripts/setup_data.sh /path/to/ICCAD25_PorbC.zip
set -e
zip=${1:?path to ICCAD25_PorbC.zip}
ROOT=$(dirname "$(dirname "$(readlink -f "$0")")")
mkdir -p "$ROOT/data"
unzip -q -o "$zip" "ASAP7/*" "ICCAD25_testcases/*" "openRoad_eval_script/*" -d "$ROOT/data"
for d in aes des ac97_top aes_cipher_top pci_bridge32 ariane; do
  test -f "$ROOT/data/ICCAD25_testcases/$d/$d.def" && echo "ok  $d" || echo "MISSING $d"
done
ls "$ROOT/data/ASAP7/LIB" | grep -c nldm | xargs echo "NLDM libraries:"
