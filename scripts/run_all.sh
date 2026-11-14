#!/bin/bash
# All six ICCAD'25 Problem C designs, one at a time, then the results table (~16 min on an i7-12700).
#   bash scripts/run_all.sh [tag]
ROOT=$(dirname "$(dirname "$(readlink -f "$0")")")
tag=${1:-final}
for d in aes des ac97_top aes_cipher_top pci_bridge32 ariane; do
  bash "$ROOT/scripts/run_design.sh" "$d" "$tag" || echo "$d FAILED"
done
python3 "$ROOT/scripts/make_table.py" "$tag"
