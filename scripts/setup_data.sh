#!/bin/bash
# Put the ICCAD 2025 CAD Contest Problem C package into data/ (ASAP7/, ICCAD25_testcases/, openRoad_eval_script/).
# Download the "Test Cases" of Problem C from https://www.iccad-contest.org/2025/Problems.html, then:
#   bash scripts/setup_data.sh <downloaded .zip, or a folder holding the package (also nested zips)>
set -e
src=${1:?path to the downloaded package (.zip or folder)}
ROOT=$(dirname "$(dirname "$(readlink -f "$0")")")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if [ -d "$src" ]; then cp -r "$src"/. "$tmp"/; else unzip -q -o "$src" -d "$tmp" 2>/dev/null || true; fi   # (tolerates odd entries, checked below)
# unpack zips found inside (a cloud-folder download is often a zip of zips)
for i in 1 2 3; do
  find "$tmp" -name "*.zip" -print0 | while IFS= read -r -d '' z; do { unzip -q -o "$z" -d "$(dirname "$z")" 2>/dev/null || true; rm -f "$z"; }; done
done
mkdir -p "$ROOT/data"
for need in ASAP7 ICCAD25_testcases openRoad_eval_script; do
  dir=$(find "$tmp" -type d -name "$need" | head -1)
  [ -n "$dir" ] || { echo "not found in the package: $need/"; exit 1; }
  rm -rf "$ROOT/data/$need"; cp -r "$dir" "$ROOT/data/$need"
done
for d in aes des ac97_top aes_cipher_top pci_bridge32 ariane; do
  test -f "$ROOT/data/ICCAD25_testcases/$d/$d.def" && echo "ok  $d" || echo "MISSING $d"
done
echo "NLDM libraries: $(ls "$ROOT/data/ASAP7/LIB" | grep -c nldm)"
