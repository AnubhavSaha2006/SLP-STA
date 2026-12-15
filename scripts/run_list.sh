#!/bin/bash
# Run a chosen list of ICCAD'25 Problem C designs one after the other, then print the results table for them.
#   bash scripts/run_list.sh [-t tag] <design> [<design> ...]
#   bash scripts/run_list.sh all                       # the six designs, smallest first
# Design names: aes des ac97_top aes_cipher_top pci_bridge32 ariane
ROOT=$(dirname "$(dirname "$(readlink -f "$0")")")
VALID="aes des ac97_top aes_cipher_top pci_bridge32 ariane"
tag=final
if [ "$1" = "-t" ]; then tag=${2:?tag}; shift 2; fi
[ $# -gt 0 ] || { echo "usage: bash scripts/run_list.sh [-t tag] <design> ... | all   (designs: $VALID)"; exit 2; }
[ "$1" = all ] && set -- des aes ac97_top aes_cipher_top pci_bridge32 ariane
for d in "$@"; do
  case " $VALID " in *" $d "*) ;; *) echo "unknown design '$d' (valid: $VALID)"; exit 2;; esac
done
echo "running $# design(s) with tag '$tag': $*"
failed=()
for d in "$@"; do
  bash "$ROOT/scripts/run_design.sh" "$d" "$tag" || { echo "$d FAILED"; failed+=("$d"); }
done
echo
python3 "$ROOT/scripts/make_table.py" "$tag" "$@"
[ ${#failed[@]} -eq 0 ] || { echo "failed: ${failed[*]}"; exit 1; }
