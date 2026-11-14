#!/bin/bash
# Run a command (default: an interactive shell) in the Docker image with this repository mounted at /work.
#   bash scripts/docker_run.sh                                 # shell
#   bash scripts/docker_run.sh bash scripts/run_design.sh aes  # one design
IMG=${IMG:-slp-sta-sizer}
ROOT=$(dirname "$(dirname "$(readlink -f "$0")")")
TTY=""; [ -t 0 ] && TTY="-it"
exec docker run --rm --entrypoint= $TTY -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$ROOT":/work -w /work "$IMG" "${@:-bash}"
