#!/bin/sh
set -eu
root=${TASKMINT_EVALUATOR_STORAGE:-/var/lib/taskmint-evaluator}
if [ "$(id -u)" -ne 0 ]; then
  echo "Run with sudo to create storage owned by evaluator UID 10003." >&2
  exit 1
fi
install -d -o 10003 -g 10003 -m 0700 "$root" "$root/holdouts"
printf 'Evaluator storage ready at %s (owner 10003:10003, mode 0700).\n' "$root"
