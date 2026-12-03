#!/bin/sh
set -eu

if [ "${SKIP_PREFLIGHT:-0}" != "1" ]; then
    python -m core.preflight
fi

exec "$@"
