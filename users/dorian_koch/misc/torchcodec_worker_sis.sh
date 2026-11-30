#!/bin/sh
# Stands in for ./sis under misc/torchcodec_worker.py (see there): the Sisyphus worker in the job venv.
exec "$TORCHCODEC_WORKER_PYTHON" -c "$TORCHCODEC_WORKER_BOOT" "$@"
