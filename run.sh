#!/usr/bin/env bash
set -euo pipefail

cd /home/gabyrod7/side_project/heutemorgen

export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:$PWD/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"

uv run main.py
