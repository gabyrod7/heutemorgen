#!/usr/bin/env bash

set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: $0 <file.mp3>"
    exit 1
fi

FILE="$1"

if [ ! -f "$FILE" ]; then
    echo "Error: File not found: $FILE"
    exit 1
fi

#exec ffplay -nodisp -autoexit -hide_banner "$FILE"
#mpv $FILE
powershell.exe -NoProfile -Command "Start-Process '$(wslpath -w "$FILE")'"
