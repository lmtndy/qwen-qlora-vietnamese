#!/usr/bin/env bash
# Web UI of this project (MkDocs): bash docs.sh  ->  http://localhost:8102
# First run creates .venv-docs and installs MkDocs (~1 minute). Ctrl+C to stop.
set -euo pipefail
cd "$(dirname "$0")"
PORT="${PORT:-8102}"
VENV="${DOCS_VENV:-.venv-docs}"
PY=python3; command -v "$PY" >/dev/null 2>&1 || PY=python
[ -d "$VENV" ] || "$PY" -m venv "$VENV"
BIN="$VENV/bin"; [ -d "$VENV/Scripts" ] && BIN="$VENV/Scripts"
"$BIN/python" -c "import material" 2>/dev/null || "$BIN/python" -m pip install -q --disable-pip-version-check -r requirements-docs.txt
echo "→ http://localhost:$PORT/   (Ctrl+C to stop)"
exec "$BIN/python" -m mkdocs serve -a "127.0.0.1:$PORT"
