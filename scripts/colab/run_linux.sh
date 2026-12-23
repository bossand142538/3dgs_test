#!/usr/bin/env bash
# The source tree builds the web viewer with Node. The portable ZIP already has it.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(cd "$here/../.." && pwd)
if [[ $# -eq 0 || "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  exec python3 "$here/studio_worker.py" --help
fi
if [[ "$(uname -sm)" != 'Linux x86_64' ]]; then
  echo 'This launcher needs Linux x86_64 and an NVIDIA GPU. See README.md for macOS.' >&2
  exit 1
fi

started=$(date +%s.%N)
export SPLAT_ENV_DIR=${SPLAT_ENV_DIR:-"$project/.venv-nvidia"}
python="$SPLAT_ENV_DIR/bin/python"
marker="$SPLAT_ENV_DIR/.studio-setup"
expected=$(sha256sum "$here/setup.sh" | cut -d' ' -f1)
if [[ ! -x "$python" || ! -f "$marker" || $(cat "$marker") != "$expected" ]]; then
  bash "$here/setup.sh"
  printf '%s' "$expected" > "$marker"
fi

if [[ ! -s "$here/viewer-template.html" ]]; then
  if [[ ! -f "$project/web/offline.js" || ! -f "$here/build_bundle.py" ]]; then
    echo 'Unpack the complete Studio ZIP, including scripts/colab/viewer-template.html.' >&2
    exit 1
  fi
  if [[ ! -d "$project/web/node_modules" ]]; then
    npm --prefix "$project/web" ci
  fi
  mkdir -p "$SPLAT_ENV_DIR/share/splat"
  export SPLAT_VIEWER_TEMPLATE="$SPLAT_ENV_DIR/share/splat/viewer-template.html"
  "$python" - "$here" <<'PY'
import os
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from build_bundle import build_viewer_template
build_viewer_template(Path(os.environ["SPLAT_VIEWER_TEMPLATE"]).resolve())
PY
fi

export SPLAT_SETUP_SECONDS
SPLAT_SETUP_SECONDS=$("$python" -c 'import sys,time; print(round(time.time()-float(sys.argv[1]),3))' "$started")
exec "$python" -u "$here/studio_worker.py" "$@"
