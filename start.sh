#!/usr/bin/env bash
# Lyrivo Offline - one-command start (Termux or any Linux)
cd "$(dirname "$0")" || exit 1

[ -d .venv ] && source .venv/bin/activate

if [ ! -f models/mms_fa_dynamic_int8.onnx ]; then
  echo "ERROR: models/mms_fa_dynamic_int8.onnx is missing. Copy your model file there."
  exit 1
fi

# Private key for this copy only (created once, never leaves the phone)
if [ ! -f .lyrivo_api_key ]; then
  python - <<'PY'
import secrets
open(".lyrivo_api_key", "w").write(secrets.token_urlsafe(24))
PY
  chmod 600 .lyrivo_api_key
fi
export LYRIVO_API_KEY="$(cat .lyrivo_api_key)"

# Threads for the model (override: LYRIVO_THREADS=2 ./start.sh)
export LYRIVO_THREADS="${LYRIVO_THREADS:-4}"

echo "Lyrivo Offline: open  http://127.0.0.1:8001  in Chrome"
echo "API Key (paste it in the page):  $LYRIVO_API_KEY"
cd backend && exec uvicorn main:app --host 127.0.0.1 --port 8001
