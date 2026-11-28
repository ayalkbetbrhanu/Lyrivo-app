# Lyrivo Offline (personal copy)

1. Put your model here:  models/mms_fa_dynamic_int8.onnx
2. (first time only)    pip install -r requirements.txt     # reuse your existing .venv if it works
3. Start:               ./start.sh
4. Open Chrome:         http://127.0.0.1:8001   (Studio: /studio)
   The API key is printed by start.sh and stored in .lyrivo_api_key.

- Works with no internet: the frontend has no CDN dependencies.
- Local only (127.0.0.1): other devices on your network cannot reach it.
- Uploaded songs and lyrics are saved in backend/uploads and backend/lyrics.
- Slow phone? LYRIVO_THREADS=2 ./start.sh   (or 6/8 on a faster one)
- backend/ctc_viterbi.py is the vectorised aligner (same output as the old loops).
- Model licence: MMS_FA is CC-BY-NC 4.0 - personal, non-commercial use only.
