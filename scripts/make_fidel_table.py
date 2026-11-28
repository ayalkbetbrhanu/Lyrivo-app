name: Prepare offline assets
on:
  workflow_dispatch:
permissions:
  contents: write
jobs:
  prepare:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - name: fidel_table.json
        run: |
          pip install uroman
          mkdir -p frontend scripts
          cp -n make_fidel_table.py scripts/ 2>/dev/null || true
          cd frontend && python ../scripts/make_fidel_table.py
      - name: ONNX Runtime Web files
        run: |
          mkdir -p frontend/ort
          npm pack onnxruntime-web@1.19.2
          tar -xzf onnxruntime-web-1.19.2.tgz
          cp package/dist/ort.min.js frontend/ort/
          for f in package/dist/*.wasm package/dist/*.mjs; do
            case "$f" in *jsep*) ;; *) cp "$f" frontend/ort/ ;; esac
          done
          rm -rf package onnxruntime-web-1.19.2.tgz
          ls -la frontend/ort
      - name: Commit
        run: |
          git config user.name "github-actions"
          git config user.email "actions@github.com"
          git add frontend/fidel_table.json frontend/ort
          git commit -m "Add offline assets (fidel table + ORT)" || echo "nothing to commit"
          git push
