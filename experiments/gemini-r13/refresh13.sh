#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source ../gemini-r4/environment.sh
exec 8>report13.lock
flock -x 8
phase=$(python -c "import json; print(json.load(open('queue_state.json'))['phase'])")
case "$phase" in
  error|matrix_complete) npu-smi info > closure_cards.txt ;;
esac
python analyze13.py
python pack13.py
python report13.py
python augment13.py
sha256sum gptreport_13.md summary13.json matrix13.json evidence13.tgz > report_files.sha256
sha256sum --check --status report_files.sha256
