#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
baseline=$(cat latest-baseline)
until [[ -f "$baseline/devices-after.txt" ]]; do sleep 5; done
[[ -f "$baseline/request-result.json" ]] || exit 3
for v in hccl gloo profile; do
 bash run.sh "$v" || exit $?
done
