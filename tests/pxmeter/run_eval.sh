#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then echo "usage: $0 MODEL.cif OUTPUT.json REF.cif" >&2; exit 2; fi
model=$1; output=$2; ref=$3
pxm=${PXM:-/tmp/pxmeter-eval-venv/bin/pxm}
[[ -x "$pxm" && -f "$model" && -f "$ref" ]] || { echo 'missing pxm/model/reference' >&2; exit 2; }
"$pxm" -r "$ref" -m "$model" -o "$output"
