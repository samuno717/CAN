#!/usr/bin/env bash
# Whole HCRL check for both training variants, with a log of every step in reports/hcrl/<variant>/.
# Run from the project root:  bash scripts/hcrl/run_all.sh
set -e
# Output goes to files, which Python on Windows would otherwise write in the ANSI code page and stop
# with an error on the first non-ASCII character
export PYTHONIOENCODING=utf-8
for v in normal_run session; do
  export HCRL_TRAIN=$v
  mkdir -p reports/hcrl/$v
  uv run python -m scripts.hcrl.prepare > reports/hcrl/$v/prepare.log 2>&1
  uv run python -m scripts.hcrl.train > reports/hcrl/$v/train.log 2>&1
  uv run python -m scripts.hcrl.evaluate > reports/hcrl/$v/evaluate.log 2>&1
  echo "== $v done"
  # Progress bars in the log overwrite one line with \r, so split them before looking for the results
  tr '\r' '\n' < reports/hcrl/$v/evaluate.log | grep -E "SUCCESS.*F1" | sed 's/.*__main__[^-]*- //'
done
