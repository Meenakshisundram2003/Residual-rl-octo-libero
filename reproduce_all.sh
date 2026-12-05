#!/usr/bin/env bash
# Regenerate every table and figure in the report from the saved evaluation files.
# CPU only. Needs Python 3 with numpy and matplotlib (see requirements.txt). Takes under a minute.
#   bash reproduce_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
OUT=outputs
mkdir -p "$OUT"

echo "=== PPO residual and Octo baseline: Tables I-III (PPO part), Section V.D numbers, Figs. 2(a) and 4 ==="
( cd ppo/scripts
  for s in table1_octo_baseline table2_ppo_all50 table3_ppo_heldout hard_starts fig2a_ppo_curves fig4_head2head; do
    echo "--- $s.py"; "$PY" "$s.py"
  done ) 2>&1 | tee "$OUT/ppo_tables.txt"

echo
echo "=== Off-policy residual: Table III, Figs. 2(b), 3 and 4 (every bar computed from files) ==="
"$PY" offpolicy/reproduce_offpolicy.py --root offpolicy/results --ppo-dir ppo --out "$OUT/offpolicy" 2>&1 | tee "$OUT/offpolicy_tables.txt"

echo
echo "Done. Text output: $OUT/*.txt   Figures: $OUT/offpolicy/*.png|pdf and ppo/figures/*_regenerated.*"
