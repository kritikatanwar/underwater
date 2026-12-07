#!/usr/bin/env bash
# Full pipeline, in order. Usage:  ./run_all.sh [configs/default.toml]
# Nothing in this script has been executed yet (see README, "Status").
set -euo pipefail
cd "$(dirname "$0")"
CFG="${1:-configs/default.toml}"
PY=.venv/bin/python

echo "== 0. Mathematical validation (no data, no training)";   $PY -m validation.validate_math
echo "== 1. Synthetic EG training library";                    $PY -m src.synthetic          --config "$CFG"
echo "== 2. Approach A: amortised MLP training + selection";   $PY -m src.train_mlp          --config "$CFG"
echo "== 3. Coverage of targets by the synthetic library";     $PY -m src.coverage           --config "$CFG"
for MODE in split full; do
  echo "== 4. [$MODE] MLP-A estimates";                        $PY -m src.estimate_parameters --config "$CFG" --mode $MODE
  echo "== 5. [$MODE] Approach B: self-supervised NLL";        $PY -m src.train_selfsup      --config "$CFG" --mode $MODE
  echo "== 6. [$MODE] EM baseline";                            $PY -m src.em_baseline        --config "$CFG" --mode $MODE
  echo "== 7. [$MODE] Evaluation";                             $PY -m src.evaluate           --config "$CFG" --mode $MODE
  echo "== 8. [$MODE] Figures";                                $PY -m src.plot_results       --config "$CFG" --mode $MODE --method MLP-A
  $PY -m src.plot_results --config "$CFG" --mode $MODE --method MLP-A --overlay-em
  echo "== 9. [$MODE] Tables / report";                        $PY -m src.generate_report    --config "$CFG" --mode $MODE
done
