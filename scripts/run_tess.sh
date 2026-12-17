#!/bin/bash
cd ~/ellinv_dev
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
NUMS=$(cat set1000_tess_numbers.txt | tr '\n' ' ')
mkdir -p runs/set1000_notess
for n in $NUMS; do [ -f runs/set1000/$n.json ] && mv runs/set1000/$n.json runs/set1000_notess/; done
for pass in 1 2 3; do
  echo PASS $pass
  python3 -u -m ellinv.dataset --numbers $NUMS --device cuda --batch 8 --out runs/set1000
  grep -l '"status": "error"' runs/set1000/[0-9]*.json | xargs -r grep -l "HTTP" | xargs -r rm -f
done
echo ALLDONE
