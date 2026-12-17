#!/bin/bash
cd ~/ellinv_dev
mkdir -p runs/set1000
# reuse the pilot's successful records; failed ones are retried
for f in runs/pilot300/[0-9]*.json; do
  grep -q '"status": "ok"' "$f" && cp -n "$f" runs/set1000/
done
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PILOT=$(python3 -c "import json;print(' '.join(map(str,json.load(open('runs/pilot300/_sample.json')))))")
for pass in 1 2 3; do
  echo PASS $pass
  python3 -u -m ellinv.dataset --numbers $PILOT --device cuda --batch 8 --out runs/set1000
  python3 -u -m ellinv.dataset --n 1000 --seed 1 --device cuda --batch 8 --out runs/set1000
  # failed records (HTTP errors) are removed so the next pass retries them
  grep -l '"status": "error"' runs/set1000/[0-9]*.json | xargs -r grep -l "HTTP" | xargs -r rm -f
done
echo ALLDONE
