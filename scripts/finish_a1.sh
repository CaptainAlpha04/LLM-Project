#!/usr/bin/env bash
# Finish Assignment 1 once every source has been filtered:
#   export our crawl -> clean it -> global dedup -> split -> verify trainer
#   -> train the 50k tokenizer on the full train.txt -> encode bins
#   -> analysis, data card, report.
# Usage: bash scripts/finish_a1.sh [WORKERS]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python
W=${1:-28}
export PYTHONIOENCODING=utf-8
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "export crawl";               $PY -m collection.scrape_news export
log "clean crawl";                $PY -m cleaning.pipeline linecount --sources scraped_news --workers 4
                                  $PY -m cleaning.pipeline filter --sources scraped_news --workers 4
log "dedup";                      $PY -m cleaning.pipeline dedup
log "split";                      $PY -m cleaning.pipeline split
log "verify fast == reference";   $PY -u train_tokenizer.py --train data/final/train.txt --verify-mb 1 --verify-vocab 2000
log "train tokenizer";            $PY -u train_tokenizer.py --train data/final/train.txt \
                                      --out artifacts/urdu_bpe_50k.json --workers "$W"
log "encode";                     $PY -u encode_corpus.py --tokenizer artifacts/urdu_bpe_50k.json \
                                      --workers "$W" data/final/train.txt data/final/val.txt
log "analysis";                   $PY -m analysis.analyze_tokenizer --tokenizer artifacts/urdu_bpe_50k.json \
                                      --test data/final/test.txt
log "data card";                  $PY -m cleaning.report --counts artifacts/urdu_bpe_50k.counts.pkl --out DATA_CARD.md
log "report";                     $PY -m analysis.build_report --out report.pdf
log "done"
