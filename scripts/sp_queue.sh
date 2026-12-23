#!/usr/bin/env bash
# Whole remaining GPU pipeline, safe to stop at any moment (sleep, shutdown, Ctrl-C) and re-run:
#   bash scripts/sp_queue.sh            (from the repo root; log goes to data/sp/queue.log)
# Every step is skipped when its output exists; training resumes from its last checkpoint
# (saved every 15 min). GPU power/utilisation is sampled to results/compute/gpu_usage.csv.
set -uo pipefail
cd "$(dirname "$0")/.."
exec >> data/sp/queue.log 2>&1   # always log here (also when started from the Startup folder)
PY=.venv/Scripts/python.exe
export HF_HOME="$PWD/data/hf" HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8
log() { echo "[$(date '+%F %T')] $*"; }
stage() { echo "$1" > checkpoints/current_stage.txt; log "stage: $1"; }

# One queue at a time.
LOCK=checkpoints/queue.pid
if [[ -f $LOCK ]] && ps -p "$(cat $LOCK)" >/dev/null 2>&1; then
  echo "queue already running (pid $(cat $LOCK))"; exit 1
fi
echo $$ > $LOCK
$PY -m sp.gpumon --interval 15 --parent "$(cat /proc/$$/winpid)" &
MON=$!
trap 'kill $MON 2>/dev/null; echo idle > checkpoints/current_stage.txt; rm -f $LOCK' EXIT
log "queue (re)started"

LR=$(cat checkpoints/chosen_lr.txt)       # from the LR sweep (scripts/sp_queue1.sh)
MAIN_FRAC=0.75                            # brief: 20-30% English replay; Q1 ablation reported separately

ppl() { [[ -f results/ppl/$2.json ]] || { stage "ppl:$2"; $PY -m sp.eval.ppl --model "$1" --name "$2"; }; }
mcq() { [[ -f results/mcq/$2.json ]] || { stage "mcq:$2"; $PY -m sp.eval.mcq --model "$1" --out results/mcq/$2.json; }; }
gen() { [[ -f results/gen/$2/metrics.json ]] || { stage "gen:$2"; $PY -m sp.eval.generate --model "$1" --name "$2" --bs "${3:-16}"; }; }

# 1) Q1 ablation: Urdu share of CPT tokens (20M tokens each).
for f in 0.5 0.75 0.9 1.0; do
  n=abl_ur$f
  [[ -f checkpoints/$n/done ]] && continue
  if [[ ! -f checkpoints/$n/final/config.json ]]; then
    stage "train:$n"
    $PY -m sp.train_cpt --name $n --urdu-frac $f --tokens 20e6 --lr "$LR" --eval-steps 50 --resume || exit 1
  fi
  ppl checkpoints/$n/final $n || exit 1
  mcq checkpoints/$n/final $n || exit 1
  rm -rf checkpoints/$n/final && touch checkpoints/$n/done
done

# 2) Q2 arm: SFT directly on the untouched base model.
if [[ ! -f checkpoints/sft_base/final/config.json ]]; then
  stage "train:sft_base"
  $PY -m sp.train_sft --name sft_base --init Qwen/Qwen2.5-0.5B --resume || exit 1
fi

# 3) Main CPT run, then SFT on top of it.
if [[ ! -f checkpoints/cpt_main/final/config.json ]]; then
  stage "train:cpt_main"
  $PY -m sp.train_cpt --name cpt_main --urdu-frac $MAIN_FRAC --tokens 150e6 --lr "$LR" --eval-steps 100 --resume || exit 1
fi
if [[ ! -f checkpoints/sft_cpt/final/config.json ]]; then
  stage "train:sft_cpt"
  $PY -m sp.train_sft --name sft_cpt --init checkpoints/cpt_main/final --resume || exit 1
fi

# 4) Evaluation of every model (each result file is a skip marker).
ppl Qwen/Qwen2.5-0.5B base;               gen Qwen/Qwen2.5-0.5B base
ppl Qwen/Qwen2.5-0.5B-Instruct instruct;  gen Qwen/Qwen2.5-0.5B-Instruct instruct
ppl checkpoints/cpt_main/final cpt_main;  mcq checkpoints/cpt_main/final cpt_main
for n in sft_cpt sft_base; do
  ppl checkpoints/$n/final $n; mcq checkpoints/$n/final $n; gen checkpoints/$n/final $n
done
mcq Qwen/Qwen2.5-1.5B-Instruct instruct_1.5b; gen Qwen/Qwen2.5-1.5B-Instruct instruct_1.5b 16
mcq Qwen/Qwen2.5-3B-Instruct instruct_3b;     gen Qwen/Qwen2.5-3B-Instruct instruct_3b 8

# 5) LLM judge (local LM Studio server) when it is reachable; otherwise left for later.
if [[ ! -f results/judge/done ]] && curl -s -m 5 http://localhost:1234/v1/models >/dev/null; then
  stage "judge"
  $PY -m sp.eval.judge --models base instruct sft_base sft_cpt instruct_1.5b instruct_3b && touch results/judge/done
fi

stage "report"
$PY -m sp.gpumon --summary > /dev/null
$PY -m sp.aggregate > /dev/null
log "queue done"
