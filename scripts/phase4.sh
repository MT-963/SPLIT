#!/usr/bin/env bash
# Phase 4 on the RunPod pod: the seven frozen seed-0 runs, one after the other, then the evaluation.
#   bash scripts/phase4.sh          start, or continue after an interruption (options go to scripts/phase4.py run)
#   bash scripts/phase4.sh validate [options]    checks and ten-update smoke tests only; also: train, evaluate, import-history,
#                                   statistics, report (see scripts/phase4.py)
#   bash scripts/phase4.sh log      follow the output; Ctrl+C leaves the view, not the work
#   bash scripts/phase4.sh status   finished runs on the volume
#   bash scripts/phase4.sh stop     stop the work, keep the pod on
# The pod stops itself at the end; `touch /root/split_work/KEEP` or --keep-on prevents that.
set -euo pipefail
cd "$(dirname "$0")/.."
WORK=/root/split_work
LOG=$WORK/phase4.log
PY=$(command -v python || command -v python3)
case "${1:-}" in
  log)    exec tail -n 40 -F "$LOG" ;;
  status) exec "$PY" scripts/phase4.py status ;;
  stop)   tmux kill-session -t phase4; echo "stopped; the pod is still on"; exit ;;
esac
case "$PWD" in /workspace*) echo "the repository must be outside /workspace, e.g. in /root"; exit 1 ;; esac
command -v tmux >/dev/null && command -v ffmpeg >/dev/null || { apt-get update -qq && apt-get install -y -qq ffmpeg tmux >/dev/null; }
for s in split phase3 phase4 screen; do
  if tmux has-session -t "$s" 2>/dev/null; then echo "tmux session '$s' is running; one job at a time on this GPU"; exit 1; fi
done
if ! mountpoint -q /workspace; then echo "/workspace is not a volume: results would be lost with the pod"; exit 1; fi
free=$(df -BG --output=avail /root | tail -1 | tr -dc 0-9)
if [ "$free" -lt 130 ] && [ ! -e "$WORK/asvspoof5/.complete" ]; then echo "container disk: $free GB free, 130 GB needed"; exit 1; fi
mkdir -p "$WORK"
export HF_HOME=$WORK/hf PIP_ROOT_USER_ACTION=ignore PIP_BREAK_SYSTEM_PACKAGES=1
torch=$("$PY" -c "import torch; assert torch.cuda.is_available(), 'torch sees no GPU'; print(torch.__version__.split('+')[0])")
# the versions of the controls (run.json); torch stays the version of the image, as it was for them
"$PY" -m pip install -q "torch==$torch" "torchaudio==$torch" -r requirements.txt "speechbrain==1.1.2" \
  numpy==2.5.5 scipy==1.18.1 soundfile==0.14.0 PyYAML==6.0.5 transformers==5.27.1 tokenizers==0.23.3 safetensors==0.8.0 matplotlib
"$PY" -c "import torch, torchaudio, speechbrain; assert torch.cuda.is_available()"
COMMAND=run
case "${1:-}" in validate|run|train|evaluate|import-history|statistics|report) COMMAND=$1; shift ;; esac
OPTIONS=""
[ $# -gt 0 ] && OPTIONS=$(printf '%q ' "$@")
tmux new-session -d -s phase4 "$PY -u scripts/phase4.py $COMMAND $OPTIONS 2>&1 | tee -a $LOG"
echo "Started. Follow it with: bash scripts/phase4.sh log"
