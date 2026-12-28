#!/usr/bin/env bash
# F3 pilot on a RunPod pod. Run it from the repository, which must NOT be inside /workspace:
#   bash scripts/runpod.sh prepare        cheap pod: GPU check, corpus, processed pairs, saved on the volume
#   bash scripts/runpod.sh train          train B and E, evaluate; does whatever "prepare" has not done yet
#                                         (further options are passed to scripts/pod.py)
#   bash scripts/runpod.sh log            follow the output; Ctrl+C leaves the view, not the training
#   bash scripts/runpod.sh stop           stop the work, keep the pod on
set -euo pipefail
cd "$(dirname "$0")/.."
WORK=/root/split_work
LOG=$WORK/pod.log

MODE=()
case "${1:-}" in
  log)  exec tail -n 40 -F "$LOG" ;;
  stop) tmux kill-session -t split; echo "stopped; the pod is still on"; exit ;;
  prepare) MODE=(--prepare-only); shift ;;
  train) shift ;;
  *) sed -n '2,8p' scripts/runpod.sh; exit 1 ;;
esac

PY=$(command -v python || command -v python3)
case "$PWD" in /workspace*) echo "clone the repository outside /workspace, e.g. in /root: a global volume breaks git"; exit 1 ;; esac
if tmux has-session -t split 2>/dev/null; then echo "already running: bash scripts/runpod.sh log"; exit 1; fi
if ! mountpoint -q /workspace; then
  echo "/workspace is not a volume, so results would be lost with the pod. Deploy again with the global volume attached."; exit 1
fi
free=$(df -BG --output=avail /root | tail -1 | tr -dc 0-9)
if [ "$free" -lt 130 ] && [ ! -e "$WORK/asvspoof5/.complete" ]; then
  echo "container disk: $free GB free, 130 GB needed. Deploy again with a container disk of 160 GB."; exit 1
fi

mkdir -p "$WORK"
export HF_HOME=$WORK/hf PIP_ROOT_USER_ACTION=ignore PIP_BREAK_SYSTEM_PACKAGES=1
if ! command -v ffmpeg >/dev/null || ! command -v tmux >/dev/null; then
  apt-get update -qq && apt-get install -y -qq ffmpeg tmux >/dev/null
fi
"$PY" -c "import torch; assert torch.cuda.is_available(), 'torch sees no GPU'"
torch=$("$PY" -c "import torch; print(torch.__version__.split('+')[0])")
# torch stays the version of the image: it matches the GPU driver
"$PY" -m pip install -q "torch==$torch" "torchaudio==$torch" -r requirements.txt "speechbrain==1.1.2"
"$PY" -c "import torch, torchaudio, speechbrain; assert torch.cuda.is_available()"

tmux new-session -d -s split "$PY -u scripts/pod.py --local $WORK $(printf '%q ' "${MODE[@]}" "$@") 2>&1 | tee -a $LOG"
echo "Started. It keeps running when you close VS Code. Follow it with: bash scripts/runpod.sh log"
