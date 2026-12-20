#!/bin/bash
# Control the training plan on the cluster (v3 by default; V2_PLAN=v2 for the finished v2). Anyone can use it.
#
#   bash ctl.sh start        start the driver in tmux session "v3" (carries on from wherever it stopped)
#   bash ctl.sh pause        training saves a checkpoint and stops (~1 min); scoring and copying jobs freeze.
#                            GPU compute and CPU drop to ~0. Copying jobs keep their GPU memory while frozen:
#                            if someone needs ALL the GPU memory, use stop instead.
#   bash ctl.sh resume       carry on exactly where it paused
#   bash ctl.sh share N      use at most N% of the machine (10-100). Cores: at once. Fewer training runs at
#                            once: when the current 5M-step chunk ends (pause + resume to apply it at once).
#   bash ctl.sh priority low|normal   low: our jobs yield CPU to everyone else's (nice 10), at once.
#                            normal (the v3 default: we take free CPU first): jobs started from then on.
#   bash ctl.sh stop         everything saves/ends, then the driver exits. Nothing finished is lost.
#   bash ctl.sh status       paused or running, share, what is running, and the report
#   bash ctl.sh dry          the task list and what would start now (starts nothing)
#   bash ctl.sh progress     which stage the plan is at, scores so far, each running job's progress and time left
#   bash ctl.sh usage        CPU, RAM and GPU: the whole machine, ours vs everyone else, top users
cd "$(dirname "$0")"
PLAN=${V2_PLAN:-v3}
V2=${V2_ROOT:-runs/$PLAN}
SESSION=${V2_SESSION:-$PLAN}
mkdir -p $V2
case "$1" in
  start)
    for p in $(pgrep -f "v2_driver.py"); do
      if tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "V2_ROOT=$V2"; then
        echo "the $PLAN driver is already running (pid $p): tmux attach -t $SESSION to watch"; exit 1; fi
    done
    tmux has-session -t $SESSION 2>/dev/null && tmux kill-session -t $SESSION   # a finished driver's shell
    rm -f $V2/STOP
    tmux new -d -s $SESSION "V2_PLAN=$PLAN V2_ROOT=$V2 V2_QUICK=${V2_QUICK:-} .venv/bin/python -u v2_driver.py 2>&1 | tee -a $V2/driver.log; sleep 86400"
    echo "started: tmux attach -t $SESSION to watch (Ctrl-b d to leave it running)";;
  priority)
    [ "$2" = low ] || [ "$2" = normal ] || { echo "usage: bash ctl.sh priority low|normal"; exit 1; }
    echo "$2" > $V2/priority; echo "priority set to $2";;
  pause)  touch $V2/PAUSED; echo "pausing: training stops at its next update with a checkpoint";;
  resume) rm -f $V2/PAUSED; echo "resuming within ~20 s";;
  share)
    [[ "$2" =~ ^[0-9]+$ ]] && [ "$2" -ge 10 ] && [ "$2" -le 100 ] || { echo "usage: bash ctl.sh share 10..100"; exit 1; }
    echo "$2" > $V2/share; echo "share set to $2%";;
  stop)   touch $V2/STOP; echo "stopping: the driver exits once every job has saved/ended";;
  status)
    .venv/bin/python -c "
import json; s = json.load(open('$V2/state.json'))
print('updated', s['time'], '|', 'PAUSED' if s['paused'] else 'running', '| share', s['share'], '% | training slots', s['gpu_slots'])
print('running:', ', '.join(s['running']) or '-'); print('failed:', ', '.join(s['failed']) or '-')
print('tasks done', s['done'], '| waiting', s['pending'])" 2>/dev/null || echo "no state yet (driver not started)"
    pgrep -f "v2_driver.py" >/dev/null && echo "driver: up" || echo "driver: NOT running (bash ctl.sh start)"
    echo; cat $V2/report.md 2>/dev/null;;
  dry)    V2_PLAN=$PLAN V2_ROOT=$V2 V2_QUICK=${V2_QUICK:-} .venv/bin/python v2_driver.py --dry;;
  progress) V2_PLAN=$PLAN V2_ROOT=$V2 .venv/bin/python v2_progress.py;;
  usage)
    echo "=== whole machine ==="
    echo "CPU: $(nproc) cores | load (1/5/15 min): $(cut -d' ' -f1-3 /proc/loadavg)   (above $(nproc) = work waiting)"
    free -g | awk 'NR==2 {print "RAM: " $2 " GB total | " $3 " GB used | " $7 " GB available"}'
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader | \
      awk -F', ' '{print "GPU: " $1 " | compute " $2 " | memory " $3 " of " $4}'
    echo; echo "=== GPU memory by process (ours = bml_clash/training) ==="
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while IFS=, read p m; do
      printf "%10s  %s\n" "$m" "$(ps -o args= -p $p | cut -c1-100)"; done
    echo; echo "=== CPU and RAM: ours vs everyone else ==="
    ps -eo pcpu,rss,args --no-headers | awk '
      /bml_clash\/training/ {oc+=$1; orr+=$2; next} {ec+=$1; er+=$2}
      END {printf "ours:   %5.1f cores  %5.1f GB RAM\nothers: %5.1f cores  %5.1f GB RAM\n", oc/100, orr/1e6, ec/100, er/1e6}'
    echo; echo "=== top 8 CPU users ==="
    ps -eo pcpu,rss,args --sort=-pcpu --no-headers | head -n 8 | \
      awk '{printf "%5.1f cores %5.1f GB  ", $1/100, $2/1e6; $1=$2=""; print substr($0, 3, 90)}'
    echo; echo "=== our share setting ==="
    echo "plan: $PLAN | share: $(cat $V2/share 2>/dev/null || echo 100)% | priority: $(cat $V2/priority 2>/dev/null || echo normal) | paused: $([ -f $V2/PAUSED ] && echo yes || echo no)";;
  *)      sed -n 2,17p "$0";;
esac
