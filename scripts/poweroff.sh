#!/usr/bin/env bash
# Power off the AutoDL instance (billing stops) and leave a trace of whether it worked.
#   bash scripts/poweroff.sh <who-called>
#
# AutoDL's /usr/bin/shutdown is a 3-line script: empty the trash, log to PID 1, then
#   ps -ef | grep supervisord | grep -v grep | awk '{print $2}' | xargs kill
# i.e. it stops the container by killing supervisord. 12-03: it worked when run from a terminal but failed
# from on_boot.sh and the dead-man timer (kill printed its usage text = no pid found). The process table we
# logged in those runs was cut off ("/bin/supervisord -c /init/supervisor"): ps there limits lines to a
# narrow width, and `ps -ef` puts the command at column ~52, so "supervisord" fell off the line and grep
# found nothing. So we do the same steps ourselves, finding supervisord by process name (pgrep -x), which
# does not depend on the line width.
LOG=/root/autodl-fs/poweroff_attempts.log
log() { echo "$*" >> "$LOG"; }
log "=== $(date '+%F %T') poweroff requested by ${1:-unknown} (COLUMNS=${COLUMNS:-unset})"
log "container RAM used $(( $(cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes) / 1048576 )) MiB"
pids=$(pgrep -x supervisord)
if [ -z "$pids" ]; then   # fallback without procps: scan /proc
    for d in /proc/[0-9]*; do [ "$(cat "$d/comm" 2>/dev/null)" = supervisord ] && pids="$pids ${d#/proc/}"; done
fi
log "supervisord pid(s): ${pids:-NONE}"
sync
rm -rf /root/.local/share/Trash
echo "[$(date +"%Y-%m-%d %H:%M:%S")] user execute shutdown command in container!" > /proc/1/fd/1 2>/dev/null
[ -n "$pids" ] && kill $pids >> "$LOG" 2>&1
sleep 60
log "$(date '+%F %T') still running 60 s after killing supervisord -> SIGKILL"
sync
[ -n "$pids" ] && kill -9 $pids >> "$LOG" 2>&1
sleep 30
log "$(date '+%F %T') still running: power off by hand in the AutoDL console"
