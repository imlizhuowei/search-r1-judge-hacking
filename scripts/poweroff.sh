#!/usr/bin/env bash
# Power off the AutoDL instance (billing stops) and leave a trace of whether it worked.
#   bash scripts/poweroff.sh <who-called>
# AutoDL's /usr/bin/shutdown is a 3-line script: empty the trash, log to PID 1, then
#   ps -ef | grep supervisord | grep -v grep | awk '{print $2}' | xargs kill
# i.e. it stops the container by killing supervisord. On earlier runs it only printed kill's usage text
# (xargs got no pid: supervisord was not found) and the instance stayed on. We don't know why yet, so this
# writes what the process table looked like to persistent storage before trying, and falls back to
# signalling PID 1 if the container is still alive a minute later.
LOG=/root/autodl-fs/poweroff_attempts.log
{
    echo "=== $(date '+%F %T') poweroff requested by ${1:-unknown}"
    ps -eo pid,ppid,rss,cmd | grep -v grep | grep -E "supervisord|boot.sh" || echo "!! supervisord / boot.sh not in the process table"
    # `free` shows the whole ~1 TB host, not this container: read the container's cgroup
    echo "container RAM used $(( $(cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes) / 1048576 )) MiB"
} >> "$LOG" 2>&1
sync
/usr/bin/shutdown >> "$LOG" 2>&1
sleep 60
echo "$(date '+%F %T') still running 60 s after /usr/bin/shutdown -> kill -TERM 1" >> "$LOG"
sync
kill -TERM 1 >> "$LOG" 2>&1
sleep 30
echo "$(date '+%F %T') still running after kill -TERM 1: power off by hand in the AutoDL console" >> "$LOG"
