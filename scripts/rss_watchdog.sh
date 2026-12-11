#!/usr/bin/env bash
# RSS watchdog for one training process group.
set -uo pipefail

train_pid="${1:?training pid required}"
save_path="${2:?save path required}"
pgid=$(ps -o pgid= -p "$train_pid" | tr -d ' ')
interval="${WALLX_RSS_CHECK_INTERVAL_S:-60}"
ratio="${WALLX_RSS_SOFT_LIMIT_RATIO:-0.85}"
grace="${WALLX_RSS_HARD_EXIT_AFTER_S:-120}"
log="$save_path/rss.log"

read_cgroup_limit() {
  local file value
  for file in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do
    if [ -f "$file" ]; then
      value=$(cat "$file")
      if [ "$value" != "max" ]; then
        echo "$value"
        return
      fi
    fi
  done
}

limit="${WALLX_RSS_SOFT_LIMIT_BYTES:-$(read_cgroup_limit)}"
echo "$(date -Is) watchdog start pid=$train_pid pgid=$pgid limit_bytes=${limit:-unlimited} ratio=$ratio" >> "$log"
violations=0
while kill -0 "$train_pid" 2>/dev/null; do
  rss_kib=$(ps -eo pgid,rss,args | awk -v id="$pgid" '$1 == id {sum += $2} END {print sum+0}')
  echo "$(date -Is) rss_kib=$rss_kib" >> "$log"
  if [ -n "$limit" ]; then
    threshold=$(awk -v x="$limit" -v r="$ratio" 'BEGIN {printf "%.0f", x*r}')
    if [ "$rss_kib" -gt "$threshold" ]; then
      violations=$((violations + 1))
    else
      violations=0
    fi
    if [ "$violations" -ge 2 ]; then
      echo "$(date -Is) RSS_SOFT_LIMIT exceeded; terminating pgid=$pgid" >> "$log"
      kill -TERM -- -"$pgid" 2>/dev/null || true
      sleep "$grace"
      kill -KILL -- -"$pgid" 2>/dev/null || true
      exit 137
    fi
  fi
  sleep "$interval"
done
echo "$(date -Is) watchdog stop pgid=$pgid" >> "$log"
