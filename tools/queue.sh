#!/bin/sh
# Sequential render queue: waits for PID $1, then renders each clip listed in the queue file, one by one.
W=/tmp/claude-0/-home-user-ued-effect/39894a06-2d58-5baf-b8e5-ccd361b6db28/scratchpad
while [ "$1" -gt 1 ] && kill -0 "$1" 2>/dev/null; do sleep 5; done
cd $W/scripts
while true; do
  c=$(head -n1 $W/queue.txt 2>/dev/null)
  [ -z "$c" ] && break
  sed -i '1d' $W/queue.txt
  python3 -I vfx.py $c
done
echo QUEUE_EMPTY
