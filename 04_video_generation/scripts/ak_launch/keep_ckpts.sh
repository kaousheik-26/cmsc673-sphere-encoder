#!/usr/bin/env bash
OUT=$1
EVERY=${2:-1}
C=$OUT/ckpt
last=""
while :; do
  if [ -f $C/latest.pt ]; then
    m=$(stat -c %Y $C/latest.pt)
    if [ "$m" != "$last" ]; then
      sleep 5
      s=$(grep -oE 'VAL step [0-9]+' $OUT/train.log | tail -1 | awk '{print $3}')
      if [ -n "$s" ] && [ $((s % EVERY)) -eq 0 ] && [ ! -f $C/step$(printf %05d $s).pt ]; then
        cp $C/latest.pt $C/step$(printf %05d $s).pt.tmp && mv $C/step$(printf %05d $s).pt.tmp $C/step$(printf %05d $s).pt
        echo "$(date '+%F %T') kept step $s"
      fi
      last=$m
    fi
  fi
  [ -f $OUT/DONE ] && [ "$(stat -c %Y $C/latest.pt)" = "$last" ] && exit 0
  sleep 30
done
