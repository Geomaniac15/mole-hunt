#!/bin/sh
# Lights each LED on the UNO Q for 5 seconds, one after another, and says which one is on. Watch the board.
ADB=$(command -v adb || ls ~/Library/Arduino15/packages/arduino/tools/adb/*/adb | tail -1)
for l in red:user red:panic green:user blue:user; do
  echo "Now lit: $l (5 s)"
  "$ADB" shell "echo 1 > /sys/class/leds/$l/brightness; sleep 5; echo 0 > /sys/class/leds/$l/brightness"
  sleep 1
done
echo "Now: the mole's trickle pattern on the red LEDs (8 s)"
"$ADB" shell 'end=$(( $(date +%s) + 8 )); while [ $(date +%s) -lt $end ]; do for v in 1 1 1 0 1 1 0 1 1 1 1 0 1 0; do echo $v > /sys/class/leds/red:user/brightness; echo $v > /sys/class/leds/red:panic/brightness; sleep 0.12; done; done; echo 0 > /sys/class/leds/red:user/brightness; echo 0 > /sys/class/leds/red:panic/brightness'
echo done
