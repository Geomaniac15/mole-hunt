#!/bin/sh
# Measures the stopwatch on this Mac and on the UNO Q (over USB) and compares them.
cd "$(dirname "$0")"
RUNS=${1:-30}
ADB=${MOLE_ADB:-$(command -v adb || ls ~/Library/Arduino15/packages/arduino/tools/adb/*/adb | tail -1)}
echo "Timing $RUNS runs on this Mac..."
python3 measure_stopwatch.py "$RUNS" > /tmp/mac.json
echo "Timing $RUNS runs on the UNO Q..."
"$ADB" push measure_stopwatch.py /tmp/measure_stopwatch.py >/dev/null && "$ADB" shell python3 /tmp/measure_stopwatch.py "$RUNS" > /tmp/board.json
python3 - <<'PY'
import json
m, b = json.load(open('/tmp/mac.json')), json.load(open('/tmp/board.json'))
for name, d in (('Mac', m), ('UNO Q', b)):
    print(f"{name:6} {d['system']}/{d['machine']} x{d['cores']}: median {d['median']} ms, range {d['min']}-{d['max']} ms, stdev {d['stdev']} ms")
print(f"\nThe UNO Q is {b['median']/m['median']:.1f}x slower (median vs median).")
gap = b['min'] - m['max']
print(f"Slowest Mac run {m['max']} ms vs fastest UNO Q run {b['min']} ms: " + (f"NO OVERLAP, gap of {gap} ms." if gap > 0 else "the ranges OVERLAP."))
thr = (m['max'] + b['min']) / 2
acc = (sum(x < thr for x in m['all_ms']) + sum(x >= thr for x in b['all_ms'])) / (len(m['all_ms']) + len(b['all_ms']))
print(f"A single test with a {thr:.0f} ms threshold classifies {acc:.0%} of runs correctly.")
json.dump({'mac': m, 'uno_q': b}, open('stopwatch_proof.json', 'w'), indent=1)
print('Saved stopwatch_proof.json')
PY
