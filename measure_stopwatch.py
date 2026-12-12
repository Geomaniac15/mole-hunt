'''Time the game's real stopwatch job (agent.stopwatch, SHA-256 x 300,000) many times on this machine.
Usage: python3 measure_stopwatch.py [runs]   -> prints one JSON line'''
import sys, json, statistics, platform, os, hashlib, time

def stopwatch(n):  # identical to agent.stopwatch
    h, t0 = b'mole-hunt', time.perf_counter()
    for _ in range(n):
        h = hashlib.sha256(h).digest()
    return round((time.perf_counter() - t0) * 1000)

runs = int(sys.argv[1]) if len(sys.argv) > 1 else 30
ms = [stopwatch(300000) for _ in range(runs)]
q = statistics.quantiles(ms, n=20)
print(json.dumps({'host': platform.node(), 'machine': platform.machine(), 'system': platform.system(),
                  'cores': os.cpu_count(), 'runs': runs, 'min': min(ms), 'p5': q[0], 'median': statistics.median(ms),
                  'p95': q[-1], 'max': max(ms), 'stdev': round(statistics.stdev(ms), 1), 'all_ms': ms}))
