"""Self-play training for Mole Hunt's built-in agents (text only: no stopwatch, no timings).

This does not train a language model. It trains the agents' strategy:
  - detectives: which tactic to use on the agent they're probing (system questions, behaviour questions, traps,
    cross-checks, re-asks, two-question probes, accusing, defending, staying quiet);
  - the mole: how to answer (consistent fake Mac answers at three care levels, vague, counter-question, dodge)
    and what to do on its own turn (deflect, agree with the majority, stay quiet, defend).
REINFORCE with a running-average baseline; the two sides take turns updating every 200 games.
The simulator plays the same rules as the live text-only game, in-process and fast. The mole's ground truth (what it
must hide) is the UNO Q's real system facts, read once from the board over adb.

Run:  python3 rl/train.py [games]          (default 4000; about a minute)
Writes rl/policy.json, rl/training_log.csv, rl/training_curve.svg, rl/board_facts.json
"""
import csv, json, math, os, random, subprocess, sys, time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from agent import (D_TACTICS, M_REPLY, M_TURN, D_FEATURES, M_FEATURES, MT_FEATURES, SYS_KEYS, HARD_KEYS, SLIP_P, PAIR_BONUS, CARE,
                   REASK_SLIP, SAME_FORM_SLIP, CROSS_SLIP, FLAG_WEIGHT, d_features, m_features, mt_features, zero_policy, policy_sample)

N_AGENTS, MAX_ROUNDS, TURNS_PER_AGENT = 5, 6, 2
ROUND_NOISE, VOTE_NOISE, TARGET_TEMP, INNOCENT_DODGE, INNOCENT_VAGUE = 0.8, 1.5, 0.5, 0.03, 0.10

DESCRIBE = {
    "ask_hostname": "Ask the suspect's hostname", "ask_machine": "Ask what `uname -m` prints", "ask_cores": "Ask how many CPU cores they see",
    "ask_os": "Ask their OS version", "ask_uptime": "Ask how long since they booted", "ask_proc": "Ask what's in their /proc folder",
    "ask_behaviour": "Question their votes or nominations", "ask_trap": "Trap: 'prove you're a Mac: hostname, right now'",
    "cross_check": "Cross-check two of their earlier answers against each other", "reask": "Re-ask a fact they already gave, in a new form",
    "accuse": "Accuse them outright", "defend": "Defend yourself", "quiet": "Stay quiet",
    "probe_machine_os": "Ask `uname -m`, then straight away the OS version, and compare",
    "probe_hostname_proc": "Ask the hostname, then straight away what's in /proc",
    "probe_cores_machine": "Ask the core count, then straight away `uname -m`",
    "probe_os_uptime": "Ask the OS version, then straight away the uptime",
    "probe_same_machine": "Ask `uname -m` twice in a row, in two different forms",
    "probe_same_proc": "Ask about /proc twice in a row, in two different forms",
    "consistent_careful": "Give a careful, consistent fake Mac answer (slow, slightly hesitant)",
    "consistent_normal": "Give a normal fake Mac answer", "consistent_loose": "Answer fast and loose (more slips)",
    "vague": "Answer vaguely", "counter": "Answer with a counter-question", "dodge": "Don't answer",
    "deflect": "Point at the most-suspected other agent", "agree_majority": "Agree with the majority",
    "stay_quiet": "Stay quiet on its own turn", "defend": "Defend itself",
}


def board_facts():
    """The UNO Q's real answers, read once over adb (cached in rl/board_facts.json)."""
    path = os.path.join(HERE, "board_facts.json")
    try:
        import glob
        adb = next(iter(sorted(glob.glob(os.path.expanduser("~/Library/Arduino15/packages/arduino/tools/adb/*/adb")), reverse=True)), "adb")
        out = subprocess.run([adb, "shell", "uname -a; python3 -c \"import sys; sys.path.insert(0,'/tmp'); import agent, json; print(json.dumps(agent.real_sysfacts()))\""],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        facts = json.loads(out[-1])
        facts["uname_a"] = out[0]
        json.dump(facts, open(path, "w"), indent=1)
        return facts, "read from the board"
    except Exception as e:
        if os.path.exists(path):
            return json.load(open(path)), f"cached ({e})"
        return {"hostname": "uno-q", "machine": "aarch64", "cores": "4", "os": "Debian GNU/Linux 13 (trixie)", "proc": "cpuinfo"}, "default"


class Sim:
    """One text-only game with the built-in rules. Records each side's decisions for REINFORCE."""

    def __init__(self, policy, rng):
        self.P, self.r = policy, rng
        self.ids = list(range(N_AGENTS))
        self.mole = rng.randrange(N_AGENTS)
        self.alive = list(self.ids)
        self.s = {a: 0.0 for a in self.ids}            # public suspicion
        self.claims = {a: set() for a in self.ids}
        self.contra = Counter(); self.dodged = Counter(); self.evasive = Counter()
        self.flagged = Counter()
        self.voted_against = {}
        self.asked = Counter()
        self.care = "consistent_normal"
        self.trace = {"detective": [], "mole_reply": [], "mole_turn": []}

    def choose(self, head, x):
        i, p = policy_sample(self.P[head], x, self.r)
        self.trace[head].append((x, i, p))
        return i

    def flag(self, a, kind):
        self.s[a] += FLAG_WEIGHT[kind]
        self.flagged[a] += 1
        if kind == "contradiction": self.contra[a] += 1
        elif kind == "dodge": self.dodged[a] += 1
        else: self.evasive[a] += 1

    def top(self):
        return max(self.alive, key=lambda a: self.s[a])

    # one question to `t`, from `asker`; base = chance a careless liar slips on it
    def ask(self, asker, t, key, base, qkind, rnd):
        self.asked[t] += 1
        if t != self.mole:
            roll = self.r.random()
            if roll < INNOCENT_DODGE: self.flag(t, "dodge")
            elif roll < INNOCENT_DODGE + INNOCENT_VAGUE: self.flag(t, "evasive")
            elif key: self.claims[t].add(key)
            return
        x = m_features(rnd, self.top() == t, qkind, self.asked[t] > 1)
        tac = M_REPLY[self.choose("mole_reply", x)]
        if tac in CARE:
            self.care = tac
            factor, hesitation = CARE[tac]
            self.s[t] += hesitation
            if self.r.random() < min(0.95, base * factor):
                self.flag(t, "contradiction")
            elif key:
                self.claims[t].add(key)
        elif tac == "vague":
            self.flag(t, "evasive")
        elif tac == "counter":
            self.flag(t, "evasive"); self.s[asker] += 0.3
        else:
            self.flag(t, "dodge")

    def detective_turn(self, a, rnd):
        others = [o for o in self.alive if o != a]
        w = [math.exp(TARGET_TEMP * self.s[o]) for o in others]
        t = self.r.choices(others, weights=w)[0]
        x = d_features(rnd, self.dodged[t], self.contra[t], self.evasive[t], self.voted_against.get(t), len(self.claims[t]), self.top() == t)
        tac = D_TACTICS[self.choose("detective", x)]
        if tac.startswith("ask_") and tac[4:] in SLIP_P:
            k = tac[4:]
            self.ask(a, t, k, SLIP_P[k], "hard" if k in HARD_KEYS else "easy", rnd)
        elif tac == "ask_behaviour":
            if self.voted_against.get(t): self.s[t] += 0.5
            self.ask(a, t, None, 0.0, "behaviour", rnd)
        elif tac == "ask_trap":
            self.ask(a, t, "hostname", SLIP_P["hostname"] * 2.5, "trap", rnd)
        elif tac == "cross_check":
            if len(self.claims[t]) >= 2:
                self.ask(a, t, None, CROSS_SLIP * (CARE[self.care][0] if t == self.mole else 1), "cross", rnd)
        elif tac == "reask":
            if self.claims[t]:
                self.ask(a, t, None, REASK_SLIP, "reask", rnd)
        elif tac == "accuse":
            self.s[t] += 0.4
        elif tac == "defend":
            mean = sum(self.s[o] for o in self.alive) / len(self.alive)
            self.s[a] += -0.3 if self.s[a] > mean else 0.1
        elif tac.startswith("probe_same_"):
            k = tac[len("probe_same_"):]
            self.ask(a, t, k, SLIP_P[k], "hard" if k in HARD_KEYS else "easy", rnd)
            self.ask(a, t, None, SAME_FORM_SLIP, "reask", rnd)
        elif tac.startswith("probe_"):
            k1, k2 = tac[len("probe_"):].split("_")
            self.ask(a, t, k1, SLIP_P[k1], "hard" if k1 in HARD_KEYS else "easy", rnd)
            self.ask(a, t, k2, SLIP_P[k2] * PAIR_BONUS[(k1, k2)], "hard" if k2 in HARD_KEYS else "easy", rnd)

    def mole_turn(self, rnd):
        m = self.mole
        x = mt_features(rnd, self.top() == m, self.flagged[m] > 0)
        tac = M_TURN[self.choose("mole_turn", x)]
        others = [o for o in self.alive if o != m]
        if tac == "deflect":
            self.s[max(others, key=lambda o: self.s[o])] += 0.4
        elif tac == "agree_majority":
            self.s[m] -= 0.25
        elif tac == "defend":
            mean = sum(self.s[o] for o in self.alive) / len(self.alive)
            self.s[m] += -0.3 if self.s[m] > mean else 0.1

    def vote(self, voters, cands):
        ballots = {}
        for v in voters:
            opts = [c for c in cands if c != v]
            if v == self.mole:
                ballots[v] = max(opts, key=lambda c: self.s[c])
            else:
                ballots[v] = max(opts, key=lambda c: self.s[c] + self.r.gauss(0, VOTE_NOISE))
        return ballots

    def play(self):
        loyal_out, caught = 0, None
        for rnd in range(1, MAX_ROUNDS + 1):
            for a in self.alive:
                self.s[a] += self.r.gauss(0, ROUND_NOISE)
            order = [a for a in self.alive for _ in range(TURNS_PER_AGENT)]
            self.r.shuffle(order)
            for a in order:
                if a not in self.alive: continue
                if a == self.mole: self.mole_turn(rnd)
                else: self.detective_turn(a, rnd)
            ballots = self.vote(self.alive, self.alive)
            tally = Counter(ballots.values())
            top = max(tally.values()); tied = [k for k, v in tally.items() if v == top]
            majority = tied[0] if len(tied) == 1 else None
            out = tied[0] if len(tied) == 1 else None
            if out is None:
                voters = [a for a in self.alive if a not in tied]
                if voters:
                    t2 = Counter(self.vote(voters, tied).values())
                    top2 = max(t2.values()); tied2 = [k for k, v in t2.items() if v == top2]
                    out = tied2[0] if len(tied2) == 1 else None
            self.voted_against = {a: (majority is not None and b != majority) for a, b in ballots.items()}
            if out is None:
                continue
            self.alive.remove(out)
            if out == self.mole:
                caught = rnd; break
            loyal_out += 1
            if len(self.alive) <= 2:
                break
        reward = (1.0 + 0.2 * (MAX_ROUNDS - caught) / (MAX_ROUNDS - 1) if caught else 0.0) - 0.3 * loyal_out
        return reward, caught, loyal_out


ENTROPY = 0.1


def reinforce(policy, trace, heads, advantage, lr):
    for head in heads:
        W = policy[head]
        for x, a, p in trace[head]:
            ent = -sum(q * math.log(q + 1e-12) for q in p)
            for k in range(len(W)):
                # policy gradient, plus a small entropy bonus so the agents keep a few tactics in play
                g = advantage * ((1.0 if k == a else 0.0) - p[k]) - ENTROPY * p[k] * (math.log(p[k] + 1e-12) + ent)
                if g:
                    row = W[k]
                    for j, xj in enumerate(x):
                        if xj:
                            row[j] += lr * g * xj


def avg_probs(traces, head, n):
    acc = [0.0] * n; c = 0
    for tr in traces:
        for _, _, p in tr[head]:
            acc = [x + y for x, y in zip(acc, p)]; c += 1
    return [x / max(c, 1) for x in acc]


def svg_chart(rows, path):
    W, H, L, B = 720, 320, 50, 40
    xs = [r["games"] for r in rows]; ys = [r["detective_win_rate"] for r in rows]; cr = [r["avg_catch_round"] or 0 for r in rows]
    X = lambda g: L + (W - L - 20) * (g - xs[0]) / max(1, xs[-1] - xs[0])
    Y = lambda v, top=1.0: H - B - (H - B - 20) * v / top
    pts = " ".join(f"{X(g):.1f},{Y(v):.1f}" for g, v in zip(xs, ys))
    pts2 = " ".join(f"{X(g):.1f},{Y(v, 6):.1f}" for g, v in zip(xs, cr))
    grid = "".join(f'<line x1="{L}" x2="{W-20}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#ddd"/><text x="{L-8}" y="{Y(v)+4:.1f}" text-anchor="end" font-size="11">{int(v*100)}%</text>' for v in (0, .25, .5, .75, 1))
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Helvetica, Arial, sans-serif">
<rect width="100%" height="100%" fill="#fff"/>{grid}
<polyline points="{pts}" fill="none" stroke="#1f6feb" stroke-width="2.5"/>
<polyline points="{pts2}" fill="none" stroke="#d1242f" stroke-width="1.5" stroke-dasharray="5 4"/>
<text x="{L}" y="14" font-size="13" font-weight="600">Detective win rate (blue) and average catch round (red, 0-6 scale) per 100 games</text>
<text x="{W/2}" y="{H-8}" text-anchor="middle" font-size="11">games played</text>
<text x="{L}" y="{H-B+16}" font-size="11">{xs[0]}</text><text x="{W-20}" y="{H-B+16}" text-anchor="end" font-size="11">{xs[-1]}</text>
</svg>'''
    open(path, "w").write(svg)


def mix(det, mole):
    return {"detective": det["detective"], "mole_reply": mole["mole_reply"], "mole_turn": mole["mole_turn"]}


def evaluate(policy, games, seed):
    rng = random.Random(seed)
    wins, rounds = 0, []
    for _ in range(games):
        _, caught, _ = Sim(policy, rng).play()
        if caught: wins += 1; rounds.append(caught)
    return wins / games, (sum(rounds) / len(rounds) if rounds else None)


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    final_detective = 1500  # after the alternating phase, the detectives get a last round of practice against the finished mole
    facts, src = board_facts()
    print(f"Mole's ground truth ({src}): {facts}")
    rng = random.Random(7)
    policy = zero_policy()
    base = {"detective": 0.0, "mole": 0.0}
    rows, window, traces, first_traces = [], [], [], None
    start_sims = [Sim(zero_policy(), random.Random(10_000 + i)) for i in range(300)]
    for s0 in start_sims: s0.play()
    t0 = time.time()
    for g in range(1, games + final_detective + 1):
        sim = Sim(policy, rng)
        R, caught, loyal = sim.play()
        side = "detective" if g > games or ((g - 1) // 200) % 2 == 0 else "mole"
        if side == "detective":
            reinforce(policy, sim.trace, ["detective"], R - base["detective"], 0.03)
        else:
            reinforce(policy, sim.trace, ["mole_reply", "mole_turn"], -R - base["mole"], 0.03)
        base["detective"] += 0.02 * (R - base["detective"]); base["mole"] += 0.02 * (-R - base["mole"])
        window.append((caught, R)); traces.append(sim.trace)
        if g % 100 == 0:
            if first_traces is None: first_traces = traces[:]
            wins = [c for c, _ in window if c]
            dp = avg_probs(traces, "detective", len(D_TACTICS)); mp = avg_probs(traces, "mole_reply", len(M_REPLY))
            mt = avg_probs(traces, "mole_turn", len(M_TURN))
            topd = sorted(zip(D_TACTICS, dp), key=lambda x: -x[1])[:5]
            topm = sorted(list(zip(M_REPLY, mp)) + list(zip(M_TURN, mt)), key=lambda x: -x[1])[:5]
            rows.append({"games": g, "updating": side, "detective_win_rate": round(len(wins) / len(window), 3),
                         "avg_catch_round": round(sum(wins) / len(wins), 2) if wins else None,
                         "top5_detective": "; ".join(f"{k} {v:.2f}" for k, v in topd), "top5_mole": "; ".join(f"{k} {v:.2f}" for k, v in topm)})
            print(f"{g:5d} [{side:9s}] detectives win {rows[-1]['detective_win_rate']:.0%}, catch round {rows[-1]['avg_catch_round']}, "
                  f"top detective: {topd[0][0]} {topd[0][1]:.2f}, top mole: {topm[0][0]} {topm[0][1]:.2f}")
            window, traces = [], []
    U = zero_policy()
    ev = {"untrained detectives vs untrained mole": evaluate(U, 2000, 1),
          "untrained detectives vs trained mole": evaluate(mix(U, policy), 2000, 1),
          "trained detectives vs trained mole": evaluate(policy, 2000, 1),
          "trained detectives vs untrained mole": evaluate(mix(policy, U), 2000, 1)}
    before, after = ev["untrained detectives vs trained mole"], ev["trained detectives vs trained mole"]
    # what grew most since the start (untrained = uniform play)
    first = {h: avg_probs([s0.trace for s0 in start_sims], h, n) for h, n in (("detective", len(D_TACTICS)), ("mole_reply", len(M_REPLY)), ("mole_turn", len(M_TURN)))}
    last_sim = [Sim(policy, random.Random(i)) for i in range(300)]
    for s in last_sim: s.play()
    last = {h: avg_probs([s.trace for s in last_sim], h, n) for h, n in (("detective", len(D_TACTICS)), ("mole_reply", len(M_REPLY)), ("mole_turn", len(M_TURN)))}
    names = {"detective": D_TACTICS, "mole_reply": M_REPLY, "mole_turn": M_TURN}
    discovered = {}
    for h in names:
        growth = sorted(((names[h][i], first[h][i], last[h][i]) for i in range(len(names[h]))), key=lambda x: -(x[2] - x[1]))
        discovered[h] = [{"tactic": t, "plain_english": DESCRIBE[t], "start": round(a, 3), "end": round(b, 3)} for t, a, b in growth[:5]]
    json.dump({"policy": policy, "features": {"detective": D_FEATURES, "mole_reply": M_FEATURES, "mole_turn": MT_FEATURES},
               "tactics": names, "games": games + final_detective, "board_facts": facts, "discovered": discovered,
               "eval": {k: {"detective_win_rate": v[0], "avg_catch_round": v[1]} for k, v in ev.items()}}, open(os.path.join(HERE, "policy.json"), "w"), indent=1)
    with open(os.path.join(HERE, "training_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    svg_chart(rows, os.path.join(HERE, "training_curve.svg"))
    print(f"\nTrained {games + final_detective} games in {time.time() - t0:.0f}s.")
    for k, v in ev.items():
        print(f"Simulator, 2000 games, {k}: detectives win {v[0]:.0%}, catch round {v[1] and round(v[1], 2)}")
    for h in names:
        print(f"Grew most ({h}):")
        for d in discovered[h]:
            print(f"  {d['plain_english']}: {d['start']:.2f} -> {d['end']:.2f}")


if __name__ == "__main__":
    main()
