"""The referee. Every agent is its own process: the Macs' agents run here, the mole runs on the Arduino UNO Q over USB (adb).
The referee runs the rounds, routes questions to each process, runs stopwatch tests on the target's own hardware, and emits events."""
import glob, hashlib, json, os, queue, random, re, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from personas import PERSONAS, QUESTIONS, QUESTIONS_TEXT
from brains import MockBrain
from agent import norm, opening, SLIP_RE, zero_policy

HERE = os.path.dirname(os.path.abspath(__file__))
AGENT_PY = os.path.join(HERE, "agent.py")
BOARD_PATH = "/tmp/agent.py"
STOPWATCH_N = int(os.environ.get("MOLE_STOPWATCH_N", 300000))
DECOY_LOAD = float(os.environ.get("MOLE_DECOY_LOAD", 0.35))
CHAT_SECONDS = float(os.environ.get("MOLE_CHAT_SECONDS", 90))
FAST_CHAT_SECONDS = float(os.environ.get("MOLE_FAST_CHAT_SECONDS", 4))  # chat length when pace is 0 (tests)
TESTS_PER_ROUND = int(os.environ.get("MOLE_TESTS_PER_ROUND", 2))      # 0 = every agent's own test, as before
MAX_CHAT_LINES = int(os.environ.get("MOLE_MAX_CHAT_LINES", 4))         # per agent per round
TEXT_ONLY = os.environ.get("MOLE_TEXT_ONLY", "0") == "1"
VOTE_SECONDS = float(os.environ.get("MOLE_VOTE_SECONDS", 15))
POLICY_FILE = os.path.join(HERE, "rl", "policy.json")


def load_policy(which=None):
    """'trained' uses rl/policy.json if it exists; 'untrained' (or no file) means uniform play."""
    which = which or os.environ.get("MOLE_POLICY", "trained")
    if which == "trained" and os.path.exists(POLICY_FILE):
        return "trained", json.load(open(POLICY_FILE))["policy"]
    return "untrained", zero_policy()


class EventBus:
    def __init__(self):
        self.events, self.cond = [], threading.Condition()

    def emit(self, type_, **data):
        with self.cond:
            self.events.append({"type": type_, "t": time.time(), **data})
            self.cond.notify_all()

    def reset(self):
        with self.cond:
            self.events = []
            self.cond.notify_all()


# ------------------------------------------------------------------ the board
def local_llm_up():
    import urllib.request
    try:
        return all(b"ok" in urllib.request.urlopen(f"http://127.0.0.1:{p}/health", timeout=2).read() for p in (8081, 8082, 8083, 8084))
    except Exception:
        return False


def find_adb():
    for p in [os.environ.get("MOLE_ADB"), shutil.which("adb"),
              *sorted(glob.glob(os.path.expanduser("~/Library/Arduino15/packages/arduino/tools/adb/*/adb")), reverse=True)]:
        if p and os.path.isfile(p):
            return p
    return None


def board_serial(adb):
    want = os.environ.get("MOLE_SERIAL")
    out = subprocess.run([adb, "devices"], capture_output=True, text=True, timeout=10).stdout
    devs = [l.split()[0] for l in out.splitlines()[1:] if l.strip().endswith("device")]
    if want:
        return want if want in devs else None
    return devs[0] if devs else None


def prepare_board(port):
    """Push agent.py to the board and let the board reach the Mac's relay over USB. Returns (adb, serial) or raises."""
    adb = find_adb()
    if not adb:
        raise RuntimeError("adb not found")
    serial = board_serial(adb)
    if not serial:
        raise RuntimeError("no UNO Q found over USB")
    for cmd in (["push", AGENT_PY, BOARD_PATH], ["reverse", f"tcp:{port}", f"tcp:{port}"]):
        r = subprocess.run([adb, "-s", serial, *cmd], capture_output=True, text=True, timeout=30)
        if r.returncode:
            raise RuntimeError(f"adb {cmd[0]} failed: {(r.stderr or r.stdout).strip()[:120]}")
    return adb, serial


# ------------------------------------------------------------------ one agent = one process
class AgentProcess:
    def __init__(self, persona, is_mole, cmd, timeout=280):
        self.persona, self.is_mole, self.id, self.timeout = persona, is_mole, persona["id"], timeout
        self.lock, self.lines, self.dead = threading.Lock(), queue.Queue(), False
        self.fallback = MockBrain(persona, is_mole)
        self.host, self.cpu = "?", "?"
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def request(self, msg):
        if self.dead:
            raise RuntimeError("process is dead")
        with self.lock:
            try:
                self.p.stdin.write(json.dumps(msg) + "\n")
                self.p.stdin.flush()
                while True:
                    line = self.lines.get(timeout=self.timeout)
                    if line is None:
                        raise RuntimeError("process exited")
                    if line.strip().startswith("{"):
                        break
                reply = json.loads(line)
            except Exception:
                self.dead = True
                raise
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def init(self, mode, relay, policy=None, llm_port=None):
        r = self.request({"op": "init", "persona": self.persona, "is_mole": self.is_mole, "relay": relay, "mode": mode, "policy": policy,
                          "llm_port": llm_port})
        self.host, self.cpu, self.ident = r["host"], r["cpu"], {k: r.get(k) for k in ("code_hash", "policy_hash", "llm")}

    def stopwatch(self):
        return self.request({"op": "stopwatch", "n": STOPWATCH_N})["ms"]

    def led(self, on):
        try:
            self.request({"op": "led", "mode": on if isinstance(on, str) else "trickle" if on else "off"})
        except Exception:
            pass

    def act(self, phase, ctx):
        try:
            return self.request({"op": "act", "phase": phase, "ctx": ctx})
        except Exception as e:
            print(f"[agent] {self.id} {phase} fell back to the Mac: {e}")
            return self.fallback.act(phase, ctx)

    def close(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        try:
            self.p.terminate()
            self.p.wait(timeout=3)
        except Exception:
            self.p.kill()


# ------------------------------------------------------------------ the game
class Game:
    def __init__(self, bus, mode="mock", max_rounds=6, pace=1.0, seed=None, n_agents=5, port=None, use_board=True,
                 tests_per_round=None, chat_seconds=None, text_only=None, policy=None):
        self.bus, self.mode, self.max_rounds, self.pace = bus, mode, max_rounds, pace
        if mode == "mock" and os.environ.get("MOLE_BRAIN", "auto") in ("auto", "local") and local_llm_up():
            self.mode = "local"   # a llama-server per agent is running: every agent thinks with the same small model
        self.port = port or int(os.environ.get("PORT", 8000))
        self.use_board = use_board
        self.tests_per_round = TESTS_PER_ROUND if tests_per_round is None else tests_per_round
        self.chat_seconds = chat_seconds or (CHAT_SECONDS * pace if pace > 0 else FAST_CHAT_SECONDS)
        self.text_only = TEXT_ONLY if text_only is None else bool(text_only)
        self.llm_stats = []
        self.policy_name, self.policy = load_policy(policy)
        self.rng = random.Random(seed)
        cast = PERSONAS[:max(3, min(n_agents, len(PERSONAS)))]
        mole = self.rng.randrange(len(cast))
        self.agents = [dict(p, is_mole=(i == mole), hardware="Arduino UNO Q" if i == mole else "Mac") for i, p in enumerate(cast)]
        self.by_id = {a["id"]: a for a in self.agents}
        self.alive = [a["id"] for a in self.agents]
        self.expelled, self.transcript, self.evidence = [], [], []
        self.ballots, self.nominations, self.asked, self.flags = [], [], set(), []
        self.claims = {}                                    # agent -> {key: first value stated}
        self.used_lines, self.used_openings, self.used_thoughts = set(), set(), set()
        self.procs, self.baseline = {}, None
        self.floor = threading.Lock()
        self.chat_open = False
        self.stopped = False
        self._warned = False

    def emit(self, type_, **data):
        if not self.stopped:
            self.bus.emit(type_, **data)

    def sleep(self, s):
        time.sleep(s * self.pace)

    def read_time(self, text):
        """How long a line stays on screen: 1.2 s plus 60 ms per character (a 15-word line is about 6 s)."""
        return 1.2 + 0.06 * len(text or "")

    # ---- processes -------------------------------------------------------
    def spawn(self):
        relay = f"http://127.0.0.1:{self.port}/llm"
        board = None
        if self.use_board:
            try:
                board = prepare_board(self.port)
            except Exception as e:
                self.emit("notice", text=f"UNO Q not available ({e}). The mole runs as a local process on the Mac this game.")
        for a in self.agents:
            persona = {k: a[k] for k in ("id", "name", "trait")}
            if a["is_mole"] and board:
                adb, serial = board
                cmd = [adb, "-s", serial, "shell", "python3", "-u", BOARD_PATH]
            else:
                cmd = [sys.executable, "-u", AGENT_PY]
            self.procs[a["id"]] = AgentProcess(persona, a["is_mole"], cmd)
        with ThreadPoolExecutor(max_workers=len(self.procs)) as ex:
            # one llama-server per agent: Mac agents on 8081..8084, the mole on its own server on the board (port 8081 there)
            macs = [p for p in self.procs.values() if not (p.is_mole and board)]
            ports = {p.id: 8081 + macs.index(p) if p in macs else 8081 for p in self.procs.values()}
            list(ex.map(lambda p: p.init(self.mode, relay, self.policy, ports[p.id]), self.procs.values()))
        for a in self.agents:
            a["host"] = self.procs[a["id"]].host
        hosts = Counter((p.host, p.cpu) for p in self.procs.values())
        self.emit("info", text="Hosts in play: " + "; ".join(f"{n} on {h} ({c})" for (h, c), n in hosts.items()))
        idents = {json.dumps(p.ident, sort_keys=True) for p in self.procs.values()}
        one = next(iter(self.procs.values())).ident
        if len(idents) == 1:
            llm = one.get("llm")
            h = hashlib.sha256(next(iter(idents)).encode()).hexdigest()[:12]
            detail = f"code {one['code_hash']}, strategy {one['policy_hash']}" + (f", model {llm['model_hash']}, context {llm['n_ctx']}" if llm else ", built-in brain")
            self.emit("info", text=f"All agents identical: {h} ({detail})")
        else:
            self.emit("info", text="WARNING: agents differ: " + "; ".join(f"{p.id}: {p.ident}" for p in self.procs.values()))
        if not self.text_only:
            mac = next(p for p in self.procs.values() if not p.is_mole)
            self.baseline = min(mac.stopwatch(), mac.stopwatch())

    def close(self):
        for p in self.procs.values():
            p.close()

    def stop(self):
        self.stopped = True
        self.close()

    # ---- shared state ----------------------------------------------------
    def ctx(self, round_, question=None, **extra):
        return {"round": round_, "alive": list(self.alive), "expelled": list(self.expelled), "question": question,
                "tested": sorted({e["target"] for e in self.evidence}), "baseline_ms": self.baseline,
                "evidence": self.evidence[-30:], "transcript": self.transcript[-40:],
                "ballots": self.ballots[-20:], "nominations": self.nominations[-20:], "flags": self.flags,
                "asked": sorted(self.asked), "used_lines": sorted(self.used_lines), "used_openings": sorted(self.used_openings),
                "used_thoughts": sorted(self.used_thoughts), "claims": self.claims, "text_only": self.text_only, **extra}

    def is_fresh(self, text):
        return bool(text) and norm(text) not in self.used_lines and opening(text) not in self.used_openings

    def remember(self, text):
        self.used_lines.add(norm(text))
        self.used_openings.add(opening(text))

    def clean_thought(self, th):
        """A thought is shown only once per game."""
        if not th or norm(th) in self.used_thoughts:
            return ""
        self.used_thoughts.add(norm(th))
        return th

    def note_fallback(self, out):
        if out.get("fallback") and not self._warned:
            self._warned = True
            self.emit("notice", text=f"Some AI calls failed, so agents are thinking with their built-in minds. ({out['fallback'][:160]})")

    def act(self, p, phase, ctx):
        t0 = time.time()
        out = p.act(phase, ctx)
        self.note_fallback(out)
        if self.mode == "local" and phase != "followup":
            self.llm_stats.append({"agent": p.id, "mole": p.is_mole, "host": getattr(p, "host", "?"), "phase": phase, "secs": round(time.time() - t0, 2),
                                   "fallback": bool(out.get("fallback")), **(out.get("llm") or {})})
        return out

    def as_ready(self, phase, ctx):
        """No seat order: each agent takes its own time to think, and replies are handled in the order they are ready."""
        done = queue.Queue()
        procs = [self.procs[i] for i in self.alive]

        def work(p):
            time.sleep(random.uniform(0.3, 3.0) * max(self.pace, 0.02))
            done.put((p, self.act(p, phase, ctx)))
        for p in procs:
            threading.Thread(target=work, args=(p,), daemon=True).start()
        for _ in procs:
            yield done.get(timeout=200)

    def unique(self, p, phase, ctx_fn, field, out):
        """Make sure a public line hasn't been said before this game; ask the agent again (up to 3 times) if it has."""
        for _ in range(3):
            if self.is_fresh(out.get(field)):
                return out
            out = self.act(p, phase, ctx_fn())
        return out if self.is_fresh(out.get(field)) else dict(out, **{field: ""})

    def say(self, agent_id, phase, text, round_, thought="", **extra):
        if not self.is_fresh(text):
            return False
        self.remember(text)
        self.transcript.append({"agent": agent_id, "text": text, "round": round_, **({"ask": extra["ask"]} if extra.get("ask") else {})})
        mole = self.by_id[agent_id]["is_mole"]
        if mole:
            self.procs[agent_id].led(True)  # the board's red LED trickles while the mole's words are typed out
        self.emit("agent_said", agent=agent_id, phase=phase, text=text, round=round_, thought=self.clean_thought(thought), mole=mole, **extra)
        self.sleep(self.read_time(text))
        if mole:
            self.procs[agent_id].led(False)
        return True

    def phase(self, name, round_, **extra):
        self.emit("phase_changed", phase=name, round=round_, **extra)
        self.sleep(4.0)

    def band(self, ms):
        x = ms / self.baseline
        return "FAST" if x < 1.6 else "NORMAL" if x < 3 else "SLOW"

    # ---- evidence: the table shares a few tests ----------------------------
    def run_test(self, target):
        p = self.procs[target]
        try:
            ms = p.stopwatch()
        except Exception as e:
            print(f"[stopwatch] {target} failed: {e}")
            ms = round(self.baseline * (5.5 if p.is_mole else 1.0) * random.uniform(0.9, 1.2))
        if not p.is_mole and random.random() < DECOY_LOAD:
            ms = round(ms * random.uniform(2, 4))  # decoy: a Mac under load
        return ms, p.host

    def evidence_phase(self, r):
        n = self.tests_per_round
        self.phase("evidence", r, tests=n)
        noms = []
        for p, out in self.as_ready("evidence", self.ctx(r)):
            if self.stopped:
                return
            t = out.get("target")
            if t not in self.alive or t == p.id:
                t = random.choice([a for a in self.alive if a != p.id])
                out["target"] = t
            out = self.unique(p, "evidence", lambda: self.ctx(r), "why", out)
            why = out.get("why", "")
            if why:
                self.remember(why)
            noms.append((p.id, t))
            self.nominations.append({"round": r, "by": p.id, "target": t, "why": why})
            self.emit("nominated", by=p.id, target=t, why=why, thought=self.clean_thought(out.get("thought", "")), round=r,
                      mole=self.by_id[p.id]["is_mole"])
            self.sleep(self.read_time(why))
        if n <= 0:  # old rule: every nomination is tested
            picks = [(t, [by]) for by, t in noms]
        else:
            tally = Counter(t for _, t in noms)
            order = sorted(tally, key=lambda t: (-tally[t], random.random()))
            picks = [(t, [by for by, x in noms if x == t]) for t in order[:n]]
            self.emit("info", text="Tests this round: " + ", ".join(f"{t} ({tally[t]} vote{'s' if tally[t] > 1 else ''})" for t, _ in picks))
            self.sleep(2.5)
        for t, by in picks:
            if self.stopped:
                return
            self.emit("test_started", target=t, round=r)
            t0 = time.time()
            ms, host = self.run_test(t)
            time.sleep(max(0.0, 3.0 * self.pace - (time.time() - t0)))  # the "timing..." state stays up at least 3 s
            e = {"round": r, "by": by[0], "nominated_by": by, "target": t, "ms": ms, "band": self.band(ms)}
            self.evidence.append(e)
            self.emit("test_result", test="stopwatch", host=host, **e)
            self.sleep(3.0)

    # ---- free-form chat with a countdown and direct questions --------------
    def reply_to(self, r, asker, target, qid, text, extra=None):
        """The asked agent gets the floor next (the caller already holds it). About 8 s to answer at Normal pace."""
        p = self.procs[target]
        q = {"id": qid, "from": asker, "text": text, **(extra or {})}
        x = re.search(r"(?:vote for|vote|test on|nominate|about|off) ([A-Z]{3,})", text)
        if x:
            q["x"] = x.group(1)
        box = {}

        def work():
            box["out"] = self.act(p, "reply", self.ctx(r, q=q))
        th = threading.Thread(target=work, daemon=True)
        th.start()
        th.join(timeout=max(8.0 * self.pace, 0.0) + (60 if self.mode == "claude" else 130 if self.mode == "local" else 5))
        out = box.get("out")
        if out and out.get("speak") and not self.is_fresh(out.get("say")):
            out = self.act(p, "reply", self.ctx(r, q=q))
        if not out or not out.get("speak") or not out.get("say") or not self.say(target, "chat", out["say"], r, out.get("thought", ""), reply_to=asker):
            why = f"{target} didn't answer {asker}'s question"
            self.flags.append({"agent": target, "why": why, "kind": "dodge", "round": r})
            self.emit("tell", agent=target, kind="dodge", text=f"{target} didn't answer.", round=r)
            self.sleep(2.0)
            return
        self.check_answer(target, out, r, asker)

    def check_answer(self, target, out, r, asker=None):
        claim = out.get("claim")
        if claim and claim.get("key"):
            k, v = claim["key"], str(claim.get("value", ""))
            prev = self.claims.setdefault(target, {}).get(k)
            why = None
            if SLIP_RE.search(v):
                why = f"{target} said '{v}' for {k}, which isn't a Mac answer"
            elif prev is not None and prev != v:
                why = f"{target} first said {k} '{prev}', now '{v}'"
            self.claims[target].setdefault(k, v)
            if why:
                self.flags.append({"agent": target, "why": why, "kind": "contradiction", "round": r})
                self.emit("tell", agent=target, kind="contradiction", text=why, round=r)
                self.sleep(2.0)
        if out.get("evasive") and asker:
            self.flags.append({"agent": target, "why": f"{target} was evasive with {asker}", "kind": "evasive", "round": r})
            self.emit("tell", agent=target, kind="evasive", text=f"{target} evaded {asker}'s question.", round=r)
        if out.get("hesitant"):
            self.flags.append({"agent": target, "why": f"{target} hesitated", "kind": "hesitant", "round": r})

    def chat(self, r):
        start = time.time() + 4.0 * self.pace
        deadline = start + self.chat_seconds
        self.emit("phase_changed", phase="chat", round=r, deadline_ms=int(deadline * 1000), seconds=round(self.chat_seconds))
        time.sleep(max(0.0, start - time.time()))
        self.chat_open = True
        counts = {a: 0 for a in self.alive}
        lazy = max(self.pace, 0.02)

        def agent_loop(aid):
            p = self.procs[aid]
            time.sleep(random.uniform(0.2, 2.0) * lazy)
            reasked = False
            while self.chat_open and not self.stopped and time.time() < deadline:
                if counts[aid] >= MAX_CHAT_LINES:
                    time.sleep(0.5)
                    continue
                seen = len(self.transcript)
                out = self.act(p, "chat", self.ctx(r, my_count=counts[aid], seconds_left=round(deadline - time.time())))
                if not out.get("speak") or not out.get("say"):
                    time.sleep(random.uniform(2.0, 5.0) * lazy)  # nothing to say: wait a few seconds, then think again
                    continue
                with self.floor:  # nobody interrupts: wait for the floor
                    if not self.chat_open or time.time() >= deadline:
                        return
                    if len(self.transcript) != seen and not reasked:
                        reasked = True  # the talk moved on while I was thinking: think again
                        continue
                    reasked = False
                    ask = out.get("ask") if out.get("ask") in self.alive and out.get("ask") != aid else None
                    if not self.say(aid, "chat", out["say"], r, out.get("thought", ""), **({"ask": ask} if ask else {})):
                        continue
                    counts[aid] += 1
                    if ask:
                        self.asked.add((ask, out.get("qid") or norm(out["say"])))
                        self.reply_to(r, aid, ask, out.get("qid") or "", out["say"])
                        q2 = out.get("qid2")
                        if q2 and ask in self.alive and self.chat_open and time.time() < deadline:
                            fu = self.act(p, "followup", self.ctx(r, q={"to": ask, "id": q2}))
                            if fu.get("say") and self.say(aid, "chat", fu["say"], r, "", ask=ask):
                                self.asked.add((ask, q2))
                                first = out.get("qid")
                                extra = {"same_form": True} if q2 == f"reask_{first}" else {"pair": [first, q2]}
                                self.reply_to(r, aid, ask, q2, fu["say"], extra)
                time.sleep(random.uniform(0.5, 2.5) * lazy)

        threads = [threading.Thread(target=agent_loop, args=(a,), daemon=True) for a in self.alive]
        for t in threads:
            t.start()
        while time.time() < deadline and not self.stopped:
            time.sleep(0.1)
        with self.floor:  # a line already being shown finishes; then the chat locks
            self.chat_open = False
        self.emit("chat_closed", round=r, text="TIME'S UP · CAST YOUR VOTES")
        self.sleep(2.5)

    # ---- votes -----------------------------------------------------------
    def collect_votes(self, r, voters, ctx_fn, candidates, deadline=None):
        res = []
        procs = [self.procs[a] for a in voters]

        def one(p):
            time.sleep(random.uniform(1.0, 0.7 * VOTE_SECONDS) * min(self.pace, 1.0))   # agents finish voting at their own moment
            out = self.act(p, "vote", ctx_fn())
            self.emit("ballot_cast", by=p.id, round=r)   # who voted is public; who they voted for is not, yet
            return out
        with ThreadPoolExecutor(max_workers=len(procs) or 1) as ex:
            outs = list(ex.map(one, procs))
        if deadline:
            self.sleep(max(0.0, deadline - time.time()) / max(self.pace, 1e-9) if self.pace else 0)
        for p, out in zip(procs, outs):
            v = out.get("vote")
            if v not in candidates or v == p.id:
                v = random.choice([a for a in candidates if a != p.id])
            out = self.unique(p, "vote", ctx_fn, "reason", dict(out, vote=v))
            reason = out.get("reason", "")
            if reason:
                self.remember(reason)
            res.append({"by": p.id, "vote": v, "reason": reason, "thought": self.clean_thought(out.get("thought", "")),
                        "mole": self.by_id[p.id]["is_mole"]})
        return res

    def reveal_wait(self, n):
        self.sleep(1.5 * n + 3.0)  # the page reveals ballots one at a time, 1.5 s apart

    def decide(self, r, tally):
        top = max(tally.values())
        tied = sorted(k for k, v in tally.items() if v == top)
        if len(tied) == 1:
            return tied[0]
        voters = [a for a in self.alive if a not in tied]
        if not voters:
            self.emit("notice", text=f"Tie between {' and '.join(tied)}, and nobody else can vote. Nobody is expelled this round.")
            self.sleep(4)
            return None
        self.emit("info", text=f"Tie between {' and '.join(tied)}. Revote: only the other agents vote, and only between them.")
        self.sleep(3)
        ballots = self.collect_votes(r, voters, lambda: self.ctx(r, candidates=tied), tied)
        tally2 = Counter(b["vote"] for b in ballots)
        self.emit("votes_revealed", round=r, tally=dict(tally2), ballots=ballots, revote=True)
        self.reveal_wait(len(ballots))
        top2 = max(tally2.values())
        tied2 = [k for k, v in tally2.items() if v == top2]
        if len(tied2) == 1:
            return tied2[0]
        self.emit("notice", text=f"Still tied between {' and '.join(sorted(tied2))}. Nobody is expelled this round.")
        self.sleep(4)
        return None

    # ---- main loop -----------------------------------------------------
    def run(self):
        try:
            self._run()
        except Exception as e:
            if not self.stopped:
                self.emit("notice", text=f"Game error: {type(e).__name__}: {e}")
                raise
        finally:
            self.close()

    def _run(self):
        b = self
        self.spawn()
        if self.stopped:
            return
        b.emit("game_started", mode=self.mode, max_rounds=self.max_rounds, baseline_ms=self.baseline, tests_per_round=self.tests_per_round,
               text_only=self.text_only, policy=self.policy_name,
               agents=[{k: a[k] for k in ("id", "name", "trait", "icon", "hardware", "host")} for a in self.agents])
        self.phase("briefing", 0, text=f"{len(self.agents)} agents. {len(self.agents) - 1} run on Macs. One runs on an Arduino UNO Q. They must find it.")
        winner, r = None, 0
        for r in range(1, self.max_rounds + 1):
            if self.stopped:
                return
            b.emit("round_started", round=r)
            # 1. Interrogation: answers arrive in the order the agents are ready
            qs = QUESTIONS_TEXT if self.text_only else QUESTIONS
            q = qs[(r - 1) % len(qs)]
            self.phase("interrogation", r, question=q)
            for p, out in self.as_ready("answer", self.ctx(r, q)):
                out = self.unique(p, "answer", lambda: self.ctx(r, q), "say", out)
                if out.get("say") and self.say(p.id, "interrogation", out["say"], r, out.get("thought", "")):
                    self.check_answer(p.id, out, r)
            # 2. Evidence: nominations, then the shared tests run on each target's own hardware
            if not self.text_only:
                self.evidence_phase(r)
            if self.stopped:
                return
            # 3. Open chat with a countdown
            self.chat(r)
            # 4. Vote
            vote_deadline = time.time() + 4.0 * self.pace + VOTE_SECONDS * self.pace
            self.phase("vote", r, deadline_ms=int(vote_deadline * 1000))
            ballots = self.collect_votes(r, list(self.alive), lambda: self.ctx(r), self.alive, vote_deadline)
            self.ballots += [dict(x, round=r) for x in ballots]
            b.emit("votes_sealed", count=len(ballots), round=r)
            self.sleep(3)
            tally = Counter(x["vote"] for x in ballots)
            b.emit("votes_revealed", round=r, tally=dict(tally), ballots=ballots)
            self.reveal_wait(len(ballots))
            out_id = self.decide(r, tally)
            if out_id is None:
                continue
            was_mole = self.by_id[out_id]["is_mole"]
            self.alive.remove(out_id)
            self.expelled.append(out_id)
            b.emit("agent_expelled", agent=out_id, was_mole=was_mole, hardware=self.by_id[out_id]["hardware"],
                   host=self.by_id[out_id]["host"], round=r)
            time.sleep(0 if not self.pace else max(7.5, 8 * self.pace))   # the ejection screen needs its full 7 s
            if was_mole:
                winner = "spies"; break
            if len(self.alive) <= 2:
                winner = "mole"; break
        mole = next(a["id"] for a in self.agents if a["is_mole"])
        self.procs[mole].led("caught" if winner == "spies" else "win")   # the board's matrix shows the ending
        b.emit("game_over", winner=winner or "mole", mole=mole, rounds=r,
               tells=[e for e in self.evidence if e["target"] == mole],
               caught=[f for f in self.flags if f["agent"] == mole])
