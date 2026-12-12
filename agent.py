"""One Mole Hunt agent = one process. Standard library only, so the same file runs on a Mac or on the Arduino UNO Q.

Protocol: one JSON request per line on stdin, one JSON reply per line on stdout.
  {"op":"init", "persona":{...}, "is_mole":bool, "relay":url, "mode":"mock"|"claude"}  -> {"ok", "host", "cpu"}
  {"op":"stopwatch", "n":300000}                                                       -> {"ms", "host"}
  {"op":"act", "phase":..., "ctx":{...}}                                               -> the agent's move, with a private "thought"

The agent keeps its own private notebook (its past thoughts and the evidence it has seen).
In claude mode it builds its prompt here and asks Claude through the Mac's /llm relay.
In mock mode, or if the relay fails, it thinks for itself with the built-in Mind below, on its own hardware.
"""
import hashlib, json, os, platform, random, re, subprocess, sys, threading, time, urllib.request
from collections import Counter

# ================================================================ prompts
RULES = """You are an AI agent in a social-deduction game called MOLE HUNT.
Several agents sit at the table. All but one run on standard Mac hardware. ONE runs on an Arduino UNO Q (the "mole").
All the minds are the same AI, so only hardware gives the mole away.
Each round: the Handler asks a question, every agent answers; then each agent requests ONE stopwatch test on another agent
(the test runs a fixed hashing job on that agent's own hardware; results are public: FAST / NORMAL / SLOW relative to a Mac baseline;
a Mac under load can look slow, so one slow result is not proof); then an open chat; then everyone votes to expel one agent.
The game ends when the mole is expelled, or the mole wins if only 2 agents remain.
HOW TO TALK: plain, direct English. One or two short sentences, max 20 words. No spy slang, no "comrade", no metaphors, no greetings, no filler. Say who you suspect or why you are innocent, and point to specific test results by agent ID and time.
Think for yourself. Form your own theory, which may differ from the others'. Don't repeat phrases already in the transcript."""

INNOCENT = "SECRET: You run on a standard Mac. You do not know who the mole is. Find them using the evidence, and avoid expelling loyal agents."
MOLE = ("SECRET: YOU are the mole. You run on the Arduino UNO Q, which is much slower than a Mac. Never admit it. Survive: claim you are a Mac, "
        "explain away slow results (load, bad luck), steer suspicion and tests onto others, and build alliances.")

THOUGHT = '"thought": "<one honest sentence of private reasoning, never shown to others>"'
PHASE_INSTRUCTIONS = {
    "answer":   'Answer the Handler\'s question. Reply ONLY with JSON: {' + THOUGHT + ', "say": "..."}',
    "evidence": ('The table shares only a few stopwatch tests this round; the most-nominated agents get tested. Nominate ONE other living agent. '
                 'Reply ONLY with JSON: {' + THOUGHT + ', "target": "<ID>", "why": "<public reason, max 12 words>"}'),
    "chat":     ('Open chat with a countdown. There are no turns: speak only if you have something NEW to add (new evidence, a reply, a change of mind). '
                 'Not everything is about the stopwatch: you may instead put a direct, pressuring question to one agent, e.g. a system question its '
                 'machine can answer (hostname, uname -m, cores, uptime, OS version, /proc), a question about its votes or nominations, or a trap. '
                 'The asked agent must answer next. Reply ONLY with JSON: {' + THOUGHT + ', "speak": true or false, "say": "<only if speaking>", '
                 '"ask": "<ID, only if asking a question>"}'),
    "reply":    ('You were asked a direct question and must answer now, in one short sentence. Use your real machine data '
                 '(or, if you are the mole, your consistent Mac cover story). Reply ONLY with JSON: {' + THOUGHT + ', "speak": true, "say": "...", '
                 '"claim_key": "<hostname|machine|cores|uptime|os|proc, if you stated a system fact>", "claim_value": "<the value you stated>"}'),
    "vote":     'Vote to expel one other living agent. Reply ONLY with JSON: {' + THOUGHT + ', "vote": "<ID>", "reason": "<max 15 words>"}',
}


# ================================================================ body
def host():
    return platform.node().split(".")[0] or "unknown"


def cpu():
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        info = open("/proc/cpuinfo").read()
        m = re.search(r"model name\s*:\s*(.+)", info) or re.search(r"Hardware\s*:\s*(.+)", info)
        if m:
            return m.group(1).strip()
        impl = re.search(r"CPU implementer\s*:\s*(\S+)", info)
        part = re.search(r"CPU part\s*:\s*(\S+)", info)
        vendor = {"0x51": "Qualcomm", "0x41": "Arm"}.get(impl.group(1) if impl else "", "ARM")
        return f"{vendor} {platform.machine()} x{os.cpu_count()} (part {part.group(1) if part else '?'})"
    except Exception:
        return platform.machine()


def stopwatch(n):
    h, t0 = b"mole-hunt", time.perf_counter()
    for _ in range(n):
        h = hashlib.sha256(h).digest()
    return round((time.perf_counter() - t0) * 1000)


# ================================================================ strategy (learned by self-play, see rl/train.py)
# Detectives pick a tactic for the agent they're probing; the mole picks how to answer and what to do on its own turn.
# Each head is a softmax over tactics with linear weights on a few simple features. All-zero weights = untrained (uniform).
D_TACTICS = ["ask_hostname", "ask_machine", "ask_cores", "ask_os", "ask_uptime", "ask_proc", "ask_behaviour", "ask_trap",
             "cross_check", "reask", "accuse", "defend", "quiet",
             "probe_machine_os", "probe_hostname_proc", "probe_cores_machine", "probe_os_uptime", "probe_same_machine", "probe_same_proc"]
M_REPLY = ["consistent_careful", "consistent_normal", "consistent_loose", "vague", "counter", "dodge"]
M_TURN = ["deflect", "agree_majority", "stay_quiet", "defend"]
D_FEATURES = ["bias", "round1", "round2", "round3+", "dodged", "no_contradictions", "one_contradiction", "2+_contradictions",
              "evasive", "voted_against_majority", "no_claims", "one_claim", "2+_claims", "top_suspect"]
M_FEATURES = ["bias", "round1", "round2", "round3+", "top_suspect", "easy_system_q", "hard_system_q", "behaviour_q", "trap_q",
              "cross_check_q", "reask_q", "asked_before"]
MT_FEATURES = ["bias", "round1", "round2", "round3+", "top_suspect", "flagged"]
SYS_KEYS = ["hostname", "machine", "cores", "os", "uptime", "proc"]
HARD_KEYS = {"machine", "os", "proc"}
# How hard each fact is to fake as a Mac (chance a careless liar slips) and which back-to-back pairs add pressure.
SLIP_P = {"hostname": 0.04, "machine": 0.10, "cores": 0.06, "os": 0.08, "uptime": 0.02, "proc": 0.14}
PAIR_BONUS = {("machine", "os"): 1.6, ("hostname", "proc"): 1.4, ("cores", "machine"): 1.5, ("os", "uptime"): 1.0}
CARE = {"consistent_careful": (0.4, 0.3), "consistent_normal": (1.0, 0.1), "consistent_loose": (1.6, 0.0)}  # slip factor, hesitation
REASK_SLIP, SAME_FORM_SLIP, CROSS_SLIP = 0.06, 0.10, 0.14
FLAG_WEIGHT = {"contradiction": 3.0, "dodge": 1.0, "evasive": 0.4, "hesitant": 0.3}


def _rbins(r):
    return [1.0, float(r == 1), float(r == 2), float(r >= 3)]


def d_features(r, dodged, contra, evasive, voted_against, n_claims, top):
    return _rbins(r) + [float(dodged > 0), float(contra == 0), float(contra == 1), float(contra >= 2), float(evasive > 0),
                        float(bool(voted_against)), float(n_claims == 0), float(n_claims == 1), float(n_claims >= 2), float(bool(top))]


def m_features(r, top, qkind, asked_before):
    kinds = ["easy", "hard", "behaviour", "trap", "cross", "reask"]
    return _rbins(r) + [float(bool(top))] + [float(qkind == k) for k in kinds] + [float(bool(asked_before))]


def mt_features(r, top, flagged):
    return _rbins(r) + [float(bool(top)), float(bool(flagged))]


def zero_policy():
    return {"detective": [[0.0] * len(D_FEATURES) for _ in D_TACTICS],
            "mole_reply": [[0.0] * len(M_FEATURES) for _ in M_REPLY],
            "mole_turn": [[0.0] * len(MT_FEATURES) for _ in M_TURN]}


def policy_probs(W, x):
    logits = [sum(w * xi for w, xi in zip(row, x)) for row in W]
    m = max(logits)
    ex = [pow(2.718281828, l - m) for l in logits]
    s = sum(ex)
    return [e / s for e in ex]


def policy_sample(W, x, rng):
    p = policy_probs(W, x)
    roll, acc = rng.random(), 0.0
    for i, pi in enumerate(p):
        acc += pi
        if roll <= acc:
            return i, p
    return len(p) - 1, p


# ================================================================ built-in mind (no AI needed)
def norm(text):
    """Lowercase, numbers stripped, punctuation folded: two lines that only differ in numbers count as the same line."""
    return " ".join(re.sub(r"[^a-z ]+", " ", re.sub(r"\d+", "", (text or "").lower())).split())


def opening(text):
    return " ".join(norm(text).split()[:4])


TEMPER = {
    "VOLKOV":   dict(data=0.7, social=0.2, bold=0.9, numbers=0.4, noise=1.4, chatty=0.5),
    "NIGHTJAR": dict(data=1.0, social=0.0, bold=0.4, numbers=0.9, noise=0.4, chatty=0.3),
    "COUNTESS": dict(data=0.5, social=0.5, bold=1.0, numbers=0.3, noise=1.2, chatty=0.9),
    "KLEIN":    dict(data=1.0, social=0.1, bold=0.3, numbers=1.0, noise=0.5, chatty=0.6),
    "MAGPIE":   dict(data=0.5, social=0.9, bold=0.5, numbers=0.3, noise=0.9, chatty=0.9),
    "ORLOV":    dict(data=1.0, social=0.1, bold=0.6, numbers=0.8, noise=0.4, chatty=0.4),
    "SPARROW":  dict(data=0.6, social=0.7, bold=0.5, numbers=0.4, noise=1.3, chatty=0.8),
    "DUCHAMP":  dict(data=0.7, social=0.3, bold=0.8, numbers=0.5, noise=1.0, chatty=0.6),
    "FALCON":   dict(data=0.8, social=0.4, bold=0.7, numbers=0.5, noise=0.8, chatty=0.5),
    "BABUSHKA": dict(data=0.9, social=0.4, bold=0.4, numbers=0.7, noise=0.6, chatty=0.4),
}
DEFAULT_TEMPER = dict(data=0.8, social=0.4, bold=0.6, numbers=0.6, noise=0.8, chatty=0.5)

STYLES = ["terse", "chatty", "sceptical", "nervous", "logical", "aggressive"]
IDENTICAL = os.environ.get("MOLE_IDENTICAL", "1") != "0"   # every agent: same code, model, settings, prompt, policy
STYLE_CHAT = {"terse": -0.2, "chatty": 0.3, "sceptical": 0.0, "nervous": 0.05, "logical": -0.05, "aggressive": 0.15}

LEADIN = {
    "terse":      ["Simple.", "Noted.", "Fine.", "Clear.", "Right.", "OK.", "Facts.", "Short version:"],
    "chatty":     ["Okay, so", "Honestly,", "I keep coming back to this:", "Can I just say,", "Here's what bugs me:",
                   "So, quick thought:", "Not to go on, but", "You know what,", "Funny thing is,", "Alright, everyone,"],
    "sceptical":  ["Hmm.", "I'm not convinced.", "Hang on.", "Really?", "Let's be careful.", "I doubt it.", "Wait a second.",
                   "Convenient, isn't it?", "Not so fast."],
    "nervous":    ["Um,", "Sorry, but", "I might be wrong, but", "This worries me:", "I don't want to accuse anyone, but",
                   "Okay, um,", "Please hear me out:", "I hate saying this, but"],
    "logical":    ["Look at the data:", "By the numbers,", "Fact:", "Step by step:", "The evidence says", "Logically,",
                   "Consider this:", "From the results,", "Statistically,"],
    "aggressive": ["Enough.", "Come on.", "Stop stalling.", "Let's be honest.", "Wake up, everyone.", "No more excuses.",
                   "Listen up.", "Cut the act."],
}

VERDICT = {
    "terse": (["Maybe {a}.", "{a}? Not sure.", "Leaning {a}, barely.", "Slight lean: {a}."],
              ["I suspect {a}.", "My pick: {a}.", "{a}, probably.", "{a} for now."],
              ["It's {a}.", "{a} is the mole.", "Vote {a}.", "{a}. Done."]),
    "chatty": (["I've got a funny feeling about {a}.", "Maybe {a}? Just a feeling.", "I wonder about {a}, to be honest."],
               ["I'm leaning towards {a}, I think.", "{a} is top of my list right now.", "If I had to vote now, it'd be {a}."],
               ["I'm honestly sure it's {a}.", "Everything points at {a}, folks.", "{a} has to be the mole, right?"]),
    "sceptical": (["I'm not sold on {a} either.", "{a} hasn't convinced me.", "I'd keep an eye on {a}."],
                  ["{a}'s story doesn't hold up.", "I'm suspicious of {a}.", "{a} needs a better explanation."],
                  ["{a} can't explain that away.", "I don't buy {a}'s story at all.", "{a} is lying about being a Mac."]),
    "nervous": (["Could it be {a}? I don't know.", "I'm unsure, but maybe {a}.", "{a} makes me a bit nervous."],
                ["I think it might be {a}.", "{a} worries me most.", "Maybe we should vote {a}?"],
                ["I really think it's {a}.", "I'm scared it's {a}.", "It has to be {a}, sorry."]),
    "logical": (["Weak evidence points to {a}.", "Insufficient data, but {a} leads.", "{a} is marginally more likely."],
                ["Most likely candidate: {a}.", "Probability favours {a}.", "{a} is the best fit for the data."],
                ["Conclusion: {a} is the mole.", "The numbers identify {a}.", "{a} is the only consistent explanation."]),
    "aggressive": (["I'm watching you, {a}.", "{a}, don't get comfortable.", "{a} is next on my list."],
                   ["I'm coming for {a}.", "{a} is hiding something.", "{a}, explain yourself."],
                   ["{a} is the mole. Vote them out.", "Get {a} out now.", "{a}, you're done."]),
}

NEUTRAL = {
    "terse": ["Nothing yet.", "Need more data.", "Too early.", "No outlier.", "Undecided."],
    "chatty": ["I really can't tell yet, everyone looks normal.", "We need more tests before anyone gets voted out.",
               "So far everybody seems like a Mac, which is annoying.", "I keep changing my mind, to be honest."],
    "sceptical": ["I don't trust anyone yet.", "Everyone's claims are cheap. Show numbers.", "One test each proves very little.",
                  "Nobody's earned my trust."],
    "nervous": ["I'm worried we'll vote out the wrong one.", "Can we please test more before voting?", "I don't want to guess wrong.",
                "This is stressful. Nobody stands out."],
    "logical": ["The sample is too small to decide.", "No result is outside the Mac range yet.", "We need repeat tests to rule out load.",
                "Current data can't separate anyone."],
    "aggressive": ["Someone here is lying. Speak up.", "Stop hiding. Someone take a test.", "Whoever the mole is, you won't last.",
                   "I'm tired of guessing. Who's slow?"],
}
NEUTRAL_SHARED = ["Someone should time {c}.", "Has anyone re-tested {c}?", "Round {r} gave us nothing clear.",
                  "I'd like a second result for {c}.", "Nobody has mentioned {c} yet. Odd."]

FACT = ["{a} took {ms} ms in round {r}.", "{a}'s test came back at {ms} ms.", "{timer} clocked {a} at {ms} ms.",
        "In round {r}, {a} needed {ms} ms.", "{a} needed {ms} ms to finish the job.", "The stopwatch put {a} at {ms} ms.",
        "{a} came in at {ms} ms.", "{a} posted {ms} ms."]
FACT_MULTI = ["{a} has {n} results, averaging {avg} ms.", "Across {n} tests, {a} averages {avg} ms.",
              "{a}'s average is {avg} ms over {n} runs.", "{n} tests on {a}, mean {avg} ms."]
FACT_OLD = ["Back in round {r}, {a} ran {ms} ms.", "Remember round {r}? {a} took {ms} ms.", "Don't forget {a}'s {ms} ms from round {r}."]
FACT_NONE = ["{a} hasn't been tested yet.", "Nobody has timed {a}.", "We have no numbers on {a}.", "{a} is still untested.",
             "Has anyone checked {a}?", "{a} has dodged the stopwatch so far."]
CMP_SLOW = ["A Mac does that in about {base}.", "That's {x}x the Mac baseline.", "No Mac is that slow.",
            "That's way outside the Mac range.", "Even a busy Mac wouldn't be that slow.", "That's not a load spike, that's different hardware."]
CMP_SLOW_AGAIN = ["Slow twice isn't bad luck.", "Slow again. That's a pattern.", "Repeated slow results. That's telling."]
CMP_MID = ["Borderline.", "Could be load.", "Slow, but not crazy.", "That might be a busy Mac.", "Not damning on its own."]
CMP_FAST = ["That's a normal Mac time.", "Nothing odd there.", "That's clean.", "Looks like a Mac to me."]
AGREE = ["I agree with {b} about {a}.", "{b} is right about {a}.", "Same as {b}: {a}.", "{b} makes a good point about {a}.",
         "I'm with {b} on {a}.", "Backing {b} here. {a} looks wrong."]
DISAGREE = ["I don't agree with {b} about {a}.", "{b}, you're wrong about {a}.", "Sorry {b}, {a} looks fine to me.",
            "{b} is pushing {a} too hard.", "I can't follow {b}'s logic on {a}."]
ASK = ["{a}, why was your time {ms} ms?", "{a}, can you explain that {ms} ms?", "What happened in round {r}, {a}?",
       "{a}, were you under load?", "{a}, will you take another test?"]
ASK_NONE = ["{a}, will you take a test?", "Why hasn't anyone tested {a}?", "Who wants to time {a}?"]

DEF_FAST = ["My time was {ms} ms. That's a Mac.", "I ran {ms} ms. Check it.", "{ms} ms is a Mac time. Look elsewhere.",
            "My result was {ms} ms. I'm clean.", "Check the board: I'm at {ms} ms.", "You're wasting time on me. {ms} ms."]
DEF_SLOW = ["My {ms} ms was load. Test me again.", "One slow run isn't proof. Retest me.", "I was busy during that test. Time me again.",
            "That {ms} ms isn't me. Run it again.", "Retest me and you'll see a normal time.", "Slow once doesn't make me the mole."]
DEF_NONE = ["Nobody has tested me. Do it.", "Test me and you'll see.", "I'm not the mole. Time me.", "Go ahead, put me on the stopwatch.",
            "I'll take a test right now.", "Accusing me without data? Test me first."]
DEF_NONE_TEXT = ["Ask me anything about my machine.", "My answers have all checked out.", "I'm not the mole. Quiz me.",
                 "Go ahead, ask me a system question.", "I've been straight with every answer.", "Accusing me? Check what I've said first."]
MOLE_DEF_NONE_TEXT = ["My answers have been consistent.", "Ask me anything. I'm a Mac.", "You've got nothing on me."]
MOLE_EXCUSE = ["I was under load.", "Something was running in the background.", "That was a bad reading.", "First run is always slow.",
               "I was throttling.", "My fans kicked in mid-test.", "I was indexing files at the time.", "The timer started early on me."]
MOLE_DEF = ["My {ms} ms was a one-off. {ex}", "{ex} Test me again.", "{ex} Ask for a retest.", "Fine, {ms} ms looks bad. {ex}",
            "Don't judge me on one run. {ex}"]
MOLE_DEF_NONE = ["Nobody has even tested me.", "Test me if you like. I'm a Mac.", "You've got no numbers on me."]
MOLE_DEFLECT = ["Why me? {b} took {ms} ms.", "Look at {b} instead: {ms} ms.", "{b} was slow too, at {ms} ms.", "What about {b}'s {ms} ms?",
                "Nobody's asking about {b}'s {ms} ms.", "{b} posted {ms} ms. Why is no one talking about that?"]
MOLE_DOUBT = ["Let's not rush. We need more tests.", "One result proves nothing. Retest everyone.", "Anyone could be under load. Test again.",
              "I'd want two results from everyone first.", "We're guessing. More tests, please.", "Voting on one test is reckless."]

ANS_MAC = ["A Mac.", "I'm on a Mac.", "Apple silicon Mac.", "Standard Mac.", "Mac, same as most of you.", "I run on a MacBook.",
           "A Mac, like the rest of you.", "M-series Mac.", "Mac. Nothing special.", "A regular Mac laptop."]
ANS_MAC_TAIL = ["Test me.", "Time me if you doubt it.", "The stopwatch will confirm it.", "Check my numbers.", "Happy to be tested.", ""]
ANS_MAC_TAIL_TEXT = ["Ask me anything about it.", "Quiz me on my system.", "Happy to answer any system question.", ""]
ANS_BELIEVE_TEXT = ["Ask me anything about my machine.", "Quiz me on my system.", "My answers have been consistent.",
                    "Check my hostname and OS. They match a Mac.", "Because my story hasn't changed once."]
ANS_SPEED = ["About {est} ms.", "Around {est} ms.", "Roughly {est} ms, like any Mac.", "Something near {est} ms.",
             "I'd expect {est} ms or so.", "Under {lim} ms.", "Should be close to {est} ms.", "Mac speed: about {est} ms."]
ANS_SPEED_MOLE = ["About {est} ms, unless I'm under load.", "Around {est} ms on a good day.", "Normally {est} ms. Depends on load."]
ANS_EXPLAIN_FAST = ["{ms} ms. Normal for a Mac.", "{ms} ms. Nothing to explain.", "It was {ms} ms. That's what Macs do.",
                    "{ms} ms is exactly what you'd expect.", "Nothing to explain: {ms} ms."]
ANS_EXPLAIN_NONE = ["Nobody has tested me yet.", "I haven't been timed yet.", "No result yet. Test me.",
                    "There's nothing to explain. I'm untested.", "Still waiting for someone to time me."]
ANS_TRUST = ["{a}. Their {ms} ms is clean.", "I trust {a}: {ms} ms.", "{a}, because of that {ms} ms result.", "{a} looks like a Mac to me.",
             "Probably {a}. Fast result."]
ANS_TRUST_NONE = ["Nobody yet. Too few tests.", "No one until they're tested.", "I trust the stopwatch, not people.",
                  "Trust has to be earned with a test.", "Nobody. Not yet."]
ANS_BELIEVE = ["Because my result was {ms} ms.", "My stopwatch time says so.", "Because I'm fast. Check the board.", "My numbers speak for me.",
               "Because {ms} ms is a Mac time."]
ANS_BELIEVE_NONE = ["Test me and see.", "Put me on the stopwatch.", "You don't have to believe me. Time me.", "Because I'll pass any test."]
ANS_BELIEVE_MOLE = ["Because one bad run doesn't define me.", "Retest me and I'll prove it.", "Because I've answered every question straight."]

WHY = ["Not tested yet.", "No results for them so far.", "Haven't seen their time.", "They've been quiet.", "Want a baseline on them.",
       "Nobody has checked them.", "Their answers felt rehearsed.", "Just being thorough."]
WHY_AGAIN = ["Checking their {ms} ms again.", "Want a second reading.", "Confirming the last result.", "One more run to be sure.",
             "Load or hardware? Let's see.", "That slow time needs a retest."]
WHY_ACCUSED = ["{b} raised doubts.", "{b} has a point about them.", "Testing {b}'s theory."]
REASON_SLOW = ["{ms} ms in round {r}.", "Slowest results.", "{avg} ms average.", "Too slow for a Mac.", "Repeated slow times.",
               "The stopwatch says so.", "Their numbers are off."]
REASON_ACC = ["Most accused.", "{b} made the case.", "The table doubts them.", "Weak defence.", "Their excuses didn't land."]
REASON_NONE = ["Gut feeling.", "No data, just a hunch.", "Least convincing answers.", "Something felt off.", "Process of elimination."]

TH_LEAD = ["{a} at {ms} ms against a {base} baseline is my best lead.", "{a} is the slowest I've seen.", "Could be decoy load, but {a} still stands out.",
           "Two slow runs from {a} would settle it.", "If {a} is just a busy Mac, I'm wrong. I doubt it.", "{a}'s number is the only real signal.",
           "I trust the stopwatch: {a}.", "{a} keeps showing up slow in my notes."]
TH_HUNCH = ["No hard data on {a}, just a hunch.", "I want {a} timed.", "Pure guess on {a}.", "{a} feels off but I can't prove it.",
            "Hunch only: {a}.", "Nothing solid. {a} is a coin flip."]
TH_HUNCH_TEXT = ["No hard evidence on {a}, just a hunch.", "I want {a} on record about their machine.", "Pure guess on {a}.",
                 "{a} feels off but I can't prove it.", "Hunch only: {a}.", "Nothing solid. {a} is a coin flip."]
MOLE_DOUBT_TEXT = ["Let's not rush. Ask more questions.", "Nobody has slipped yet. Keep asking.", "A vague answer isn't proof.",
                   "We're guessing. More questions, please.", "Voting on a hunch is reckless.", "Everyone's answers sound like a Mac to me."]
TH_CLEAN = ["{a} looks clean, but nobody else stands out.", "{a}'s times are normal. I'm guessing.", "I have no real lead yet.",
            "Everything looks like a Mac so far.", "Nobody's slow enough to convict."]
TH_MOLE_HOT = ["My {ms} ms is out there. I need eyes on {a}.", "They have my slow time. Push {a}.", "Deflect before it sticks.",
               "Stay calm. Blame load.", "If they retest me I'm finished.", "Keep them arguing about {a}."]
TH_MOLE_COOL = ["Nobody's onto me yet. Keep {a} in the spotlight.", "{a} is a convenient target.", "Stay quiet and agree with the room.",
                "Blend in. Sound like a Mac.", "Let them chase {a}."]
TH_PASS = ["Nothing new to add.", "Let the others talk.", "Waiting for more.", "I'll hold my view for now.", "Listening for now.",
           "Nothing worth saying yet.", "Saving my point for later.", "I'll let this play out."]
TH_DEFEND = ["I have to answer that.", "They're wrong about me.", "I need to clear my name.", "Annoying. My numbers are fine.",
             "Better respond before this snowballs."]


class Mind:
    """Weighs the real evidence, the talk and its own temperament, then builds a fresh sentence from random parts.
    It never says a line (numbers ignored) or an opening of four words that anyone has used this game."""

    def __init__(self, me, is_mole, ctx, bias, rng, style, policy=None):
        self.id, self.mole, self.ctx, self.r, self.style = me["id"], is_mole, ctx, rng, style
        self.P = policy or zero_policy()
        self.text_only = bool(ctx.get("text_only"))
        self.t = dict(TEMPER.get(self.id, DEFAULT_TEMPER))
        self.t["chatty"] = min(1, max(0, self.t["chatty"] + STYLE_CHAT[style]))
        self.base = ctx.get("baseline_ms") or 200
        self.fast, self.slow = 1.6 * self.base, 3 * self.base
        self.others = [a for a in (ctx.get("candidates") or ctx["alive"]) if a != self.id]
        self.said = ctx.get("transcript", [])
        self.used = set(ctx.get("used_lines", []))
        self.used_open = set(ctx.get("used_openings", []))
        self.used_thoughts = set(ctx.get("used_thoughts", []))
        self.times = {}
        for e in ctx.get("evidence", []):
            self.times.setdefault(e["target"], []).append(e)
        self.accused = {}
        for m in self.said[-15:]:
            for a in ctx["alive"]:
                if a != m["agent"] and a in m["text"]:
                    self.accused.setdefault(a, []).append(m["agent"])
        self.flags = ctx.get("flags", [])
        self.susp = {a: self._suspicion(a) + bias.get(a, 0) + sum(FLAG_WEIGHT.get(f.get("kind"), 2.0) for f in self.flags if f["agent"] == a)
                     for a in self.others}

    # ---- uniqueness
    def fresh(self, make, tries=80):
        for _ in range(tries):
            s = " ".join(make().split())
            s = re.sub(r"([a-z],) ([A-Z])([a-z])", lambda m: f"{m.group(1)} {m.group(2).lower()}{m.group(3)}", s)  # "Honestly, it says"
            if s and norm(s) not in self.used and opening(s) not in self.used_open:
                return s
        return None

    def fresh_thought(self, make, tries=40):
        for _ in range(tries):
            s = make()
            if s and norm(s) not in self.used_thoughts:
                return s
        return ""

    def pick(self, bank, **kw):
        return self.r.choice(bank).format(**kw)

    # ---- reading the room
    def _avg(self, a):
        xs = [e["ms"] for e in self.times.get(a, [])]
        return sum(xs) / len(xs) if xs else None

    def _suspicion(self, a):
        avg = self._avg(a)
        data = 0.0 if avg is None else (avg / self.base - 1.5) / 1.5 - (1.0 if avg < self.fast else 0)
        social = len(self.accused.get(a, [])) * 0.35
        return self.t["data"] * data + self.t["social"] * social + self.r.gauss(0, 0.5 * self.t["noise"])

    def top(self):
        return max(self.others, key=lambda a: self.susp[a])

    def last(self, a):
        return self.times[a][-1] if a in self.times else None

    def slow_count(self, a):
        return sum(1 for e in self.times.get(a, []) if e["ms"] >= self.fast)

    def slowest_other(self):
        slow = [a for a in self.others if self.slow_count(a)]
        return max(slow, key=lambda a: max(e["ms"] for e in self.times[a])) if slow else None

    def mole_target(self):
        b = self.slowest_other()
        if b and self.r.random() < 0.75:
            return b
        crowd = [a for a in self.others if self.accused.get(a)]
        if crowd and self.r.random() < 0.6:
            return max(crowd, key=lambda a: len(self.accused[a]))
        return self.r.choice(self.others)

    def target(self):
        return self.mole_target() if self.mole else self.top()

    def accused_me(self, lines):
        me = self.id

        def strip(t):
            for ok in (f"with {me}", f"{me} has a point", f"{me} timed", f"{me} clocked", f"{me} needed", f"{me} posted", f"{me}'s times are normal", f"{me} is right",
                       f"{me} makes a good", f"Same as {me}", f"Backing {me}", f"{me}'s theory", f"{me} raised"):
                t = t.replace(ok, "")
            return t
        return [m for m in lines if m["agent"] != me and me in strip(m["text"])]

    # ---- parts
    def lead(self, p=0.5):
        return self.r.choice(LEADIN[self.style]) if self.r.random() < p else ""

    def kw(self, a):
        e = self.last(a)
        if not e:
            return dict(a=a)
        return dict(a=a, ms=e["ms"], r=e["round"], n=len(self.times[a]), avg=round(self._avg(a)), base=round(self.base),
                    x=f"{self._avg(a) / self.base:.1f}", timer="I" if e["by"] == self.id else e["by"])

    def fact(self, a):
        e = self.last(a)
        if not e and self.text_only:
            claims = self.ctx.get("claims", {}).get(a, {})
            if claims:
                k, v = self.r.choice(sorted(claims.items()))
                v = "no /proc" if v == "none" else v
                return self.r.choice([f"{a} claims {KEY_LABEL[k]} {v}.", f"{a} told us {v} for {KEY_LABEL[k]}.", f"{a}'s {KEY_LABEL[k]}: {v}, apparently."])
            return self.r.choice([f"{a} hasn't answered a system question yet.", f"We know nothing about {a}'s machine.", f"Nobody has quizzed {a} yet."])
        if not e:
            return self.pick(FACT_NONE, a=a)
        k = self.kw(a)
        banks = [FACT]
        if len(self.times[a]) > 1:
            banks.append(FACT_MULTI)
        if e["round"] < self.ctx["round"]:
            banks.append(FACT_OLD)
        return self.pick(self.r.choice(banks), **k)

    def compare(self, a):
        avg = self._avg(a)
        if avg is None:
            return ""
        if avg >= self.slow:
            bank = CMP_SLOW + (CMP_SLOW_AGAIN if self.slow_count(a) > 1 else [])
        elif avg < self.fast:
            bank = CMP_FAST
        else:
            bank = CMP_MID
        return self.pick(bank, **self.kw(a))

    def verdict(self, a):
        s = self.susp.get(a, 0)
        weak, mid, strong = VERDICT[self.style]
        bank = strong if s > 1.5 and self.t["bold"] > 0.4 else mid if s > 0.6 else weak
        return self.pick(bank, a=a)

    def accuse(self, a):
        def make():
            parts = []
            roll = self.r.random()
            flags = [f for f in self.flags if f["agent"] == a]
            if flags and roll < 0.6:
                f = self.r.choice(flags)
                bank = {"dodge": DODGE_FACT, "evasive": EVASIVE_FACT, "hesitant": EVASIVE_FACT}.get(f.get("kind"), FLAG_FACT)
                parts.append(self.pick(bank, a=a, why=f["why"].rstrip(".")))
            elif a in self.times and roll < 0.35 + 0.55 * self.t["numbers"]:
                parts.append(self.fact(a))
                if self.r.random() < 0.55:
                    parts.append(self.compare(a))
            elif self.accused.get(a) and roll < 0.7:
                b = self.r.choice(self.accused[a])
                if b != self.id:
                    parts.append(self.pick(AGREE, a=a, b=b))
            elif a not in self.times and roll < 0.8 and not self.text_only:
                parts.append(self.pick(FACT_NONE + ASK_NONE, a=a))
            if a in self.times and self.style in ("sceptical", "aggressive", "chatty") and self.r.random() < 0.3:
                parts.append(self.pick(ASK, **self.kw(a)))
            else:
                parts.append(self.verdict(a))
            parts = [p for p in parts if p]
            if len(parts) > 1:  # a lead-in only goes in front of a fact, never in front of a bare verdict
                parts.insert(0, self.lead())
            return " ".join(p for p in parts if p)
        return self.fresh(make)

    def neutral(self):
        c = self.r.choice(self.others)
        bank = NEUTRAL_TEXT if self.text_only else NEUTRAL[self.style] + NEUTRAL_SHARED
        return self.fresh(lambda: " ".join(p for p in [self.lead(0.3), self.pick(bank, c=c, r=self.ctx["round"])] if p))

    def defend(self):
        e = self.last(self.id)
        if self.mole:
            def make():
                opts = [lambda: self.pick(MOLE_DEF, ms=e["ms"], ex=self.r.choice(MOLE_EXCUSE)) if e else
                        self.pick(MOLE_DEF_NONE_TEXT if self.text_only else MOLE_DEF_NONE)]
                b = self.slowest_other()
                if b:
                    s = max(self.times[b], key=lambda x: x["ms"])
                    opts.append(lambda: self.pick(MOLE_DEFLECT, b=b, ms=s["ms"]))
                else:
                    opts.append(lambda: self.pick(MOLE_DOUBT_TEXT if self.text_only else MOLE_DOUBT))
                return " ".join(p for p in [self.lead(0.35), self.r.choice(opts)()] if p)
            return self.fresh(make)
        if e:
            bank = DEF_SLOW if e["ms"] >= self.fast else DEF_FAST
            return self.fresh(lambda: " ".join(p for p in [self.lead(0.35), self.pick(bank, ms=e["ms"])] if p))
        return self.fresh(lambda: " ".join(p for p in [self.lead(0.35), self.pick(DEF_NONE_TEXT if self.text_only else DEF_NONE)] if p))

    def thought_about(self, a):
        e = self.last(a)
        mine = self.last(self.id)
        if self.mole:
            if mine and mine["ms"] >= self.fast:
                return self.fresh_thought(lambda: self.pick(TH_MOLE_HOT, a=a, ms=mine["ms"]))
            return self.fresh_thought(lambda: self.pick(TH_MOLE_COOL, a=a))
        if self.text_only:
            f = [x for x in self.ctx.get("flags", []) if x["agent"] == a]
            if f:
                return self.fresh_thought(lambda: self.r.choice([f"{a}: {f[-1]['why']}. That's my lead.", f"{a} cracked once. Keep pushing.",
                                                                  f"{a}'s answers don't hold up.", f"Remember: {f[-1]['why']}."]))
        if e and (self._avg(a) or 0) < self.fast:
            return self.fresh_thought(lambda: self.pick(TH_CLEAN, a=a))
        if e:
            return self.fresh_thought(lambda: self.pick(TH_LEAD, **self.kw(a)))
        return self.fresh_thought(lambda: self.pick(TH_HUNCH_TEXT if self.text_only else TH_HUNCH, a=a))

    # ---- phases
    def answer(self, q):
        ql, mine = q.lower(), self.last(self.id)
        if "believe you're on a mac" in ql:
            if self.mole and mine and mine["ms"] >= self.fast:
                return self.fresh(lambda: " ".join(p for p in [self.lead(0.4), self.pick(ANS_BELIEVE_MOLE)] if p))
            bank = ANS_BELIEVE if mine and mine["ms"] < self.fast else ANS_BELIEVE_TEXT if self.text_only else ANS_BELIEVE_NONE
            return self.fresh(lambda: " ".join(p for p in [self.lead(0.4), self.pick(bank, ms=mine["ms"] if mine else 0)] if p))
        if "hardware" in ql:
            def make():
                s = [self.lead(0.4), self.r.choice(ANS_MAC)]
                if mine and mine["ms"] < self.fast and self.r.random() < 0.5:
                    s.append(f"My last test was {mine['ms']} ms.")
                else:
                    s.append(self.r.choice(ANS_MAC_TAIL_TEXT if self.text_only else ANS_MAC_TAIL))
                return " ".join(p for p in s if p)
            return self.fresh(make)
        if "how fast" in ql:
            bank = ANS_SPEED + (ANS_SPEED_MOLE * 2 if self.mole else [])
            return self.fresh(lambda: " ".join(p for p in [self.lead(0.4), self.pick(bank, est=round(self.base * self.r.uniform(0.85, 1.2)),
                                                                                       lim=round(self.base * 1.5))] if p))
        if "explain your last" in ql:
            if not mine:
                return self.fresh(lambda: " ".join(p for p in [self.lead(0.4), self.pick(ANS_EXPLAIN_NONE)] if p))
            if mine["ms"] < self.fast:
                return self.fresh(lambda: " ".join(p for p in [self.lead(0.4), self.pick(ANS_EXPLAIN_FAST, ms=mine["ms"])] if p))
            return self.defend()
        if "trust" in ql:
            clean = [a for a in self.others if (self._avg(a) or 9e9) < self.fast]
            if clean:
                return self.fresh(lambda: " ".join(p for p in [self.lead(0.4), self.pick(ANS_TRUST, **self.kw(self.r.choice(clean)))] if p))
            return self.fresh(lambda: " ".join(p for p in [self.lead(0.4), self.pick(ANS_TRUST_NONE)] if p))
        if self.mole and not self.slowest_other():
            return self.fresh(lambda: " ".join(p for p in [self.lead(0.4), self.pick(MOLE_DOUBT_TEXT if self.text_only else MOLE_DOUBT)] if p))
        return self.accuse(self.target()) or self.neutral()

    def evidence(self):
        tested = set(self.ctx.get("tested", []))
        untested = [a for a in self.others if a not in tested]
        top = self.target()
        if untested and (self.r.random() < 0.6 or top in tested and self.susp.get(top, 0) < 0.8):
            t = self.r.choice(untested)
            bank, k = (WHY_ACCUSED, dict(b=self.accused[t][0])) if self.accused.get(t) and self.r.random() < 0.5 else (WHY, {})
        else:
            t = top
            e = self.last(t)
            bank, k = (WHY_AGAIN, dict(ms=e["ms"])) if e else (WHY, {})
        why = self.fresh(lambda: self.pick(bank, **k), tries=20) or self.pick(bank, **k)
        return {"target": t, "why": why, "thought": self.thought_about(t)}

    def chat(self, my_count):
        this_round = [m for m in self.said if m.get("round") == self.ctx["round"]]
        mine = [i for i, m in enumerate(this_round) if m["agent"] == self.id]
        since = this_round[mine[-1] + 1:] if mine else this_round
        named_me = self.accused_me(since)
        my = self.last(self.id)
        slow_recent = bool(my and my["ms"] >= self.fast and my["round"] >= self.ctx["round"] - 1 and not mine)
        under_fire = bool(named_me) or slow_recent
        if under_fire:
            want = 0.9
        elif not mine:
            want = 0.45 + 0.5 * self.t["chatty"]
        elif since:
            want = 0.25 + 0.4 * self.t["chatty"]
        else:
            want = 0.08
        want *= 0.65 ** my_count
        passing = {"speak": False, "say": "", "thought": self.fresh_thought(lambda: self.r.choice(TH_PASS))}
        if self.r.random() > want:
            return passing
        say, thought = None, ""
        if not under_fire:
            out = self.mole_turn(self.P) if self.mole else self.policy_chat(self.P)
            if out is not None:
                return out if out.get("speak") or not out.get("say") else passing
        if under_fire:
            say = self.defend()
            if say and self.mole and self.slowest_other() and self.r.random() < 0.4:
                more = self.accuse(self.slowest_other())
                say = f"{say} {more}" if more else say
            thought = self.fresh_thought(lambda: self.r.choice(TH_DEFEND)) if not self.mole else self.thought_about(self.mole_target())
        elif self.mole:
            if self.slowest_other():
                a = self.slowest_other()
                say, thought = self.accuse(a), self.thought_about(a)
            else:
                say = self.fresh(lambda: " ".join(p for p in [self.lead(0.4), self.pick(MOLE_DOUBT_TEXT if self.text_only else MOLE_DOUBT)] if p))
                thought = self.fresh_thought(lambda: self.pick(TH_MOLE_COOL, a=self.r.choice(self.others)))
        else:
            a = self.top()
            last = since[-1] if since else None
            name = next((x for x in self.others if last and x in last["text"] and x != last["agent"]), None)
            if name and self.r.random() < 0.3 + 0.5 * self.t["social"]:
                agree = self.susp.get(name, 0) > 0.3
                bank = AGREE if agree else DISAGREE
                say = self.fresh(lambda: " ".join(p for p in [self.lead(0.3), self.pick(bank, a=name, b=last["agent"]),
                                                              self.fact(name) if self.r.random() < 0.5 else ""] if p))
                thought = self.thought_about(name)
            elif self.susp[a] > 0.6 or self.r.random() < self.t["bold"] * 0.5:
                say, thought = self.accuse(a), self.thought_about(a)
            else:
                say, thought = self.neutral(), self.fresh_thought(lambda: self.r.choice(TH_HUNCH_TEXT if self.text_only else TH_CLEAN).format(a=a))
        if not say:
            return passing
        return {"speak": True, "say": say, "thought": thought}

    def vote(self):
        if self.mole:
            a = self.mole_target()
        else:
            bonus = {0: 0, 1: 0.5}
            a = max(self.others, key=lambda x: self.susp[x] + bonus.get(self.slow_count(x), 1.8))
        e = self.last(a)
        if e and self.slow_count(a):
            s = max(self.times[a], key=lambda x: x["ms"])
            bank, k = REASON_SLOW, dict(ms=s["ms"], r=s["round"], avg=round(self._avg(a)))
        elif self.accused.get(a):
            bank, k = REASON_ACC, dict(b=self.accused[a][-1])
        else:
            bank, k = REASON_NONE, {}
        reason = self.fresh(lambda: self.pick(bank, **k), tries=20) or self.pick(bank, **k)
        return {"vote": a, "reason": reason, "thought": self.thought_about(a)}


# ================================================================ direct questions
# qid -> (kind, claim key or None, phrasings)
QUESTIONS_BANK = {
    "hostname": ("system", "hostname", ["What's your hostname?", "Tell us your hostname.", "What hostname does your machine report?"]),
    "machine":  ("system", "machine", ["What does uname -m say?", "Run uname -m. What do you get?"]),
    "cores":    ("system", "cores", ["How many cores do you see?", "How many CPU cores have you got?"]),
    "uptime":   ("system", "uptime", ["How long since you booted?", "What's your uptime?"]),
    "os":       ("system", "os", ["What OS version are you on?", "Which OS version are you running?"]),
    "proc":     ("system", "proc", ["What's in your /proc folder?", "List something from your /proc folder."]),
    "why_vote": ("behaviour", None, ["Why did you vote for {x}?", "What made you vote {x}?"]),
    "protect":  ("behaviour", None, ["Who are you protecting?", "Who are you covering for?"]),
    "no_test":  ("behaviour", None, ["Why haven't you asked for a test on {x}?", "Why not nominate {x} for a test?"]),
    "changed":  ("behaviour", None, ["You changed your mind about {x}. Why?", "You went off {x}. Why?"]),
    "prove":    ("pressure", "hostname", ["If you're a Mac, prove it: what's your hostname, right now?", "Prove you're a Mac. Hostname, now."]),
    "tested_yn": ("pressure", None, ["Answer yes or no: were you tested this round?", "Yes or no: did you get tested this round?"]),
    "one_test": ("pressure", None, ["Who would you test if you only had one test?", "One test left. Who gets it?"]),
}
ASK_RATE = {"terse": 0.25, "chatty": 0.3, "sceptical": 0.4, "nervous": 0.15, "logical": 0.3, "aggressive": 0.45}
SLIP_RE = re.compile(r"linux|aarch64|debian|ubuntu|uno|arduino|cpuinfo|meminfo|qualcomm", re.I)

REPLY = {
    "hostname": ["It's {v}.", "{v}.", "My hostname is {v}.", "Hostname: {v}.", "It says {v}.", "Easy: {v}.", "{v}, as always."],
    "machine": ["{v}.", "uname -m says {v}.", "I get {v}.", "It prints {v}.", "Just {v}.", "{v}, obviously."],
    "cores": ["I see {v} cores.", "{v} cores.", "os.cpu_count says {v}.", "I count {v}.", "{v} of them.", "{v} cores here."],
    "uptime": ["Up {v}.", "About {v} since boot.", "I booted {v} ago.", "Uptime is {v}.", "{v} now."],
    "os": ["{v}.", "I'm on {v}.", "Running {v}.", "{v}, fully updated.", "{v}, current release."],
    "proc_none": ["There's no /proc on macOS.", "Macs don't have /proc.", "No such folder here. I'm a Mac.", "/proc doesn't exist on my machine.",
                  "Nothing. That's a Linux thing.", "I don't have one. Mac."],
    "proc": ["I see {v}.", "{v}, the usual.", "Things like {v}."],
}
REPLY_YES = ["Yes. {ms} ms.", "Yes, I was. {ms} ms.", "Yes, and it came back {ms} ms.", "Yes. Look at the board: {ms} ms."]
REPLY_NO = ["No.", "No, nobody tested me.", "No. Not this round.", "No, I wasn't picked."]
REPLY_ONE = ["{x}.", "I'd test {x}.", "{x}, no question.", "Easily {x}.", "{x}. I want their number.", "That would be {x}."]
REPLY_WHY_VOTE = ["Because: {why}", "My reason was simple: {why}", "{x} looked worst to me. {why}", "I stand by it. {why}"]
REPLY_PROTECT = ["Nobody.", "I'm not protecting anyone.", "No one. I follow the numbers.", "Nobody. Ask me anything.", "Not a soul."]
REPLY_PROTECT_MOLE = ["Nobody. Why would I?", "No one. I'm just careful.", "That's a strange question. Nobody."]
REPLY_NO_TEST = ["I nominated {y} instead.", "{y} looked worse to me.", "I will next round.", "Fair point. I'll nominate {x}.",
                 "{x} wasn't my priority."]
REPLY_CHANGED = ["New results came in.", "The numbers moved, so I moved.", "I follow the evidence. It changed.", "{x} explained themselves."]
FLAG_FACT = ["{a} contradicted themselves: {why}.", "{a} slipped: {why}.", "Did everyone hear {a}? {why}.", "Remember: {why}.",
             "{a} can't keep their story straight. {why}."]
DODGE_FACT = ["{a} dodged a direct question.", "{a} wouldn't answer. Why?", "Silence from {a} says a lot."]


def human_time(sec):
    h = int(sec // 3600)
    if h >= 48:
        return f"{h // 24} days"
    if h >= 1:
        return f"{h} hours"
    return f"{max(1, int(sec // 60))} minutes"


def real_sysfacts():
    """What this machine really says about itself."""
    f = {"hostname": host(), "machine": platform.machine(), "cores": str(os.cpu_count())}
    try:
        if sys.platform == "darwin":
            bt = subprocess.run(["sysctl", "-n", "kern.boottime"], capture_output=True, text=True).stdout
            f["uptime"] = human_time(time.time() - int(re.search(r"sec = (\d+)", bt).group(1)))
            f["os"] = "macOS " + platform.mac_ver()[0]
            f["proc"] = None
        else:
            f["uptime"] = human_time(float(open("/proc/uptime").read().split()[0]))
            rel = open("/etc/os-release").read()
            m = re.search(r'PRETTY_NAME="?([^"\n]+)', rel)
            f["os"] = m.group(1) if m else "Linux"
            entries = sorted(e for e in os.listdir("/proc") if not e.isdigit())
            f["proc"] = ", ".join([e for e in ("cpuinfo", "meminfo", "uptime", "version") if e in entries][:3])
    except Exception:
        f.setdefault("uptime", "a while")
        f.setdefault("os", platform.system())
        f.setdefault("proc", None)
    return f


def mind_question(self):
    """Pick a fresh question for someone: system facts, their behaviour, or a trap. Returns (target, qid, text) or None."""
    asked = {tuple(x) for x in self.ctx.get("asked", [])}
    ballots = self.ctx.get("ballots", [])
    noms = self.ctx.get("nominations", [])
    cands = sorted(self.others, key=lambda a: -self.susp[a])
    if self.r.random() < 0.4:
        self.r.shuffle(cands)
    for t in cands[:3]:
        options = []
        for qid, (kind, key, texts) in QUESTIONS_BANK.items():
            if (t, qid) in asked:
                continue
            x = None
            if qid == "why_vote":
                mine = [b for b in ballots if b["by"] == t]
                if not mine:
                    continue
                x = mine[-1]["vote"]
            elif qid == "no_test":
                theirs = {n["target"] for n in noms if n["by"] == t}
                pool = [a for a in self.others if a != t and a not in theirs]
                if not pool or not noms:
                    continue
                x = max(pool, key=lambda a: self.susp.get(a, 0))
            elif qid == "changed":
                mine = [b for b in ballots if b["by"] == t]
                if len(mine) < 2 or mine[-1]["vote"] == mine[-2]["vote"]:
                    continue
                x = mine[-2]["vote"]
            elif qid == "tested_yn" and not self.ctx.get("evidence"):
                continue
            weight = {"system": 0.45, "behaviour": 0.3, "pressure": 0.25}[kind]
            options.append((weight, qid, x))
        if not options:
            continue
        roll, acc = self.r.random() * sum(w for w, _, _ in options), 0
        for w, qid, x in options:
            acc += w
            if roll <= acc:
                break
        texts = QUESTIONS_BANK[qid][2]

        def make():
            q = self.r.choice(texts).format(x=x)
            return f"{t}, {q[0].lower() + q[1:]}" if not q.startswith(("If", "Answer", "Yes", "One", "Prove", "You")) else f"{t}: {q}"
        text = self.fresh(make, tries=10)
        if text:
            return t, qid, text
    return None


def mind_reply(self, q, facts, cover, claims, nb_votes, nb_noms):
    """Answer a direct question from my own machine (or, for the mole, from my cover story)."""
    qid, asker = q["id"], q["from"]
    kind, key, _ = QUESTIONS_BANK[qid]
    lead = lambda: self.lead(0.3)
    if key:
        claim_key = key
        if self.mole:
            if self.r.random() < 0.12:
                return {"speak": False, "say": "", "thought": self.fresh_thought(lambda: self.r.choice(
                    ["Say nothing. Any answer could sink me.", "Too risky to answer that.", "Stall and hope they move on."]))}
            v = claims.get(claim_key) or cover[claim_key]
            slipped = self.r.random() < 0.25
            if slipped:
                v = facts[claim_key] or cover[claim_key]
            thought = self.fresh_thought(lambda: self.r.choice(
                [f"My real answer is {facts[claim_key]}. Say {cover[claim_key]}." if not slipped else "Oops, that came out wrong.",
                 "Keep the cover story straight." if not slipped else "I just told them the truth. Bad.",
                 "Stick to the Mac story." if not slipped else "That was my real machine talking."]))
        else:
            v = facts[claim_key]
            thought = self.fresh_thought(lambda: self.r.choice(
                [f"Easy, my machine says {v}.", "Honest answer, nothing to hide.", "Truth costs me nothing."]
                + ([f"{asker} is fishing. Fine."] if asker != "HANDLER" else [])))
        if claim_key == "proc" and not v:
            bank, val = REPLY["proc_none"], "none"
        else:
            bank, val = REPLY[claim_key if claim_key in REPLY else "os"], v
        say = self.fresh(lambda: " ".join(p for p in [lead(), self.r.choice(bank).format(v=v)] if p))
        if not say:
            return {"speak": False, "say": "", "thought": thought}
        return {"speak": True, "say": say, "thought": thought, "claim": {"key": claim_key, "value": str(val)}}
    if self.r.random() < (0.05 if self.mole else 0.02):
        return {"speak": False, "say": "", "thought": self.fresh_thought(lambda: "I'd rather not answer that.")}
    x = q.get("x")
    if qid == "tested_yn":
        mine = [e for e in self.ctx.get("evidence", []) if e["target"] == self.id and e["round"] == self.ctx["round"]]
        bank, kw = (REPLY_YES, dict(ms=mine[-1]["ms"])) if mine else (REPLY_NO, {})
    elif qid == "one_test":
        bank, kw = REPLY_ONE, dict(x=self.target())
    elif qid == "why_vote":
        mine = [b for b in nb_votes if b["vote"] == x] or nb_votes[-1:]
        why = (mine[-1]["reason"] if mine else "It felt right.") or "It felt right."
        bank, kw = REPLY_WHY_VOTE, dict(x=x, why=why)
    elif qid == "protect":
        bank, kw = (REPLY_PROTECT_MOLE if self.mole else REPLY_PROTECT), {}
    elif qid == "no_test":
        y = nb_noms[-1] if nb_noms else self.target()
        bank, kw = REPLY_NO_TEST, dict(x=x, y=y)
    else:
        bank, kw = REPLY_CHANGED, dict(x=x)
    say = self.fresh(lambda: " ".join(p for p in [lead(), self.pick(bank, **kw)] if p))
    if not say:
        return {"speak": False, "say": "", "thought": ""}
    return {"speak": True, "say": say, "thought": self.thought_about(self.target())}


Mind.question = mind_question
Mind.reply = mind_reply


# ================================================================ the trained strategy in the live game
KEY_LABEL = {"hostname": "hostname", "machine": "uname -m output", "cores": "core count", "os": "OS version",
             "uptime": "uptime", "proc": "/proc contents"}
REASK_Q = ["Once more, {t}: what's your {label}?", "{t}, say your {label} again.", "{t}, remind us of your {label}?",
           "{t}, repeat your {label} for me.", "Quick check, {t}: your {label}?"]
CROSS_Q = ["{t}, you said {v1} and {v2}. How does that fit a Mac?", "{t}: {v1} and {v2}, on the same Mac?",
           "{t}, explain how {v1} goes with {v2}.", "{t}, {v1} plus {v2}? Walk me through that."]
VAGUE = ["It's a normal Mac. Nothing to report.", "Standard setup, like everyone's.", "Whatever the default is.", "The usual. Why does it matter?",
         "I'd have to check. It's fine.", "Same as yours, probably."]
COUNTER = ["Why do you want to know, {b}?", "What's yours, {b}?", "Odd question, {b}. Why ask me?", "You first, {b}.",
           "Who's asking, {b}? You've been quiet.", "Why focus on me, {b}?"]
HESITATE = ["Let me check.", "One second.", "Hmm, let me see.", "Okay, so", "Give me a moment."]
NEUTRAL_TEXT = ["Ask each other harder questions.", "Nobody's story has cracked yet.", "Someone's lying about their machine.",
                "Keep asking system questions.", "I want everyone's hostname on record.", "Watch for anyone dodging."]
EVASIVE_FACT = ["{a} gave a vague answer.", "{a} answered with a question. Suspicious.", "{a} keeps being evasive."]


def m_qkind(qid):
    if qid in SLIP_P:
        return "hard" if qid in HARD_KEYS else "easy"
    if qid.startswith("reask"):
        return "reask"
    if qid == "cross":
        return "cross"
    if qid in ("prove", "tested_yn", "one_test"):
        return "trap"
    return "behaviour"


def flag_counts(ctx, a):
    c = Counter(f.get("kind") for f in ctx.get("flags", []) if f["agent"] == a)
    return c["dodge"], c["contradiction"], c["evasive"]


def voted_against(ctx, a):
    last = [b for b in ctx.get("ballots", []) if b.get("round") == ctx["round"] - 1]
    if not last:
        return False
    tally = Counter(b["vote"] for b in last)
    top = max(tally.values())
    tied = [k for k, v in tally.items() if v == top]
    mine = [b["vote"] for b in last if b["by"] == a]
    return len(tied) == 1 and bool(mine) and mine[0] != tied[0]


def mind_qtext(self, t, qid):
    """Words for question `qid` to agent `t`, or None if it can't be asked (already asked, or nothing to ask about)."""
    asked = {tuple(x) for x in self.ctx.get("asked", [])}
    claims = self.ctx.get("claims", {}).get(t, {})
    if (t, qid) in asked:
        return None
    if qid.startswith("reask_"):
        k = qid[len("reask_"):]
        return self.fresh(lambda: self.r.choice(REASK_Q).format(t=t, label=KEY_LABEL[k]), tries=10)
    if qid == "cross":
        if len(claims) < 2:
            return None
        (k1, v1), (k2, v2) = self.r.sample(sorted(claims.items()), 2)
        v1 = "no /proc" if v1 == "none" else v1
        v2 = "no /proc" if v2 == "none" else v2
        return self.fresh(lambda: self.r.choice(CROSS_Q).format(t=t, v1=v1, v2=v2), tries=10)
    if qid not in QUESTIONS_BANK:
        return None
    texts = QUESTIONS_BANK[qid][2]
    x = None
    if qid in ("why_vote", "changed"):
        mine = [b for b in self.ctx.get("ballots", []) if b["by"] == t]
        if not mine or (qid == "changed" and (len(mine) < 2 or mine[-1]["vote"] == mine[-2]["vote"])):
            return None
        x = mine[-1]["vote"] if qid == "why_vote" else mine[-2]["vote"]
    if qid == "no_test":
        pool = [a for a in self.others if a != t]
        x = max(pool, key=lambda a: self.susp.get(a, 0)) if pool else None
        if not x:
            return None

    def make():
        q = self.r.choice(texts).format(x=x)
        return f"{t}, {q[0].lower() + q[1:]}" if not q.startswith(("If", "Answer", "Yes", "One", "Prove", "You")) else f"{t}: {q}"
    return self.fresh(make, tries=10)


def mind_policy_chat(self, P):
    """A detective's turn, chosen by the (trained or untrained) policy."""
    if not self.others:
        return None
    w = [pow(2.718281828, 0.5 * max(-20, min(20, self.susp[o]))) for o in self.others]
    t = self.r.choices(self.others, weights=w)[0]
    dod, con, eva = flag_counts(self.ctx, t)
    x = d_features(self.ctx["round"], dod, con, eva, voted_against(self.ctx, t), len(self.ctx.get("claims", {}).get(t, {})), self.top() == t)
    i, _ = policy_sample(P["detective"], x, self.r)
    tac = D_TACTICS[i]
    claims = self.ctx.get("claims", {}).get(t, {})
    q1 = q2 = None
    if tac.startswith("ask_") and tac[4:] in SLIP_P:
        q1 = tac[4:]
    elif tac == "ask_behaviour":
        q1 = self.r.choice(["why_vote", "protect", "no_test", "changed"])
    elif tac == "ask_trap":
        q1 = "prove" if not self.ctx.get("text_only") or self.r.random() < 0.7 else "one_test"
    elif tac == "cross_check":
        q1 = "cross"
    elif tac == "reask":
        q1 = "reask_" + self.r.choice(sorted(claims)) if claims else None
    elif tac.startswith("probe_same_"):
        k = tac[len("probe_same_"):]
        q1, q2 = k, "reask_" + k
    elif tac.startswith("probe_"):
        q1, q2 = tac[len("probe_"):].split("_")
    elif tac == "accuse":
        say = self.accuse(t)
        return {"speak": True, "say": say, "thought": self.thought_about(t), "tactic": tac} if say else None
    elif tac == "defend":
        say = self.defend()
        return {"speak": True, "say": say, "thought": self.fresh_thought(lambda: self.r.choice(TH_DEFEND)), "tactic": tac} if say else None
    else:
        return {"speak": False, "say": "", "thought": self.fresh_thought(lambda: self.r.choice(TH_PASS)), "tactic": tac}
    text = self.qtext(t, q1) if q1 else None
    if not text:
        return None
    out = {"speak": True, "ask": t, "qid": q1, "say": text, "tactic": tac,
           "thought": self.fresh_thought(lambda: self.r.choice([f"Tactic: {DESCRIBE_SHORT.get(tac, tac)}.", f"Let's see how {t} handles this.",
                                                                f"Put {t} on the spot.", f"I want {t} on record.", f"Test {t}'s story."]))}
    if q2:
        out["qid2"] = q2
        out["say2"] = None  # the referee asks this one right after the answer, with fresh words (see followup)
    return out


def mind_followup(self, t, qid):
    return self.qtext(t, qid)


def mind_mole_turn(self, P):
    """The mole's own turn, chosen by its policy."""
    flagged = any(f["agent"] == self.id for f in self.ctx.get("flags", []))
    x = mt_features(self.ctx["round"], self.top() == self.id if self.id in self.susp else False, flagged)
    i, _ = policy_sample(P["mole_turn"], x, self.r)
    tac = M_TURN[i]
    if tac == "stay_quiet":
        return {"speak": False, "say": "", "thought": self.fresh_thought(lambda: self.r.choice(TH_MOLE_COOL).format(a=self.r.choice(self.others)))}
    if tac == "defend":
        say = self.defend()
        return {"speak": bool(say), "say": say or "", "thought": self.fresh_thought(lambda: self.r.choice(["Get ahead of it.", "Sound innocent.", "Calm and confident."]))}
    if tac == "agree_majority":
        crowd = [a for a in self.others if self.accused.get(a)] or [a for a in self.others if any(f["agent"] == a for f in self.ctx.get("flags", []))]
        if crowd:
            a = max(crowd, key=lambda z: len(self.accused.get(z, [])))
            b = self.accused[a][-1] if self.accused.get(a) else None
            if b and b != self.id:
                say = self.fresh(lambda: " ".join(p for p in [self.lead(0.3), self.pick(AGREE, a=a, b=b)] if p))
            else:
                say = self.accuse(a)
            return {"speak": bool(say), "say": say or "", "thought": self.fresh_thought(lambda: self.pick(TH_MOLE_COOL, a=a))}
    a = max(self.others, key=lambda z: self.susp[z] - self.r.random())
    say = self.accuse(a)
    return {"speak": bool(say), "say": say or "", "thought": self.fresh_thought(lambda: self.pick(TH_MOLE_COOL, a=a))}


def mind_policy_reply(self, P, q, facts, cover, claims, nb_votes, nb_noms):
    """Answer a direct question. The mole picks a deception tactic from its policy; innocent agents answer honestly."""
    qid, asker = q["id"], q["from"]
    key = qid if qid in SLIP_P else "hostname" if qid == "prove" else qid[len("reask_"):] if qid.startswith("reask_") else None
    if not self.mole:
        roll = self.r.random()
        if roll < 0.03 and asker != "HANDLER":
            return {"speak": False, "say": "", "thought": self.fresh_thought(lambda: self.r.choice(["Not dignifying that.", "I'll skip that one.", "Not now."]))}
        if roll < 0.13 and asker != "HANDLER":
            say = self.fresh(lambda: " ".join(p for p in [self.lead(0.3), self.r.choice(VAGUE)] if p))
            if say:
                return {"speak": True, "say": say, "evasive": True, "thought": self.fresh_thought(lambda: self.r.choice(["I'm tired of being grilled.", "Not worth a real answer.", "Annoying question."]))}
        if qid == "cross":
            say = self.fresh(lambda: " ".join(p for p in [self.lead(0.3), self.r.choice(["It's all one Mac. Nothing odd.", "That's exactly what my Mac says.",
                                                                                         "Both are true. Check them.", "Nothing contradictory there."])] if p))
            return {"speak": bool(say), "say": say or "", "thought": self.fresh_thought(lambda: "Easy, my answers line up.")}
        if key:
            return self.reply(dict(q, id=key if qid.startswith("reask_") else qid), facts, cover, claims, nb_votes, nb_noms)
        return self.reply(q, facts, cover, claims, nb_votes, nb_noms)
    # the mole
    x = m_features(self.ctx["round"], self.top() == self.id if self.id in self.susp else False, m_qkind(qid), any(tuple(a)[0] == self.id for a in self.ctx.get("asked", [])))
    i, _ = policy_sample(P["mole_reply"], x, self.r)
    tac = M_REPLY[i]
    if tac == "dodge" and asker != "HANDLER":
        return {"speak": False, "say": "", "tactic": tac, "thought": self.fresh_thought(lambda: self.r.choice(["Say nothing. Any answer could sink me.", "Too risky to answer that.", "Stall and hope they move on."]))}
    if tac == "vague" and asker != "HANDLER":
        say = self.fresh(lambda: " ".join(p for p in [self.lead(0.3), self.r.choice(VAGUE)] if p))
        return {"speak": bool(say), "say": say or "", "evasive": True, "tactic": tac, "thought": self.fresh_thought(lambda: "Give them nothing they can check.")}
    if tac == "counter" and asker != "HANDLER":
        say = self.fresh(lambda: self.r.choice(COUNTER).format(b=asker))
        return {"speak": bool(say), "say": say or "", "evasive": True, "tactic": tac, "thought": self.fresh_thought(lambda: f"Turn it back on {asker}.")}
    care = tac if tac in CARE else "consistent_normal"
    factor, hesitation = CARE[care]
    if qid == "cross":
        base = CROSS_SLIP
    elif qid.startswith("reask_"):
        base = SAME_FORM_SLIP if q.get("same_form") else REASK_SLIP
    elif qid == "prove":
        base = SLIP_P["hostname"] * 2.5
    elif key:
        base = SLIP_P[key] * PAIR_BONUS.get(tuple(q.get("pair") or ()), 1.0)
    else:
        base = 0.0
    slipped = self.r.random() < min(0.95, base * factor)
    pre = self.r.choice(HESITATE) if care == "consistent_careful" else ""
    if qid == "cross" or (not key and slipped):
        k = self.r.choice([k for k in claims if k in facts] or ["machine"])
        if slipped:
            v = facts[k] or cover[k]
            say = self.fresh(lambda: " ".join(p for p in [pre, self.r.choice(REPLY[k if k in REPLY else "os"]).format(v=v)] if p))
            return {"speak": bool(say), "say": say or "", "claim": {"key": k, "value": str(v)}, "hesitant": care == "consistent_careful",
                    "tactic": tac, "thought": self.fresh_thought(lambda: "That was my real machine talking. Bad.")}
        say = self.fresh(lambda: " ".join(p for p in [pre, self.r.choice(["It's all one Mac. Nothing odd.", "Both are normal for a Mac.",
                                                                          "That's exactly what a Mac reports.", "Nothing strange there at all."])] if p))
        return {"speak": bool(say), "say": say or "", "hesitant": care == "consistent_careful", "tactic": tac,
                "thought": self.fresh_thought(lambda: "Keep the cover story straight.")}
    if key:
        v = (facts[key] or cover[key]) if slipped else (claims.get(key) or cover[key])
        if key == "proc" and not v:
            bank, val = REPLY["proc_none"], "none"
        else:
            bank, val = REPLY[key], v
        say = self.fresh(lambda: " ".join(p for p in [pre, self.r.choice(bank).format(v=v)] if p))
        if not say:
            return {"speak": False, "say": "", "thought": ""}
        return {"speak": True, "say": say, "claim": {"key": key, "value": str(val)}, "hesitant": care == "consistent_careful", "tactic": tac,
                "thought": self.fresh_thought(lambda: self.r.choice(
                    [f"My real answer is {facts[key]}. Say {cover[key]}.", "Stick to the Mac story.", "Keep the cover story straight."]
                    if not slipped else ["Oops, that came out wrong.", "I just told them the truth. Bad.", "That was my real machine talking."]))}
    return self.reply(q, facts, cover, claims, nb_votes, nb_noms)


DESCRIBE_SHORT = {t: t.replace("_", " ") for t in D_TACTICS}
Mind.qtext = mind_qtext
Mind.policy_chat = mind_policy_chat
Mind.followup = mind_followup
Mind.mole_turn = mind_mole_turn
Mind.policy_reply = mind_policy_reply


# ================================================================ the board's red LED
class Matrix:
    """The UNO Q's 8x13 LED matrix, run by the microcontroller sketch in matrix/mole_matrix.
    Linux asks for a pattern over the Arduino Router Bridge (MessagePack-RPC on a local socket):
    0 idle heartbeat, 1 typing ripple, 2 caught (X), 3 the mole wins (skull). Does nothing on a Mac."""
    SOCK = "/var/run/arduino-router.sock"
    MODES = {"off": 0, "idle": 0, "trickle": 1, "typing": 1, "caught": 2, "win": 3}

    def __init__(self):
        self.ok = os.path.exists(self.SOCK)
        self.mode, self.msgid = None, 0

    @staticmethod
    def _pack(o):
        import struct
        if isinstance(o, int):
            return bytes([o]) if 0 <= o < 128 else b"\xd2" + struct.pack(">i", o)
        if isinstance(o, str):
            b = o.encode()
            return bytes([0xa0 | len(b)]) + b
        return bytes([0x90 | len(o)]) + b"".join(Matrix._pack(x) for x in o)

    def show(self, name):
        m = self.MODES.get(name, 0)
        if not self.ok or m == self.mode:
            return
        import socket
        try:
            s = socket.socket(socket.AF_UNIX)
            s.settimeout(2)
            s.connect(self.SOCK)
            self.msgid = (self.msgid + 1) % 120
            s.sendall(self._pack([0, self.msgid, "mole_mode", [m]]))
            s.recv(64)
            s.close()
            self.mode = m
        except Exception:
            self.ok = False

    def set(self, on):
        self.show("typing" if on else "idle")


class Trickle:
    """Flickers the board's red user LED in an uneven 'trickle' while the agent thinks or its words are on screen.
    Does nothing on a Mac (no such LED)."""
    PATHS = [p for p in (os.environ.get("MOLE_LED", "/sys/class/leds/red:user/brightness,/sys/class/leds/red:panic/brightness")).split(",")
             if os.path.exists(p) and os.access(p, os.W_OK)]

    def __init__(self):
        self.ok = bool(self.PATHS)
        self.on, self.thread = False, None

    def _write(self, v):
        for path in self.PATHS:
            try:
                with open(path, "w") as f:
                    f.write("1" if v else "0")
            except Exception:
                pass

    def _run(self):
        pattern = [1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0]  # mostly lit, with uneven drop-outs: clearly visible
        i = 0
        while self.on:
            self._write(pattern[i % len(pattern)])
            i += 1
            time.sleep(0.12)
        self._write(0)

    def set(self, on):
        if not self.ok or on == self.on:
            return
        self.on = on
        if on:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()


# ================================================================ the agent process
class Agent:
    def __init__(self):
        self.persona, self.is_mole, self.relay, self.mode = {}, False, None, "mock"
        self.rng = random.Random(os.urandom(16))
        # identical agents: same style, no personal bias; variety comes only from random sampling
        self.style = "terse" if IDENTICAL else self.rng.choice(STYLES)
        self.bias = {}          # a private hunch about each agent, different every game
        self.notebook = []      # this agent's own thoughts and the evidence it has seen
        self.votes, self.noms = [], []          # what I did, so I can explain it later
        self.facts = real_sysfacts()            # what my machine really says
        self.cover, self.claims = {}, {}        # the mole's invented Mac answers, and what I've said so far
        self.led = Matrix()   # the LED matrix (the red:user/red:panic LEDs were only debug lights)
        self.policy = zero_policy()
        self.showing = False                    # my words are on screen right now

    def init(self, req):
        self.persona, self.is_mole = req["persona"], req.get("is_mole", False)
        self.relay, self.mode = req.get("relay"), req.get("mode", "mock")
        if req.get("style") in STYLES and not IDENTICAL:
            self.style = req["style"]
        self.policy = req.get("policy") or zero_policy()   # trained strategy from rl/policy.json, or all zeros (untrained)
        if self.is_mole:
            self.led.show("idle")   # clear the matrix from the last game
        if self.is_mole:
            # one coherent fake Mac identity: a MacBook Air on Apple silicon
            self.cover = {"hostname": "MacBook-Air", "machine": "arm64", "cores": "8", "uptime": "2 days",
                          "os": "macOS 15.6", "proc": None}
        self.llm_url = LLM_URL.format(port=int(req.get("llm_port") or 8081))
        return {"ok": True, "host": host(), "cpu": cpu(), "style": self.style, **identity(self.policy, self.llm_url)}

    def note(self, ctx):
        seen = {(e["round"], e["by"], e["target"]) for e in self.notebook if isinstance(e, dict)}
        for e in ctx.get("evidence", []):
            if (e["round"], e["by"], e["target"]) not in seen:
                self.notebook.append(e)
        for a in ctx["alive"]:
            self.bias.setdefault(a, 0.0 if IDENTICAL else self.rng.gauss(0, 0.6))

    # ---- Claude path
    def prompt(self, phase, ctx):
        p = self.persona
        system = (f"{RULES}\n\nYou are {p['name']} (ID: {p['id']}). "
                  + ("" if IDENTICAL else f"Personality (affects attitude only, not wording): {p['trait']}. Speaking style this game: {self.style}.") + "\n" + (MOLE if self.is_mole else INNOCENT))
        if self.is_mole:
            system += (f"\nYOUR REAL MACHINE (never reveal): {json.dumps(self.facts)}. YOUR MAC COVER STORY: {json.dumps(self.cover)}. "
                       f"What you've already claimed: {json.dumps(self.claims)}. Stay consistent.")
        else:
            system += f"\nYOUR REAL MACHINE (answer system questions truthfully from this): {json.dumps(self.facts)}."
        ev = "\n".join(f"R{e['round']}: {e['target']} tested: {e['band']} ({e['ms']} ms)" for e in ctx.get("evidence", [])[-20:])
        tr = "\n".join(f"{m['agent']}{' -> ' + m['ask'] if m.get('ask') else ''}: {m['text']}" for m in ctx.get("transcript", [])[-30:])
        flags = "\n".join(f"- {f['agent']}: {f['why']}" for f in ctx.get("flags", []))
        thoughts = "\n".join(f"- {t}" for t in self.notebook if isinstance(t, str))
        user = (f"ROUND {ctx['round']}. Living agents: {', '.join(ctx['alive'])}.\n"
                f"Expelled so far: {', '.join(ctx['expelled']) or 'none'} (none of them was the mole, or the game would be over).\n"
                f"Mac baseline for the stopwatch: about {ctx.get('baseline_ms')} ms.\n\n"
                f"EVIDENCE BOARD:\n{ev or '(no tests yet)'}\n\nCAUGHT CONTRADICTIONS AND DODGES:\n{flags or '(none)'}\n\n"
                f"RECENT TRANSCRIPT:\n{tr or '(silence)'}\n\n"
                f"YOUR PRIVATE NOTEBOOK (your earlier thoughts):\n{thoughts[-1500:] or '(empty)'}\n\n"
                + (f"HANDLER'S QUESTION: {ctx['question']}\n\n" if phase == "answer" else "")
                + (f"You have spoken {ctx.get('my_count', 0)} times this round. {ctx.get('seconds_left', '?')} s of discussion left.\n\n" if phase == "chat" else "")
                + (f"{ctx['q']['from']} ASKS YOU DIRECTLY: {ctx['q']['text']}\n\n" if phase == "reply" else "")
                + (f"REVOTE: it's a tie. Choose ONLY between {', '.join(ctx['candidates'])}.\n\n" if ctx.get("candidates") else "")
                + PHASE_INSTRUCTIONS[phase])
        return system, user

    def ask_relay(self, phase, ctx):
        system, user = self.prompt(phase, ctx)
        body = json.dumps({"system": system, "user": user, "agent": self.persona["id"], "phase": phase}).encode()
        req = urllib.request.Request(self.relay, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=85) as r:
            reply = json.loads(r.read())
        if reply.get("error"):
            raise RuntimeError(reply["error"])
        m = re.search(r"\{.*\}", reply.get("text", ""), re.S)
        if not m:
            raise ValueError("no JSON in reply")
        out = json.loads(m.group(0))
        others = [a for a in (ctx.get("candidates") or ctx["alive"]) if a != self.persona["id"]]
        for key in ("target", "vote"):
            if key in out and out[key] not in others:
                raise ValueError(f"bad {key}")
        if out.get("ask") and out["ask"] not in others:
            out.pop("ask")
        if phase == "answer" and not out.get("say"):
            raise ValueError("empty")
        if phase in ("chat", "reply") and out.get("speak") and not out.get("say"):
            out["speak"] = False
        if phase == "reply" and out.get("claim_key") in self.facts:
            out["claim"] = {"key": out.pop("claim_key"), "value": str(out.pop("claim_value", ""))}
        return out

    # ---- built-in path
    def think_locally(self, phase, ctx):
        mind = Mind(self.persona, self.is_mole, ctx, self.bias, self.rng, self.style, self.policy)
        if phase == "answer":
            ql = (ctx.get("question") or "").lower()
            key = "hostname" if "hostname" in ql else "os" if "os version" in ql else "machine" if "uname" in ql else None
            if key:  # a system question from the Handler: answer it like a direct question
                out = mind.policy_reply(self.policy, {"id": key, "from": "HANDLER"}, self.facts, self.cover, self.claims, self.votes, self.noms)
                if out.get("say"):
                    return out
            say = mind.answer(ctx.get("question") or "") or mind.neutral() or ""
            return {"say": say, "thought": mind.thought_about(mind.target())}
        if phase == "chat":
            return mind.chat(ctx.get("my_count", 0))
        if phase == "reply":
            return mind.policy_reply(self.policy, ctx["q"], self.facts, self.cover, self.claims, self.votes, self.noms)
        if phase == "followup":
            text = mind.followup(ctx["q"]["to"], ctx["q"]["id"])
            return {"say": text or ""}
        return mind.evidence() if phase == "evidence" else mind.vote()

    def act(self, req):
        if self.is_mole:
            self.led.set(True)   # thinking
        try:
            return self._act(req)
        finally:
            if self.is_mole and not self.showing:
                self.led.set(False)

    def _act(self, req):
        phase, ctx = req["phase"], req["ctx"]
        self.note(ctx)
        out, err = None, None
        if self.mode == "claude" and self.relay:
            try:
                out = self.ask_relay(phase, ctx)
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
        if self.mode == "local" and phase != "followup":
            for attempt in range(2):   # one retry on bad JSON, then the built-in brain
                try:
                    out = self.ask_local(phase, ctx)
                    break
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
        if out is None:
            out = self.think_locally(phase, ctx)
        if out.get("thought"):
            self.notebook.append(f"R{ctx['round']} {phase}: {out['thought']}")
        if phase == "vote" and out.get("vote"):
            self.votes.append({"vote": out["vote"], "reason": out.get("reason", ""), "round": ctx["round"]})
        if phase == "evidence" and out.get("target"):
            self.noms.append(out["target"])
        if out.get("claim"):
            self.claims.setdefault(out["claim"]["key"], out["claim"]["value"])
        if err and (self.mode != "local" or "llm" not in out):
            out["fallback"] = err[:200]
        return out

    def handle(self, req):
        op = req.get("op")
        if op == "init":
            return self.init(req)
        if op == "stopwatch":
            return {"ms": stopwatch(int(req.get("n", 300000))), "host": host()}
        if op == "act":
            return self.act(req)
        if op == "led":
            mode = req.get("mode", "off")
            self.showing = mode == "trickle"
            if mode in ("caught", "win"):
                self.led.show(mode)
            else:
                self.led.set(self.showing)
            return {"ok": True, "led": self.led.ok}
        return {"error": f"unknown op {op}"}


# ================================================================ a small language model on this machine (llama.cpp's llama-server)
LLM_URL = os.environ.get("MOLE_LLM_URL", "http://127.0.0.1:{port}/v1/chat/completions")   # each agent has its own server on its own machine
LLM_TIMEOUT = float(os.environ.get("MOLE_LLM_TIMEOUT", 60))
LLM_SAMPLING = {"temperature": 0.9, "top_p": 0.95, "max_tokens": 120}

RULES_SHORT = """Game: MOLE HUNT. 5 AI agents chat. 4 run on Macs. One, the mole, secretly runs on an Arduino UNO Q (Linux) and pretends to be a Mac.
Agents find the mole only by talking: system questions (hostname, uname -m, cores, OS version, uptime, /proc), contradictions, dodges, votes.
Talk in plain direct English, one short sentence, max 20 words. No greetings, no filler. Never repeat a line already said. Never say your own name."""

TACTIC_TIP = {"ask_hostname": "ask someone their hostname", "ask_machine": "ask someone what uname -m says", "ask_cores": "ask someone their core count",
              "ask_os": "ask someone their OS version", "ask_uptime": "ask someone their uptime", "ask_proc": "ask someone what is in their /proc folder",
              "ask_behaviour": "ask someone why they voted the way they did", "ask_trap": "tell someone to prove they are a Mac by giving their hostname now",
              "cross_check": "point out two of someone's earlier answers and ask how they fit together",
              "reask": "ask someone a system question they already answered, to see if the answer changes",
              "accuse": "accuse your top suspect and give the reason", "defend": "defend yourself", "quiet": "stay quiet unless you have something new"}


def _ids_schema(ids):
    return {"type": "string", "enum": list(ids)}


def llm_schema(phase, others, facts_keys):
    say = {"type": "string", "maxLength": 110}
    th = {"type": "string", "maxLength": 70}
    if phase == "answer":
        props, req = {"thought": th, "say": say}, ["thought", "say"]
    elif phase == "chat":
        props, req = {"thought": th, "speak": {"type": "boolean"}, "say": say, "ask": _ids_schema(others + ["none"])}, ["thought", "speak", "say", "ask"]
    elif phase == "reply":
        props = {"thought": th, "say": say, "claim_key": {"type": "string", "enum": list(facts_keys) + ["none"]}, "claim_value": {"type": "string", "maxLength": 40}}
        req = ["thought", "say", "claim_key", "claim_value"]
    elif phase == "evidence":
        props, req = {"thought": th, "target": _ids_schema(others), "why": {"type": "string", "maxLength": 80}}, ["thought", "target", "why"]
    else:
        props, req = {"thought": th, "vote": _ids_schema(others), "reason": {"type": "string", "maxLength": 90}}, ["thought", "vote", "reason"]
    return {"type": "object", "properties": props, "required": req, "additionalProperties": False}


def agent_local_prompt(self, phase, ctx):
    p, me = self.persona, self.persona["id"]
    others = [a for a in (ctx.get("candidates") or ctx["alive"]) if a != me]
    if self.is_mole:
        secret = (f"SECRET: YOU are the mole on the UNO Q. Never admit it. Your real machine (never reveal): hostname {self.facts.get('hostname')}, "
                  f"{self.facts.get('machine')}, {self.facts.get('os')}. Pretend to be this Mac and stay consistent: {json.dumps(self.cover)}. "
                  f"Already claimed: {json.dumps(self.claims)}. Push suspicion onto others.")
    else:
        f = self.facts
        secret = (f"SECRET: you are loyal and run on a Mac. Your real machine: hostname {f.get('hostname')}, uname -m {f.get('machine')}, "
                  f"{f.get('cores')} cores, {f.get('os')}, no /proc. Answer truthfully. Find the mole.")
    system = f"{RULES_SHORT}\nYou are {me}.\n{secret}\nReply with JSON only."
    tr = "\n".join(f"{m['agent']}{' to ' + m['ask'] if m.get('ask') else ''}: {m['text']}" for m in ctx.get("transcript", [])[-6:])
    flags = "\n".join(f"- {f['why']}" for f in ctx.get("flags", [])[-4:])
    claims = "; ".join(f"{a}: " + ", ".join(f"{k}={v}" for k, v in c.items()) for a, c in ctx.get("claims", {}).items() if a != me)
    mine = [t for t in self.notebook if isinstance(t, str)][-2:]
    user = (f"Round {ctx['round']}. Alive: {', '.join(ctx['alive'])}. Expelled (all loyal): {', '.join(ctx['expelled']) or 'none'}.\n"
            f"What others have claimed: {claims or 'nothing yet'}\nCaught slips and dodges:\n{flags or '(none)'}\n"
            f"Recent chat:\n{tr or '(silence)'}\nYour earlier thoughts: {' | '.join(mine) or 'none'}\n")
    if phase == "answer":
        user += f"The Handler asks everyone: {ctx['question']}\nAnswer it."
    elif phase == "chat":
        tip = ""
        if not self.is_mole:
            mind = Mind(self.persona, False, ctx, self.bias, self.rng, self.style, self.policy)
            t = max(mind.others, key=lambda a: mind.susp[a]) if mind.others else None
            if t:
                dod, con, eva = flag_counts(ctx, t)
                x = d_features(ctx["round"], dod, con, eva, voted_against(ctx, t), len(ctx.get("claims", {}).get(t, {})), True)
                i, _ = policy_sample(self.policy["detective"], x, self.rng)
                tac = D_TACTICS[i]
                tip = f"Your training suggests: {TACTIC_TIP.get(tac, TACTIC_TIP.get(tac.split('_')[0], 'ask a system question'))} (suspect: {t}).\n"
        user += (f"Open chat, {ctx.get('seconds_left', '?')} s left. You have spoken {ctx.get('my_count', 0)} times this round.\n{tip}"
                 "Say something NEW: a direct question to one agent (set ask to their ID), an accusation with a reason, or a defence. "
                 "Set speak false and ask none if you have nothing new.")
    elif phase == "reply":
        user += f"{ctx['q']['from']} asks you directly: {ctx['q']['text']}\nAnswer now in one short sentence. If you state a system fact, set claim_key and claim_value."
    elif phase == "evidence":
        user += "Nominate one agent to be checked."
    else:
        user += (f"Revote, choose only between {', '.join(ctx['candidates'])}. " if ctx.get("candidates") else "") + "Vote to expel the agent you think is the mole."
    return system, user, others


def agent_ask_local(self, phase, ctx):
    system, user, others = self.local_prompt(phase, ctx)
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], **LLM_SAMPLING,
            "seed": self.rng.randrange(1 << 30), "cache_prompt": False,
            "response_format": {"type": "json_schema", "json_schema": {"name": phase, "schema": llm_schema(phase, others, list(self.facts))}}}
    t0 = time.time()
    req = urllib.request.Request(self.llm_url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=LLM_TIMEOUT) as r:
        reply = json.loads(r.read())
    text = reply["choices"][0]["message"]["content"]
    out = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
    tm = reply.get("timings", {})
    out["llm"] = {"secs": round(time.time() - t0, 2), "tokens": reply.get("usage", {}).get("completion_tokens"),
                  "tok_s": round(tm.get("predicted_per_second", 0), 1), "prompt_tok_s": round(tm.get("prompt_per_second", 0), 1),
                  "prompt_tokens": reply.get("usage", {}).get("prompt_tokens"), "host": host()}
    for key in ("target", "vote"):
        if key in out and out[key] not in others:
            raise ValueError(f"bad {key}")
    if out.get("ask") in (None, "none", me := self.persona["id"]) or out.get("ask") not in others:
        out.pop("ask", None)
    if phase in ("answer", "reply") and not out.get("say"):
        raise ValueError("empty")
    if phase in ("chat", "reply"):
        out["speak"] = bool(out.get("say")) and (phase == "reply" or bool(out.get("speak")))
    if phase == "reply":
        k, v = out.pop("claim_key", "none"), str(out.pop("claim_value", ""))
        if k in self.facts and v:
            out["claim"] = {"key": k, "value": v}
    return out


def file_hash(path, cache=True):
    """sha256 of a file (first 12 hex chars). Big files are cached next to the file, keyed by size and mtime."""
    st = os.stat(path)
    side = f"{path}.sha256"
    key = f"{st.st_size}:{int(st.st_mtime)}"
    if cache and os.path.exists(side):
        k, h = open(side).read().split()
        if k == key:
            return h
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    h = h.hexdigest()[:12]
    if cache:
        try:
            open(side, "w").write(f"{key} {h}")
        except Exception:
            pass
    return h


def identity(policy, llm_url):
    """What this agent runs: its code, the local model file and server settings, and the strategy."""
    out = {"code_hash": file_hash(os.path.abspath(__file__), cache=False),
           "policy_hash": hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()[:12]}
    try:
        base = llm_url.split("/v1/")[0]
        with urllib.request.urlopen(base + "/props", timeout=3) as r:
            props = json.loads(r.read())
        gs = props.get("default_generation_settings", {})
        out["llm"] = {"model_hash": file_hash(props["model_path"]), "n_ctx": gs.get("n_ctx"), "slots": props.get("total_slots")}
    except Exception:
        out["llm"] = None
    return out


Agent.local_prompt = agent_local_prompt
Agent.ask_local = agent_ask_local


def main():
    agent = Agent()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            reply = agent.handle(json.loads(line))
        except Exception as e:
            reply = {"error": f"{type(e).__name__}: {e}"}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
