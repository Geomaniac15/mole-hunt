"""Play one Mole Hunt game in the terminal, no browser needed.
Flags: --text (text only, no stopwatch), --untrained (ignore rl/policy.json)
Usage:  python3 play.py            (5 agents, full speed, mole on the UNO Q if plugged in)
        python3 play.py 7          (7 agents)
        python3 play.py 5 claude   (Claude agents; needs ANTHROPIC_API_KEY)
"""
import sys
from game import Game, EventBus
from agent import norm


def transcript(g, b, out=print):
    mole = next(a for a in g.agents if a["is_mole"])
    M = lambda aid: f"{aid} (MOLE)" if aid == mole["id"] else aid
    out(f"MOLE: {mole['id']} on {mole['host']}. {'Text only' if g.text_only else f'Mac baseline {g.baseline} ms'}. Strategy: {g.policy_name}. "
        f"Players: {', '.join(a['id'] for a in g.agents)}")
    for e in b.events:
        t = e["type"]
        th = f" [{e['thought']}]" if e.get("thought") else ""
        if t in ("notice", "info") and "Hosts" not in e["text"]: out(f"{t.upper()}: {e['text']}")
        elif t == "round_started": out(f"\n== ROUND {e['round']} ==")
        elif t == "phase_changed" and e.get("question"): out(f"Q: {e['question']}")
        elif t == "phase_changed" and e["phase"] == "evidence": out(f"Nominations ({e.get('tests') or 'one each'} tests):")
        elif t == "phase_changed" and e["phase"] == "chat": out(f"Chat ({e.get('seconds')} s):")
        elif t == "agent_said" and e["phase"] == "interrogation": out(f"  {M(e['agent'])}: {e['text']}{th}")
        elif t == "nominated": out(f"  {M(e['by'])} nominates {e['target']}: {e['why']}{th}")
        elif t == "test_result": out(f"  TEST {e['target']}: {e['ms']} ms {e['band']} ({e['host']})")
        elif t == "agent_said" and e["phase"] == "chat":
            arrow = f" -> {e['ask']}" if e.get("ask") else f" (answering {e['reply_to']})" if e.get("reply_to") else ""
            out(f"  {M(e['agent'])}{arrow}: {e['text']}{th}")
        elif t == "tell": out(f"  ! {e['text']}")
        elif t == "chat_closed": out(f"  -- {e['text']} --")
        elif t == "votes_revealed": out(("Revote: " if e.get("revote") else "Votes: ") + ", ".join(f"{M(x['by'])}->{x['vote']}" for x in e["ballots"]))
        elif t == "agent_expelled": out(f"EXPELLED: {e['agent']} ({'THE MOLE' if e['was_mole'] else 'loyal'}, {e['host']})")
        elif t == "game_over": out(f"\nGAME OVER: {'spies' if e['winner'] == 'spies' else 'the mole'} win after {e['rounds']} round(s).")


def duplicates(b):
    """Every public line and every thought, normalised (lowercase, numbers stripped). Returns the repeats."""
    seen, opens, dups = set(), set(), []
    for e in b.events:
        texts = []
        if e["type"] == "agent_said": texts.append(e["text"])
        if e["type"] == "nominated": texts.append(e["why"])
        if e["type"] == "votes_revealed": texts += [x["reason"] for x in e["ballots"]]
        for s in filter(None, texts):
            n, o = norm(s), " ".join(norm(s).split()[:4])
            if n in seen or o in opens: dups.append(s)
            seen.add(n); opens.add(o)
    thoughts = [x for e in b.events for x in ([e.get("thought")] + [y.get("thought") for y in e.get("ballots", [])]) if x]
    dups += [t for i, t in enumerate(thoughts) if norm(t) in {norm(x) for x in thoughts[:i]}]
    return dups


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n = int(args[0]) if args else 5
    mode = args[1] if len(args) > 1 else "mock"
    b = EventBus()
    g = Game(b, mode=mode, pace=0, n_agents=n, text_only="--text" in sys.argv,
             policy="untrained" if "--untrained" in sys.argv else None)
    g.run()
    transcript(g, b)
    print("Duplicate lines/thoughts:", len(duplicates(b)))
