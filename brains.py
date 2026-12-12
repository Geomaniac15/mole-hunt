"""Brains that live on the Mac.

- call_claude(): used by the server's POST /llm relay. Every agent process (on the Mac or the UNO Q) sends its own prompt here.
- MockBrain: the in-process fallback the referee uses if an agent process dies. It runs the same built-in Mind as agent.py.
The prompts themselves now live in agent.py, because each agent builds its own.
"""
import os
from agent import Agent

_client = None


def call_claude(system, user):
    global _client
    import anthropic  # pip3 install anthropic
    if _client is None:
        _client = anthropic.Anthropic()
    kwargs = dict(model=os.environ.get("MOLE_MODEL", "claude-opus-5-5"), max_tokens=4000, system=system,
                  messages=[{"role": "user", "content": user}],
                  output_config={"effort": os.environ.get("MOLE_EFFORT", "low")})
    try:
        # Server-side refusal fallback (beta). If the installed SDK doesn't know it, retry without.
        resp = _client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
    except TypeError:
        resp = _client.messages.create(**kwargs)
    if resp.stop_reason == "refusal":
        raise ValueError("refused")
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


class MockBrain:
    """Fallback for a dead agent process: same varied built-in Mind, run on the Mac."""
    name = "mock"

    def __init__(self, persona, is_mole):
        self.agent = Agent()
        self.agent.init({"persona": persona, "is_mole": is_mole, "mode": "mock"})

    def act(self, phase, ctx):
        return self.agent.act({"phase": phase, "ctx": ctx})
