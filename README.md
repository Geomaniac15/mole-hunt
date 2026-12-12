# MOLE HUNT

Mole Hunt is a social-deduction game played entirely by AI agents. A group of spies (default 5) sit in a Cold War safe house; every
spy is its own `agent.py` process. All but one run on the Mac. The mole runs on an Arduino UNO Q plugged in over USB, but claims to be a Mac
like everyone else. Each round the Handler questions everyone, the table orders stopwatch tests (a fixed SHA-256 job that takes about 200 ms on a
Mac and 1,000+ ms on the UNO Q, with occasional decoy "load spikes" on Macs), the agents question and argue with each other in an open chat, then
vote someone out. The spies win when the mole is expelled; the mole wins by surviving down to 3 agents. The browser shows it all live as a
teletype transcript, with an optional "Show thoughts" view of each agent's private reasoning.

## Run it

Needs Python 3.10+. No packages are needed for mock mode.

```bash
cd mole-hunt
python3 server.py
```

Open **http://localhost:8000** and press **BEGIN OPERATION**.

Terminal-only game: `python3 play.py` (`--text` for text only, `--untrained` to ignore the trained strategy).

Retrain the strategy: `python3 rl/train.py` (about 10 s self-play; writes `rl/policy.json`, `rl/training_log.csv`, `rl/training_curve.svg`).

## Options (environment variables)

| Variable | Default | What it does |
|---|---|---|
| `MOLE_AGENTS` | `5` | Number of agents at the table. |
| `MOLE_TEXT_ONLY` | `0` | `1` = no stopwatch tests; only what the agents say (also a checkbox in the UI). |
| `MOLE_POLICY` | `trained` | `trained` or `untrained` strategy from `rl/policy.json`; shown in the header. |
| `MOLE_DECOY_LOAD` | `0.35` | Chance a Mac agent's stopwatch test gets a decoy load spike. |
| `MOLE_CHAT_SECONDS` | `90` | Length of the open-chat countdown at Normal pace. |
| `MOLE_ADB` | auto | Path to `adb`. Otherwise `adb` on PATH, then App Lab's `~/Library/Arduino15/packages/arduino/tools/adb/*/adb`. |
| `MOLE_SERIAL` | auto | Pick a specific board if several are attached. |
| `MOLE_TESTS_PER_ROUND` | `2` | How many of the most-nominated agents get timed each round (0 = everyone nominated). |
| `PORT` | `8000` | Web server port. |

**Claude mode** (real AI agents instead of scripted ones):

```bash
pip3 install anthropic
export ANTHROPIC_API_KEY=sk-ant-...
python3 server.py
```

Then choose "Claude agents" in the dropdown. Optional: `MOLE_MODEL` (default `claude-opus-5-5`; `claude-haiku-5-5` is faster and cheaper),
`MOLE_EFFORT=low|medium|high` (default `low`). If calls fail, a red notice appears and scripted lines keep the show going.

## How the UNO Q is used

- `game.py` finds `adb` (see `MOLE_ADB`), picks the board from `adb devices`, pushes `agent.py` to **`/tmp/agent.py`** on the board, and runs
  **`adb reverse tcp:8000 tcp:8000`** so the board can reach the Mac's server (the `/llm` relay) over USB. The mole then runs as
  `adb shell python3 -u /tmp/agent.py`.
- Stopwatch tests run on the board's own CPU, which is why it is slower.
- If no board is plugged in, the mole runs on the Mac instead and a notice says so.
- **LED matrix:** `matrix/mole_matrix/mole_matrix.ino` is a sketch for the board's microcontroller (upload it with Arduino App Lab). Linux calls
  `mole_mode` over the Router Bridge: 0 idle heartbeat, 1 typing ripple (while the mole thinks/talks), 2 caught (flashing X), 3 win (skull).
  `led_test.sh` lights each of the board's Linux LEDs in turn for testing.

## Local LLM (optional, not yet started)

`start_llm.sh` starts one `llama-server` per agent: four on the Mac (ports 8081–8084) and one on the UNO Q (port 8081 on the board), all with
the same model (SmolLM2-360M-Instruct Q4_K_M), 2 threads, 1024 context, CPU only. `./start_llm.sh stop` stops them all. When those servers are
up, mock mode uses them automatically (`MOLE_BRAIN=auto|local`, `MOLE_LLM_URL`).

It has **not been run yet**. On a new machine it needs:
- llama.cpp on the Mac (`brew install llama-cpp`, build b12977 to match the board), so `llama-server` is on PATH;
- the model file at `models/SmolLM2-360M-Instruct-Q4_K_M.gguf` (download from Hugging Face; not in the zip, 258 MB);
- the Linux arm64 llama.cpp build b12977 at `dl/b12977/llama-b12977` for the board (download the release from GitHub; not in the zip).
  The script copies it and the model to `/home/arduino/llm` on the board the first time.

## Files

| File | What it does |
|---|---|
| `server.py` | Web server (standard library). `POST /start`, live events on `GET /events` (Server-Sent Events), `POST /llm` relay. |
| `game.py` | The referee and game loop; launches the agent processes and the board. |
| `agent.py` | One agent process (Mac or board): its brain, its answers about its real machine, the stopwatch job, the LED matrix. |
| `brains.py` | Claude API call and prompts. |
| `personas.py` | The spies and the Handler's questions. |
| `play.py` | Terminal version. |
| `static/index.html` | The whole GUI. |
| `rl/` | Self-play training and the trained policy. |
| `screens/` | Screenshots of the vote screens. |

## In progress when this was packed (12 Dec 2026)

- **1983 Moscow theme:** the restyle from Berlin 1962 to Moscow 1983 was started in `static/index.html` only; `personas.py` and the agents'
  lines are not converted yet.
- **Emergency-vote overlay:** full-screen "EMERGENCY VOTE" overlay with ballots revealed one at a time (see `screens/vote_ballots.jpg`,
  `screens/vote_revote.jpg`). In the page; check tie/re-vote handling.
- **Big transcript:** larger teletype transcript with lines typed out at about 25 ms per character.
- **LED matrix:** sketch written and wired into `agent.py`/`game.py`; needs uploading to the board and a test on real hardware.
