'''Batch-evaluate how well the spies catch the mole.
Usage: python3 eval_games.py [games_per_setting] [agents] [parallel_games]
Plays mock games headless (no board needed: the mole's stopwatch is simulated ~5.5x slower)
and compares settings: stopwatch tests + trained strategy, tests + untrained, and text only.
'''
import sys, os, time, statistics, contextlib, io
from concurrent.futures import ProcessPoolExecutor
from game import Game, EventBus

def play(seed, n_agents, text_only, policy):
    b = EventBus()
    g = Game(b, mode=os.environ.get('MOLE_EVAL_MODE', 'mock'), pace=0, n_agents=n_agents, seed=seed, use_board=False,
             text_only=text_only, policy=policy)
    with contextlib.redirect_stdout(io.StringIO()):
        g.run()
    over = next(e for e in b.events if e['type'] == 'game_over')
    expelled = [e for e in b.events if e['type'] == 'agent_expelled']
    wrong = sum(1 for e in expelled if not e['was_mole'])
    caught_round = next((i + 1 for i, e in enumerate(expelled) if e['was_mole']), None)
    tests = sum(1 for e in b.events if e['type'] == 'test_result')
    return {'win': over['winner'] == 'spies', 'rounds': over['rounds'], 'wrong': wrong,
            'caught_round': caught_round, 'tests': tests}

def summarise(name, rs):
    n = len(rs); wins = [r for r in rs if r['win']]
    ci = 1.96 * (len(wins) / n * (1 - len(wins) / n) / n) ** 0.5
    print(f'\n{name}  ({n} games)')
    print(f'  Spies win (mole caught): {len(wins)/n:6.1%}  (+/- {ci:.1%} at 95%)')
    if wins:
        print(f'  Caught in round:         mean {statistics.mean(r["caught_round"] for r in wins):.2f}, '
              f'round-1 catches {sum(r["caught_round"] == 1 for r in wins)/n:.1%} of all games')
    print(f'  Innocents expelled/game: {statistics.mean(r["wrong"] for r in rs):.2f}')
    print(f'  Game length (rounds):    {statistics.mean(r["rounds"] for r in rs):.2f}')
    print(f'  Stopwatch tests/game:    {statistics.mean(r["tests"] for r in rs):.1f}')

if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    A = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    W = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    settings = [('Stopwatch tests + trained strategy', False, 'trained'),
                ('Stopwatch tests + untrained strategy', False, 'untrained'),
                ('Text only (no tests), trained', True, 'trained')]
    if os.environ.get('MOLE_EVAL_ONLY_TESTS'):
        settings = settings[:1]
    print(f"mode={os.environ.get('MOLE_EVAL_MODE', 'mock')}")
    print(f'{A} agents, {N} games per setting, seeds 0..{N-1} (same seeds for every setting)')
    for name, text_only, policy in settings:
        t = time.time()
        with ProcessPoolExecutor(W) as ex:
            rs = list(ex.map(play, range(N), [A]*N, [text_only]*N, [policy]*N))
        summarise(name, rs)
        print(f'  ({time.time()-t:.0f} s)')
