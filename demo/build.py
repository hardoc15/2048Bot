"""Build demo/tuplet_vs_villain.html: replays of the trained Tuplet bot, normal game vs. the villain.

Usage:
    python3 -m demo.build                 # all 100 seeds used in experiments/all_agents.py
    python3 -m demo.build --games 10

Plays the real Python agent (by default the 6-cell network,
td/checkpoints_6/ntuple_1000000.npz) against the real spawners, on seeds 0..games-1, exactly as experiments/all_agents.py does,
and records every move and every new tile. The page replays those recordings
with the browser engine in slides/src/game.js, so the games on screen are the
games behind the reported results. The output is one self-contained HTML file.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time

from game.board import ALL_DIRECTIONS, apply_move, is_game_over, max_tile, place_tile
from game.game import Game
from spawners import RandomSpawner, VillainSpawner
from td.agent import TDAgent

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SLIDES_SRC = os.path.join(REPO, "slides", "src")
SPAWN_CODE = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"  # 16 cells x {2, 4} -> one character


def record(agent, spawner, seed: int) -> dict:
    """Play one game like spawners.runner.play_game_with_spawner and record it compactly."""
    game = Game(seed=seed)
    spawner.reset(game.rng)
    board, score, moves = game.board, 0, 0
    start = [v for row in board for v in row]
    dirs, spawns = [], []
    while not is_game_over(board):
        direction = agent.choose_move(board)
        board, gained, changed = apply_move(board, direction)
        if not changed:
            raise RuntimeError(f"illegal move {direction}")
        score += gained
        moves += 1
        row, col, value = spawner.choose_spawn(board)
        board = place_tile(board, row, col, value)
        dirs.append(str(ALL_DIRECTIONS.index(direction)))
        spawns.append(SPAWN_CODE[2 * (4 * row + col) + (value == 4)])
    return {"start": start, "dirs": "".join(dirs), "spawns": "".join(spawns),
            "score": score, "moves": moves, "tile": max_tile(board)}


def pick_default(games) -> int:
    """A typical game: normal score and villain survival both close to the averages, and 2048 reached."""
    n = len(games)
    avg_n = sum(g["normal"]["score"] for g in games) / n
    avg_v = sum(g["villain"]["moves"] for g in games) / n
    ok = [i for i, g in enumerate(games) if g["normal"]["tile"] >= 2048] or list(range(n))
    return min(ok, key=lambda i: abs(games[i]["normal"]["score"] / avg_n - 1) + abs(games[i]["villain"]["moves"] / avg_v - 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Record Tuplet games and build the replay demo.")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--network", choices=["4", "6"], default="6", help="which Tuplet network plays")
    parser.add_argument("--out", default=os.path.join(HERE, "tuplet_vs_villain.html"))
    args = parser.parse_args()

    agent = TDAgent.load(1_000_000, network=args.network)
    games, t0 = [], time.perf_counter()
    for seed in range(args.games):
        games.append({"seed": seed,
                      "normal": record(agent, RandomSpawner(), seed),
                      "villain": record(agent, VillainSpawner(depth=2), seed)})
        print(f"\rRecorded {seed + 1}/{args.games} games ({time.perf_counter() - t0:.0f}s)", end="", flush=True)
    print()

    n = len(games)
    summary = {
        "games": n,
        "normal_avg": sum(g["normal"]["score"] for g in games) / n,
        "normal_2048": 100 * sum(g["normal"]["tile"] >= 2048 for g in games) / n,
        "villain_avg": sum(g["villain"]["score"] for g in games) / n,
        "villain_moves": sum(g["villain"]["moves"] for g in games) / n,
        "villain_2048": 100 * sum(g["villain"]["tile"] >= 2048 for g in games) / n,
    }

    with open(os.path.join(HERE, "template.html")) as f:
        html = f.read()
    with open(os.path.join(SLIDES_SRC, "game.js")) as f:
        game_js = f.read()
    with open(os.path.join(SLIDES_SRC, "fonts", "Nunito-latin.woff2"), "rb") as f:
        font = "data:font/woff2;base64," + base64.b64encode(f.read()).decode()
    note = {"6": "This is the paper's larger network: it reads the board through 2x3 rectangles and rows of 4.",
            "4": "This is our smaller network: it reads the board through rows of 4 and 2x2 squares."}[args.network]
    values = {"NETWORK_NOTE": note, "GAME_JS": game_js, "FONT_NUNITO": font, "DEFAULT_GAME": str(pick_default(games)),
              "GAMES_JSON": json.dumps(games, separators=(",", ":")),
              "SUMMARY_JSON": json.dumps(summary, separators=(",", ":"))}
    for key, value in values.items():
        html = html.replace("{{" + key + "}}", value)
    with open(args.out, "w") as f:
        f.write(html)
    print(f"Wrote {os.path.relpath(args.out, REPO)} ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
