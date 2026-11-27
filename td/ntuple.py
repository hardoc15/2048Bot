"""N-tuple network trained by temporal-difference (TD) learning.

Method: Szubert & Jaskowski, "Temporal Difference Learning of N-Tuple
Networks for the Game 2048" (IEEE CIG 2014). Implemented from scratch here.

The value of a board is the sum of entries from several lookup tables. Each
table covers a fixed group of cells (an "n-tuple"); the tile exponents in
those cells form an index into the table (16^n entries for n cells). Every
pattern is applied in all 8 rotations/reflections of the board, sharing one
table ("symmetric sampling"), so the network learns symmetric knowledge with
less data.

Two networks are available:

- ``"4"``: five 4-cell tuples (two straight lines, three 2x2 squares),
  327,680 weights. Covers the same patterns as the paper's small network.
- ``"6"``: the paper's large network: two straight 4-cell lines and two
  2x3 rectangles, 33,685,504 weights (16 values per cell; the paper uses 15).

Learning uses afterstates (the board right after a slide, before the random
tile appears). The agent picks the move maximizing reward + V(afterstate).
After each move, V(previous afterstate) is nudged toward
reward_next + V(next afterstate), the TD(0) target; at game end the target
is 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from numba import njit

from td.bitboard import (
    ROW_LEFT,
    ROW_RIGHT,
    SCORE_LEFT,
    SCORE_RIGHT,
    max_exponent,
    move,
    spawn_random,
)

Cell = Tuple[int, int]

# Base patterns as (row, col) cells. Each is expanded to 8 symmetric copies.
BASE_TUPLES: Dict[str, List[List[Cell]]] = {
    "4": [
        [(0, 0), (0, 1), (0, 2), (0, 3)],  # outer row
        [(1, 0), (1, 1), (1, 2), (1, 3)],  # inner row
        [(0, 0), (0, 1), (1, 0), (1, 1)],  # corner square
        [(0, 1), (0, 2), (1, 1), (1, 2)],  # edge square
        [(1, 1), (1, 2), (2, 1), (2, 2)],  # center square
    ],
    "6": [
        [(0, 0), (0, 1), (0, 2), (0, 3)],                   # outer row
        [(1, 0), (1, 1), (1, 2), (1, 3)],                   # inner row
        [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)],   # 2x3 rectangle on the edge
        [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)],   # 2x3 rectangle through the middle
    ],
}
DEFAULT_NETWORK = "4"


def _symmetries(r, c):
    """The 8 rotations/reflections of cell (r, c) on a 4x4 board."""
    n = 3
    return [(r, c), (c, n - r), (n - r, n - c), (n - c, r),       # rotations
            (r, n - c), (n - c, n - r), (n - r, c), (c, r)]       # reflections


@dataclass(frozen=True)
class Network:
    """A network layout: which cells each tuple reads, and where its table starts in the flat weight array.

    ``arrays`` is the (features, lengths, offsets) triple passed to the numba functions:
    features[t, s, k] = cell index (4 * row + col) of cell k of tuple t under symmetry s.
    """

    name: str
    tuples: List[List[Cell]]
    features: np.ndarray
    lengths: np.ndarray
    offsets: np.ndarray
    size: int

    @property
    def arrays(self):
        return self.features, self.lengths, self.offsets


def build_network(name: str) -> Network:
    tuples = BASE_TUPLES[name]
    width = max(len(t) for t in tuples)
    feats = np.zeros((len(tuples), 8, width), dtype=np.int64)
    lengths = np.array([len(t) for t in tuples], dtype=np.int64)
    offsets = np.zeros(len(tuples), dtype=np.int64)
    total = 0
    for t, cells in enumerate(tuples):
        offsets[t] = total
        total += 16 ** len(cells)
        for k, (r, c) in enumerate(cells):
            for s, (rr, cc) in enumerate(_symmetries(r, c)):
                feats[t, s, k] = 4 * rr + cc
    return Network(name, tuples, feats, lengths, offsets, total)


NETWORKS = {name: build_network(name) for name in BASE_TUPLES}


def new_weights(network: str = DEFAULT_NETWORK):
    return np.zeros(NETWORKS[network].size, dtype=np.float64)


@njit(cache=True)
def _index(board, cells, n):
    idx = 0
    for k in range(n):
        idx |= int((board >> np.uint64(4 * cells[k])) & np.uint64(0xF)) << (4 * k)
    return idx


@njit(cache=True)
def value(board, weights, feats, lengths, offsets):
    total = 0.0
    for t in range(feats.shape[0]):
        for s in range(feats.shape[1]):
            total += weights[offsets[t] + _index(board, feats[t, s], lengths[t])]
    return total


@njit(cache=True)
def _update(board, weights, feats, lengths, offsets, delta):
    for t in range(feats.shape[0]):
        for s in range(feats.shape[1]):
            weights[offsets[t] + _index(board, feats[t, s], lengths[t])] += delta


@njit(cache=True)
def best_move(board, weights, feats, lengths, offsets, row_left, row_right, score_left, score_right):
    """Return (direction, afterstate, reward) maximizing reward + V(afterstate); direction -1 if none.

    Ties go to the first direction in order UP, DOWN, LEFT, RIGHT.
    """
    best_d, best_after, best_r, best_v = -1, board, 0, -1e300
    for d in range(4):
        after, r = move(board, d, row_left, row_right, score_left, score_right)
        if after == board:
            continue
        v = r + value(after, weights, feats, lengths, offsets)
        if v > best_v:
            best_d, best_after, best_r, best_v = d, after, r, v
    return best_d, best_after, best_r


@njit(cache=True)
def seed_rng(seed):
    np.random.seed(seed)


@njit(cache=True)
def train_games(weights, feats, lengths, offsets, n_games, alpha, row_left, row_right, score_left, score_right):
    """Play n_games of self-play against random tile spawns, learning as it goes.

    Returns arrays of each game's score, highest tile exponent, and move count.
    """
    scores = np.zeros(n_games, dtype=np.int64)
    max_tiles = np.zeros(n_games, dtype=np.int64)
    moves = np.zeros(n_games, dtype=np.int64)
    for g in range(n_games):
        board = spawn_random(spawn_random(np.uint64(0)))
        d, after, r = best_move(board, weights, feats, lengths, offsets, row_left, row_right, score_left, score_right)
        score, n = 0, 0
        while d != -1:
            score += r
            n += 1
            board = spawn_random(after)
            d2, after2, r2 = best_move(board, weights, feats, lengths, offsets,
                                       row_left, row_right, score_left, score_right)
            target = 0.0 if d2 == -1 else r2 + value(after2, weights, feats, lengths, offsets)
            error = target - value(after, weights, feats, lengths, offsets)
            _update(after, weights, feats, lengths, offsets, alpha * error)
            d, after, r = d2, after2, r2
        scores[g] = score
        max_tiles[g] = max_exponent(board)
        moves[g] = n
    return scores, max_tiles, moves


def network_for(weights) -> str:
    """The network a flat weight array belongs to, from its size."""
    for name, net in NETWORKS.items():
        if weights.size == net.size:
            return name
    raise ValueError(f"no network has {weights.size} weights")


def train(weights, n_games, alpha=0.0025):
    """Python-friendly wrapper; the network is inferred from the weight array's size."""
    net = NETWORKS[network_for(weights)]
    return train_games(weights, *net.arrays, n_games, alpha, ROW_LEFT, ROW_RIGHT, SCORE_LEFT, SCORE_RIGHT)


def board_value(weights, bitboard) -> float:
    return value(np.uint64(bitboard), weights, *NETWORKS[network_for(weights)].arrays)


def choose(weights, bitboard):
    net = NETWORKS[network_for(weights)]
    d, _, _ = best_move(np.uint64(bitboard), weights, *net.arrays, ROW_LEFT, ROW_RIGHT, SCORE_LEFT, SCORE_RIGHT)
    return d
