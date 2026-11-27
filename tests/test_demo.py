"""Check that the demo's recorded games replay correctly in the browser engine.

Records two seeds (normal game and villain) with demo.build.record, replays them
with slides/src/game.js under Node.js, and compares the final score, move count
and highest tile. Skipped automatically if Node.js or numba is not installed.
"""

import json
import os
import shutil
import subprocess
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAME_JS = os.path.join(REPO, "slides", "src", "game.js")

NODE_SCRIPT = r"""
const G = require(process.argv[1]);
const C = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef";
const games = JSON.parse(require("fs").readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(games.map(r => {
  let b = r.start.slice(), score = 0, legal = true;
  for (let k = 0; k < r.moves; k++) {
    const m = G.move(b, +r.dirs[k]);
    const c = C.indexOf(r.spawns[k]);
    if (!m.changed || m.board[c >> 1] !== 0) legal = false;
    m.board[c >> 1] = c & 1 ? 4 : 2;
    b = m.board; score += m.score;
  }
  return { score, tile: Math.max(...b), legal, over: G.legalMoves(b).length === 0 };
})));
"""


@unittest.skipUnless(shutil.which("node"), "Node.js not installed")
class TestDemoReplay(unittest.TestCase):
    def test_recordings_replay_exactly(self):
        try:
            from demo.build import record
            from spawners import RandomSpawner, VillainSpawner
            from td.agent import TDAgent
        except ImportError as e:
            self.skipTest(f"needs numba/numpy: {e}")
        agent = TDAgent.load(1_000_000)
        games = [record(agent, spawner, seed) for seed in (0, 1)
                 for spawner in (RandomSpawner(), VillainSpawner(depth=2))]
        out = subprocess.run(["node", "-e", NODE_SCRIPT, GAME_JS], input=json.dumps(games),
                             capture_output=True, text=True, check=True).stdout
        for rec, rep in zip(games, json.loads(out)):
            self.assertTrue(rep["legal"])
            self.assertTrue(rep["over"])
            self.assertEqual(rep["score"], rec["score"])
            self.assertEqual(rep["tile"], rec["tile"])


if __name__ == "__main__":
    unittest.main()
