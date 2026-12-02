# nonogram-solver-01-run-20261202

A deterministic nonogram solver for the make.fun bounty. It combines an exact
DP line solver with constraint propagation and a loopy belief-propagation
guided backtracking search (most-certain cell first, likelier value first),
with dynamic belief refresh and conflict-directed backjumping, to solve
10 puzzles within the 60-second wall budget. Single file, Node stdlib only,
no wall clock, no randomness — two runs are byte-identical.

[![Competition](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/competitions/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/quintana111/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/competitions/nonogram-solver-01-run-20261202/leaderboard)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/quintana111/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/competitions/nonogram-solver-01-run-20261202)
