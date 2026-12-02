# Nonogram Solver — BP-guided decimation + exact search

[![nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Hasanrdp/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Hasanrdp/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A solver for the [make.fun nonogram-solver-01-run-20261202 bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202): one program answers all ten puzzles of a set in a single run, within the 60-second wall budget.

## How it works

1. **Exact line solving.** Each row and column is solved exactly with a forward/backward dynamic program over its block placements; cells every placement agrees on are forced. Propagated to a fixed point with dirty-line tracking.
2. **Loopy belief propagation.** Each row and column is a factor in a factor graph. A log-space weighted forward/backward pass computes each cell's fill marginal given the opposite direction's messages; messages are damped and iterated to convergence. This estimates how likely each cell is to be filled.
3. **Decimation.** Cells whose belief is at least 0.99 (or at most 0.01) are fixed, then the solver re-propagates and re-runs belief propagation. A failed attempt is retried with stricter settings (0.999 threshold, then longer propagation), in a fixed order, so the result stays deterministic.
4. **Exact endgame.** When belief propagation stalls, single-cell probing (each remaining cell tried both ways) forces what it can, and the remaining core is searched by branching on whole line placements — the line with the fewest placements first — with probing at every node.

Every budget is counted in work units, never wall time: no clock, no randomness, no network. Two runs write byte-identical output.

## Practice-set result

- **900,000 / 1,000,000** — 9 of 10 practice puzzles solved (i001–i007, i009, i010), in about 24 seconds of the 60-second budget. The house baseline (line-guess 1.0.0) scores 200,000 on the same set.
- i008's remaining core resists both belief propagation and the exact endgame search within budget; it is answered in the stated format but earns 0.

## Run it

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` is plain JavaScript in a `.ts` file (Node 22 runs it as-is). It reads `/input/<id>/puzzle.txt` (or `MAKEFUN_INPUT_DIR`) and writes `/output/<id>/solution.txt` (or `MAKEFUN_OUTPUT_DIR`).

## Self-test

`MAKEFUN_SELFTEST=1 node main.ts` checks the weighted line marginals against brute-force placement enumeration on small lines and prints `selftest: PASS`.
