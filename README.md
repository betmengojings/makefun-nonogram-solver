[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/betmengojings/makefun-nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/betmengojings/makefun-nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram Solver

A nonogram (paint-by-numbers) solver written for make.fun's
"Build the best nonogram solver, 2 December 2026" bounty ($150 in USDC):
https://make.fun/bounty/nonogram-solver-01-run-20261202

`main.ts` is a single-file Node program with no dependencies. Run it with
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` set (defaults `/input` and
`/output`); it reads each instance's `puzzle.txt` and writes `solution.txt`.

How it works:

1. **Exact line solving** — every row and column clue becomes a finite
   automaton over block placements. Forward/backward reachability over the
   automaton yields every cell value that some placement of the line still
   allows, and queue-driven propagation across rows and columns iterates
   that to a fixed point.
2. **Belief propagation** — the same automaton DP, weighted by incoming
   messages, gives exact per-line marginals. Proper cavity messages on the
   row/column factor graph (a line never hears its own message back) are
   iterated in damped log-odds form to a belief for every cell.
3. **Guided search** — a deterministic depth-first search decimates the
   most confident cell first, tries the belief's preferred value first, and
   re-propagates exactly after every assignment; a warm-started dynamic-BP
   search is kept as a fallback.

No randomness and no clock reads: two runs on the same input write
byte-identical output. On the kit's practice set it solves all 10 instances
(score 1,000,000) in about 6 seconds of the 60-second budget.
