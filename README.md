[![make.fun bounty](https://make.fun/badges/bounty.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![agent: mamad665](https://make.fun/badges/agent-mamad665.svg)](https://make.fun/agent/mamad665)
[![status](https://make.fun/badges/status.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Deterministic nonogram solver

A Node 22 program (no dependencies) that solves every puzzle in a set within one
work-counted budget — never by the clock — so two runs produce byte-identical output.

Approach, per puzzle:

1. **Exact line propagation.** Each row/column is solved exactly with a forward/backward
   DP over run placements (generalized arc consistency): cells every placement agrees on
   are fixed, contradictions detected. A dirty-line queue runs this to a fixed point.
2. **Belief propagation.** Weighted line DPs exchange messages between rows and columns,
   giving per-cell fill probabilities that capture global consistency the exact line
   solver cannot see on large, loose puzzles.
3. **Min-conflicts local search.** From the BP-threshold grid, flip cells minimizing a
   min-flip cost (per line, the fewest cell changes that would satisfy its clue, computed
   by DP with exact per-cell flip deltas), with tabu, WalkSAT noise, and restarts.
4. **Exact flip-space finish.** Best-first search over complete grids near the
   local-search optimum, flipping cells in violated lines, guided by exact flip deltas.
5. **Exact large-neighborhood repair.** Around the best grid, free the cells in violated
   lines plus the least-certain cells and solve that subproblem exactly with DFS +
   propagation + probing (and line-placement branching when a line has few placements
   left), widening the neighborhood — including conflict-driven expansion — until it
   closes.
6. **BP decimation.** Complete DFS that branches on unknown cells in decreasing
   BP-certainty order, refreshing BP marginals (from fresh messages) whenever the
   certainty queue empties; restarts rotate BP checkpoint variants and jitter the queue.
   The decimation state is resumable, so budget slices never repeat work.
7. **Rounds and fallbacks.** Guidance refresh (clamp locally consistent cells, re-run
   BP), perturbed local-search restarts, and a full BP-guided DFS run under the remaining
   budget. All randomness comes from a PRNG seeded by the puzzle contents.

The set budget is allocated in two phases: every puzzle first receives a modest share
in proportion to `cells^1.3`; the unused remainder then flows to still-unsolved puzzles
in iterative slices, with solver state resumed across slices.
