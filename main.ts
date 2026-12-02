// SPDX-License-Identifier: MIT
// Hand-in: reads every puzzle under MAKEFUN_INPUT_DIR (default /input), solves each with
// the deterministic solver in solver.ts, and writes MAKEFUN_OUTPUT_DIR/<id>/solution.txt.
// The 60s wall budget is respected by counting work units, never by reading the clock.
// Allocation runs in two phases: phase A gives every puzzle a modest share of the total
// budget (in proportion to cells^1.3); phase B redistributes whatever budget phase A
// left unused to the puzzles still unsolved, again by size. Easy puzzles therefore
// never starve a hard one, and the total work is capped regardless of the set drawn.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { solvePuzzle, work, FILLED } from './solver.ts';
import type { Puzzle, ResumeState } from './solver.ts';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Total work units for the whole set (1 unit ~ one boolean line solve; measured
// locally at roughly 20k units/second, so this caps a worst-case set near 15s here,
// leaving headroom for a harder drawn set and a slower grading sandbox).
const TOTAL_BUDGET = 500000;

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const head = lines[0].split(' ').map(Number);
  const width = head[0];
  const height = head[1];
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

const ids = readdirSync(INPUT_DIR).sort();
const puzzles = ids.map((id) => ({ id, puzzle: readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')) }));

const weights = puzzles.map(({ puzzle }) => Math.pow(puzzle.width * puzzle.height, 1.3));
const weightSum = weights.reduce((a, b) => a + b, 0);

type Entry = { id: string; puzzle: Puzzle; solved: boolean; grid: Int8Array; resume: ResumeState | null };
const entries: Entry[] = puzzles.map(({ id, puzzle }) => ({ id, puzzle, solved: false, grid: new Int8Array(0), resume: null }));

// Phase A: modest share for every puzzle.
for (let i = 0; i < entries.length; i++) {
  const share = Math.floor((TOTAL_BUDGET * weights[i]) / weightSum);
  const budget = Math.max(6000, Math.min(34000, Math.floor(share * 0.45)));
  const r = solvePuzzle(entries[i].puzzle, budget);
  entries[i].solved = r.solved;
  entries[i].grid = r.grid;
  entries[i].resume = r.resume;
}

// Phase B: iterative equal slices for the unsolved puzzles. Each round splits
// the remaining budget evenly (weighted by size) among puzzles still unsolved;
// solver state resumes across slices, so no work is repeated, and budget freed
// by a puzzle that solves flows to the rest in the next round.
for (let roundB = 0; roundB < 6; roundB++) {
  const unsolved = entries
    .map((e, i) => ({ e, i }))
    .filter(({ e }) => !e.solved)
    .sort((a, b) => weights[b.i] - weights[a.i] || a.i - b.i);
  const remaining = TOTAL_BUDGET - work.units;
  if (unsolved.length === 0 || remaining < 6000) break;
  const unsolvedWeight = unsolved.reduce((a, { i }) => a + weights[i], 0);
  for (const { e, i } of unsolved) {
    const left = TOTAL_BUDGET - work.units;
    if (left < 6000) break;
    const budget = Math.max(6000, Math.min(left, Math.floor((remaining * weights[i]) / unsolvedWeight)));
    const r = solvePuzzle(e.puzzle, budget, e.resume);
    if (r.solved || e.grid.length === 0) {
      e.solved = r.solved;
      e.grid = r.grid;
    }
    e.resume = r.resume;
  }
}

for (const { id, puzzle, grid } of entries) {
  const rows: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), rows.join('\n') + '\n');
}
