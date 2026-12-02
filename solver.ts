// SPDX-License-Identifier: MIT
// Deterministic nonogram solver: exact line propagation (generalized arc consistency via
// forward/backward DP over run placements), belief-propagation marginals, min-conflicts
// local search on a min-flip cost, exact large-neighborhood repair, and DFS with probing.
// All budgets are counted in work units (never wall time) and all randomness comes from a
// PRNG seeded by the puzzle contents, so two runs produce byte-identical output.

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

export type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

// Work accounting: 1 unit ~ one boolean line solve. Budgets everywhere use this counter.
export const work = { units: 0 };

// Search statistics (diagnostics; do not influence decisions).
export const stats = { dfsNodes: 0, lsMoves: 0, lsCalls: 0, dfsCalls: 0, bpCalls: 0 };

const MAXL = 160;
const MAXK = 80;
const INF16 = 30000;

const emptyPref = new Int32Array(MAXL + 1);
const filledPref = new Int32Array(MAXL + 1);
const fwdB = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwdB = new Uint8Array((MAXK + 1) * (MAXL + 2));
const fwdC = new Float64Array((MAXK + 1) * (MAXL + 1));
const bwdC = new Float64Array((MAXK + 1) * (MAXL + 2));
const canEmpty = new Uint8Array(MAXL);
const fillMark = new Int32Array(MAXL + 1);
const fillWays = new Float64Array(MAXL + 1);
const rwTab = new Float64Array(MAXK * MAXL);
const zcScratch = new Int32Array(MAXL + 1);
const prefScratch = new Float64Array(MAXL + 1);
const wFScratch = new Float64Array(MAXL);
const wEScratch = new Float64Array(MAXL);

// Exact line solver (boolean): writes into `out` the value every valid placement agrees on
// (UNKNOWN where placements disagree). Returns false iff no placement fits `line`.
export function solveLineB(line: Int8Array, L: number, clue: number[], out: Int8Array): boolean {
  work.units += 1;
  const k = clue.length;
  if (k === 0) {
    for (let i = 0; i < L; i++) {
      if (line[i] === FILLED) return false;
      out[i] = EMPTY;
    }
    return true;
  }
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const W1 = L + 1;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) fwdB[i] = filledPref[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwdB[base] = 0;
    for (let i = 1; i <= L; i++) {
      let b = fwdB[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!b) {
        const s = i - len;
        if (s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
          if (j === 1) b = fwdB[s] === 1;
          else b = s >= 1 && line[s - 1] !== FILLED && fwdB[prev + s - 1] === 1;
        }
      }
      fwdB[base + i] = b ? 1 : 0;
    }
  }
  if (fwdB[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwdB[k * W2 + i] = filledPref[L] - filledPref[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwdB[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let b = line[i] !== FILLED && bwdB[base + i + 1] === 1;
      if (!b) {
        const e = i + len;
        if (e <= L && emptyPref[e] - emptyPref[i] === 0) {
          if (j === k - 1) b = bwdB[k * W2 + e] === 1;
          else b = e < L && line[e] !== FILLED && bwdB[next + e + 1] === 1;
        }
      }
      bwdB[base + i] = b ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      canEmpty[c] = 0;
      continue;
    }
    let v = 0;
    for (let j = 0; j <= k; j++) {
      if (fwdB[j * W1 + c] === 1 && bwdB[j * W2 + c + 1] === 1) {
        v = 1;
        break;
      }
    }
    canEmpty[c] = v;
  }
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
      const left = j === 0 ? fwdB[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwdB[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwdB[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwdB[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Counting line solver: fills prob[c] = fraction of valid placements filling c;
// returns the number of placements, or false on contradiction.
export function solveLineC(line: Int8Array, L: number, clue: number[], prob: Float64Array): number | false {
  work.units += 2;
  const k = clue.length;
  if (k === 0) {
    for (let i = 0; i < L; i++) {
      if (line[i] === FILLED) return false;
      prob[i] = 0;
    }
    return 1;
  }
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const W1 = L + 1;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) fwdC[i] = filledPref[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwdC[base] = 0;
    for (let i = 1; i <= L; i++) {
      let c = line[i - 1] !== FILLED ? fwdC[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
        if (j === 1) c += fwdC[s];
        else if (s >= 1 && line[s - 1] !== FILLED) c += fwdC[prev + s - 1];
      }
      fwdC[base + i] = c;
    }
  }
  const total = fwdC[k * W1 + L];
  if (!(total > 0)) return false;
  for (let i = 0; i <= L; i++) bwdC[k * W2 + i] = filledPref[L] - filledPref[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwdC[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let c = line[i] !== FILLED ? bwdC[base + i + 1] : 0;
      const e = i + len;
      if (e <= L && emptyPref[e] - emptyPref[i] === 0) {
        if (j === k - 1) c += bwdC[k * W2 + e];
        else if (e < L && line[e] !== FILLED) c += bwdC[next + e + 1];
      }
      bwdC[base + i] = c;
    }
  }
  for (let i = 0; i <= L; i++) fillWays[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
      let leftC: number;
      if (j === 0) leftC = fwdC[s];
      else {
        if (s < 1 || line[s - 1] === FILLED) continue;
        leftC = fwdC[j * W1 + s - 1];
      }
      if (!(leftC > 0)) continue;
      const e = s + len;
      let rightC: number;
      if (j === k - 1) rightC = bwdC[k * W2 + e];
      else {
        if (e >= L || line[e] === FILLED) continue;
        rightC = bwdC[(j + 1) * W2 + e + 1];
      }
      if (!(rightC > 0)) continue;
      const w = leftC * rightC;
      fillWays[s] += w;
      fillWays[e] -= w;
    }
  }
  let runW = 0;
  for (let c = 0; c < L; c++) {
    runW += fillWays[c];
    prob[c] = Math.min(1, Math.max(0, runW / total));
  }
  return total;
}

// Weighted line marginals for belief propagation: prior[i] = P(cell i filled);
// a placement's weight is the product of its cells' prior weights.
export function weightedMarginal(line: Int8Array, L: number, clue: number[], prior: Float64Array, out: Float64Array): number | false {
  work.units += 3;
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    wFScratch[i] = prior[i];
    wEScratch[i] = 1 - prior[i];
  }
  prefScratch[0] = 1;
  zcScratch[0] = 0;
  for (let i = 0; i < L; i++) {
    prefScratch[i + 1] = prefScratch[i] * (wFScratch[i] === 0 ? 1 : wFScratch[i]);
    zcScratch[i + 1] = zcScratch[i] + (wFScratch[i] === 0 ? 1 : 0);
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      rwTab[j * MAXL + s] = zcScratch[s + len] - zcScratch[s] > 0 ? 0 : prefScratch[s + len] / prefScratch[s];
    }
  }
  const W1 = L + 1;
  const W2 = L + 2;
  fwdC[0] = 1;
  for (let i = 1; i <= L; i++) fwdC[i] = fwdC[i - 1] * wEScratch[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwdC[base] = 0;
    for (let i = 1; i <= L; i++) {
      let c = fwdC[base + i - 1] * wEScratch[i - 1];
      const s = i - len;
      if (s >= 0) {
        const rw = rwTab[(j - 1) * MAXL + s];
        if (rw > 0) {
          if (j === 1) c += fwdC[s] * rw;
          else if (s >= 1) c += fwdC[prev + s - 1] * wEScratch[s - 1] * rw;
        }
      }
      fwdC[base + i] = c;
    }
  }
  const total = fwdC[k * W1 + L];
  if (!(total > 0)) return false;
  bwdC[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) bwdC[k * W2 + i] = bwdC[k * W2 + i + 1] * wEScratch[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwdC[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let c = bwdC[base + i + 1] * wEScratch[i];
      const e = i + len;
      if (e <= L) {
        const rw = rwTab[j * MAXL + i];
        if (rw > 0) {
          if (j === k - 1) c += rw * bwdC[k * W2 + e];
          else if (e < L) c += rw * wEScratch[e] * bwdC[next + e + 1];
        }
      }
      bwdC[base + i] = c;
    }
  }
  for (let i = 0; i <= L; i++) fillWays[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const rw = rwTab[j * MAXL + s];
      if (!(rw > 0)) continue;
      let leftC: number;
      if (j === 0) leftC = fwdC[s];
      else {
        if (s < 1) continue;
        leftC = fwdC[j * W1 + s - 1] * wEScratch[s - 1];
      }
      if (!(leftC > 0)) continue;
      const e = s + len;
      let rightC: number;
      if (j === k - 1) rightC = bwdC[k * W2 + e];
      else {
        if (e >= L) continue;
        rightC = wEScratch[e] * bwdC[(j + 1) * W2 + e + 1];
      }
      if (!(rightC > 0)) continue;
      const w = leftC * rw * rightC;
      fillWays[s] += w;
      fillWays[e] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillWays[c];
    out[c] = Math.min(1, Math.max(0, run / total));
  }
  return total;
}

// Enumerate placements of a line consistent with its current assignment, up to `limit`.
export function enumPlacements(line: Int8Array, L: number, clue: number[], limit: number): Int8Array[] {
  const k = clue.length;
  const res: Int8Array[] = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const suf = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suf[j] = suf[j + 1] + clue[j] + (j < k - 1 ? 1 : 0);
  const eP = new Int32Array(L + 1);
  const fP = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    eP[i + 1] = eP[i] + (line[i] === EMPTY ? 1 : 0);
    fP[i + 1] = fP[i] + (line[i] === FILLED ? 1 : 0);
  }
  const rec = (j: number, pos: number): void => {
    if (res.length >= limit) return;
    if (j === k) {
      if (fP[L] - fP[pos] === 0) res.push(cur.slice());
      return;
    }
    const len = clue[j];
    const latest = L - suf[j];
    for (let s = pos; s <= latest; s++) {
      if (fP[s] - fP[pos] > 0) break;
      if (eP[s + len] - eP[s] > 0) continue;
      const e = s + len;
      if (j < k - 1 && line[e] === FILLED) continue;
      for (let c = s; c < e; c++) cur[c] = FILLED;
      rec(j + 1, j < k - 1 ? e + 1 : e);
      for (let c = s; c < e; c++) cur[c] = EMPTY;
      if (res.length >= limit) return;
    }
  };
  rec(0, 0);
  return res;
}

const _line = new Int8Array(MAXL);
const _out = new Int8Array(MAXL);
const _rQ = new Uint8Array(MAXL);
const _cQ = new Uint8Array(MAXL);
const _rStack = new Int32Array(MAXL);
const _cStack = new Int32Array(MAXL);
export const propStats = { assigned: 0, chgR: new Int32Array(MAXL), chgC: new Int32Array(MAXL), chgRCount: 0, chgCCount: 0, contraIsRow: true, contraIdx: -1 };

// Propagate exact line solving to a fixed point, seeded from the given dirty lines
// (null = all lines). Mutates grid. Returns 'solved' | 'stuck' | 'contradiction'.
export function propagate(p: Puzzle, grid: Int8Array, seedRows: number[] | null, seedCols: number[] | null): string {
  const W = p.width;
  const H = p.height;
  _rQ.fill(0);
  _cQ.fill(0);
  let rTop = 0;
  let cTop = 0;
  let assigned = 0;
  propStats.chgRCount = 0;
  propStats.chgCCount = 0;
  const chgRSeen = new Uint8Array(MAXL);
  const chgCSeen = new Uint8Array(MAXL);
  const markR = (y: number): void => {
    if (!chgRSeen[y]) {
      chgRSeen[y] = 1;
      propStats.chgR[propStats.chgRCount++] = y;
    }
  };
  const markC = (x: number): void => {
    if (!chgCSeen[x]) {
      chgCSeen[x] = 1;
      propStats.chgC[propStats.chgCCount++] = x;
    }
  };
  const pushR = (y: number): void => {
    if (!_rQ[y]) {
      _rQ[y] = 1;
      _rStack[rTop++] = y;
    }
  };
  const pushC = (x: number): void => {
    if (!_cQ[x]) {
      _cQ[x] = 1;
      _cStack[cTop++] = x;
    }
  };
  if (seedRows === null || seedCols === null) {
    for (let y = 0; y < H; y++) pushR(y);
    for (let x = 0; x < W; x++) pushC(x);
  } else {
    for (const y of seedRows) pushR(y);
    for (const x of seedCols) pushC(x);
  }
  // A full line is checked directly against its clue in O(L) instead of by DP.
  const fullOk = (L: number, clue: number[]): boolean => {
    let j = 0;
    let run = 0;
    for (let i = 0; i < L; i++) {
      if (_line[i] === FILLED) run++;
      else if (run > 0) {
        if (j >= clue.length || clue[j] !== run) return false;
        j++;
        run = 0;
      }
    }
    if (run > 0) {
      if (j >= clue.length || clue[j] !== run) return false;
      j++;
    }
    return j === clue.length;
  };
  while (rTop > 0 || cTop > 0) {
    while (rTop > 0) {
      const y = _rStack[--rTop];
      _rQ[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        _line[x] = grid[y * W + x];
        if (_line[x] === UNKNOWN) unk++;
      }
      if (unk === 0) {
        if (!fullOk(W, p.rows[y])) {
          propStats.assigned = assigned;
          propStats.contraIsRow = true;
          propStats.contraIdx = y;
          return 'contradiction';
        }
        continue;
      }
      if (!solveLineB(_line, W, p.rows[y], _out)) {
        propStats.assigned = assigned;
        propStats.contraIsRow = true;
        propStats.contraIdx = y;
        return 'contradiction';
      }
      for (let x = 0; x < W; x++) {
        if (_out[x] !== _line[x]) {
          grid[y * W + x] = _out[x];
          assigned++;
          markR(y);
          markC(x);
          pushC(x);
        }
      }
    }
    while (cTop > 0) {
      const x = _cStack[--cTop];
      _cQ[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        _line[y] = grid[y * W + x];
        if (_line[y] === UNKNOWN) unk++;
      }
      if (unk === 0) {
        if (!fullOk(H, p.cols[x])) {
          propStats.assigned = assigned;
          propStats.contraIsRow = false;
          propStats.contraIdx = x;
          return 'contradiction';
        }
        continue;
      }
      if (!solveLineB(_line, H, p.cols[x], _out)) {
        propStats.assigned = assigned;
        propStats.contraIsRow = false;
        propStats.contraIdx = x;
        return 'contradiction';
      }
      for (let y = 0; y < H; y++) {
        if (_out[y] !== _line[y]) {
          grid[y * W + x] = _out[y];
          assigned++;
          markR(y);
          markC(x);
          pushR(y);
        }
      }
    }
  }
  propStats.assigned = assigned;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

export function countUnk(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

export function lineClueOf(cells: Int8Array): number[] {
  const o: number[] = [];
  let r = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) r++;
    else if (r > 0) {
      o.push(r);
      r = 0;
    }
  }
  if (r > 0) o.push(r);
  return o;
}

export function verify(p: Puzzle, grid: Int8Array): boolean {
  const W = p.width;
  const H = p.height;
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClueOf(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClueOf(col), p.cols[x])) return false;
  }
  return true;
}

// --- belief propagation ---
export type BpState = { lr: Float64Array; lc: Float64Array; comb: Float64Array };

export function makeBpState(p: Puzzle): BpState {
  const n = p.width * p.height;
  return { lr: new Float64Array(n), lc: new Float64Array(n), comb: new Float64Array(n) };
}

const logit = (q: number): number => {
  const c = Math.min(1 - 1e-12, Math.max(1e-12, q));
  return Math.log(c / (1 - c));
};
const sigmoid = (x: number): number => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)));
const clampP = (q: number): number => (q < 1e-6 ? 1e-6 : q > 1 - 1e-6 ? 1 - 1e-6 : q);

const _prior = new Float64Array(MAXL);
const _marg = new Float64Array(MAXL);
const _bpLine = new Int8Array(MAXL);

// Run BP sweeps (warm-started from state). Returns combined per-cell probabilities,
// or null if some line has zero total weight (cannot happen on a propagated grid).
export function bpRun(p: Puzzle, grid: Int8Array, state: BpState, sweeps: number, damp: number, tol: number): Float64Array | null {
  stats.bpCalls++;
  const W = p.width;
  const H = p.height;
  const lr = state.lr;
  const lc = state.lc;
  const comb = state.comb;
  for (let sweep = 0; sweep < sweeps; sweep++) {
    let maxChange = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        _bpLine[x] = grid[i];
        _prior[x] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : clampP(sigmoid(lc[i]));
      }
      if (weightedMarginal(_bpLine, W, p.rows[y], _prior, _marg) === false) return null;
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        const msg = logit(_marg[x]) - lc[i];
        const nv = (1 - damp) * lr[i] + damp * msg;
        const ch = Math.abs(nv - lr[i]);
        if (ch > maxChange) maxChange = ch;
        lr[i] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        _bpLine[y] = grid[i];
        _prior[y] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : clampP(sigmoid(lr[i]));
      }
      if (weightedMarginal(_bpLine, H, p.cols[x], _prior, _marg) === false) return null;
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        const msg = logit(_marg[y]) - lr[i];
        const nv = (1 - damp) * lc[i] + damp * msg;
        const ch = Math.abs(nv - lc[i]);
        if (ch > maxChange) maxChange = ch;
        lc[i] = nv;
      }
    }
    if (maxChange < tol) break;
  }
  for (let i = 0; i < W * H; i++) comb[i] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : sigmoid(lr[i] + lc[i]);
  return comb;
}

// BP with checkpoints: BP can over-iterate into a poor fixed point on hard puzzles,
// so snapshot the combined probabilities at increasing sweep counts and keep the
// snapshot whose threshold grid has the lowest min-flip cost (computed exactly).
const BP_VARIANTS: number[][] = [
  [3, 7, 12, 18],
  [3, 6, 10, 15],
  [2, 4, 6, 9],
];
const BP_VARIANT_TOLS = [5e-4, 1e-3, 1e-3];
export function bpRunBest(p: Puzzle, grid: Int8Array, state: BpState, full = true, variant = 0): Float64Array | null {
  const W = p.width;
  const H = p.height;
  const cells = W * H;
  const checkpoints = full ? [3, 7, 12, 18, 28, 42] : BP_VARIANTS[variant % BP_VARIANTS.length];
  const tol = full ? 1e-4 : BP_VARIANT_TOLS[variant % BP_VARIANT_TOLS.length];
  let done = 0;
  let bestProbs: Float64Array | null = null;
  let bestCost = Infinity;
  const threshold = new Int8Array(cells);
  const buf = new Int8Array(Math.max(W, H));
  const dtmp = new Int16Array(Math.max(W, H));
  for (const target of checkpoints) {
    const probs = bpRun(p, grid, state, target - done, 0.5, tol);
    done = target;
    if (!probs) return bestProbs;
    for (let i = 0; i < cells; i++) threshold[i] = grid[i] !== UNKNOWN ? grid[i] : probs[i] >= 0.5 ? FILLED : EMPTY;
    let cost = 0;
    const fbuf = new Uint8Array(Math.max(W, H));
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        buf[x] = threshold[y * W + x];
        fbuf[x] = grid[y * W + x] !== UNKNOWN ? 1 : 0;
      }
      cost += lineInfo(buf, W, p.rows[y], dtmp, fbuf);
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        buf[y] = threshold[y * W + x];
        fbuf[y] = grid[y * W + x] !== UNKNOWN ? 1 : 0;
      }
      cost += lineInfo(buf, H, p.cols[x], dtmp, fbuf);
    }
    if (cost < bestCost) {
      bestCost = cost;
      bestProbs = probs.slice();
    }
    if (bestCost === 0) break;
  }
  return bestProbs;
}

// --- local search on min-flip cost ---
const _F16 = new Int32Array((MAXK + 1) * (MAXL + 1));
const _B16 = new Int32Array((MAXK + 1) * (MAXL + 2));
const _fPref = new Int32Array(MAXL + 1);
const _ePref = new Int32Array(MAXL + 1);
const _costF = new Int16Array(MAXL);
const _makeE = new Int16Array(MAXL);
const _makeF = new Int16Array(MAXL);
const _makeFPref = new Int32Array(MAXL + 1);
const _infFPref = new Int32Array(MAXL + 1);
const _pcScratch = new Int32Array(MAXL);
const _dqScratch = new Int32Array(MAXL);

// Min number of cell flips making `cells` satisfy `clue`; deltaOut[c] = change in
// this line's cost if cell c is flipped. When `fixedLine` is given, placements must
// agree with fixed cells (flipping one is impossible, delta = INF): the cost is then
// the true repair cost under the propagation-forced cells. Returns the line cost.
export function lineInfo(cells: Int8Array, L: number, clue: number[], deltaOut: Int16Array, fixedLine: Uint8Array | null = null): number {
  work.units += 3;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  // makeEmpty[i]: cost of cell i being empty; makeFilled[i]: cost of cell i being filled.
  for (let i = 0; i < L; i++) {
    const f = cells[i] === FILLED ? 1 : 0;
    const fx = fixedLine && fixedLine[i] ? 1 : 0;
    _fPref[i + 1] = _fPref[i] + f;
    _ePref[i + 1] = _ePref[i] + (1 - f);
    _makeE[i] = f === 0 ? 0 : fx ? INF16 : 1;
    _makeF[i] = f === 1 ? 0 : fx ? INF16 : 1;
  }
  // Prefix sums of makeFilled for run costs (INF-aware via counts of INF cells).
  _makeFPref[0] = 0;
  _infFPref[0] = 0;
  for (let i = 0; i < L; i++) {
    _makeFPref[i + 1] = _makeFPref[i] + (_makeF[i] >= INF16 ? 0 : _makeF[i]);
    _infFPref[i + 1] = _infFPref[i] + (_makeF[i] >= INF16 ? 1 : 0);
  }
  const runCost = (a: number, b: number): number => (_infFPref[b] - _infFPref[a] > 0 ? INF16 : _makeFPref[b] - _makeFPref[a]);
  const addC = (a: number, b: number): number => (a >= INF16 || b >= INF16 ? INF16 : a + b);
  _F16[0] = 0;
  for (let i = 1; i <= L; i++) _F16[i] = addC(_F16[i - 1], _makeE[i - 1]);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    _F16[base] = INF16;
    for (let i = 1; i <= L; i++) {
      let best = addC(_F16[base + i - 1], _makeE[i - 1]);
      const s = i - len;
      if (s >= 0) {
        const left = j === 1 ? _F16[s] : s >= 1 ? addC(_F16[prev + s - 1], _makeE[s - 1]) : INF16;
        const cand = addC(left, runCost(s, i));
        if (cand < best) best = cand;
      }
      _F16[base + i] = best;
    }
  }
  _B16[k * W2 + L] = 0;
  for (let i = L - 1; i >= 0; i--) _B16[k * W2 + i] = addC(_B16[k * W2 + i + 1], _makeE[i]);
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    _B16[base + L] = INF16;
    for (let i = L - 1; i >= 0; i--) {
      let best = addC(_B16[base + i + 1], _makeE[i]);
      const e = i + len;
      if (e <= L) {
        const right = j === k - 1 ? _B16[k * W2 + e] : e < L ? addC(_makeE[e], _B16[next + e + 1]) : INF16;
        const cand = addC(runCost(i, e), right);
        if (cand < best) best = cand;
      }
      _B16[base + i] = best;
    }
  }
  const cost = _F16[k * W1 + L];
  for (let c = 0; c < L; c++) _costF[c] = INF16;
  // costF[c] = min placement cost over runs covering c: per run, sliding-window min.
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const nS = L - len + 1;
    for (let s = 0; s < nS; s++) {
      const e = s + len;
      const left = j === 0 ? _F16[s] : s >= 1 ? addC(_F16[j * W1 + s - 1], _makeE[s - 1]) : INF16;
      const right = j === k - 1 ? _B16[k * W2 + e] : e < L ? addC(_makeE[e], _B16[(j + 1) * W2 + e + 1]) : INF16;
      _pcScratch[s] = addC(addC(left, runCost(s, e)), right);
    }
    // deque of candidate starts with increasing pc
    let head = 0;
    let tail = 0;
    for (let c = 0; c < L; c++) {
      if (c < nS) {
        while (tail > head && _pcScratch[_dqScratch[tail - 1]] >= _pcScratch[c]) tail--;
        _dqScratch[tail++] = c;
      }
      while (tail > head && _dqScratch[head] < c - len + 1) head++;
      if (tail > head) {
        const v = _pcScratch[_dqScratch[head]];
        if (v < _costF[c]) _costF[c] = v;
      }
    }
  }
  for (let c = 0; c < L; c++) {
    if (fixedLine && fixedLine[c]) {
      deltaOut[c] = INF16;
      continue;
    }
    let costE = INF16;
    for (let j = 0; j <= k; j++) {
      const cand = addC(addC(_F16[j * W1 + c], _makeE[c]), _B16[j * W2 + c + 1]);
      if (cand < costE) costE = cand;
    }
    const forcedOpp = cells[c] === FILLED ? costE : _costF[c];
    // forcedOpp counts the flip of c itself; after flipping, the remaining cost is one less.
    deltaOut[c] = forcedOpp >= INF16 ? INF16 : forcedOpp - 1 - cost;
  }
  return cost;
}

export interface Rng {
  s: number;
}
export function makeRng(seed: number): Rng {
  return { s: seed >>> 0 };
}
export function rngNext(r: Rng): number {
  r.s = (r.s + 0x6d2b79f5) >>> 0;
  let t = r.s;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

export function hashPuzzle(p: Puzzle): number {
  let h = 2166136261;
  const mix = (v: number): void => {
    h ^= v;
    h = Math.imul(h, 16777619);
  };
  mix(p.width);
  mix(p.height);
  for (const c of p.rows) for (const v of c) mix(v + 1);
  for (const c of p.cols) for (const v of c) mix(v + 101);
  return h >>> 0;
}

export type LsResult = { solved: boolean; grid: Int8Array; bestCost: number; moves: number };

// Min-conflicts local search from a complete grid. Deterministic given `seed`.
// Stops at maxMoves moves or when work.units reaches workLimit.
export function localSearch(
  p: Puzzle,
  grid0: Int8Array,
  probs: Float64Array | null,
  seed: number,
  maxMoves: number,
  workLimit: number,
  fixed: Uint8Array | null = null,
): LsResult {
  stats.lsCalls++;
  const W = p.width;
  const H = p.height;
  const rand = makeRng(seed);
  const grid = grid0.slice();
  const rowCost = new Int32Array(H);
  const colCost = new Int32Array(W);
  const rowDelta: Int16Array[] = [];
  const colDelta: Int16Array[] = [];
  for (let y = 0; y < H; y++) rowDelta.push(new Int16Array(W));
  for (let x = 0; x < W; x++) colDelta.push(new Int16Array(H));
  const buf = new Int8Array(Math.max(W, H));
  const fbuf = new Uint8Array(Math.max(W, H));
  const computeRow = (y: number): void => {
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
    if (fixed) for (let x = 0; x < W; x++) fbuf[x] = fixed[y * W + x];
    rowCost[y] = lineInfo(buf, W, p.rows[y], rowDelta[y], fixed ? fbuf : null);
  };
  const computeCol = (x: number): void => {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    if (fixed) for (let y = 0; y < H; y++) fbuf[y] = fixed[y * W + x];
    colCost[x] = lineInfo(buf, H, p.cols[x], colDelta[x], fixed ? fbuf : null);
  };
  for (let y = 0; y < H; y++) computeRow(y);
  for (let x = 0; x < W; x++) computeCol(x);
  let totalCost = 0;
  for (let y = 0; y < H; y++) totalCost += rowCost[y];
  for (let x = 0; x < W; x++) totalCost += colCost[x];
  let bestCost = totalCost;
  const bestGrid = grid.slice();
  const tabu = new Int32Array(W * H).fill(-1000000);
  const tabuTenure = 15;
  const noise = 0.06;
  const restartEvery = 2500;
  let moves = 0;
  let sinceBest = 0;
  let restarts = 0;
  const badRows: number[] = [];
  const badCols: number[] = [];
  const refreshBad = (): void => {
    badRows.length = 0;
    badCols.length = 0;
    for (let y = 0; y < H; y++) if (rowCost[y] > 0) badRows.push(y);
    for (let x = 0; x < W; x++) if (colCost[x] > 0) badCols.push(x);
  };
  refreshBad();
  while (moves < maxMoves && work.units < workLimit) {
    if (totalCost === 0) return { solved: verify(p, grid), grid, bestCost: 0, moves };
    let flipCell = -1;
    const pickRandomInBadLine = (): number => {
      const nBad = badRows.length + badCols.length;
      for (let tries = 0; tries < 12; tries++) {
        const pick = (rngNext(rand) * nBad) | 0;
        const cell = pick < badRows.length ? badRows[pick] * W + ((rngNext(rand) * W) | 0) : ((rngNext(rand) * H) | 0) * W + badCols[pick - badRows.length];
        if (!fixed || !fixed[cell]) return cell;
      }
      return -1;
    };
    if (rngNext(rand) < noise) {
      flipCell = pickRandomInBadLine();
    } else if (rngNext(rand) < 0.85) {
      // Focused min-conflicts: best flip within one randomly chosen violated line.
      // Far cheaper per move than a global steepest scan when many lines are bad.
      let bestScore = Infinity;
      let tieCount = 0;
      const consider = (cell: number, delta: number): void => {
        if (fixed && fixed[cell]) return;
        let score = delta;
        if (probs) {
          const newFilled = grid[cell] !== FILLED;
          const agree = newFilled === (probs[cell] >= 0.5) ? Math.abs(2 * probs[cell] - 1) : -Math.abs(2 * probs[cell] - 1);
          score = delta - agree;
        }
        if (score < bestScore - 1e-9) {
          if (moves - tabu[cell] > tabuTenure || totalCost + delta < bestCost) {
            bestScore = score;
            flipCell = cell;
            tieCount = 1;
          }
        } else if (Math.abs(score - bestScore) <= 1e-9 && flipCell >= 0) {
          tieCount++;
          if (rngNext(rand) < 1 / tieCount && (moves - tabu[cell] > tabuTenure || totalCost + delta < bestCost)) flipCell = cell;
        }
      };
      const nBad = badRows.length + badCols.length;
      const pick = (rngNext(rand) * nBad) | 0;
      if (pick < badRows.length) {
        const y = badRows[pick];
        const rd = rowDelta[y];
        for (let x = 0; x < W; x++) consider(y * W + x, rd[x] + colDelta[x][y]);
      } else {
        const x = badCols[pick - badRows.length];
        const cd = colDelta[x];
        for (let y = 0; y < H; y++) consider(y * W + x, rowDelta[y][x] + cd[y]);
      }
      if (flipCell < 0) flipCell = pickRandomInBadLine();
    } else {
      // Steepest flip by cost delta, biased toward BP agreement so the search does
      // not settle into cost-local minima that contradict the global marginals.
      let bestScore = Infinity;
      let tieCount = 0;
      const consider = (cell: number, delta: number): void => {
        if (fixed && fixed[cell]) return;
        let score = delta;
        if (probs) {
          const newFilled = grid[cell] !== FILLED;
          const agree = newFilled === (probs[cell] >= 0.5) ? Math.abs(2 * probs[cell] - 1) : -Math.abs(2 * probs[cell] - 1);
          score = delta - agree;
        }
        if (score < bestScore - 1e-9) {
          if (moves - tabu[cell] > tabuTenure || totalCost + delta < bestCost) {
            bestScore = score;
            flipCell = cell;
            tieCount = 1;
          }
        } else if (Math.abs(score - bestScore) <= 1e-9 && flipCell >= 0) {
          tieCount++;
          if (rngNext(rand) < 1 / tieCount && (moves - tabu[cell] > tabuTenure || totalCost + delta < bestCost)) flipCell = cell;
        }
      };
      for (const y of badRows) {
        const rd = rowDelta[y];
        for (let x = 0; x < W; x++) consider(y * W + x, rd[x] + colDelta[x][y]);
      }
      for (const x of badCols) {
        const cd = colDelta[x];
        for (let y = 0; y < H; y++) {
          if (rowCost[y] > 0) continue;
          consider(y * W + x, rowDelta[y][x] + cd[y]);
        }
      }
      if (flipCell < 0) flipCell = pickRandomInBadLine();
    }
    if (flipCell < 0) break;
    const y = (flipCell / W) | 0;
    const x = flipCell % W;
    totalCost -= rowCost[y] + colCost[x];
    grid[flipCell] = grid[flipCell] === FILLED ? EMPTY : FILLED;
    computeRow(y);
    computeCol(x);
    totalCost += rowCost[y] + colCost[x];
    tabu[flipCell] = moves;
    moves++;
    stats.lsMoves++;
    sinceBest++;
    if (totalCost < bestCost) {
      bestCost = totalCost;
      bestGrid.set(grid);
      sinceBest = 0;
      if (bestCost === 0) return { solved: verify(p, grid), grid, bestCost, moves };
    }
    refreshBad();
    if (sinceBest >= restartEvery && totalCost > 0) {
      restarts++;
      sinceBest = 0;
      grid.set(restarts % 4 === 0 ? grid0 : bestGrid);
      const m = 4 + ((rngNext(rand) * 20) | 0);
      const pool: number[] = [];
      for (const yy of badRows) for (let xx = 0; xx < W; xx++) pool.push(yy * W + xx);
      for (const xx of badCols) for (let yy = 0; yy < H; yy++) pool.push(yy * W + xx);
      for (let t = 0; t < m; t++) {
        const c = pool.length > 0 && rngNext(rand) < 0.8 ? pool[(rngNext(rand) * pool.length) | 0] : (rngNext(rand) * grid.length) | 0;
        if (fixed && fixed[c]) continue;
        grid[c] = grid[c] === FILLED ? EMPTY : FILLED;
      }
      for (let yy = 0; yy < H; yy++) computeRow(yy);
      for (let xx = 0; xx < W; xx++) computeCol(xx);
      totalCost = 0;
      for (let yy = 0; yy < H; yy++) totalCost += rowCost[yy];
      for (let xx = 0; xx < W; xx++) totalCost += colCost[xx];
      refreshBad();
      tabu.fill(-1000000);
      if (totalCost < bestCost) {
        bestCost = totalCost;
        bestGrid.set(grid);
      }
    }
  }
  return { solved: bestCost === 0 && verify(p, bestGrid), grid: bestGrid, bestCost, moves };
}


// Exact search in flip space around a near-solution grid: branch on flips in a
// violated line (single flips that reduce cost first, then line-improving flips,
// then cost-reducing pairs), with a transposition table. Deterministic.
export type FlipResult = { solved: boolean; grid: Int8Array | null; nodes: number };

type FlipNode = {
  grid: Int8Array;
  rowCost: Int32Array;
  colCost: Int32Array;
  rowDelta: Int16Array[];
  colDelta: Int16Array[];
  cost: number;
  depth: number;
};

export function flipSearch(
  p: Puzzle,
  grid0: Int8Array,
  probs: Float64Array | null,
  fixed: Uint8Array | null,
  workLimit: number,
  maxDepth = 80,
): FlipResult {
  const W = p.width;
  const H = p.height;
  const buf = new Int8Array(Math.max(W, H));
  const fbuf = new Uint8Array(Math.max(W, H));
  const fixedRow = (y: number): Uint8Array | null => {
    if (!fixed) return null;
    for (let x = 0; x < W; x++) fbuf[x] = fixed[y * W + x];
    return fbuf;
  };
  const fixedCol = (x: number): Uint8Array | null => {
    if (!fixed) return null;
    for (let y = 0; y < H; y++) fbuf[y] = fixed[y * W + x];
    return fbuf;
  };
  const mkNode = (grid: Int8Array, depth: number): FlipNode => {
    const rowCost = new Int32Array(H);
    const colCost = new Int32Array(W);
    const rowDelta: Int16Array[] = [];
    const colDelta: Int16Array[] = [];
    let cost = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
      const d = new Int16Array(W);
      rowCost[y] = lineInfo(buf, W, p.rows[y], d, fixedRow(y));
      rowDelta.push(d);
      cost += rowCost[y];
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
      const d = new Int16Array(H);
      colCost[x] = lineInfo(buf, H, p.cols[x], d, fixedCol(x));
      colDelta.push(d);
      cost += colCost[x];
    }
    return { grid, rowCost, colCost, rowDelta, colDelta, cost, depth };
  };
  const hashGrid = (g: Int8Array): number => {
    let h = 2166136261;
    for (let i = 0; i < g.length; i++) {
      h ^= g[i];
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  };
  const applyFlip = (node: FlipNode, cell: number): FlipNode => {
    const y = (cell / W) | 0;
    const x = cell % W;
    const grid = node.grid.slice();
    grid[cell] = grid[cell] === FILLED ? EMPTY : FILLED;
    const rowCost = node.rowCost.slice();
    const colCost = node.colCost.slice();
    const rowDelta = node.rowDelta.slice();
    const colDelta = node.colDelta.slice();
    let cost = node.cost - rowCost[y] - colCost[x];
    for (let xx = 0; xx < W; xx++) buf[xx] = grid[y * W + xx];
    const rd = new Int16Array(W);
    rowCost[y] = lineInfo(buf, W, p.rows[y], rd, fixedRow(y));
    rowDelta[y] = rd;
    for (let yy = 0; yy < H; yy++) buf[yy] = grid[yy * W + x];
    const cd = new Int16Array(H);
    colCost[x] = lineInfo(buf, H, p.cols[x], cd, fixedCol(x));
    colDelta[x] = cd;
    cost += rowCost[y] + colCost[x];
    return { grid, rowCost, colCost, rowDelta, colDelta, cost, depth: node.depth + 1 };
  };
  const root = mkNode(grid0.slice(), 0);
  if (root.cost === 0) return { solved: verify(p, root.grid), grid: root.grid, nodes: 0 };
  // Best-first frontier keyed by (cost, depth, insertion order).
  const heap: { node: FlipNode; seq: number }[] = [];
  let seq = 0;
  const less = (a: { node: FlipNode; seq: number }, b: { node: FlipNode; seq: number }): boolean =>
    a.node.cost < b.node.cost || (a.node.cost === b.node.cost && (a.node.depth < b.node.depth || (a.node.depth === b.node.depth && a.seq < b.seq)));
  const push = (node: FlipNode): void => {
    heap.push({ node, seq: seq++ });
    let i = heap.length - 1;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (!less(heap[i], heap[parent])) break;
      const tmp = heap[i];
      heap[i] = heap[parent];
      heap[parent] = tmp;
      i = parent;
    }
  };
  const pop = (): FlipNode => {
    const top = heap[0].node;
    const last = heap.pop() as { node: FlipNode; seq: number };
    if (heap.length > 0) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < heap.length && less(heap[l], heap[m])) m = l;
        if (r < heap.length && less(heap[r], heap[m])) m = r;
        if (m === i) break;
        const tmp = heap[i];
        heap[i] = heap[m];
        heap[m] = tmp;
        i = m;
      }
    }
    return top;
  };
  const seen = new Map<number, number>();
  seen.set(hashGrid(root.grid), 0);
  push(root);
  let nodes = 0;
  const totalDelta = (node: FlipNode, cell: number): number => {
    const y = (cell / W) | 0;
    const x = cell % W;
    return node.rowDelta[y][x] + node.colDelta[x][y];
  };
  const agreeOf = (node: FlipNode, cell: number): number => {
    if (!probs) return 0;
    const newFilled = node.grid[cell] !== FILLED;
    return newFilled === (probs[cell] >= 0.5) ? Math.abs(2 * probs[cell] - 1) : -Math.abs(2 * probs[cell] - 1);
  };
  while (heap.length > 0) {
    const node = pop();
    nodes++;
    if (work.units >= workLimit) return { solved: false, grid: null, nodes };
    if (node.cost === 0) return { solved: verify(p, node.grid), grid: node.grid, nodes };
    if (node.depth >= maxDepth) continue;
    // Candidate flips: cells in violated lines with delta <= 1, plus cells where
    // BP strongly disagrees with the grid (locally consistent but wrong regions).
    const candMap = new Map<number, number>();
    const addCand = (cell: number, maxDelta: number): void => {
      if (fixed && fixed[cell]) return;
      if (candMap.has(cell)) return;
      const d = totalDelta(node, cell);
      if (d <= maxDelta) candMap.set(cell, d);
    };
    for (let y = 0; y < H; y++) if (node.rowCost[y] > 0) for (let x = 0; x < W; x++) addCand(y * W + x, 1);
    for (let x = 0; x < W; x++) if (node.colCost[x] > 0) for (let y = 0; y < H; y++) addCand(y * W + x, 1);
    if (probs) {
      for (let i = 0; i < node.grid.length; i++) {
        if ((node.grid[i] === FILLED && probs[i] < 0.35) || (node.grid[i] === EMPTY && probs[i] > 0.65)) addCand(i, 2);
      }
    }
    const cands = [...candMap.entries()].map(([cell, delta]) => ({ cell, delta }));
    cands.sort((a, b) => a.delta - agreeOf(node, a.cell) - (b.delta - agreeOf(node, b.cell)) || a.cell - b.cell);
    const limit = Math.min(cands.length, 80);
    for (let i = 0; i < limit; i++) {
      const child = applyFlip(node, cands[i].cell);
      const h = hashGrid(child.grid);
      const prev = seen.get(h);
      if (prev !== undefined && prev <= child.depth) continue;
      seen.set(h, child.depth);
      push(child);
    }
  }
  return { solved: false, grid: null, nodes };
}

// --- exact DFS with probing ---
export type DfsResult = { solved: boolean; grid: Int8Array | null; nodes: number; exhausted: boolean };

type DfsNode = { grid: Int8Array; sr: number[] | null; sc: number[] | null; rowCnt: Float64Array; colCnt: Float64Array; dirtyR: Uint8Array; dirtyC: Uint8Array };

export function dfsExact(
  p: Puzzle,
  grid0: Int8Array,
  probs: Float64Array,
  nodeBudget: number,
  probeCells: number,
  workLimit: number,
  useLineBranch: boolean,
  valueGrid: Int8Array | null = null,
  branchMode: string = 'failfirst',
): DfsResult {
  stats.dfsCalls++;
  const W = p.width;
  const H = p.height;
  let totalNodes = 0;
  const lineBuf = new Int8Array(Math.max(W, H));
  const probBuf = new Float64Array(Math.max(W, H));
  const trial = (grid: Int8Array, cell: number, v: number): { status: string; grid: Int8Array; assigned: number } => {
    const g = grid.slice();
    g[cell] = v;
    const st = propagate(p, g, [(cell / W) | 0], [cell % W]);
    return { status: st, grid: g, assigned: propStats.assigned };
  };
  // Restarts: node caps split the budget; later restarts jitter candidate order.
  const caps = [Math.floor(nodeBudget / 4), Math.floor(nodeBudget / 4), nodeBudget];
  for (let restart = 0; restart < caps.length; restart++) {
    const nodeCap = caps[restart];
    const rand = makeRng(hashPuzzle(p) + restart * 131071);
    const jitter = restart === 0 ? 0 : 0.05;
    let nodes = 0;
    const root: DfsNode = {
      grid: grid0.slice(),
      sr: null,
      sc: null,
      rowCnt: new Float64Array(H).fill(-1),
      colCnt: new Float64Array(W).fill(-1),
      dirtyR: new Uint8Array(H).fill(1),
      dirtyC: new Uint8Array(W).fill(1),
    };
    const stack: DfsNode[] = [root];
    let cutOff = false;
    while (stack.length > 0) {
      const node = stack.pop() as DfsNode;
      stats.dfsNodes++;
      totalNodes++;
      if (++nodes > nodeCap || totalNodes > nodeBudget || work.units >= workLimit) {
        cutOff = true;
        break;
      }
      let st = propagate(p, node.grid, node.sr, node.sc);
      if (st === 'solved') return { solved: verify(p, node.grid), grid: node.grid, nodes: totalNodes, exhausted: true };
      if (st === 'contradiction') continue;
      for (let t = 0; t < propStats.chgRCount; t++) node.dirtyR[propStats.chgR[t]] = 1;
      for (let t = 0; t < propStats.chgCCount; t++) node.dirtyC[propStats.chgC[t]] = 1;
      // Refresh cached placement counts for changed lines.
      const refreshCounts = (): void => {
        for (let y = 0; y < H; y++) {
          if (!node.dirtyR[y]) continue;
          node.dirtyR[y] = 0;
          let unk = 0;
          for (let x = 0; x < W; x++) {
            lineBuf[x] = node.grid[y * W + x];
            if (lineBuf[x] === UNKNOWN) unk++;
          }
          if (unk === 0) node.rowCnt[y] = 1;
          else {
            const t = solveLineC(lineBuf, W, p.rows[y], probBuf);
            node.rowCnt[y] = t === false ? 0 : t;
          }
        }
        for (let x = 0; x < W; x++) {
          if (!node.dirtyC[x]) continue;
          node.dirtyC[x] = 0;
          let unk = 0;
          for (let y = 0; y < H; y++) {
            lineBuf[y] = node.grid[y * W + x];
            if (lineBuf[y] === UNKNOWN) unk++;
          }
          if (unk === 0) node.colCnt[x] = 1;
          else {
            const t = solveLineC(lineBuf, H, p.cols[x], probBuf);
            node.colCnt[x] = t === false ? 0 : t;
          }
        }
      };
      refreshCounts();
      const minCountLine = (): { isRow: boolean; idx: number; cnt: number } => {
        let best = Infinity;
        let isRow = true;
        let idx = -1;
        for (let y = 0; y < H; y++) if (node.rowCnt[y] > 1 && node.rowCnt[y] < best) { best = node.rowCnt[y]; isRow = true; idx = y; }
        for (let x = 0; x < W; x++) if (node.colCnt[x] > 1 && node.colCnt[x] < best) { best = node.colCnt[x]; isRow = false; idx = x; }
        return { isRow, idx, cnt: best };
      };
      let branchCell = -1;
      let branchP = 0.5;
      let dead = false;
      // Probing rounds: fix cells one value of which contradicts; apply common consequences.
      for (let iter = 0; iter < 3; iter++) {
        if (work.units >= workLimit) break;
        // Candidates: cells of the three most constrained lines, then most-uncertain cells.
        const lineOrder: { isRow: boolean; idx: number; cnt: number }[] = [];
        for (let y = 0; y < H; y++) if (node.rowCnt[y] > 1) lineOrder.push({ isRow: true, idx: y, cnt: node.rowCnt[y] });
        for (let x = 0; x < W; x++) if (node.colCnt[x] > 1) lineOrder.push({ isRow: false, idx: x, cnt: node.colCnt[x] });
        lineOrder.sort((a, b) => a.cnt - b.cnt || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
        const candSet = new Set<number>();
        const cand: number[] = [];
        const addCand = (cell: number): void => {
          if (node.grid[cell] === UNKNOWN && !candSet.has(cell)) {
            candSet.add(cell);
            cand.push(cell);
          }
        };
        for (let li = 0; li < Math.min(3, lineOrder.length); li++) {
          const { isRow, idx } = lineOrder[li];
          if (isRow) for (let x = 0; x < W; x++) addCand(idx * W + x);
          else for (let y = 0; y < H; y++) addCand(y * W + idx);
        }
        const uncertain: number[] = [];
        for (let i = 0; i < node.grid.length; i++) if (node.grid[i] === UNKNOWN) uncertain.push(i);
        uncertain.sort((a, b) => Math.abs(probs[a] - 0.5) - Math.abs(probs[b] - 0.5) || a - b);
        for (let t = 0; t < Math.min(8, uncertain.length); t++) addCand(uncertain[t]);
        cand.sort((a, b) => Math.abs(probs[a] - 0.5) + (jitter ? rngNext(rand) * jitter : 0) - (Math.abs(probs[b] - 0.5) + (jitter ? rngNext(rand) * jitter : 0)) || a - b);
        let progressed = false;
        const common = new Int8Array(node.grid.length);
        let commonCount = 0;
        let bestGain = -1;
        branchCell = -1;
        const P = Math.min(probeCells, cand.length);
        for (let t = 0; t < P; t++) {
          const cell = cand[t];
          if (node.grid[cell] !== UNKNOWN) continue;
          const a = trial(node.grid, cell, FILLED);
          if (a.status === 'solved') {
            node.grid.set(a.grid);
            st = 'solved';
            progressed = true;
            break;
          }
          const b = trial(node.grid, cell, EMPTY);
          if (b.status === 'solved' && a.status === 'contradiction') {
            node.grid.set(b.grid);
            st = 'solved';
            progressed = true;
            break;
          }
          if (a.status === 'contradiction' && b.status === 'contradiction') {
            dead = true;
            break;
          }
          if (a.status === 'contradiction') {
            node.grid.set(b.grid);
            progressed = true;
            break;
          }
          if (b.status === 'contradiction') {
            node.grid.set(a.grid);
            progressed = true;
            break;
          }
          for (let i = 0; i < node.grid.length; i++) {
            if (node.grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i] && common[i] === 0) {
              common[i] = a.grid[i];
              commonCount++;
            }
          }
          const gain = Math.min(a.assigned, b.assigned);
          if (gain > bestGain) {
            bestGain = gain;
            branchCell = cell;
            branchP = probs[cell];
          }
        }
        if (st === 'solved' || dead) break;
        if (progressed) {
          node.dirtyR.fill(1);
          node.dirtyC.fill(1);
          refreshCounts();
          continue;
        }
        if (commonCount > 0) {
          const sr: number[] = [];
          const sc: number[] = [];
          const srSeen = new Uint8Array(H);
          const scSeen = new Uint8Array(W);
          for (let i = 0; i < node.grid.length; i++) {
            if (common[i] !== 0) {
              node.grid[i] = common[i];
              const y = (i / W) | 0;
              const x = i % W;
              if (!srSeen[y]) { srSeen[y] = 1; sr.push(y); }
              if (!scSeen[x]) { scSeen[x] = 1; sc.push(x); }
            }
          }
          st = propagate(p, node.grid, sr, sc);
          if (st === 'solved' || st === 'contradiction') {
            if (st === 'contradiction') dead = true;
            break;
          }
          for (let t = 0; t < propStats.chgRCount; t++) node.dirtyR[propStats.chgR[t]] = 1;
          for (let t = 0; t < propStats.chgCCount; t++) node.dirtyC[propStats.chgC[t]] = 1;
          for (const y of sr) node.dirtyR[y] = 1;
          for (const x of sc) node.dirtyC[x] = 1;
          refreshCounts();
          continue;
        }
        break;
      }
      if (st === 'solved') return { solved: verify(p, node.grid), grid: node.grid, nodes: totalNodes, exhausted: true };
      if (dead) continue;
      const mkChild = (g: Int8Array, sr: number[], sc: number[]): DfsNode => {
        const dirtyR = node.dirtyR.slice();
        const dirtyC = node.dirtyC.slice();
        for (const y of sr) dirtyR[y] = 1;
        for (const x of sc) dirtyC[x] = 1;
        return { grid: g, sr, sc, rowCnt: node.rowCnt.slice(), colCnt: node.colCnt.slice(), dirtyR, dirtyC };
      };
      // Line-placement branching when some line has few placements left.
      if (useLineBranch) {
        const mc = minCountLine();
        if (mc.idx >= 0 && mc.cnt <= 64) {
          const L = mc.isRow ? W : H;
          const line = new Int8Array(L);
          if (mc.isRow) for (let x = 0; x < W; x++) line[x] = node.grid[mc.idx * W + x];
          else for (let y = 0; y < H; y++) line[y] = node.grid[y * W + mc.idx];
          const clue = mc.isRow ? p.rows[mc.idx] : p.cols[mc.idx];
          const placements = enumPlacements(line, L, clue, 64);
          if (placements.length > 1) {
            const scored = placements.map((pl) => {
              let s = 0;
              for (let t = 0; t < L; t++) {
                const cell = mc.isRow ? mc.idx * W + t : t * W + mc.idx;
                const q = Math.min(0.999999, Math.max(0.000001, probs[cell]));
                s += pl[t] === FILLED ? Math.log(q) : Math.log(1 - q);
                if (valueGrid && pl[t] === valueGrid[cell]) s += 0.7;
              }
              return { s, pl };
            });
            scored.sort((a, b) => b.s - a.s);
            for (let i = scored.length - 1; i >= 0; i--) {
              const pl = scored[i].pl;
              const g = node.grid.slice();
              const srSeen = new Uint8Array(H);
              const scSeen = new Uint8Array(W);
              const sr: number[] = [];
              const sc: number[] = [];
              for (let t = 0; t < L; t++) {
                const cell = mc.isRow ? mc.idx * W + t : t * W + mc.idx;
                if (g[cell] !== pl[t]) {
                  g[cell] = pl[t];
                  const y = (cell / W) | 0;
                  const x = cell % W;
                  if (!srSeen[y]) { srSeen[y] = 1; sr.push(y); }
                  if (!scSeen[x]) { scSeen[x] = 1; sc.push(x); }
                }
              }
              if (mc.isRow && !srSeen[mc.idx]) sr.push(mc.idx);
              if (!mc.isRow && !scSeen[mc.idx]) sc.push(mc.idx);
              stack.push(mkChild(g, sr, sc));
            }
            continue;
          }
        }
      }
      if (branchMode === 'certain' || branchMode === 'hybrid') {
        let bestCert = -1;
        let cCell = -1;
        let cP = 0.5;
        for (let i = 0; i < node.grid.length; i++) {
          if (node.grid[i] === UNKNOWN) {
            const c = Math.abs(probs[i] - 0.5);
            if (c > bestCert) { bestCert = c; cCell = i; cP = probs[i]; }
          }
        }
        if (cCell >= 0 && (branchMode === 'certain' || bestCert > 0.4)) {
          branchCell = cCell;
          branchP = cP;
        }
      }
      if (branchCell < 0) {
        const mc = minCountLine();
        if (mc.idx >= 0) {
          let bestD = Infinity;
          if (mc.isRow) {
            for (let x = 0; x < W; x++) {
              const cell = mc.idx * W + x;
              if (node.grid[cell] === UNKNOWN) {
                const d = Math.abs(probs[cell] - 0.5);
                if (d < bestD) { bestD = d; branchCell = cell; branchP = probs[cell]; }
              }
            }
          } else {
            for (let y = 0; y < H; y++) {
              const cell = y * W + mc.idx;
              if (node.grid[cell] === UNKNOWN) {
                const d = Math.abs(probs[cell] - 0.5);
                if (d < bestD) { bestD = d; branchCell = cell; branchP = probs[cell]; }
              }
            }
          }
        }
        if (branchCell < 0) {
          let best = Infinity;
          for (let i = 0; i < node.grid.length; i++) {
            if (node.grid[i] === UNKNOWN) {
              const d = Math.abs(probs[i] - 0.5);
              if (d < best) { best = d; branchCell = i; branchP = probs[i]; }
            }
          }
        }
        if (branchCell < 0) continue;
      }
      const y = (branchCell / W) | 0;
      const x = branchCell % W;
      const first = valueGrid ? valueGrid[branchCell] : branchP >= 0.5 ? FILLED : EMPTY;
      const second = first === FILLED ? EMPTY : FILLED;
      for (const v of [second, first]) {
        const g = node.grid.slice();
        g[branchCell] = v;
        stack.push(mkChild(g, [y], [x]));
      }
    }
    if (!cutOff) return { solved: false, grid: null, nodes: totalNodes, exhausted: true };
    if (work.units >= workLimit || totalNodes > nodeBudget) break;
  }
  return { solved: false, grid: null, nodes: totalNodes, exhausted: false };
}


// Complete BP decimation: branch on unknown cells in decreasing BP-certainty order,
// refreshing BP (fresh messages, warm-started within the search) whenever the certainty
// queue empties. Both values are branched, so the search is complete. The search state
// is resumable: runDecimation continues exactly where a previous call was cut off.
export interface DecNode {
  grid: Int8Array;
  sr: number[] | null;
  sc: number[] | null;
  lr: Float64Array;
  lc: Float64Array;
  queue: number[] | null;
  qi: number;
  probs: Float64Array | null;
}
export interface DecState {
  stack: DecNode[];
  restart: number;
  nodesInRestart: number;
  restartWorkStart: number;
  rng: Rng;
  totalNodes: number;
  done: boolean;
  grid0: Int8Array;
}
const DEC_CAPS = [8000, 20000, 1000000000]; // node caps per restart
const DEC_JITTERS = [0, 0.08, 0.15];
export function makeDecimation(p: Puzzle, grid0: Int8Array): DecState {
  const cells = p.width * p.height;
  return {
    stack: [{ grid: grid0.slice(), sr: null, sc: null, lr: new Float64Array(cells), lc: new Float64Array(cells), queue: null, qi: 0, probs: null }],
    restart: 0,
    nodesInRestart: 0,
    restartWorkStart: work.units,
    rng: makeRng(hashPuzzle(p)),
    totalNodes: 0,
    done: false,
    grid0: grid0.slice(),
  };
}
export function runDecimation(p: Puzzle, st: DecState, workLimit: number): DfsResult {
  stats.dfsCalls++;
  const W = p.width;
  const cells = W * p.height;
  const queueCap = 150;
  while (!st.done) {
    const jitter = DEC_JITTERS[st.restart];
    while (st.stack.length > 0) {
      const node = st.stack.pop() as DecNode;
      stats.dfsNodes++;
      st.totalNodes++;
      if (++st.nodesInRestart > DEC_CAPS[st.restart]) {
        // Restart cap hit: abandon this ordering, move to the next jittered restart.
        st.restart++;
        if (st.restart >= DEC_CAPS.length) {
          st.done = true;
          return { solved: false, grid: null, nodes: st.totalNodes, exhausted: false };
        }
        st.nodesInRestart = 0;
        st.restartWorkStart = work.units;
        st.rng = makeRng(hashPuzzle(p) + st.restart * 977);
        st.stack = [{ grid: st.grid0.slice(), sr: null, sc: null, lr: new Float64Array(cells), lc: new Float64Array(cells), queue: null, qi: 0, probs: null }];
        break;
      }
      if (work.units >= workLimit) {
        st.stack.push(node);
        return { solved: false, grid: null, nodes: st.totalNodes, exhausted: false };
      }
      const pst = propagate(p, node.grid, node.sr, node.sc);
      if (pst === 'solved') {
        st.done = true;
        return { solved: verify(p, node.grid), grid: node.grid, nodes: st.totalNodes, exhausted: true };
      }
      if (pst === 'contradiction') continue;
      let queue = node.queue;
      let qi = node.qi;
      let probs = node.probs;
      if (queue) while (qi < queue.length && node.grid[queue[qi]] !== UNKNOWN) qi++;
      if (!queue || qi >= queue.length) {
        const state: BpState = { lr: node.lr, lc: node.lc, comb: new Float64Array(cells) };
        probs = bpRunBest(p, node.grid, state, false, st.restart);
        if (!probs) continue;
        queue = [];
        for (let i = 0; i < cells; i++) if (node.grid[i] === UNKNOWN) queue.push(i);
        const pr = probs;
        const rng = st.rng;
        queue.sort((a, b) => Math.abs(pr[b] - 0.5) + (jitter ? rngNext(rng) * jitter : 0) - (Math.abs(pr[a] - 0.5) + (jitter ? rngNext(rng) * jitter : 0)) || a - b);
        queue = queue.slice(0, queueCap);
        qi = 0;
        node.lr = state.lr;
        node.lc = state.lc;
      }
      if (!probs || qi >= queue.length) continue;
      const cell = queue[qi];
      const bpVal = probs[cell] >= 0.5 ? FILLED : EMPTY;
      const opp = bpVal === FILLED ? EMPTY : FILLED;
      for (const v of [opp, bpVal]) {
        const g = node.grid.slice();
        g[cell] = v;
        st.stack.push({ grid: g, sr: [(cell / W) | 0], sc: [cell % W], lr: node.lr.slice(), lc: node.lc.slice(), queue, qi: qi + 1, probs });
      }
    }
    if (st.stack.length > 0) {
      if (work.units >= workLimit) return { solved: false, grid: null, nodes: st.totalNodes, exhausted: false };
      continue;
    }
    // Stack exhausted without hitting the restart cap: complete search found
    // no solution under this ordering (should not happen for solvable puzzles).
    st.done = true;
    return { solved: false, grid: null, nodes: st.totalNodes, exhausted: true };
  }
  return { solved: false, grid: null, nodes: st.totalNodes, exhausted: true };
}
export function dfsDecimate(p: Puzzle, grid0: Int8Array, _bpState0: BpState, workLimit: number): DfsResult {
  void _bpState0;
  return runDecimation(p, makeDecimation(p, grid0), workLimit);
}

// Independent row/column marginals combined (cheap probs when BP is not run).
export function combinedMarginals(p: Puzzle, grid: Int8Array): Float64Array | null {
  const W = p.width;
  const H = p.height;
  const pr = new Float64Array(W * H);
  const pc = new Float64Array(W * H);
  const out = new Float64Array(W * H);
  const line = new Int8Array(Math.max(W, H));
  const prob = new Float64Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (solveLineC(line, W, p.rows[y], prob) === false) return null;
    for (let x = 0; x < W; x++) pr[y * W + x] = prob[x];
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (solveLineC(line, H, p.cols[x], prob) === false) return null;
    for (let y = 0; y < H; y++) pc[y * W + x] = prob[y];
  }
  for (let i = 0; i < W * H; i++) {
    if (grid[i] === FILLED) out[i] = 1;
    else if (grid[i] === EMPTY) out[i] = 0;
    else {
      const a = pr[i];
      const b = pc[i];
      const x = a * b;
      const y = (1 - a) * (1 - b);
      out[i] = x / (x + y + 1e-300);
    }
  }
  return out;
}

export type ResumeState = {
  probs: Float64Array;
  best: Int8Array;
  bestCost: number;
  threshold: Int8Array;
  bpState: BpState;
  grid: Int8Array;
};
export type SolveResult = { solved: boolean; grid: Int8Array; resume: ResumeState | null };

// Full per-puzzle pipeline. `budget` is in work units for this puzzle. With a resume
// state from an earlier call, BP and the first local search are skipped and the
// LNS/refresh rounds continue from the earlier best grid.
export function solvePuzzle(p: Puzzle, budget: number, resume: ResumeState | null = null): SolveResult {
  const W = p.width;
  const H = p.height;
  const cells = W * H;
  const startWork = work.units;
  const limit = startWork + budget;
  const seed = hashPuzzle(p);
  const buf = new Int8Array(Math.max(W, H));
  const dtmp = new Int16Array(Math.max(W, H));
  const fbuf2 = new Uint8Array(Math.max(W, H));
  let grid: Int8Array;
  let bpState: BpState;
  let best: Int8Array;
  let bestCost: number;
  let curProbs: Float64Array;
  let curThreshold: Int8Array;
  let fixedMask: Uint8Array;
  let decState: DecState | null = null;
  const makeResume = (): ResumeState => ({ probs: curProbs, best, bestCost, threshold: curThreshold, bpState, grid, dec: decState });

  // LNS exact repair around a candidate grid, with per-layer work caps summing
  // to roughly `cap` units. Returns a solution grid or null.
  const lnsAttempt = (cand: Int8Array, probs: Float64Array, cap: number): Int8Array | null => {
    const badRow = new Uint8Array(H);
    const badCol = new Uint8Array(W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        buf[x] = cand[y * W + x];
        fbuf2[x] = fixedMask[y * W + x];
      }
      if (lineInfo(buf, W, p.rows[y], dtmp, fbuf2) > 0) badRow[y] = 1;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        buf[y] = cand[y * W + x];
        fbuf2[y] = fixedMask[y * W + x];
      }
      if (lineInfo(buf, H, p.cols[x], dtmp, fbuf2) > 0) badCol[x] = 1;
    }
    const order: number[] = [];
    for (let i = 0; i < cells; i++) order.push(i);
    order.sort((a, b) => Math.abs(probs[a] - 0.5) - Math.abs(probs[b] - 0.5) || a - b);
    const layers = [0.03, 0.08, 0.16, 0.3, 0.5, 0.75, 1.0];
    const attemptLimit = Math.min(limit, work.units + cap);
    for (const frac of layers) {
      if (work.units >= attemptLimit) break;
      const varSet = new Uint8Array(cells);
      for (let y = 0; y < H; y++) if (badRow[y]) for (let x = 0; x < W; x++) varSet[y * W + x] = 1;
      for (let x = 0; x < W; x++) if (badCol[x]) for (let y = 0; y < H; y++) varSet[y * W + x] = 1;
      const nVar = Math.floor(cells * frac);
      for (let t = 0; t < nVar; t++) varSet[order[t]] = 1;
      for (let i = 0; i < cells; i++) {
        if (grid[i] === UNKNOWN && cand[i] !== curThreshold[i]) varSet[i] = 1;
        if (grid[i] === UNKNOWN && ((cand[i] === FILLED && probs[i] < 0.35) || (cand[i] === EMPTY && probs[i] > 0.65))) varSet[i] = 1;
      }
      // Conflict-driven expansion.
      for (let expand = 0; expand < 60; expand++) {
        const sub0 = new Int8Array(cells);
        for (let i = 0; i < cells; i++) sub0[i] = varSet[i] ? UNKNOWN : cand[i];
        const subPre = sub0.slice();
        const pst = propagate(p, sub0, null, null);
        if (pst === 'solved') return sub0;
        if (pst !== 'contradiction') break;
        let added = 0;
        const addCell = (cell: number): void => {
          if (!varSet[cell] && !fixedMask[cell]) {
            varSet[cell] = 1;
            added++;
          }
        };
        const addRow = (y: number): void => {
          for (let x = 0; x < W; x++) addCell(y * W + x);
        };
        const addCol = (x: number): void => {
          for (let y = 0; y < H; y++) addCell(y * W + x);
        };
        if (propStats.contraIsRow) {
          const y = propStats.contraIdx;
          addRow(y);
          for (let x = 0; x < W; x++) {
            const cell = y * W + x;
            if (fixedMask[cell] || subPre[cell] !== sub0[cell]) addCol(x);
          }
        } else {
          const x = propStats.contraIdx;
          addCol(x);
          for (let y = 0; y < H; y++) {
            const cell = y * W + x;
            if (fixedMask[cell] || subPre[cell] !== sub0[cell]) addRow(y);
          }
        }
        if (added === 0) break;
      }
      const sub = new Int8Array(cells);
      for (let i = 0; i < cells; i++) sub[i] = varSet[i] ? UNKNOWN : cand[i];
      const nodeBudget = 6000 + Math.floor(frac * 60000);
      let subProbs = probs;
      if (frac >= 0.16 && attemptLimit - work.units > 25000) {
        const subState = makeBpState(p);
        for (let i = 0; i < cells; i++) {
          const q = Math.min(1 - 1e-6, Math.max(1e-6, probs[i]));
          const l = Math.log(q / (1 - q)) / 2;
          subState.lr[i] = l;
          subState.lc[i] = l;
        }
        const sp = bpRunBest(p, sub, subState, false);
        if (sp) subProbs = sp;
      }
      const layerCap = Math.floor(cap * (0.05 + frac * 0.16));
      const r = dfsExact(p, sub, subProbs, nodeBudget, 12, Math.min(attemptLimit, work.units + layerCap), true, cand);
      if (r.solved && r.grid) return r.grid;
      if (!r.exhausted) break;
    }
    return null;
  };

  if (resume) {
    grid = resume.grid;
    bpState = resume.bpState;
    best = resume.best;
    bestCost = resume.bestCost;
    curProbs = resume.probs;
    curThreshold = resume.threshold;
    fixedMask = new Uint8Array(cells);
    for (let i = 0; i < cells; i++) fixedMask[i] = grid[i] !== UNKNOWN ? 1 : 0;
    decState = resume.dec;
  } else {
    grid = new Int8Array(cells);
    const st = propagate(p, grid, null, null);
    if (st === 'solved') return { solved: verify(p, grid), grid, resume: null };
    if (st === 'contradiction') return { solved: false, grid: new Int8Array(cells).fill(EMPTY), resume: null };
    fixedMask = new Uint8Array(cells);
    for (let i = 0; i < cells; i++) fixedMask[i] = grid[i] !== UNKNOWN ? 1 : 0;
    const unk0 = countUnk(grid);
    if (unk0 <= 80) {
      const probs0 = combinedMarginals(p, grid);
      if (probs0) {
        const r = dfsExact(p, grid, probs0, 200000, 24, limit, true);
        if (r.solved && r.grid) return { solved: true, grid: r.grid, resume: null };
      }
    }
    bpState = makeBpState(p);
    const probs = bpRunBest(p, grid, bpState);
    if (!probs) {
      const fallback = new Int8Array(cells);
      for (let i = 0; i < cells; i++) fallback[i] = grid[i] === FILLED ? FILLED : EMPTY;
      return { solved: false, grid: fallback, resume: null };
    }
    curProbs = probs;
    curThreshold = new Int8Array(cells);
    for (let i = 0; i < cells; i++) curThreshold[i] = grid[i] !== UNKNOWN ? grid[i] : probs[i] >= 0.5 ? FILLED : EMPTY;
    best = curThreshold;
    bestCost = Infinity;
    // Portfolio stage 1: local search + flip finish + LNS around the LS best.
    const ls1 = localSearch(p, curThreshold, curProbs, seed, 10000, Math.min(limit, work.units + Math.floor(budget * 0.12)), fixedMask);
    if (ls1.solved) return { solved: true, grid: ls1.grid, resume: null };
    best = ls1.grid;
    bestCost = ls1.bestCost;
    const fs1 = flipSearch(p, best, curProbs, fixedMask, Math.min(limit, work.units + Math.floor(budget * 0.08)));
    if (fs1.solved && fs1.grid) return { solved: true, grid: fs1.grid, resume: null };
    const lns1 = lnsAttempt(best, curProbs, Math.floor(budget * 0.2));
    if (lns1) return { solved: verify(p, lns1), grid: lns1, resume: null };
    // Portfolio stage 2: BP decimation with a large share (resumable state).
    decState = makeDecimation(p, grid);
    const dec1 = runDecimation(p, decState, Math.min(limit, work.units + Math.floor(budget * 0.5)));
    if (dec1.solved && dec1.grid) return { solved: true, grid: dec1.grid, resume: null };
    // Portfolio stage 3: LNS around the raw BP threshold (different neighborhood).
    const lns2 = lnsAttempt(curThreshold, curProbs, Math.floor(budget * 0.15));
    if (lns2) return { solved: verify(p, lns2), grid: lns2, resume: null };
  }

  // Rounds: decimation first (it needs a large contiguous share), then
  // refresh guidance, diversify LS, flip finish, LNS.
  for (let round = 1; round <= 4 && work.units < limit; round++) {
    if (!decState) decState = makeDecimation(p, grid);
    const dec = runDecimation(p, decState, Math.min(limit, work.units + Math.max(Math.floor(budget * 0.55), Math.floor((limit - work.units) * 0.85))));
    if (dec.solved && dec.grid) return { solved: true, grid: dec.grid, resume: null };
    if (work.units >= limit) break;
    const rowCostB = new Int32Array(H);
    const colCostB = new Int32Array(W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        buf[x] = best[y * W + x];
        fbuf2[x] = fixedMask[y * W + x];
      }
      rowCostB[y] = lineInfo(buf, W, p.rows[y], dtmp, fbuf2);
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        buf[y] = best[y * W + x];
        fbuf2[y] = fixedMask[y * W + x];
      }
      colCostB[x] = lineInfo(buf, H, p.cols[x], dtmp, fbuf2);
    }
    const partial = new Int8Array(cells);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        partial[i] = grid[i] !== UNKNOWN ? grid[i] : rowCostB[y] === 0 && colCostB[x] === 0 ? best[i] : UNKNOWN;
      }
    }
    const pst = propagate(p, partial, null, null);
    if (pst === 'solved') return { solved: verify(p, partial), grid: partial, resume: null };
    if (pst === 'stuck') {
      const probs2 = bpRunBest(p, partial, bpState, false, 0);
      if (probs2) {
        curProbs = probs2;
        curThreshold = new Int8Array(cells);
        for (let i = 0; i < cells; i++) curThreshold[i] = partial[i] !== UNKNOWN ? partial[i] : probs2[i] >= 0.5 ? FILLED : EMPTY;
      }
    }
    const rand = makeRng(seed + round * 7919);
    const start = curThreshold.slice();
    for (let i = 0; i < cells; i++) {
      if (grid[i] === UNKNOWN && Math.abs(curProbs[i] - 0.5) < 0.35 && rngNext(rand) < 0.4) {
        start[i] = start[i] === FILLED ? EMPTY : FILLED;
      }
    }
    const ls = localSearch(p, start, curProbs, seed + round * 104729, 10000, Math.min(limit, work.units + Math.floor(budget * 0.08)), fixedMask);
    if (ls.solved) return { solved: true, grid: ls.grid, resume: null };
    if (ls.bestCost < bestCost) {
      best = ls.grid;
      bestCost = ls.bestCost;
    }
    const fs = flipSearch(p, best, curProbs, fixedMask, Math.min(limit, work.units + Math.floor(budget * 0.05)));
    if (fs.solved && fs.grid) return { solved: true, grid: fs.grid, resume: null };
    const lns = lnsAttempt(best, curProbs, Math.floor(budget * 0.12));
    if (lns) return { solved: verify(p, lns), grid: lns, resume: null };
  }

  // Final exact fallbacks with whatever budget remains.
  if (work.units < limit) {
    if (!decState) decState = makeDecimation(p, grid);
    const dec = runDecimation(p, decState, limit);
    if (dec.solved && dec.grid) return { solved: true, grid: dec.grid, resume: null };
  }
  if (work.units < limit) {
    const r = dfsExact(p, grid, curProbs, 400000, 12, limit, true);
    if (r.solved && r.grid) return { solved: true, grid: r.grid, resume: null };
  }
  return { solved: bestCost === 0 && verify(p, best), grid: best, resume: makeResume() };
}
