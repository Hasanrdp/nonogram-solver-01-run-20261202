// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// One program answers all ten puzzles of a set in a single run. The approach:
// exact line solving (forward/backward DP) to a fixed point, then loopy belief
// propagation over the row/column factors to estimate each cell's fill
// probability, decimation of the most confident cells, and a deterministic
// depth-first search that branches on the most confident remaining cell.
// Every budget is counted in work units, never wall time, so two runs write
// the same bytes. No network, no clock, no randomness.
//
// Run locally on the practice set:
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const NEG = -Infinity;

// ---------------------------------------------------------------------------
// Exact line solving: every placement of the blocks consistent with the line
// is weighed; a cell every placement agrees on is forced. Returns false on
// contradiction, and writes the forced cells into `out`.
// ---------------------------------------------------------------------------
const MAXL = 72;
const fwd = new Uint8Array(MAXL * MAXL);
const bwd = new Uint8Array(MAXL * (MAXL + 1));
const emptyBefore = new Int32Array(MAXL);
const filledBefore = new Int32Array(MAXL);
const canEmpty = new Uint8Array(MAXL);
const fillMark = new Int32Array(MAXL + 1);

function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const pbase = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[pbase + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const nbase = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[nbase + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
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

// ---------------------------------------------------------------------------
// Propagation to a fixed point, tracking dirty lines. Returns 'solved',
// 'stuck', 'contradiction' or 'out' (work budget spent).
// ---------------------------------------------------------------------------
function propagate(p, grid, st, dirtyRows, dirtyCols) {
  const W = p.width;
  const H = p.height;
  const rowDirty = dirtyRows || new Uint8Array(H).fill(1);
  const colDirty = dirtyCols || new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (++st.work > st.budget) return 'out';
      if (!solveLine(rowBuf, p.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (++st.work > st.budget) return 'out';
      if (!solveLine(colBuf, p.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p, grid) {
  const W = p.width;
  const H = p.height;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  for (let x = 0; x < W; x++) if (!same(lineClue(Array.from({ length: H }, (_, y) => grid[y * W + x])), p.cols[x])) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Weighted line marginals in log space. logP[i] / logQ[i] are the log prior
// odds that cell i is filled / empty (from the opposite direction's message);
// known cells carry 0 / -Infinity. Writes P(cell filled) into `marg` and
// returns the log total weight, or -Infinity when no placement fits.
// ---------------------------------------------------------------------------
const logF = new Float64Array(MAXL * MAXL);
const logB = new Float64Array(MAXL * MAXL);
const prefP = new Float64Array(MAXL + 1);
const prefQ = new Float64Array(MAXL + 1);
const logP = new Float64Array(MAXL);
const logQ = new Float64Array(MAXL);

function lse(a, b) {
  if (a === NEG) return b;
  if (b === NEG) return a;
  if (a > b) {
    const d = a - b;
    return d > 30 ? a : a + Math.log1p(Math.exp(-d));
  }
  const d = b - a;
  return d > 30 ? b : b + Math.log1p(Math.exp(-d));
}

function lineMarginals(line, clue, prior, marg) {
  const L = line.length;
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    if (line[i] === FILLED) { logP[i] = 0; logQ[i] = -25; }
    else if (line[i] === EMPTY) { logP[i] = -25; logQ[i] = 0; }
    else {
      const pr = prior[i] < 1e-6 ? 1e-6 : prior[i] > 1 - 1e-6 ? 1 - 1e-6 : prior[i];
      logP[i] = Math.log(pr);
      logQ[i] = Math.log1p(-pr);
    }
  }
  prefP[0] = 0;
  prefQ[0] = 0;
  for (let i = 0; i < L; i++) { prefP[i + 1] = prefP[i] + logP[i]; prefQ[i + 1] = prefQ[i] + logQ[i]; }
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) logF[i] = prefQ[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const pbase = (j - 1) * W1;
    for (let i = 0; i <= L; i++) logF[base + i] = NEG;
    for (let i = 1; i <= L; i++) {
      let v = logF[base + i - 1] === NEG || logQ[i - 1] === NEG ? NEG : logF[base + i - 1] + logQ[i - 1];
      const s = i - len;
      if (s >= 0 && prefP[i] - prefP[s] > NEG) {
        let block;
        if (j === 1) block = logF[s] === NEG ? NEG : logF[s] + prefP[i] - prefP[s];
        else if (s >= 1 && logQ[s - 1] > NEG && logF[pbase + s - 1] > NEG) block = logF[pbase + s - 1] + logQ[s - 1] + prefP[i] - prefP[s];
        else block = NEG;
        v = lse(v, block);
      }
      logF[base + i] = v;
    }
  }
  const logZ = logF[k * W1 + L];
  if (logZ === NEG) return NEG;
  const W2 = L + 1;
  for (let i = 0; i <= L; i++) logB[k * W2 + i] = prefQ[L] - prefQ[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const nbase = (j + 1) * W2;
    for (let i = 0; i <= L; i++) logB[base + i] = NEG;
    for (let i = L - 1; i >= 0; i--) {
      let v = logB[base + i + 1] === NEG || logQ[i] === NEG ? NEG : logB[base + i + 1] + logQ[i];
      const e = i + len;
      if (e <= L && prefP[e] - prefP[i] > NEG) {
        let block;
        if (j === k - 1) block = logB[k * W2 + e] === NEG ? NEG : logB[k * W2 + e] + prefP[e] - prefP[i];
        else if (e < L && logQ[e] > NEG && logB[nbase + e + 1] > NEG) block = logB[nbase + e + 1] + logQ[e] + prefP[e] - prefP[i];
        else block = NEG;
        v = lse(v, block);
      }
      logB[base + i] = v;
    }
  }
  for (let c = 0; c < L; c++) marg[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (prefP[s + len] - prefP[s] === NEG) continue;
      let left;
      if (j === 0) left = logF[s];
      else if (s >= 1 && logQ[s - 1] > NEG) left = logF[j * W1 + s - 1] === NEG ? NEG : logF[j * W1 + s - 1] + logQ[s - 1];
      else continue;
      if (left === NEG) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = logB[k * W2 + e];
      else if (e < L && logQ[e] > NEG) right = logB[(j + 1) * W2 + e + 1] === NEG ? NEG : logB[(j + 1) * W2 + e + 1] + logQ[e];
      else continue;
      if (right === NEG) continue;
      const w = Math.exp(left + prefP[e] - prefP[s] + right - logZ);
      for (let c = s; c < e; c++) marg[c] += w;
    }
  }
  return logZ;
}

// ---------------------------------------------------------------------------
// Loopy belief propagation. rowMsg / colMsg hold log-odds messages, warm
// started across decimation rounds. Writes the cell beliefs into `bel`.
// ---------------------------------------------------------------------------
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const logit = (p) => {
  const c = p < 1e-4 ? 1e-4 : p > 1 - 1e-4 ? 1 - 1e-4 : p;
  return Math.log(c / (1 - c));
};

function bpBeliefs(p, grid, rowMsg, colMsg, bel, st, iters) {
  const W = p.width;
  const H = p.height;
  const prior = new Float64Array(Math.max(W, H));
  const marg = new Float64Array(Math.max(W, H));
  const line = new Int8Array(Math.max(W, H));
  for (let it = 0; it < iters; it++) {
    let change = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { line[x] = grid[y * W + x]; prior[x] = sigmoid(colMsg[y * W + x]); }
      if (lineMarginals(line.subarray(0, W), p.rows[y], prior, marg) === NEG) return false;
      st.work += 8;
      if (st.work > st.budget) return false;
      for (let x = 0; x < W; x++) {
        const nm = logit(marg[x]) - colMsg[y * W + x];
        const old = rowMsg[y * W + x];
        const nv = old + 0.7 * (nm - old);
        const d = Math.abs(nv - old);
        if (d > change) change = d;
        rowMsg[y * W + x] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { line[y] = grid[y * W + x]; prior[y] = sigmoid(rowMsg[y * W + x]); }
      if (lineMarginals(line.subarray(0, H), p.cols[x], prior, marg) === NEG) return false;
      st.work += 8;
      if (st.work > st.budget) return false;
      for (let y = 0; y < H; y++) {
        const nm = logit(marg[y]) - rowMsg[y * W + x];
        const old = colMsg[y * W + x];
        const nv = old + 0.7 * (nm - old);
        const d = Math.abs(nv - old);
        if (d > change) change = d;
        colMsg[y * W + x] = nv;
      }
    }
    if (change < 0.005) break;
  }
  for (let i = 0; i < grid.length; i++) bel[i] = sigmoid(rowMsg[i] + colMsg[i]);
  return true;
}

// ---------------------------------------------------------------------------
// Depth-first search: propagate, decimate confident cells with BP, then
// branch on the most confident remaining cell (likely value first).
// ---------------------------------------------------------------------------
const DECIDE = 0.99;
const BP_ITERS = 16;

// One cell tried both ways on a copy, line solving from its row and column.
// {grid, status}.
function trial(p, grid, cell, value, st) {
  const g = grid.slice();
  g[cell] = value;
  const W = p.width;
  const H = p.height;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  return { grid: g, status: propagate(p, g, st, dr, dc) };
}

// Single-cell probing: every unknown cell tried filled and empty; a value
// that contradicts is ruled out, and cells both trials agree on are set.
// Returns 'solved', 'stuck', 'contradiction' or 'out'.
function probe(p, grid, st) {
  let r = propagate(p, grid, st);
  if (r !== 'stuck') return r;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (st.work > st.budget) return 'out';
      const a = trial(p, grid, cell, FILLED, st);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      if (a.status === 'out') return 'out';
      const b = trial(p, grid, cell, EMPTY, st);
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
      if (b.status === 'out') return 'out';
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changed = true; }
        }
        if (changed) {
          r = propagate(p, grid, st);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// The unknown cell to branch on: the first unknown cell of the line with the
// fewest unknown cells.
function branchCell(p, grid) {
  const W = p.width;
  const H = p.height;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// Count a line's placements consistent with its known cells, capped at `cap`.
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  let prev = new Float64Array(L + 1);
  let cur = new Float64Array(L + 1);
  let hasF = 0;
  for (let i = 0; i <= L; i++) { if (i > 0 && line[i - 1] === FILLED) hasF = 1; prev[i] = hasF ? 0 : 1; }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    cur.fill(0);
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? cur[i - 1] : 0;
      const s = i - len;
      if (s >= 0) {
        let okBlock = true;
        for (let t = s; t < i; t++) if (line[t] === EMPTY) { okBlock = false; break; }
        if (okBlock) {
          if (j === 1) v += prev[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += prev[s - 1];
        }
      }
      cur[i] = v > cap ? cap : v;
    }
    const tmp = prev; prev = cur; cur = tmp;
  }
  return prev[L];
}

// Enumerate a line's placements consistent with its known cells, calling
// `emit` with each placement (an Int8Array of FILLED/EMPTY for the line).
function enumPlacements(line, clue, emit) {
  const L = line.length;
  const k = clue.length;
  const cells = new Int8Array(L).fill(EMPTY);
  const rec = (j, pos) => {
    if (j === k) {
      for (let t = pos; t < L; t++) if (line[t] === FILLED) return;
      emit(cells);
      return;
    }
    const len = clue[j];
    let rest = 0;
    for (let m = j + 1; m < k; m++) rest += clue[m] + 1;
    for (let s = pos; s + len + rest <= L; s++) {
      let ok = true;
      for (let t = pos; t < s; t++) if (line[t] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let t = s; t < s + len; t++) if (line[t] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (j < k - 1 && line[s + len] === FILLED) continue;
      for (let t = s; t < s + len; t++) cells[t] = FILLED;
      rec(j + 1, j === k - 1 ? s + len : s + len + 1);
      for (let t = s; t < s + len; t++) cells[t] = EMPTY;
    }
  };
  rec(0, 0);
}

// The line (row or column) with the fewest placements above one, if any.
// Counts are capped at 65: a count of 65 means "more than 64", too many to
// branch on line by line.
function pickBranchLine(p, grid, cap) {
  const W = p.width;
  const H = p.height;
  const line = new Int8Array(Math.max(W, H));
  let best = null;
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) { line[x] = grid[y * W + x]; if (line[x] === UNKNOWN) unk++; }
    if (unk === 0) continue;
    const c = countPlacements(line.subarray(0, W), p.rows[y], cap);
    if (c < 2 || c >= cap) continue;
    if (!best || c < best.count) { best = { isRow: true, idx: y, count: c }; if (c === 2) return best; }
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) { line[y] = grid[y * W + x]; if (line[y] === UNKNOWN) unk++; }
    if (unk === 0) continue;
    const c = countPlacements(line.subarray(0, H), p.cols[x], cap);
    if (c < 2 || c >= cap) continue;
    if (!best || c < best.count) { best = { isRow: false, idx: x, count: c }; if (c === 2) return best; }
  }
  return best;
}

// Exact endgame: probing at every node, then branching on one cell. No belief
// propagation here; it works on the small core the decimation leaves behind,
// where a probe pass is cheap and a wrong guess contradicts fast.
function exactDfs(p, grid, st) {
  st.nodes++;
  if (st.nodes > st.nodeBudget) return null;
  const s = probe(p, grid, st);
  if (s === 'out' || s === 'contradiction') return null;
  if (s === 'solved') return grid;
  const W = p.width;
  const H = p.height;
  // Branch on a whole line's placements when the line is tightly constrained:
  // one placement sets many core cells at once, so the tree stays shallow.
  const b = pickBranchLine(p, grid, 65);
  if (b) {
    const line = new Int8Array(b.isRow ? W : H);
    if (b.isRow) for (let x = 0; x < W; x++) line[x] = grid[b.idx * W + x];
    else for (let y = 0; y < H; y++) line[y] = grid[y * W + b.idx];
    const clue = b.isRow ? p.rows[b.idx] : p.cols[b.idx];
    let found = null;
    enumPlacements(line, clue, (place) => {
      if (found) return;
      const g = grid.slice();
      if (b.isRow) for (let x = 0; x < W; x++) g[b.idx * W + x] = place[x];
      else for (let y = 0; y < H; y++) g[y * W + b.idx] = place[y];
      found = exactDfs(p, g, st);
    });
    return found;
  }
  const cell = branchCell(p, grid);
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const r = exactDfs(p, g, st);
    if (r) return r;
    if (st.work > st.budget) return null;
  }
  return null;
}

let decide = DECIDE;
let bpIters = BP_ITERS;

function dfs(p, grid, st, rowMsg, colMsg) {
  st.nodes++;
  if (st.nodes > st.nodeBudget) return null;
  let s = propagate(p, grid, st);
  if (s === 'out' || s === 'contradiction') return null;
  if (s === 'solved') return grid;
  const W = p.width;
  const H = p.height;
  const bel = new Float64Array(W * H);
  for (let round = 0; round < 60; round++) {
    if (!bpBeliefs(p, grid, rowMsg, colMsg, bel, st, bpIters)) return null;
    if (st.work > st.budget) return null;
    let fixed = 0;
    let best = -1;
    let bestConf = -1;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const conf = Math.abs(bel[i] - 0.5);
      if (conf > bestConf) { bestConf = conf; best = i; }
      if (bel[i] >= decide) { grid[i] = FILLED; fixed++; }
      else if (bel[i] <= 1 - decide) { grid[i] = EMPTY; fixed++; }
    }
    if (fixed === 0) {
      if (process.env.MAKEFUN_DEBUG) console.error('  dfs node', st.nodes, 'round', round, 'BP stalled, bestConf', bestConf.toFixed(3), 'work', st.work);
      // Belief propagation stalled: exact single-cell probing may still
      // force cells in the remaining core.
      const before = countUnknown(grid);
      const pr = probe(p, grid, st);
      if (pr === 'solved') return grid;
      if (pr === 'contradiction' || pr === 'out') return null;
      if (countUnknown(grid) < before) continue;
      // Nothing moves: hand the remaining core to the exact endgame solver.
      return exactDfs(p, grid, st);
    }
    if (process.env.MAKEFUN_DEBUG) console.error('  dfs node', st.nodes, 'round', round, 'fixed', fixed, 'work', st.work);
    s = propagate(p, grid, st);
    if (s === 'out' || s === 'contradiction') return null;
    if (s === 'solved') return grid;
  }
  return null;
}

function solvePuzzle(p, budget, nodeBudget) {
  // A wrong decimation poisons the whole search, so a failed attempt is
  // retried with stricter settings: first the normal run, then a very
  // conservative decimation, then a longer belief-propagation run. The
  // sequence is fixed, so the result stays deterministic.
  const attempts = [
    { decide: 0.99, bpIters: 16, share: 0.5 },
    { decide: 0.999, bpIters: 16, share: 0.3 },
    { decide: 0.99, bpIters: 32, share: 0.2 },
  ];
  let totalWork = 0;
  let totalNodes = 0;
  for (const a of attempts) {
    const b = Math.floor(budget * a.share);
    const nb = Math.floor(nodeBudget * a.share);
    const st = { work: 0, nodes: 0, budget: b, nodeBudget: Math.max(50, nb) };
    decide = a.decide;
    bpIters = a.bpIters;
    const grid = new Int8Array(p.width * p.height);
    const rowMsg = new Float64Array(p.width * p.height);
    const colMsg = new Float64Array(p.width * p.height);
    const sol = dfs(p, grid, st, rowMsg, colMsg);
    totalWork += st.work;
    totalNodes += st.nodes;
    if (sol) return { sol, st: { work: totalWork, nodes: totalNodes, budget, nodeBudget } };
  }
  return { sol: null, st: { work: totalWork, nodes: totalNodes, budget, nodeBudget } };
}

// ---------------------------------------------------------------------------
// Self-test: compare lineMarginals against brute-force placement enumeration
// on small lines. Runs only when MAKEFUN_SELFTEST is set; the grader never
// sets it.
// ---------------------------------------------------------------------------
function selfTest() {
  const marg = new Float64Array(MAXL);
  const brute = (line, clue, prior) => {
    const L = line.length;
    const k = clue.length;
    const out = new Float64Array(L);
    let Z = 0;
    const cells = new Int8Array(L).fill(EMPTY);
    const place = (j, pos, w) => {
      if (j === k) {
        for (let t = pos; t < L; t++) { if (line[t] === FILLED) return; w *= 1 - prior[t]; }
        Z += w;
        for (let t = 0; t < L; t++) if (cells[t] === FILLED) out[t] += w;
        return;
      }
      const len = clue[j];
      let rest = 0;
      for (let m = j + 1; m < k; m++) rest += clue[m] + 1;
      for (let s = pos; s + len + rest <= L; s++) {
        let ok = true;
        let w2 = w;
        for (let t = pos; t < s; t++) { if (line[t] === FILLED) { ok = false; break; } w2 *= 1 - prior[t]; }
        if (!ok) break;
        for (let t = s; t < s + len; t++) { if (line[t] === EMPTY) { ok = false; break; } w2 *= prior[t]; }
        if (!ok) continue;
        if (j < k - 1) { if (line[s + len] === FILLED) continue; w2 *= 1 - prior[s + len]; }
        for (let t = s; t < s + len; t++) cells[t] = FILLED;
        place(j + 1, j === k - 1 ? s + len : s + len + 1, w2);
        for (let t = s; t < s + len; t++) cells[t] = EMPTY;
      }
    };
    place(0, 0, 1);
    if (Z === 0) return null;
    for (let t = 0; t < L; t++) out[t] /= Z;
    return out;
  };
  const cases = [
    { line: new Int8Array(10), clue: [3, 2], prior: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5] },
    { line: new Int8Array(12), clue: [4, 1, 3], prior: [0.3, 0.7, 0.5, 0.5, 0.2, 0.8, 0.5, 0.5, 0.5, 0.4, 0.6, 0.5] },
    { line: (() => { const l = new Int8Array(10); l[2] = FILLED; l[7] = EMPTY; return l; })(), clue: [3, 2], prior: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5] },
    { line: new Int8Array(8), clue: [], prior: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5] },
    { line: new Int8Array(9), clue: [9], prior: [0.9, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.1] },
  ];
  let bad = 0;
  for (const c of cases) {
    const b = brute(c.line, c.clue, c.prior);
    const z = lineMarginals(c.line, c.clue, new Float64Array(c.prior), marg);
    if (b === null || z === NEG) { console.error('selftest: no placement'); bad++; continue; }
    for (let i = 0; i < c.line.length; i++) {
      if (Math.abs(marg[i] - b[i]) > 1e-9) { console.error('selftest: cell', i, 'got', marg[i], 'want', b[i], 'clue', c.clue); bad++; }
    }
  }
  console.error(bad === 0 ? 'selftest: PASS' : 'selftest: FAIL ' + bad + ' mismatches');
}

if (process.env.MAKEFUN_SELFTEST) { selfTest(); process.exit(0); }

// ---------------------------------------------------------------------------
// Driver: one run answers every instance under /input, writing /output.
// ---------------------------------------------------------------------------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
// The whole set shares one work budget; small puzzles go first and cheap, so
// the big ones keep what is left. Budgets are work counts, never the clock.
const TOTAL_BUDGET = 1600000;
const TOTAL_NODES = 30000;
let spent = 0;
let spentNodes = 0;
for (const id of ids) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const share = Math.max(20000, Math.floor((TOTAL_BUDGET - spent) / (ids.length - ids.indexOf(id))));
  const nodeShare = Math.max(1000, Math.floor((TOTAL_NODES - spentNodes) / (ids.length - ids.indexOf(id))));
  const { sol, st } = solvePuzzle(p, share, nodeShare);
  spent += st.work;
  spentNodes += st.nodes;
  if (process.env.MAKEFUN_DEBUG) console.error(id, 'solved:', !!sol, 'work:', st.work, 'nodes:', st.nodes, 'share:', share);
  const grid = sol ?? new Int8Array(p.width * p.height);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
}
