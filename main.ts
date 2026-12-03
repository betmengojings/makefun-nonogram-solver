// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026" bounty.
//
// Method:
//  1. Exact line solving: each row/column clue is a finite automaton over
//     block placements; forward/backward reachability over that automaton
//     gives every cell value that some placement of the line still allows.
//     Queue-driven propagation across rows and columns reaches a fixed point.
//  2. Belief propagation on the row/column factor graph: the same automaton
//     DP, weighted by incoming messages, yields exact per-line marginals;
//     proper cavity messages (a line never hears its own message back) are
//     iterated to a fixed point, giving a belief for every cell.
//  3. Deterministic depth-first search that decimates the most confident
//     cell first, trying the belief's preferred value first, with exact
//     propagation after every assignment. If that guided search ever ran
//     out of its (deterministic) node budget, a second search re-runs BP at
//     every node with warm-started messages.
// No randomness and no clock reads anywhere: two runs on the same input
// write byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// Automaton states: gap j (0..k) has id j; being inside block j with c cells
// placed (1..blocks[j]) has id (k+1) + prefix[j] + (c-1).
function buildAutomaton(blocks) {
  const k = blocks.length;
  const prefix = new Array(k);
  let sum = 0;
  for (let j = 0; j < k; j++) { prefix[j] = sum; sum += blocks[j]; }
  const S = k + 1 + sum;
  const t0 = new Int32Array(S).fill(-1);
  const t1 = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let j = 0; j <= k; j++) {
    t0[j] = j;
    if (j < k) t1[j] = k + 1 + prefix[j];
  }
  for (let j = 0; j < k; j++) {
    for (let c = 1; c <= blocks[j]; c++) {
      const id = k + 1 + prefix[j] + (c - 1);
      if (c < blocks[j]) t1[id] = id + 1;
      else t0[id] = j + 1;
    }
  }
  accept[k] = 1;
  if (k > 0) accept[k + 1 + prefix[k - 1] + (blocks[k - 1] - 1)] = 1;
  return { S, t0, t1, accept };
}

// Exact line solve in place: -1 on contradiction, else number of cells set.
function lineSolve(auto, cells, n, fwd, bwd) {
  const { S, t0, t1, accept } = auto;
  fwd.fill(0); bwd.fill(0);
  fwd[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S, next = (i + 1) * S, v = cells[i];
    let any = false;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      if (v !== FILLED) { const ns = t0[s]; if (ns >= 0) { fwd[next + ns] = 1; any = true; } }
      if (v !== EMPTY) { const ns = t1[s]; if (ns >= 0) { fwd[next + ns] = 1; any = true; } }
    }
    if (!any) return -1;
  }
  let okEnd = false;
  for (let s = 0; s < S; s++) if (fwd[n * S + s] && accept[s]) { okEnd = true; break; }
  if (!okEnd) return -1;
  for (let s = 0; s < S; s++) if (accept[s]) bwd[n * S + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S, next = (i + 1) * S, v = cells[i];
    for (let s = 0; s < S; s++) {
      if (v !== FILLED && t0[s] >= 0 && bwd[next + t0[s]]) bwd[base + s] = 1;
      if (v !== EMPTY && t1[s] >= 0 && bwd[next + t1[s]]) bwd[base + s] = 1;
    }
  }
  let changed = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue;
    const base = i * S, next = (i + 1) * S;
    let can0 = false, can1 = false;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      if (!can0 && t0[s] >= 0 && bwd[next + t0[s]]) can0 = true;
      if (!can1 && t1[s] >= 0 && bwd[next + t1[s]]) can1 = true;
      if (can0 && can1) break;
    }
    if (!can0 && !can1) return -1;
    if (can0 !== can1) { cells[i] = can1 ? FILLED : EMPTY; changed++; }
  }
  return changed;
}

// Weighted line marginals: probs[i] is the prior probability cell i is
// filled; the result is the exact posterior per cell under this line's clue
// alone (alpha-beta over the automaton, each layer renormalised).
function lineMarginal(auto, probs, n, alpha, beta) {
  const { S, t0, t1, accept } = auto;
  alpha.fill(0); beta.fill(0);
  alpha[0] = 1;
  for (let i = 0; i < n; i++) {
    const b = i * S, nx = (i + 1) * S, p1 = probs[i], p0 = 1 - p1;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const a = alpha[b + s]; if (!a) continue;
      if (t0[s] >= 0) alpha[nx + t0[s]] += a * p0;
      if (t1[s] >= 0) alpha[nx + t1[s]] += a * p1;
    }
    for (let s = 0; s < S; s++) sum += alpha[nx + s];
    if (sum > 0) for (let s = 0; s < S; s++) alpha[nx + s] /= sum;
  }
  for (let s = 0; s < S; s++) if (accept[s]) beta[n * S + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const b = i * S, nx = (i + 1) * S, p1 = probs[i], p0 = 1 - p1;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (t0[s] >= 0) v += p0 * beta[nx + t0[s]];
      if (t1[s] >= 0) v += p1 * beta[nx + t1[s]];
      beta[b + s] = v; sum += v;
    }
    if (sum > 0) for (let s = 0; s < S; s++) beta[b + s] /= sum;
  }
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const b = i * S, nx = (i + 1) * S, p1 = probs[i], p0 = 1 - p1;
    let c0 = 0, c1 = 0;
    for (let s = 0; s < S; s++) {
      const a = alpha[b + s]; if (!a) continue;
      if (t0[s] >= 0) c0 += a * p0 * beta[nx + t0[s]];
      if (t1[s] >= 0) c1 += a * p1 * beta[nx + t1[s]];
    }
    out[i] = (c0 + c1) > 0 ? c1 / (c0 + c1) : probs[i];
  }
  return out;
}

function solvePuzzle(puzzle) {
  const W = puzzle.width, H = puzzle.height, N = W * H;
  const rowAutos = puzzle.rows.map(buildAutomaton);
  const colAutos = puzzle.cols.map(buildAutomaton);
  const maxLine = Math.max(W, H);
  const maxS = Math.max(...rowAutos.map(a => a.S), ...colAutos.map(a => a.S));
  const fwd = new Uint8Array((maxLine + 1) * maxS);
  const bwd = new Uint8Array((maxLine + 1) * maxS);
  const alpha = new Float64Array((maxLine + 1) * maxS);
  const beta = new Float64Array((maxLine + 1) * maxS);
  const lineBuf = new Int8Array(maxLine);
  const allRows = Array.from({ length: H }, (_, i) => i);
  const allCols = Array.from({ length: W }, (_, i) => i);

  function propagate(grid, seedRows, seedCols) {
    const rowQ = [], colQ = [];
    const inRow = new Uint8Array(H), inCol = new Uint8Array(W);
    for (const y of seedRows) if (!inRow[y]) { rowQ.push(y); inRow[y] = 1; }
    for (const x of seedCols) if (!inCol[x]) { colQ.push(x); inCol[x] = 1; }
    while (rowQ.length || colQ.length) {
      while (rowQ.length) {
        const y = rowQ.pop(); inRow[y] = 0;
        for (let x = 0; x < W; x++) lineBuf[x] = grid[y * W + x];
        const r = lineSolve(rowAutos[y], lineBuf.subarray(0, W), W, fwd, bwd);
        if (r < 0) return false;
        if (r > 0) for (let x = 0; x < W; x++) if (lineBuf[x] !== grid[y * W + x]) { grid[y * W + x] = lineBuf[x]; if (!inCol[x]) { colQ.push(x); inCol[x] = 1; } }
      }
      while (colQ.length) {
        const x = colQ.pop(); inCol[x] = 0;
        for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
        const r = lineSolve(colAutos[x], lineBuf.subarray(0, H), H, fwd, bwd);
        if (r < 0) return false;
        if (r > 0) for (let y = 0; y < H; y++) if (lineBuf[y] !== grid[y * W + x]) { grid[y * W + x] = lineBuf[y]; if (!inRow[y]) { rowQ.push(y); inRow[y] = 1; } }
      }
    }
    return true;
  }

  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  // Factor-graph BP with cavity messages in log-odds, damped by 1/2.
  // lo = {r, c} message arrays, warm-started in and out. Assigned cells are
  // clamped and carry no message.
  function runBP(grid, lo, maxRounds) {
    const rLO = lo.r, cLO = lo.c;
    for (let round = 0; round < maxRounds; round++) {
      const newR = new Float64Array(N), newC = new Float64Array(N);
      for (let y = 0; y < H; y++) {
        const probs = new Float64Array(W);
        for (let x = 0; x < W; x++) { const i = y * W + x; probs[x] = grid[i] !== UNKNOWN ? grid[i] : 1 / (1 + Math.exp(-cLO[i])); }
        const m = lineMarginal(rowAutos[y], probs, W, alpha, beta);
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (grid[i] !== UNKNOWN) continue;
          const mm = clamp(m[x], 1e-6, 1 - 1e-6), pin = clamp(probs[x], 1e-6, 1 - 1e-6);
          const out = Math.log(mm / (1 - mm)) - Math.log(pin / (1 - pin));
          newR[i] = clamp(rLO[i] + 0.5 * (out - rLO[i]), -30, 30);
        }
      }
      for (let x = 0; x < W; x++) {
        const probs = new Float64Array(H);
        for (let y = 0; y < H; y++) { const i = y * W + x; probs[y] = grid[i] !== UNKNOWN ? grid[i] : 1 / (1 + Math.exp(-newR[i])); }
        const m = lineMarginal(colAutos[x], probs, H, alpha, beta);
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          if (grid[i] !== UNKNOWN) continue;
          const mm = clamp(m[y], 1e-6, 1 - 1e-6), pin = clamp(probs[y], 1e-6, 1 - 1e-6);
          const out = Math.log(mm / (1 - mm)) - Math.log(pin / (1 - pin));
          newC[i] = clamp(cLO[i] + 0.5 * (out - cLO[i]), -30, 30);
        }
      }
      let maxDelta = 0;
      for (let i = 0; i < N; i++) maxDelta = Math.max(maxDelta, Math.abs(newR[i] - rLO[i]), Math.abs(newC[i] - cLO[i]));
      rLO.set(newR); cLO.set(newC);
      if (maxDelta < 0.02) break;
    }
    const belief = new Float64Array(N);
    for (let i = 0; i < N; i++) belief[i] = grid[i] !== UNKNOWN ? grid[i] : 1 / (1 + Math.exp(-(rLO[i] + cLO[i])));
    return belief;
  }

  let nodes = 0;
  // Search guided by a fixed belief array: most confident unknown first.
  function searchStatic(grid, belief, budget) {
    let unknowns = 0;
    for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) unknowns++;
    if (!unknowns) return grid;
    if (nodes > budget) return null;
    let best = -1, bestConf = -1, bestVal = FILLED;
    for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) {
      const c = Math.abs(belief[i] - 0.5);
      if (c > bestConf) { bestConf = c; best = i; bestVal = belief[i] >= 0.5 ? FILLED : EMPTY; }
    }
    const bx = best % W, by = Math.floor(best / W);
    for (const v of [bestVal, 1 - bestVal]) {
      nodes++;
      const trial = grid.slice();
      trial[best] = v;
      if (!propagate(trial, [by], [bx])) continue;
      const r = searchStatic(trial, belief, budget);
      if (r) return r;
      if (nodes > budget) return null;
    }
    return null;
  }

  // Fallback search: BP re-run (warm-started) at every node.
  function searchDynamic(grid, lo, budget) {
    let unknowns = 0;
    for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) unknowns++;
    if (!unknowns) return grid;
    if (nodes > budget) return null;
    const belief = runBP(grid, lo, 30);
    let best = -1, bestConf = -1, bestVal = FILLED;
    for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) {
      const c = Math.abs(belief[i] - 0.5);
      if (c > bestConf) { bestConf = c; best = i; bestVal = belief[i] >= 0.5 ? FILLED : EMPTY; }
    }
    const bx = best % W, by = Math.floor(best / W);
    for (const v of [bestVal, 1 - bestVal]) {
      nodes++;
      const trial = grid.slice();
      trial[best] = v;
      const lo2 = { r: lo.r.slice(), c: lo.c.slice() };
      if (!propagate(trial, [by], [bx])) continue;
      const r = searchDynamic(trial, lo2, budget);
      if (r) return r;
      if (nodes > budget) return null;
    }
    return null;
  }

  const grid = new Int8Array(N).fill(UNKNOWN);
  if (!propagate(grid, allRows, allCols)) return grid;
  const lo = { r: new Float64Array(N), c: new Float64Array(N) };
  const belief = runBP(grid, lo, 120);
  let solved = searchStatic(grid, belief, 80000);
  if (!solved) {
    nodes = 0;
    const lo2 = { r: new Float64Array(N), c: new Float64Array(N) };
    solved = searchDynamic(grid, lo2, 4000);
  }
  return solved ?? grid;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
