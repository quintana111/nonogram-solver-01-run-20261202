// Nonogram solver: exact DP line solver + propagation + deterministic
// nested backtracking (iterative DFS, node-count budgets only),
// guided by loopy belief propagation.
// Node 22 stdlib only. No wall clock, no unseeded randomness:
// every choice order is fixed, so two runs are byte-identical.
//
// Why BP: on the practice set, plain line propagation fixes almost nothing
// (e.g. i007: 2 of 8052 cells) and each line has ~1e5 consistent placements,
// so placement branching and uninformed cell branching both thrash.
// Loopy BP over the row/column factor graph aggregates the whole grid's
// constraints into a per-cell fill probability; the search then branches on
// the most certain unknown cell first, trying its likelier value first.
// Beliefs are computed once, after root propagation, with a fixed number of
// message-passing iterations (deterministic). The branch order is static
// after that; propagation still runs at every node.

import { readFileSync, writeFileSync, mkdirSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';

const BP_ITERATIONS = 15;
const BP_DAMPING = 0.5;
const BP_EPS = 1e-6;
// Refresh beliefs after the dive has advanced this many levels since the
// last refresh (depth-based, so backtracking does not trigger refreshes),
// or after this many nodes at the latest. Node/depth-count based, so the
// schedule is deterministic.
const BP_REFRESH_DEPTH = 5;
const BP_REFRESH_NODES = 500;
const BP_REFRESH_ITERATIONS = 8;

// ---------------------------------------------------------------- line solver
// Reusable workspace so the hot line solver allocates nothing per call.
function makeLineWorkspace(maxN, maxM) {
  const stride = maxM + 1;
  return {
    stride,
    emptyPref: new Int32Array(maxN + 1),
    pref: new Uint8Array((maxN + 1) * stride),
    suff: new Uint8Array((maxN + 2) * stride),
    possFilled: new Uint8Array(maxN),
    possEmpty: new Uint8Array(maxN),
    diff: new Int32Array(maxN + 1),
    forcedPos: new Int32Array(maxN),
    forcedVal: new Int8Array(maxN),
  };
}

// known: Int8Array of length n, -1 unknown, 0 empty, 1 filled.
// clues: array of block lengths (empty array = whole line empty).
// Returns { ok: false } when no placement is consistent with the known cells,
// otherwise { ok: true, forcedCount } with the forced cells in
// ws.forcedPos/Val.
function solveLine(n, clues, known, ws) {
  const m = clues.length;
  const stride = ws.stride;
  const pref = ws.pref;
  const suff = ws.suff;
  const emptyPref = ws.emptyPref;

  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (known[i] === 0 ? 1 : 0);
  const blockFits = (s, L) => emptyPref[s + L] - emptyPref[s] === 0;

  // pref[i][j]: first j blocks fit entirely within [0..i).
  pref[0] = 1;
  for (let j = 1; j <= m; j++) pref[j] = 0; // row 0: only 0 blocks fit
  for (let i = 1; i <= n; i++) {
    const base = i * stride;
    const prev = base - stride;
    for (let j = 0; j <= m; j++) {
      let v = 0;
      if (known[i - 1] !== 1 && pref[prev + j]) v = 1; // cell i-1 left empty
      if (!v && j >= 1) {
        const L = clues[j - 1];
        const s = i - L;
        if (s >= 0 && blockFits(s, L)) {
          if (s === 0) {
            if (j - 1 === 0) v = 1;
          } else if (known[s - 1] !== 1 && pref[(s - 1) * stride + (j - 1)]) {
            v = 1;
          }
        }
      }
      pref[base + j] = v;
    }
  }
  if (!pref[n * stride + m]) return { ok: false, forcedCount: 0 };

  // suff[i][j]: blocks j..m-1 fit entirely within [i..n).
  for (let j = 0; j < m; j++) suff[n * stride + j] = 0; // row n: only all blocks fit
  suff[n * stride + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * stride;
    const next = base + stride;
    for (let j = 0; j <= m; j++) {
      let v = 0;
      if (known[i] !== 1 && suff[next + j]) v = 1; // cell i left empty
      if (!v && j < m) {
        const L = clues[j];
        const e = i + L;
        if (e <= n && blockFits(i, L)) {
          if (e === n) {
            if (j + 1 === m) v = 1;
          } else if (known[e] !== 1 && suff[(e + 1) * stride + (j + 1)]) {
            v = 1;
          }
        }
      }
      suff[base + j] = v;
    }
  }

  // Possibly filled: cell p is covered by some block j starting at s where
  // the prefix before s fits with the gap cell s-1 empty, the block fits,
  // the gap cell after it is empty, and the suffix after fits.
  // Valid starts are merged with a difference array (O(1) per start).
  const possFilled = ws.possFilled;
  const possEmpty = ws.possEmpty;
  const diff = ws.diff;
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < m; j++) {
    const L = clues[j];
    for (let s = 0; s + L <= n; s++) {
      if (!blockFits(s, L)) continue;
      if (s > 0 && known[s - 1] === 1) continue; // gap before must be empty
      const e = s + L;
      if (e < n && known[e] === 1) continue; // gap after must be empty
      // prefix: first j blocks in [0..s) with cell s-1 empty (or s == 0)
      const preOk = s === 0 ? j === 0 : (known[s - 1] !== 1 && pref[(s - 1) * stride + j]);
      if (!preOk) continue;
      // suffix: blocks j+1.. in [e+1..n) (or all placed if e == n)
      const sufOk = e === n ? j + 1 === m : suff[(e + 1) * stride + (j + 1)];
      if (!sufOk) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let cover = 0;
  for (let p = 0; p < n; p++) {
    cover += diff[p];
    possFilled[p] = cover > 0 ? 1 : 0;
  }

  // Possibly empty: cell p empty, first j blocks in [0..p), rest in [p+1..n).
  possEmpty.fill(0, 0, n);
  for (let p = 0; p < n; p++) {
    if (known[p] === 1) continue;
    for (let j = 0; j <= m; j++) {
      if (pref[p * stride + j] && suff[(p + 1) * stride + j]) { possEmpty[p] = 1; break; }
    }
  }

  let forcedCount = 0;
  for (let p = 0; p < n; p++) {
    const f = known[p] !== 0 && possFilled[p];
    const e = known[p] !== 1 && possEmpty[p];
    if (!f && !e) return { ok: false, forcedCount: 0 }; // contradictory cell
    if (f && !e) { ws.forcedPos[forcedCount] = p; ws.forcedVal[forcedCount] = 1; forcedCount++; }
    else if (e && !f) { ws.forcedPos[forcedCount] = p; ws.forcedVal[forcedCount] = 0; forcedCount++; }
  }
  return { ok: true, forcedCount };
}

// ------------------------------------------------------- weighted line DP (BP)
// Float workspace for the belief-propagation factor computation.
function makeFloatWorkspace(maxN, maxM) {
  const stride = maxM + 1;
  return {
    stride,
    fF: new Float64Array((maxN + 1) * stride),
    fB: new Float64Array((maxN + 2) * stride),
    fDiff: new Float64Array(maxN + 1),
    marg: new Float64Array(maxN),
    w: new Float64Array(maxN),
    prefProd: new Float64Array(maxN + 1),
    zeroCnt: new Int32Array(maxN + 1),
  };
}

// Block product of w[s..s+L) via prefix products (O(1)); falls back to a
// direct loop when the prefix products underflowed to 0.
function makeBlockProd(fws, n, w) {
  const prefProd = fws.prefProd;
  const zeroCnt = fws.zeroCnt;
  prefProd[0] = 1;
  zeroCnt[0] = 0;
  for (let i = 0; i < n; i++) {
    zeroCnt[i + 1] = zeroCnt[i] + (w[i] === 0 ? 1 : 0);
    prefProd[i + 1] = prefProd[i] * (w[i] === 0 ? 1 : w[i]);
  }
  return (s, L) => {
    const e = s + L;
    if (zeroCnt[e] - zeroCnt[s] > 0) return 0;
    const num = prefProd[e];
    const den = prefProd[s];
    if (num === 0 || den === 0) {
      // Prefix product underflowed; compute directly.
      let prod = 1;
      for (let p = s; p < e; p++) { prod *= w[p]; if (prod === 0) break; }
      return prod;
    }
    return num / den;
  };
}

// Marginals of one line under per-cell fill weights w[p] in [0, 1]
// (the incoming message from the perpendicular factor; known cells pass
// w = 1 for filled, 0 for empty). Returns the marginal P(cell filled) in
// fws.marg, or null when no placement has positive weight.
function lineMarginals(n, clues, w, fws) {
  const m = clues.length;
  const stride = fws.stride;
  const F = fws.fF;
  const B = fws.fB;

  // Forward: F[i][j] = total weight of placements of the first j blocks in
  // [0..i), weights of all cells [0..i) included (filled: w, empty: 1-w).
  // j is feasible at i only if the first j blocks fit in i cells.
  const blockProd = makeBlockProd(fws, n, w);
  // plen[j] = min cells for the first j blocks (lengths + j-1 gaps);
  // slen[j] = min cells for blocks j..m-1.
  const plen = fws.plen || (fws.plen = new Float64Array(64));
  let acc = 0;
  plen[0] = 0;
  for (let j = 0; j < m; j++) { acc += clues[j] + (j > 0 ? 1 : 0); plen[j + 1] = acc; }
  const slen = fws.slen || (fws.slen = new Float64Array(64));
  acc = 0;
  slen[m] = 0;
  for (let j = m - 1; j >= 0; j--) { acc += clues[j] + (j < m - 1 ? 1 : 0); slen[j] = acc; }
  F[0] = 1;
  for (let j = 1; j <= m; j++) F[j] = 0;
  for (let i = 1; i <= n; i++) {
    const base = i * stride;
    const prev = base - stride;
    // max j with plen[j] <= i; also need room for the rest after i.
    let jMax = 0;
    while (jMax < m && plen[jMax + 1] <= i) jMax++;
    for (let j = 0; j <= jMax; j++) {
      let v = 0;
      if (w[i - 1] < 1) v += F[prev + j] * (1 - w[i - 1]); // cell i-1 empty
      if (j >= 1) {
        const L = clues[j - 1];
        const s = i - L;
        if (s >= 0) {
          const prod = blockProd(s, L);
          if (prod > 0) {
            if (s === 0) {
              if (j - 1 === 0) v += prod;
            } else {
              v += F[(s - 1) * stride + (j - 1)] * (1 - w[s - 1]) * prod;
            }
          }
        }
      }
      F[base + j] = v;
    }
    // Zero the infeasible entries (j > jMax): the next row's "cell empty"
    // term reads them and must see 0, not a stale value from another line.
    for (let j = jMax + 1; j <= m; j++) F[base + j] = 0;
  }
  const Z = F[n * stride + m];
  if (!(Z > 0)) return null;

  // Backward: B[i][j] = total weight of placements of blocks j..m-1 in [i..n).
  // j is feasible at i only if blocks j..m-1 fit in the remaining cells.
  for (let j = 0; j < m; j++) B[n * stride + j] = 0;
  B[n * stride + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * stride;
    const next = base + stride;
    const rem = n - i;
    let jMin = m;
    while (jMin > 0 && slen[jMin - 1] <= rem) jMin--;
    // Zero the infeasible entries (j < jMin) so the previous row's
    // "cell empty" term reads 0, not a stale value from another line.
    for (let j = 0; j < jMin; j++) B[base + j] = 0;
    for (let j = jMin; j <= m; j++) {
      let v = 0;
      if (w[i] < 1) v += B[next + j] * (1 - w[i]); // cell i empty
      if (j < m) {
        const L = clues[j];
        const e = i + L;
        if (e <= n) {
          const prod = blockProd(i, L);
          if (prod > 0) {
            if (e === n) {
              if (j + 1 === m) v += prod;
            } else {
              v += B[(e + 1) * stride + (j + 1)] * (1 - w[e]) * prod;
            }
          }
        }
      }
      B[base + j] = v;
    }
  }

  // Marginal filled weight per cell via a difference array: a block start
  // (j, s) contributes G * prod * H to every cell it covers, where G is the
  // prefix weight with the gap cell empty and H the suffix weight likewise.
  const diff = fws.fDiff;
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < m; j++) {
    const L = clues[j];
    // Block j must start at s >= plen[j] and end by n - slen[j+1].
    const sMin = plen[j];
    const sMax = n - L - slen[j + 1];
    for (let s = sMin; s <= sMax; s++) {
      const prod = blockProd(s, L);
      if (prod === 0) continue;
      if (s > 0 && w[s - 1] === 1) continue; // gap before must be empty-able
      const e = s + L;
      if (e < n && w[e] === 1) continue; // gap after must be empty-able
      const G = s === 0 ? (j === 0 ? 1 : 0) : F[(s - 1) * stride + j] * (1 - w[s - 1]);
      if (G === 0) continue;
      const H = e === n ? (j + 1 === m ? 1 : 0) : B[(e + 1) * stride + (j + 1)] * (1 - w[e]);
      if (H === 0) continue;
      const contrib = G * prod * H;
      diff[s] += contrib;
      diff[e] -= contrib;
    }
  }
  const marg = fws.marg;
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    marg[p] = run / Z;
  }
  return marg;
}

// ------------------------------------------------------- loopy belief propagation
// grid: Int8Array W*H with the root propagation already applied.
// Returns { belief, msgRow, msgCol }: Float64Array(W*H) of P(cell filled)
// beliefs (known cells: 0/1) plus the final factor->cell messages, which a
// later call may pass back as `init` to warm-start from (fewer iterations
// then suffice). Fixed iteration counts, fixed order, damped updates:
// deterministic.
function computeBeliefs(puzzle, grid, fws, iterations = BP_ITERATIONS, damping = BP_DAMPING, init = null) {
  const { W, H, rows, cols } = puzzle;
  const N = W * H;
  const msgRow = init ? init.msgRow : new Float64Array(N).fill(0.5); // row factor -> cell
  const msgCol = init ? init.msgCol : new Float64Array(N).fill(0.5); // column factor -> cell
  const w = fws.w;
  const clamp = (v) => (v < BP_EPS ? BP_EPS : (v > 1 - BP_EPS ? 1 - BP_EPS : v));

  for (let iter = 0; iter < iterations; iter++) {
    // Row factors: weights are the column messages (the other factor).
    for (let y = 0; y < H; y++) {
      const base = y * W;
      for (let x = 0; x < W; x++) {
        const g = grid[base + x];
        w[x] = g === 1 ? 1 : (g === 0 ? 0 : clamp(msgCol[base + x]));
      }
      const marg = lineMarginals(W, rows[y], w, fws);
      if (marg === null) continue;
      for (let x = 0; x < W; x++) {
        const g = grid[base + x];
        const nv = g === 1 ? 1 : (g === 0 ? 0 : clamp(marg[x]));
        msgRow[base + x] = msgRow[base + x] * (1 - damping) + nv * damping;
      }
    }
    // Column factors: weights are the row messages.
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const g = grid[y * W + x];
        w[y] = g === 1 ? 1 : (g === 0 ? 0 : clamp(msgRow[y * W + x]));
      }
      const marg = lineMarginals(H, cols[x], w, fws);
      if (marg === null) continue;
      for (let y = 0; y < H; y++) {
        const g = grid[y * W + x];
        const nv = g === 1 ? 1 : (g === 0 ? 0 : clamp(marg[y]));
        msgCol[y * W + x] = msgCol[y * W + x] * (1 - damping) + nv * damping;
      }
    }
  }

  const belief = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const g = grid[i];
    if (g === 1) belief[i] = 1;
    else if (g === 0) belief[i] = 0;
    else {
      const r = msgRow[i];
      const c = msgCol[i];
      const num = r * c;
      const den = num + (1 - r) * (1 - c);
      belief[i] = den > 0 ? num / den : 0.5;
    }
  }
  return { belief, msgRow, msgCol };
}

// ------------------------------------------------------------------- puzzles
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const W = Number(parts[0]);
  const H = Number(parts[1]);
  const clue = (l) => {
    const t = l.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y] || '0'));
  const cols = [];
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x] || '0'));
  return { W, H, rows, cols };
}

// --------------------------------------------------------------- propagation
// grid: Int8Array W*H, -1 unknown / 0 empty / 1 filled.
// level: Int16Array W*H, the decision level each cell's value depends on.
// A branch cell gets the child's depth; a propagated cell gets the highest
// level among the known cells of the line that forced it (its reason) --
// NOT the current depth. That fine-grained level is what makes
// conflict-directed backjumping skip the decisions that did not contribute
// to a contradiction. dirty: line ids (row y -> y, column x -> H + x).
// Mutates grid and level in place. Returns 'ok' or 'bad'; on 'bad',
// ctx.conflictLevel is the highest decision level among the cells of the
// contradicting line. ctx holds reusable buffers.
function propagate(grid, level, depth, W, H, rows, cols, dirty, ctx) {
  const inQ = ctx.inQ;
  inQ.fill(0); // must reset: an early 'bad' return can leave stale marks
  const queue = ctx.queue;
  queue.length = 0;
  for (let i = 0; i < dirty.length; i++) {
    queue.push(dirty[i]);
    inQ[dirty[i]] = 1;
  }
  const scratch = ctx.scratch;
  const ws = ctx.ws;
  // Highest decision level among a row's / column's cells.
  const rowLevel = (y) => {
    let m = 0;
    const base = y * W;
    for (let x = 0; x < W; x++) if (level[base + x] > m) m = level[base + x];
    return m;
  };
  const colLevel = (x) => {
    let m = 0;
    for (let y = 0; y < H; y++) if (level[y * W + x] > m) m = level[y * W + x];
    return m;
  };
  // Highest level among a line's currently KNOWN cells (the reason level
  // for cells this line-solve is about to force).
  const rowKnownLevel = (y) => {
    let m = 0;
    const base = y * W;
    for (let x = 0; x < W; x++) {
      if (grid[base + x] !== -1 && level[base + x] > m) m = level[base + x];
    }
    return m;
  };
  const colKnownLevel = (x) => {
    let m = 0;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] !== -1 && level[y * W + x] > m) m = level[y * W + x];
    }
    return m;
  };
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++];
    inQ[id] = 0;
    if (id < H) {
      const y = id;
      for (let x = 0; x < W; x++) scratch[x] = grid[y * W + x];
      const r = solveLine(W, rows[y], scratch, ws);
      if (!r.ok) { ctx.conflictLevel = rowLevel(y); return 'bad'; }
      const reason = rowKnownLevel(y);
      for (let k = 0; k < r.forcedCount; k++) {
        const p = ws.forcedPos[k];
        const v = ws.forcedVal[k];
        const idx = y * W + p;
        if (grid[idx] === -1) {
          grid[idx] = v;
          level[idx] = reason;
          const cid = H + p;
          if (!inQ[cid]) { inQ[cid] = 1; queue.push(cid); }
        } else if (grid[idx] !== v) {
          ctx.conflictLevel = rowLevel(y);
          return 'bad';
        }
      }
    } else {
      const x = id - H;
      for (let y = 0; y < H; y++) scratch[y] = grid[y * W + x];
      const r = solveLine(H, cols[x], scratch, ws);
      if (!r.ok) { ctx.conflictLevel = colLevel(x); return 'bad'; }
      const reason = colKnownLevel(x);
      for (let k = 0; k < r.forcedCount; k++) {
        const p = ws.forcedPos[k];
        const v = ws.forcedVal[k];
        const idx = p * W + x;
        if (grid[idx] === -1) {
          grid[idx] = v;
          level[idx] = reason;
          if (!inQ[p]) { inQ[p] = 1; queue.push(p); }
        } else if (grid[idx] !== v) {
          ctx.conflictLevel = colLevel(x);
          return 'bad';
        }
      }
    }
  }
  return 'ok';
}

// Iterative DFS with a BP branch order (most certain unknown cell first,
// likelier value first) and conflict-directed backjumping. BP beliefs are
// refreshed (warm-started, few iterations) once the dive has advanced
// enough since the last refresh, and the branch order is rebuilt then;
// the refresh schedule is node/depth-count based, so it is deterministic.
// nodeBudget counts every pushed frame (root counts as 1).
// Returns { solved, exhausted, grid, nodes }.
function searchPuzzle(puzzle, nodeBudget) {
  const { W, H, rows, cols } = puzzle;
  const N = W * H;
  let maxM = 0;
  for (const r of rows) if (r.length > maxM) maxM = r.length;
  for (const c of cols) if (c.length > maxM) maxM = c.length;
  const ctx = {
    scratch: new Int8Array(Math.max(W, H)),
    ws: makeLineWorkspace(Math.max(W, H), maxM),
    inQ: new Uint8Array(H + W),
    queue: [],
  };
  const root = new Int8Array(N).fill(-1);
  const rootLevel = new Int16Array(N); // all 0: root propagation level
  const allLines = [];
  for (let i = 0; i < H + W; i++) allLines.push(i);

  // Root propagation, then BP beliefs on the propagated grid.
  if (propagate(root, rootLevel, 0, W, H, rows, cols, allLines, ctx) === 'bad') {
    return { solved: false, exhausted: false, grid: root, nodes: 1 };
  }
  let complete = true;
  for (let i = 0; i < N; i++) if (root[i] === -1) { complete = false; break; }
  if (complete) return { solved: true, exhausted: false, grid: root, nodes: 1 };

  const fws = makeFloatWorkspace(Math.max(W, H), maxM);
  let bp = computeBeliefs(puzzle, root, fws);
  let belief = bp.belief;
  // Branch order: most certain unknown cell first. Rebuilt on each refresh.
  let order = [];
  const rebuildOrder = (grid) => {
    order = [];
    for (let i = 0; i < N; i++) if (grid[i] === -1) order.push(i);
    order.sort((a, b) => {
      const da = Math.abs(belief[a] - 0.5);
      const db = Math.abs(belief[b] - 0.5);
      if (db !== da) return db - da;
      return a - b;
    });
  };
  rebuildOrder(root);

  let nodes = 1;
  let partial = root; // last propagated grid, for fallback output
  let lastRefreshNodes = 1;
  let lastRefreshDepth = 0;
  const stack = [{ grid: root, level: rootLevel, depth: 0, dirty: allLines, stage: 0, cell: -1, firstVal: 1 }];
  while (stack.length > 0) {
    const f = stack[stack.length - 1];
    if (f.stage === 0) {
      const r = propagate(f.grid, f.level, f.depth, W, H, rows, cols, f.dirty, ctx);
      if (r === 'bad') {
        // Conflict-directed backjump (see propagate's level tracking).
        const targetDepth = ctx.conflictLevel - 1;
        stack.pop();
        while (stack.length > 0 && stack[stack.length - 1].depth > targetDepth) stack.pop();
        if (stack.length === 0) return { solved: false, exhausted: false, grid: partial, nodes };
        continue;
      }
      partial = f.grid;
      // BP refresh (warm-started, few iterations) once the dive has
      // advanced enough since the last refresh, or after many nodes.
      if (f.depth - lastRefreshDepth >= BP_REFRESH_DEPTH || nodes - lastRefreshNodes >= BP_REFRESH_NODES) {
        bp = computeBeliefs(puzzle, f.grid, fws, BP_REFRESH_ITERATIONS, BP_DAMPING, null);
        belief = bp.belief;
        rebuildOrder(f.grid);
        lastRefreshNodes = nodes;
        lastRefreshDepth = f.depth;
      }
      // First unknown cell in the current BP order (most certain first).
      let cell = -1;
      for (let k = 0; k < order.length; k++) {
        if (f.grid[order[k]] === -1) { cell = order[k]; break; }
      }
      if (cell === -1) return { solved: true, exhausted: false, grid: f.grid, nodes };
      f.cell = cell;
      f.firstVal = belief[cell] >= 0.5 ? 1 : 0;
      f.stage = 1;
    }
    if (f.stage === 1) {
      if (nodes >= nodeBudget) return { solved: false, exhausted: true, grid: partial, nodes };
      nodes++;
      const g = f.grid.slice();
      const lv = f.level.slice();
      g[f.cell] = f.firstVal;
      lv[f.cell] = f.depth + 1;
      stack.push({ grid: g, level: lv, depth: f.depth + 1, dirty: [Math.floor(f.cell / W), H + (f.cell % W)], stage: 0, cell: -1, firstVal: 1 });
      f.stage = 2;
    } else {
      stack.pop();
      if (nodes >= nodeBudget) return { solved: false, exhausted: true, grid: partial, nodes };
      nodes++;
      const g = f.grid.slice();
      const lv = f.level.slice();
      g[f.cell] = 1 - f.firstVal;
      lv[f.cell] = f.depth + 1;
      stack.push({ grid: g, level: lv, depth: f.depth + 1, dirty: [Math.floor(f.cell / W), H + (f.cell % W)], stage: 0, cell: -1, firstVal: 1 });
    }
  }
  return { solved: false, exhausted: false, grid: partial, nodes };
}

// ---------------------------------------------------------------------- main
function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';

  const ids = readdirSync(inputDir)
    .filter((name) => {
      try { return statSync(join(inputDir, name)).isDirectory(); } catch { return false; }
    })
    .sort();

  const puzzles = ids.map((id) => {
    const p = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    return { id, ...p, size: p.W * p.H };
  });
  // Smallest first so easy points are banked; output order is per-id anyway.
  const order = puzzles.slice().sort((a, b) => a.size - b.size || (a.id < b.id ? -1 : 1));

  const PASS1_NODES = 800;
  const PASS2_NODES = 800;
  const results = new Map();
  for (const p of order) {
    results.set(p.id, searchPuzzle(p, PASS1_NODES));
  }
  // Pass 2: only for smaller puzzles. A large puzzle that pass 1 could not
  // solve needs far more nodes than any affordable budget (practice: the
  // 60x60+ puzzles need >30,000 nodes); a second expensive dive on them
  // would only burn wall time, so skip it.
  for (const p of order) {
    const r = results.get(p.id);
    if (!r.solved && p.W * p.H <= 2500) results.set(p.id, searchPuzzle(p, PASS2_NODES));
  }

  for (const p of puzzles) {
    const r = results.get(p.id);
    const grid = r.grid;
    const lines = [];
    for (let y = 0; y < p.H; y++) {
      let s = '';
      const base = y * p.W;
      for (let x = 0; x < p.W; x++) s += grid[base + x] === 1 ? '#' : '.';
      lines.push(s);
    }
    const dir = join(outputDir, p.id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'solution.txt'), lines.join('\n') + '\n', 'utf8');
  }
}

const isMain = process.argv[1] !== undefined &&
  (process.argv[1].endsWith('/main.ts') || process.argv[1].endsWith('\\main.ts') ||
   process.argv[1] === 'main.ts');
if (isMain) main();

export { solveLine, parsePuzzle, searchPuzzle, makeLineWorkspace, lineMarginals, makeFloatWorkspace, computeBeliefs, propagate };
