// Nonogram solver: depth-first search guided by belief propagation.
// Each line's weighted DP sums its block placements, each cell weighted by the other direction's belief: that gives
// exact forcing (a value no placement allows) and a message from the line to each of its cells. The search branches
// on the cell whose row and column messages agree most, likely value first. Near the end (few unknown cells left)
// it also probes every unknown cell both ways, which catches the small hard cores a guess can leave. Restarts with
// seeded noise bound the thrashing. Everything is budgeted by work, never by the clock, so runs are deterministic.
// Reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states: 0 unknown, 1 filled, 2 empty.
const FILL = 1, EMPTY = 2;
const PROBE_BELOW = 400; // probe every unknown cell once this few are left
const WORK_LIMIT = 4e6; // line DPs per puzzle before giving up on it (keeps the whole set inside the wall)

let F = new Float64Array(0), B = new Float64Array(0);
const WE = new Float64Array(80), WF = new Float64Array(80), FL = new Float64Array(80);
let work = 0;

class Out extends Error {}

/**
 * One line's weighted DP. idx: the line's cell indices; c: its clue; prior: the other direction's belief that each
 * cell is filled; msg: where this line's messages go; g: cell states; cross: dirty flags of the crossing lines.
 * Forces cells no placement leaves open. Returns false on contradiction.
 */
function line(idx: Int32Array, c: number[], prior: Float64Array, msg: Float64Array, g: Int8Array, cross: Uint8Array): boolean {
  if (++work > WORK_LIMIT) throw new Out();
  const n = idx.length, k = c.length, W = n + 1;
  if ((k + 1) * W > F.length) {
    F = new Float64Array((k + 1) * W);
    B = new Float64Array((k + 1) * W);
  }
  for (let i = 0; i < n; i++) {
    const s = g[idx[i]];
    let q = prior[idx[i]];
    q = q < 1e-6 ? 1e-6 : q > 1 - 1e-6 ? 1 - 1e-6 : q;
    WF[i] = s === EMPTY ? 0 : s === FILL ? 1 : q;
    WE[i] = s === FILL ? 0 : s === EMPTY ? 1 : 1 - q;
  }
  // F[j*W+i]: weight of the prefix [0,i) holding exactly blocks 0..j-1; B[j*W+i]: of [i,n) holding blocks j..k-1.
  F.fill(0, 0, (k + 1) * W);
  F[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let v = WE[i - 1] * F[j * W + i - 1];
      if (j > 0) {
        const a = i - c[j - 1];
        if (a >= 0) {
          let m = a === 0 ? (j === 1 ? 1 : 0) : WE[a - 1] * F[(j - 1) * W + a - 1];
          for (let t = a; t < i && m; t++) m *= WF[t];
          v += m;
        }
      }
      F[j * W + i] = v;
    }
  }
  if (!(F[k * W + n] > 0)) return false;
  B.fill(0, 0, (k + 1) * W);
  B[k * W + n] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let v = WE[i] * B[j * W + i + 1];
      if (j < k) {
        const b = i + c[j];
        if (b <= n) {
          let m = b === n ? (j === k - 1 ? 1 : 0) : WE[b] * B[(j + 1) * W + b + 1];
          for (let t = i; t < b && m; t++) m *= WF[t];
          v += m;
        }
      }
      B[j * W + i] = v;
    }
  }
  // Fill weight of each cell: every placement of every block, summed over the cells it covers (no cancellation,
  // so a zero is exact).
  FL.fill(0, 0, n);
  for (let j = 0; j < k; j++) {
    const L = c[j];
    for (let a = 0; a + L <= n; a++) {
      const b = a + L;
      let m = a === 0 ? (j === 0 ? 1 : 0) : WE[a - 1] * F[j * W + a - 1];
      if (!m) continue;
      m *= b === n ? (j === k - 1 ? 1 : 0) : WE[b] * B[(j + 1) * W + b + 1];
      for (let t = a; t < b && m; t++) m *= WF[t];
      if (m) for (let t = a; t < b; t++) FL[t] += m;
    }
  }
  for (let i = 0; i < n; i++) {
    let e = 0;
    if (WE[i]) for (let j = 0; j <= k; j++) e += F[j * W + i] * B[j * W + i + 1];
    e *= WE[i];
    const f = FL[i];
    if (!f && !e) return false;
    const cell = idx[i];
    if (g[cell]) continue;
    if (!f || !e) {
      g[cell] = f ? FILL : EMPTY;
      cross[i] = 1;
    } else {
      const rf = f / WF[i], re = e / WE[i];
      msg[cell] = rf / (rf + re);
    }
  }
  return true;
}

type State = { g: Int8Array; mr: Float64Array; mc: Float64Array };

class Solver {
  w: number; h: number; n: number;
  rows: number[][]; cols: number[][];
  rowIdx: Int32Array[]; colIdx: Int32Array[];
  scratch: Float64Array;
  fails = 0; budget = 0; attempt = 0; seed = 1;

  constructor(w: number, h: number, rows: number[][], cols: number[][]) {
    this.w = w; this.h = h; this.n = w * h; this.rows = rows; this.cols = cols;
    this.rowIdx = rows.map((_, y) => Int32Array.from({ length: w }, (_, x) => y * w + x));
    this.colIdx = cols.map((_, x) => Int32Array.from({ length: h }, (_, y) => y * w + x));
    this.scratch = new Float64Array(this.n);
  }

  /** Line solving to a fixed point from the dirty lines; `sweeps` full passes first refresh every message. */
  propagate(s: State, dr: Uint8Array, dc: Uint8Array, sweeps: number): boolean {
    for (let pass = 0; ; pass++) {
      const all = pass < sweeps;
      for (let y = 0; y < this.h; y++) {
        if (!all && !dr[y]) continue;
        dr[y] = 0;
        if (!line(this.rowIdx[y], this.rows[y], s.mc, s.mr, s.g, dc)) return false;
      }
      for (let x = 0; x < this.w; x++) {
        if (!all && !dc[x]) continue;
        dc[x] = 0;
        if (!line(this.colIdx[x], this.cols[x], s.mr, s.mc, s.g, dr)) return false;
      }
      // Rows' forcings were consumed by the columns above; columns' forcings leave rows dirty.
      if (!dr.includes(1) && pass >= sweeps - 1) return true;
    }
  }

  /** Copy the state, set cell i to v and propagate. */
  assume(s: State, i: number, v: number, sweeps: number, messages = true): State | null {
    const t = { g: s.g.slice(), mr: messages ? s.mr.slice() : this.scratch, mc: messages ? s.mc.slice() : this.scratch };
    t.g[i] = v;
    const dr = new Uint8Array(this.h), dc = new Uint8Array(this.w);
    dr[(i / this.w) | 0] = 1;
    dc[i % this.w] = 1;
    return this.propagate(t, dr, dc, sweeps) ? t : null;
  }

  /** Failed-literal probing, once few cells are unknown. Mutates s; false on contradiction. */
  probe(s: State): boolean {
    for (;;) {
      let unknown = 0;
      for (let i = 0; i < this.n; i++) if (!s.g[i]) unknown++;
      if (unknown === 0 || unknown > PROBE_BELOW) return true;
      let progress = false;
      for (let i = 0; i < this.n; i++) {
        if (s.g[i]) continue;
        const a = this.assume(s, i, FILL, 0, false) !== null;
        const b = this.assume(s, i, EMPTY, 0, false) !== null;
        if (!a && !b) return false;
        if (a && b) continue;
        s.g[i] = a ? FILL : EMPTY;
        const dr = new Uint8Array(this.h), dc = new Uint8Array(this.w);
        dr[(i / this.w) | 0] = 1;
        dc[i % this.w] = 1;
        if (!this.propagate(s, dr, dc, 0)) return false;
        progress = true;
      }
      if (!progress) return true;
    }
  }

  random(): number {
    this.seed = (Math.imul(this.seed, 1103515245) + 12345) >>> 0;
    return this.seed / 4294967296;
  }

  fail(): null {
    this.fails++;
    if (--this.budget < 0) throw 'restart';
    return null;
  }

  dfs(s: State): Int8Array | null {
    if (!this.probe(s)) return this.fail();
    let best = -1, bestConf = -1, bestVal = FILL;
    for (let i = 0; i < this.n; i++) {
      if (s.g[i]) continue;
      const a = s.mr[i] * s.mc[i], b = (1 - s.mr[i]) * (1 - s.mc[i]);
      const q = a / (a + b);
      const conf = Math.abs(q - 0.5) + (this.attempt ? 0.1 * this.random() : 0);
      if (conf > bestConf) {
        bestConf = conf;
        best = i;
        bestVal = q >= 0.5 ? FILL : EMPTY;
      }
    }
    if (best < 0) return s.g;
    for (const v of [bestVal, FILL + EMPTY - bestVal]) {
      const t = this.assume(s, best, v, 1);
      if (!t) {
        this.fail();
        continue;
      }
      const r = this.dfs(t);
      if (r) return r;
    }
    return null;
  }

  solve(): Int8Array {
    const n = this.n;
    const root: State = { g: new Int8Array(n), mr: new Float64Array(n).fill(0.5), mc: new Float64Array(n).fill(0.5) };
    let last = root;
    work = 0;
    try {
      if (!this.propagate(root, new Uint8Array(this.h).fill(1), new Uint8Array(this.w).fill(1), 10)) return root.g;
      for (this.attempt = 0; ; this.attempt++) {
        this.budget = 50 * 1.5 ** this.attempt;
        this.seed = this.attempt * 7919 + 1;
        last = { g: root.g.slice(), mr: root.mr.slice(), mc: root.mc.slice() };
        try {
          return this.dfs(last) ?? root.g;
        } catch (e) {
          if (e !== 'restart') throw e;
        }
      }
    } catch (e) {
      if (!(e instanceof Out)) throw e;
      return root.g; // out of work: answer the forced cells only
    }
  }
}

function parse(text: string): Solver {
  const lines = text.split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (s: string) => s.split(' ').map(Number).filter((x) => x > 0);
  return new Solver(w, h, lines.slice(1, 1 + h).map(clue), lines.slice(1 + h, 1 + h + w).map(clue));
}

for (const id of readdirSync(IN).sort()) {
  const p = parse(readFileSync(`${IN}/${id}/puzzle.txt`, 'utf8'));
  const g = p.solve();
  const out: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let s = '';
    for (let x = 0; x < p.w; x++) s += g[y * p.w + x] === FILL ? '#' : '.';
    out.push(s);
  }
  mkdirSync(`${OUT}/${id}`, { recursive: true });
  writeFileSync(`${OUT}/${id}/solution.txt`, out.join('\n') + '\n');
}
