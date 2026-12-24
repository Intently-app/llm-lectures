import * as THREE from 'three';
import { fmt } from '../engine/text.ts';
import { theme } from '../engine/theme.ts';
import { lerp, smooth, stagger } from '../engine/timeline.ts';
import { Cells, IDENTITY, needsDarkText, valueColor } from '../objects/Cells.ts';

export interface NetState {
  /** Middle of the T × T square. Row 0 is on top, column 0 on the left. */
  x: number; y: number; z: number;
  /** Distance between columns and between rows. Rows usually lie on the token lines. */
  dx: number; dy: number;
  /** 0 hidden, 1 shown; rows appear from top to bottom. */
  show: number;
  /** 0: closed cells, like the matrices in the attention lecture. 1: beads on wires, so you see what is connected. */
  weave?: number;
  /** Strength of the printed weights, 0 to 1. */
  numbers?: number;
  dim?: (row: number, column: number) => number;
  gain?: number;
  /** Column colours, to follow single tokens. Without it, keys are blue, values pink and weights mint. */
  tokens?: THREE.Color[];
}

/**
 * Attention, drawn as what it does. Each token's query runs along its row; each token's key and value run down its
 * column; they meet only at earlier tokens, which gives the staircase. The bead at a crossing is the attention weight.
 */
export class AttentionNet {
  readonly T: number;
  private readonly beads: Cells;
  private readonly wires: Cells;
  private readonly per: number;
  private readonly mint = new THREE.Color(theme.s); private readonly q = new THREE.Color(theme.q);
  private readonly k = new THREE.Color(theme.k); private readonly v = new THREE.Color(theme.v);
  private readonly c = new THREE.Color(); private readonly p = new THREE.Vector3();
  private readonly a = new THREE.Vector3(); private readonly b = new THREE.Vector3();

  constructor(parent: THREE.Object3D, count: number, T: number, opts: { text?: boolean } = {}) {
    this.T = T;
    this.per = (T * (T + 1)) / 2;
    this.beads = new Cells(parent, count * this.per, { text: opts.text });
    this.wires = new Cells(parent, count * T * 3, { plain: true });
  }

  /** Where the weight of row i (who looks) on column j (looked at) sits. */
  at(s: NetState, i: number, j: number, out: THREE.Vector3) {
    return out.set(s.x + (j - (this.T - 1) / 2) * s.dx, s.y + ((this.T - 1) / 2 - i) * s.dy, s.z);
  }

  put(n: number, weights: number[][], s: NetState) {
    const { T, p, a, b, c } = this, weave = s.weave ?? 0, small = Math.min(s.dx, s.dy);
    for (let i = 0; i < T; i++) {
      const on = stagger(s.show, i, T, 0.5);
      for (let j = 0; j <= i; j++) {
        const cell = n * this.per + (i * (i + 1)) / 2 + j, v = weights[i][j], dim = s.dim?.(i, j) ?? 0;
        if (on < 0.002) { this.beads.hide(cell); continue; }
        // Closed cells fill the grid; beads grow with the square root of the weight, so area shows the weight.
        const bead = small * (0.2 + 0.66 * Math.sqrt(v)), w = lerp(s.dx * 0.92, bead, weave) * on, h = lerp(s.dy * 0.92, bead, weave) * on;
        const d = lerp(0.25 + v * 0.7, bead, weave) * lerp(1, Math.min(1, small), weave);
        this.at(s, i, j, p).z += lerp(d / 2, 0, weave);
        this.beads.put(cell, p, IDENTITY, w, h, d * on, s.tokens && weave > 0.5 ? c.copy(s.tokens[j]) : valueColor(this.mint, v, 1, c, false), dim, s.gain ?? 1);
        this.beads.label(cell, fmt(Math.round(v * 100) / 100), p, IDENTITY, d / 2 + 0.02, (s.numbers ?? 0) * (1 - dim), s.dx * 0.86, needsDarkText(v, 1));
      }
      // The query runs along the row, the key and the value come down the column.
      const wire = (n * T + i) * 3, w = 0.055 * Math.sqrt(small), across = smooth(weave) * on, down = smooth(weave) * smooth(s.show), dim = s.dim?.(i, i) ?? 0;
      if (across < 0.002) { this.wires.hide(wire); this.wires.hide(wire + 1); this.wires.hide(wire + 2); continue; }
      this.at(s, i, 0, a).x -= s.dx * 0.5; this.at(s, i, i, b);
      this.wires.line(wire, a, b, w * 1.3, s.tokens?.[i] ?? this.q, across, dim, 0.8);
      for (let kv = 0; kv < 2; kv++) {
        const off = s.tokens ? 0 : (kv ? 1 : -1) * w * 0.9;
        this.at(s, i, i, a).x += off; this.at(s, T - 1, i, b).x += off;
        if (i === T - 1 || (s.tokens && kv)) this.wires.hide(wire + 1 + kv);
        else this.wires.line(wire + 1 + kv, a, b, w * 1.3, s.tokens?.[i] ?? (kv ? this.v : this.k), down, dim, 0.8);
      }
    }
  }

  hide(n: number) {
    for (let i = 0; i < this.per; i++) this.beads.hide(n * this.per + i);
    for (let i = 0; i < this.T * 3; i++) this.wires.hide(n * this.T * 3 + i);
  }
  commit() { this.beads.commit(); this.wires.commit(); }
}
