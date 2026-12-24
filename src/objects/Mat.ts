import * as THREE from 'three';
import { fmt, nameRuns, Tag, type TextRun } from '../engine/text.ts';
import { theme, type Hue } from '../engine/theme.ts';
import { lerp, stagger } from '../engine/timeline.ts';
import { maxAbs, type Matrix } from '../math/linalg.ts';
import { Cells, needsDarkText, valueColor } from './Cells.ts';
import type { Pose } from './poses.ts';

export interface MatState {
  from: Pose;
  to?: Pose;
  /** 0 at `from`, 1 at `to`. */
  move?: number;
  /** 0 hidden, 1 shown; cells appear one after another. */
  show?: number;
  /** Per-cell version of `show`, when something else decides which cells exist yet. */
  cellShow?: (a: number, b: number) => number;
  dim?: (a: number, b: number) => number;
  glow?: (a: number, b: number) => number;
  values?: Matrix;
  /** Colour range per cell, when values change meaning (scores → probabilities). */
  maxAt?: (a: number, b: number) => number;
  /** Cells whose values run from 0 up: 0 is dark. */
  unsigned?: (a: number, b: number) => boolean;
  /** Thickness along the facing direction. */
  depth?: (a: number, b: number) => number;
  /** 0→1 turns each cell over once, to swap its value halfway without inventing in-between numbers. */
  flip?: (a: number, b: number) => number;
  bad?: (a: number, b: number) => number;
  tag?: number;
  /** Replaces the shape label, for a matrix that gains rows. */
  shape?: string;
}

/** A matrix of value blocks that can travel between poses, with a name and shape label. */
export class Mat {
  readonly rows: number; readonly cols: number;
  private readonly cells: Cells;
  private readonly base: Matrix;
  private readonly max: number;
  private readonly hue: THREE.Color;
  private readonly tag: Tag;
  private readonly label: (shape: string) => TextRun[];
  private readonly shape: string;
  private readonly p = new THREE.Vector3(); private readonly p2 = new THREE.Vector3();
  private readonly q = new THREE.Quaternion(); private readonly c = new THREE.Color();
  private readonly badHue = new THREE.Color(theme.bad);

  constructor(parent: THREE.Object3D, values: Matrix, hue: Hue, name: string, shape: string, max = maxAbs(values)) {
    this.base = values;
    this.rows = values.length; this.cols = values[0].length;
    this.max = max;
    this.hue = new THREE.Color(theme[hue]);
    this.cells = new Cells(parent, this.rows * this.cols, { text: true });
    this.shape = shape;
    this.label = (text) => [...nameRuns(name, theme[hue]), { text: `  ${text}`, color: theme.mute, size: 0.62, weight: 500 }];
    this.tag = new Tag(parent, this.label(shape), 0.95);
  }

  update(s: MatState, camera: THREE.Camera) {
    const { p, p2, q, c } = this;
    const values = s.values ?? this.base;
    const n = this.rows * this.cols;
    const mv = s.move ?? 0;
    let shown = 0;
    for (let a = 0; a < this.rows; a++) for (let b = 0; b < this.cols; b++) {
      const i = a * this.cols + b;
      const show = s.cellShow ? s.cellShow(a, b) : stagger(s.show ?? 1, i, n, 0.55);
      shown = Math.max(shown, show);
      if (show < 0.002) { this.cells.hide(i); continue; }
      s.from.at(a, b, p);
      q.copy(s.from.q);
      if (s.to && mv > 0) {
        const m = stagger(mv, i, n, 0.35);
        s.to.at(a, b, p2);
        p.lerp(p2, m);
        q.slerp(s.to.q, m);
      }
      const v = values[a][b];
      const dim = s.dim?.(a, b) ?? 0, bad = s.bad?.(a, b) ?? 0;
      const turn = s.flip ? Math.abs(Math.cos(Math.PI * s.flip(a, b))) : 1;
      const depth = (s.depth?.(a, b) ?? 0.32) * show;
      const max = s.maxAt?.(a, b) ?? this.max;
      valueColor(this.hue, Number.isFinite(v) ? v : -max, max, c, !s.unsigned?.(a, b));
      if (bad > 0) c.lerp(this.badHue, 0.3 * bad);
      this.cells.put(i, p, q, 0.92 * show, 0.92 * show * turn, depth, c, dim, 1 + (s.glow?.(a, b) ?? 0) * 0.55);
      this.cells.label(i, fmt(v), p, q, depth / 2 + 0.012, turn < 0.25 ? 0 : show * lerp(1, 0.16, dim), 0.88 * show, needsDarkText(v, max) && dim < 0.5);
    }
    this.cells.commit();

    // The name floats above it, wherever the matrix currently is.
    s.from.tag(p);
    if (s.to && mv > 0) p.lerp(s.to.tag(p2), stagger(mv, 0, 1, 0.35));
    this.tag.set(this.label(s.shape ?? this.shape));
    this.tag.place(p, shown * (s.tag ?? 1), camera);
  }
}

/** Token names along the rows or columns of a pose. */
export class TokenLabels {
  private readonly tags: Tag[];
  private readonly p = new THREE.Vector3();
  constructor(parent: THREE.Object3D, names: string[], height = 0.62) {
    this.tags = names.map((n) => new Tag(parent, n, height));
  }
  update(at: (i: number, out: THREE.Vector3) => THREE.Vector3, opacity: number, camera: THREE.Camera, anchor: 'center' | 'left' | 'right', strong?: (i: number) => number, rollDeg = 0) {
    this.tags.forEach((t, i) => {
      const s = strong ? strong(i) : 1;
      t.place(at(i, this.p), opacity * lerp(0.35, 1, s), camera, anchor, rollDeg);
    });
  }
}
