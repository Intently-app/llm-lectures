import * as THREE from 'three';
import { fmt } from '../engine/text.ts';
import { theme, type Hue } from '../engine/theme.ts';
import { clamp01, smooth } from '../engine/timeline.ts';
import { maxAbs, type Matrix } from '../math/linalg.ts';
import { Cells, IDENTITY, needsDarkText, valueColor } from './Cells.ts';
import type { Box } from './poses.ts';

export interface MatmulState {
  /** 0→1 computes the results from top left to bottom right. */
  sweep: number;
  /** One result cell shown slowly. */
  focus?: {
    i: number; j: number;
    /** Light beams reach in from the left wall and the roof. */ beams: number;
    /** Products appear where the beams meet. */ products: number;
    /** Products slide forward and add up. */ sum: number;
  };
}

const lit = 0.34; // share of a cell's sweep during which its products are visible before they move

/** The inside of a matrix-multiplication box: products, beams and how far each result cell has got. */
export class Matmul {
  private readonly products: Cells;
  private readonly beams: Cells;
  private readonly box: Box;
  /** Replace these before `update` when the inputs change live. */
  L: Matrix; R: Matrix;
  private readonly max: number;
  private readonly hue: THREE.Color; private readonly hueL: THREE.Color; private readonly hueR: THREE.Color;
  private readonly p = new THREE.Vector3(); private readonly c = new THREE.Color();

  constructor(parent: THREE.Object3D, box: Box, L: Matrix, R: Matrix, hues: { left: Hue; right: Hue; out: Hue }) {
    this.box = box; this.L = L; this.R = R;
    this.products = new Cells(parent, box.I * box.J * box.K, { text: true });
    this.beams = new Cells(parent, box.K * 2, { plain: true });
    this.max = maxAbs(L.map((r) => r.map((v, k) => v * Math.max(...R[k].map(Math.abs)))));
    this.hue = new THREE.Color(theme[hues.out]); this.hueL = new THREE.Color(theme[hues.left]); this.hueR = new THREE.Color(theme[hues.right]);
  }

  /** 0→1 for one result cell within the sweep; several cells are in flight at once. */
  private progress(s: MatmulState, i: number, j: number) {
    const { I, J } = this.box;
    const order = (i * J + j) / (I * J - 1 || 1), width = 0.24;
    return clamp01((s.sweep * (1 + width) - order) / width);
  }

  /** How much of result cell (i, j) is there: pass to Mat as `cellShow`. */
  arrived = (s: MatmulState) => (i: number, j: number) => {
    const f = s.focus;
    const bySweep = smooth((this.progress(s, i, j) - 0.78) / 0.22);
    return f && f.i === i && f.j === j ? Math.max(bySweep, smooth((f.sum - 0.72) / 0.28)) : bySweep;
  };

  update(s: MatmulState) {
    const { box, p, c, L, R } = this;
    const f = s.focus;
    for (let i = 0; i < box.I; i++) for (let j = 0; j < box.J; j++) {
      const focused = !!f && f.i === i && f.j === j;
      const g = this.progress(s, i, j);
      let seen = smooth(g / lit), go = smooth((g - lit) / (1 - lit));
      if (focused && f.sum >= 1) seen = 0; // already added up before the sweep
      for (let k = 0; k < box.K; k++) {
        const n = (i * box.J + j) * box.K + k;
        let size = 0.42 * seen * (1 - smooth((go - 0.8) / 0.2)), travel = go, label = 0;
        if (focused && f.sum < 1) {
          const born = smooth(f.products * box.K - k);
          size = 0.8 * born * (1 - smooth((f.sum - 0.85) / 0.15));
          travel = smooth(f.sum);
          label = born * (1 - smooth(f.sum * 2.5));
        }
        if (size < 0.004) { this.products.hide(n); continue; }
        const v = L[i][k] * R[k][j];
        p.set(box.x(j), box.y(i), box.z(k) + (box.frontZ - box.z(k)) * travel);
        this.products.put(n, p, IDENTITY, size, size, size, valueColor(this.hue, v, this.max, c), 0, focused ? 1.25 : 1);
        this.products.label(n, fmt(v), p, IDENTITY, size / 2 + 0.012, label, 0.76, needsDarkText(v, this.max));
      }
    }
    this.products.commit();

    for (let k = 0; k < box.K; k++) {
      const grow = f ? smooth(f.beams) : 0, fade = f ? 1 - smooth(f.sum * 3) : 0;
      if (!f || grow * fade < 0.004) { this.beams.hide(k * 2); this.beams.hide(k * 2 + 1); continue; }
      const x0 = box.wallX, x1 = box.x(f.j), y0 = box.roofY, y1 = box.y(f.i), w = 0.07 * fade;
      const xe = x0 + (x1 - x0) * grow, ye = y0 + (y1 - y0) * grow;
      this.beams.put(k * 2, p.set((x0 + xe) / 2, y1, box.z(k)), IDENTITY, xe - x0, w, w, this.hueL, 0, 1.5);
      this.beams.put(k * 2 + 1, p.set(x1, (y0 + ye) / 2, box.z(k)), IDENTITY, w, y0 - ye, w, this.hueR, 0, 1.5);
    }
    this.beams.commit();
  }
}
