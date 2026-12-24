import * as THREE from 'three';
import { Tag } from '../engine/text.ts';
import { theme } from '../engine/theme.ts';
import { clamp01, lerp, smooth, stagger } from '../engine/timeline.ts';
import { Cells, IDENTITY, valueColor } from '../objects/Cells.ts';
import { narrow, widen } from './shapes.ts';

/** The MLP, opened: the two halves of each token's diamond move apart and show the neurons between them. */
export class MlpView {
  private readonly wides: Cells; private readonly narrows: Cells; private readonly cells: Cells; private readonly names: Tag[];
  private readonly violet = new THREE.Color(theme.w); private readonly c = new THREE.Color(); private readonly p = new THREE.Vector3();
  private readonly rows: number; private readonly cols: number;

  constructor(parent: THREE.Object3D, names: string[], neurons: number) {
    this.rows = names.length; this.cols = neurons;
    this.wides = new Cells(parent, this.rows, { shape: widen() }); this.narrows = new Cells(parent, this.rows, { shape: narrow() });
    this.cells = new Cells(parent, this.rows * neurons, { plain: true });
    this.names = names.map((t) => new Tag(parent, t, 0.8));
  }

  /** `open` 0: closed diamonds of the size used in the model. 1: apart, with `values` (after GELU, so from 0 up) between them. */
  update(values: number[][], at: THREE.Vector3Like, rowY: (i: number) => number, open: number, show: number, max: number, camera: THREE.Camera) {
    const { p, c } = this, o = smooth(open), PITCH = 0.4, half = (this.cols * PITCH) / 2;
    for (let t = 0; t < this.rows; t++) {
      const y = at.y + rowY(t), w = lerp(1.6, 2.2, o) * show, h = 1.16 * show;
      if (show < 0.002) { this.wides.hide(t); this.narrows.hide(t); } else {
        this.wides.put(t, p.set(at.x - lerp(0.8, half + 1.15, o), y, at.z), IDENTITY, w, h, h, this.violet, 0, 0.9);
        this.narrows.put(t, p.set(at.x + lerp(0.8, half + 1.15, o), y, at.z), IDENTITY, w, h, h, this.violet, 0, 0.9);
      }
      for (let i = 0; i < this.cols; i++) {
        const k = t * this.cols + i, fromMiddle = Math.abs(i - (this.cols - 1) / 2) / (this.cols / 2), on = show * smooth((o * 1.25 - fromMiddle) * 4);
        if (on < 0.004) { this.cells.hide(k); continue; }
        const v = Math.max(0, values[t][i]), lit = stagger(clamp01(open * 2 - 1), i, this.cols, 0.4), d = 0.35 + Math.min(v, max * 1.5) * 1.6 * lit;
        this.cells.put(k, p.set(at.x + (i - (this.cols - 1) / 2) * PITCH, y, at.z + d / 2 - 0.2), IDENTITY, 0.34 * on, 1.14 * on, d, valueColor(this.violet, v * lit, max, c, false));
      }
      this.names[t].place(p.set(at.x - half - 2.6, y, at.z), smooth(open * 3 - 2) * show, camera, 'right');
    }
    this.wides.commit(); this.narrows.commit(); this.cells.commit();
  }
}
