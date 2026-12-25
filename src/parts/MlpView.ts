import * as THREE from 'three';
import { Tag } from '../engine/text.ts';
import { theme } from '../engine/theme.ts';
import { clamp01, lerp, smooth, stagger } from '../engine/timeline.ts';
import { Cells, IDENTITY, valueColor } from '../objects/Cells.ts';
import { disc, net } from './shapes.ts';

const LINKED = 3;

/** The MLP, opened: each token's small network grows into its two ends and a row of neurons between them. */
export class MlpView {
  private readonly icons: Cells; private readonly links: Cells; private readonly dots: Cells; private readonly names: Tag[];
  private readonly violet = new THREE.Color(theme.w); private readonly c = new THREE.Color(); private readonly p = new THREE.Vector3();
  private readonly a = new THREE.Vector3(); private readonly b = new THREE.Vector3();
  private readonly rows: number; private readonly cols: number;

  constructor(parent: THREE.Object3D, names: string[], neurons: number) {
    this.rows = names.length; this.cols = neurons;
    this.icons = new Cells(parent, this.rows, { shape: net(3.2 / 1.16) });
    // Per token: lines from both ends to the most active neurons only, so the rows stay apart; then the neurons and the two ends.
    this.links = new Cells(parent, this.rows * LINKED * 2, { plain: true }); this.dots = new Cells(parent, this.rows * (neurons + 2), { shape: disc() });
    this.names = names.map((t) => new Tag(parent, t, 0.8));
  }

  /** `open` 0: the small networks used in the model. 1: apart, with `values` (after GELU, so from 0 up) as the size of each neuron. */
  update(values: number[][], at: THREE.Vector3Like, rowY: (i: number) => number, open: number, show: number, max: number, camera: THREE.Camera) {
    const { p, a, b, c } = this, o = smooth(open), PITCH = 0.46, half = (this.cols * PITCH) / 2;
    for (let t = 0; t < this.rows; t++) {
      const y = at.y + rowY(t), m = show * (1 - smooth(open * 3));
      if (m < 0.002) this.icons.hide(t); else this.icons.put(t, p.set(at.x, y, at.z), IDENTITY, 3.2 * m, 1.16 * m, 1.16 * m, this.violet, 0, 0.9);
      const end = lerp(1.2, half + 1.1, o), shown = show * smooth(open * 3);
      for (let i = 0; i < this.cols; i++) {
        const k = t * this.cols + i, fromMiddle = Math.abs(i - (this.cols - 1) / 2) / (this.cols / 2), on = show * smooth((o * 1.25 - fromMiddle) * 4);
        const x = at.x + (i - (this.cols - 1) / 2) * PITCH, lit = stagger(clamp01(open * 2 - 1), i, this.cols, 0.4), v = (Math.max(0, values[t][i]) / max) * lit;
        const d = on * (0.26 + 0.66 * Math.min(1, v));
        if (on < 0.004) this.dots.hide(k); else this.dots.put(k, p.set(x, y, at.z + 0.05 + 0.25 * Math.min(1, v)), IDENTITY, d, d, 0.2, valueColor(this.violet, v * max, max, c, false), 0, 0.85 + 0.6 * Math.min(1, v));
      }
      const strongest = values[t].map((v, i) => [v, i]).sort((x, y) => y[0] - x[0]).slice(0, LINKED), wired = show * smooth(open * 2.5 - 1.3);
      strongest.forEach(([v, i], r) => {
        for (let side = 0; side < 2; side++) {
          const n = (t * LINKED + r) * 2 + side;
          if (wired < 0.004) this.links.hide(n);
          else this.links.line(n, a.set(at.x + (side ? end : -end), y, at.z - 0.1), b.set(at.x + (i - (this.cols - 1) / 2) * PITCH, y + (r - 1) * 0.36, at.z - 0.1), 0.035, this.violet, wired, 0.6 - 0.55 * Math.min(1, v / max), 0.8);
        }
      });
      for (let side = 0; side < 2; side++) {
        const k = this.rows * this.cols + t * 2 + side;
        if (shown < 0.004) this.dots.hide(k); else this.dots.put(k, p.set(at.x + (side ? end : -end), y, at.z), IDENTITY, shown, shown, 0.4, this.violet, 0, 0.9);
      }
      this.names[t].place(p.set(at.x - half - 2.3, y, at.z), smooth(open * 3 - 2) * show, camera, 'right');
    }
    this.icons.commit(); this.links.commit(); this.dots.commit();
  }
}
