import * as THREE from 'three';
import { fmt, Tag } from '../engine/text.ts';
import { fonts, theme, tokenHues } from '../engine/theme.ts';
import { clamp01, lerp, smooth, stagger } from '../engine/timeline.ts';
import { Cells, IDENTITY, valueLift } from '../objects/Cells.ts';
import { funnel } from './shapes.ts';

/** Softmax, opened: uneven scores on the left, the funnel, and one column of height 1 on the right. */
export class SoftmaxView {
  private readonly bars: Cells; private readonly column: Cells; private readonly cone: Cells; private readonly line: Cells;
  private readonly names: Tag[]; private readonly shares: Tag[]; private readonly one: Tag; private readonly heads: Tag[];
  private readonly hues: THREE.Color[]; private readonly mint = new THREE.Color(theme.s); private readonly mute = new THREE.Color(theme.mute);
  private readonly p = new THREE.Vector3(); private readonly q = new THREE.Vector3();

  constructor(parent: THREE.Object3D, names: string[]) {
    const n = names.length;
    this.hues = names.map((_, i) => new THREE.Color(tokenHues[i % tokenHues.length]));
    this.bars = new Cells(parent, n, { text: true }); this.column = new Cells(parent, n);
    this.cone = new Cells(parent, 1, { shape: funnel() }); this.line = new Cells(parent, 1, { plain: true });
    this.names = names.map((t, i) => new Tag(parent, [{ text: t, color: tokenHues[i % tokenHues.length] }], 0.72));
    this.shares = names.map(() => new Tag(parent, ' ', 0.72));
    this.one = new Tag(parent, '100%', 0.85);
    this.heads = ['scores', 'shares'].map((t) => new Tag(parent, [{ text: t, color: theme.mute, weight: 500 }], 0.75));
  }

  /** `at` is the middle of the funnel. `show` 0→1: scores, then the funnel, then the column fills. */
  update(scores: number[], probs: number[], at: THREE.Vector3Like, show: number, camera: THREE.Camera) {
    const { p, q } = this, n = scores.length, PITCH = 1.3, H = 6.4, reach = Math.max(1, ...scores.map(Math.abs)), scale = 4.4 / reach, base = at.y + (Math.min(...scores) >= 0 ? -2.4 : Math.max(...scores) <= 0 ? 2.6 : 0), x0 = at.x - 4.1 - (n - 1) * PITCH, colX = at.x + 4.6;
    const low = Math.min(0, ...scores) * scale, lift = valueLift(camera, 1), f = smooth(show * 4 - 0.9);
    let below = at.y - H / 2;
    for (let i = 0; i < n; i++) {
      const on = stagger(clamp01(show * 3.2), i, n), x = x0 + i * PITCH, h = scores[i] * scale * on;
      if (on < 0.002) this.bars.hide(i); else {
        this.bars.put(i, p.set(x, base + h / 2, at.z), IDENTITY, 0.98 * on, Math.max(0.05, Math.abs(h)), 0.98 * on, this.hues[i]);
        this.bars.label(i, fmt(scores[i]), q.set(x, base + (h >= 0 ? h + lift : h - 0.45), at.z + 0.5), camera.quaternion, 0, on, 1.35);
      }
      this.names[i].place(p.set(x + 0.4, base + low - 1.25, at.z + 0.5), on, camera, 'right', 38);
      const up = stagger(clamp01(show * 2.4 - 1.25), i, n), part = probs[i] * H;
      if (up < 0.002) this.column.hide(i);
      else this.column.put(i, p.set(at.x + 1.7, at.y, at.z).lerp(q.set(colX, below + part / 2, at.z), up), IDENTITY, lerp(0.3, 1.5, up), Math.max(0.03, part - 0.05) * lerp(0.4, 1, up), lerp(0.3, 1.5, up), this.hues[i]);
      this.shares[i].set([{ text: `${Math.round(probs[i] * 100)}%`, font: fonts.mono }]);
      this.shares[i].place(p.set(colX + 1.15, below + part / 2, at.z), smooth(up * 3 - 2) * (part > 0.4 ? 1 : 0), camera, 'left');
      below += part;
    }
    if (f < 0.002) { this.cone.hide(0); this.line.hide(0); } else {
      this.cone.put(0, p.set(at.x, at.y, at.z), IDENTITY, 3.6 * f, 5.6 * f, 5.6 * f, this.mint, 0, 0.85);
      this.line.put(0, p.set((x0 + at.x - 4.1) / 2, base, at.z), IDENTITY, n * PITCH * f, 0.05, 0.05, this.mute, 0.3);
    }
    this.bars.commit(); this.column.commit(); this.cone.commit(); this.line.commit();
    this.one.place(p.set(colX, at.y + H / 2 + 0.75, at.z), smooth(show * 6 - 5), camera);
    this.heads[0].place(p.set((x0 + at.x - 4.1) / 2, base + Math.max(0, ...scores) * scale + 1, at.z), f, camera);
    this.heads[1].place(p.set(colX, at.y - H / 2 - 0.8, at.z), smooth(show * 6 - 5), camera);
  }
}
