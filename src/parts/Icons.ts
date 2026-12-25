import * as THREE from 'three';
import { theme } from '../engine/theme.ts';
import { Cells, IDENTITY } from '../objects/Cells.ts';
import { bridge, comb, drawer, fork, lattice, funnel, net, pellet, plusRing, staircase, washer } from './shapes.ts';

/** How often each solid is needed for one icon. */
const NEEDS = {
  norm: { washer: 1 }, qkv: { block: 3 }, softmax: { funnel: 1 }, attention: { staircase: 4 }, add: { plus: 1 }, mlp: { net: 1 }, cache: { drawer: 4 }, latent: { pellet: 1 }, indexer: { comb: 1 }, full: { lattice: 1 }, cross: { bridge: 1 }, router: { fork: 1 },
} as const;
export type IconKind = keyof typeof NEEDS;
type Solid = 'washer' | 'block' | 'funnel' | 'staircase' | 'plus' | 'net' | 'drawer' | 'pellet' | 'comb' | 'lattice' | 'bridge' | 'fork';
const MAKE: Record<Solid, (() => THREE.BufferGeometry) | undefined> = { washer, block: undefined, funnel, staircase: () => staircase(6), plus: plusRing, net: () => net(1.25), drawer, pellet, comb, lattice, bridge, fork };

export interface IconState { x: number; y: number; z?: number; /** Height; every icon fits a square of this size. */ size: number; dim?: number; gain?: number; /** One colour for the whole icon instead of its own. */ color?: THREE.Color }

/** Small versions of the parts, as many as a scene needs: `new Icons(root, ['attention', 'mlp', …])`, then `put(0, …)`. */
export class Icons {
  private readonly solids = new Map<Solid, Cells>();
  private readonly slots: Array<{ kind: IconKind; first: Map<Solid, number> }>;
  private readonly hue = Object.fromEntries((['x', 'w', 'q', 'k', 'v', 's', 'ink'] as const).map((h) => [h, new THREE.Color(theme[h])])) as Record<'x' | 'w' | 'q' | 'k' | 'v' | 's' | 'ink', THREE.Color>;
  private readonly p = new THREE.Vector3();

  constructor(parent: THREE.Object3D, kinds: IconKind[]) {
    const count = new Map<Solid, number>();
    this.slots = kinds.map((kind) => {
      const first = new Map<Solid, number>();
      for (const [solid, n] of Object.entries(NEEDS[kind]) as Array<[Solid, number]>) { first.set(solid, count.get(solid) ?? 0); count.set(solid, (count.get(solid) ?? 0) + n); }
      return { kind, first };
    });
    for (const [solid, n] of count) { const make = MAKE[solid]; this.solids.set(solid, new Cells(parent, n, make ? { shape: make() } : {})); }
  }

  private draw(i: number, solid: Solid, n: number, x: number, y: number, z: number, sx: number, sy: number, sz: number, color: THREE.Color, gain = 1) {
    const s = this.state, k = s.size, slot = this.slots[i].first.get(solid)! + n;
    const cells = this.solids.get(solid)!;
    if (k < 0.004) { cells.hide(slot); return; }
    cells.put(slot, this.p.set(s.x + x * k, s.y + y * k, (s.z ?? 0) + z * k), IDENTITY, sx * k, sy * k, sz * k, s.color ?? color, s.dim ?? 0, gain * (s.gain ?? 0.9));
  }
  private state: IconState = { x: 0, y: 0, size: 0 };

  put(i: number, s: IconState) {
    this.state = s;
    const h = this.hue;
    switch (this.slots[i].kind) {
      case 'norm': this.draw(i, 'washer', 0, 0, 0, 0, 0.3, 0.9, 0.9, h.x, 0.8); break;
      case 'qkv': [h.q, h.k, h.v].forEach((c, n) => this.draw(i, 'block', n, (n - 1) * 0.33, 0, 0, 0.26, 0.8, 0.4, c)); break;
      case 'softmax': this.draw(i, 'funnel', 0, 0, 0, 0, 1, 0.9, 0.9, h.s); break;
      case 'attention': for (let n = 0; n < 4; n++) this.draw(i, 'staircase', n, -0.06 + n * 0.05, -0.06 + n * 0.05, 0.15 - n * 0.14, 0.88, 0.88, 0.08, h.s, n % 2 ? 0.6 : 0.95); break;
      case 'add': this.draw(i, 'plus', 0, 0, 0, 0, 0.8, 0.8, 0.8, h.ink); break;
      case 'mlp': this.draw(i, 'net', 0, 0, 0, 0, 1.05, 0.84, 0.84, h.w); break;
      case 'cache': for (let n = 0; n < 4; n++) this.draw(i, 'drawer', n, n % 2 ? 0.25 : -0.25, n < 2 ? 0.23 : -0.23, 0, 0.47, 0.43, 0.5, n < 2 ? h.k : h.v); break;
      case 'latent': this.draw(i, 'pellet', 0, 0, 0, 0, 0.75, 0.9, 0.9, h.w); break;
      case 'full': this.draw(i, 'lattice', 0, 0, 0, 0, 0.92, 0.92, 0.5, h.s); break;
      case 'cross': this.draw(i, 'bridge', 0, 0, 0, 0, 0.92, 0.92, 0.7, h.s); break;
      case 'router': this.draw(i, 'fork', 0, 0, 0, 0, 0.95, 0.95, 0.95, h.w); break;
      case 'indexer': this.draw(i, 'comb', 0, 0, 0, 0, 0.95, 0.9, 0.9, h.s); break;
    }
  }
  hide(i: number) { this.put(i, { x: 0, y: 0, size: 0 }); }
  commit() { for (const c of this.solids.values()) c.commit(); }
}
