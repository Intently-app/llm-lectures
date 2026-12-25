import * as THREE from 'three';
import { fmt, Tag, type TextRun } from '../engine/text.ts';
import { fonts, theme, type Hue } from '../engine/theme.ts';
import { clamp01, lerp, smooth, stagger, type Shot } from '../engine/timeline.ts';
import { Cells, IDENTITY, valueColor } from '../objects/Cells.ts';
import { AttentionNet, type NetState } from './AttentionNet.ts';
import { drawer, funnel, narrow, plusRing, staircase, washer, widen } from './shapes.ts';

/** Written by tools/export_series.py overview: one short sentence through the real GPT-2. */
export interface MachineData {
  tokens: string[]; ids: number[]; layer: number; head: number;
  wte: number[][]; wpe: number[][];
  /** [layer][head][token that looks][token looked at] */
  attention: number[][][][];
  /** Scores before softmax: last token, `layer`, `head`. */
  scores: number[];
  /** First 40 neurons of the MLP in `layer`, after GELU, for every token. */
  neurons: number[][];
  next: Array<{ token: string; p: number }>;
}

// The model lies along x: text on the left, the next word on the right. One line per token.
// The first block is open, so its parts can be seen; the other eleven are small copies of it.
const LANE = 1.5, T = 6, CELL = 0.55;
export const laneY = (i: number) => ((T - 1) / 2 - i) * LANE;
/** Where everything is, for cameras and for things held in front of the model. `z` is the depth of the open parts. */
export const AT = {
  words: -46, ids: -41.6, table: -39.2, vectors: -37.4, lanes: -28.4,
  norm1: -26.2, qkv: -24.2, softmax: -21.9, attention: -16.9, add1: -12, norm2: -10.3, mlp: -7.8, add2: -4.8,
  copies: -0.9, step: 2.6, end: 27.4, unembed: 30.2, softmax2: 32.8, next: 40.6, loop: 50.6, z: 2.2, front: 16,
} as const;
const BLOCKS = 12, COPIES = BLOCKS - 1, SMALL = 0.62, PER_SHARE = 130;
const copyX = (b: number) => AT.copies + b * AT.step;

export type PartId = 'tokens' | 'embeddings' | 'attention' | 'softmax' | 'heads' | 'mlp' | 'next' | 'cache';
/** The map: lecture number, name, where the name stands, and where its line starts (if not in the middle) and ends. */
export const PARTS: Record<PartId, { n: number; name: string; x: number; y: number; from?: number; to: [number, number] }> = {
  tokens: { n: 2, name: 'Tokens', x: AT.words, y: 7.8, to: [AT.words, 4.9] },
  embeddings: { n: 3, name: 'Embeddings and position', x: -34.4, y: 10.6, to: [-34.4, 4.9] },
  softmax: { n: 5, name: 'Softmax', x: -23, y: 7.8, to: [AT.softmax, 4.9] },
  attention: { n: 4, name: 'Attention', x: -17, y: 10.6, to: [-18.6, 6.3] },
  heads: { n: 6, name: 'Many heads', x: -8.6, y: 7.8, from: -12.4, to: [-15.2, 4.5] },
  mlp: { n: 7, name: 'MLP', x: AT.mlp, y: -7.6, to: [AT.mlp, -4.7] },
  next: { n: 8, name: 'The next word', x: 42, y: 7.8, to: [42, 4.9] },
  cache: { n: 9, name: 'KV cache', x: AT.attention, y: -11.4, to: [AT.attention, -9] },
};
/** The camera that shows the whole model. */
export const WHOLE: Shot = { x: -4.2, y: 0.8, z: 0, r: 134, az: -13, el: 11 };

/** The parts of the open block, in the order the data meets them. */
export const TOUR: Array<{ runs: TextRun[]; x: number; wide: number }> = [
  { runs: [{ text: 'norm', color: theme.x }], x: AT.norm1, wide: 1 },
  { runs: [{ text: 'queries', color: theme.q }, { text: ', ' }, { text: 'keys', color: theme.k }, { text: ', ' }, { text: 'values', color: theme.v }], x: AT.qkv, wide: 1.6 },
  { runs: [{ text: 'softmax', color: theme.s }], x: AT.softmax, wide: 1.6 },
  { runs: [{ text: 'attention', color: theme.s }], x: AT.attention, wide: 4.4 },
  { runs: [{ text: 'add', color: theme.ink }], x: AT.add1, wide: 1 },
  { runs: [{ text: 'norm', color: theme.x }], x: AT.norm2, wide: 1 },
  { runs: [{ text: 'MLP', color: theme.w }], x: AT.mlp, wide: 2 },
  { runs: [{ text: 'add', color: theme.ink }], x: AT.add2, wide: 1 },
];

/** Every number runs from 0 to 1 unless noted. */
export interface MachineState {
  /** Words of the sentence, the question mark, and the move from one line of text to one line per token. */
  words: number; ask: number; stack: number;
  /** The rest of the model, built from left to right. */
  build: number;
  ids: number; emb: number; pos: number;
  /** A pulse through the open block, with the name of each part as it passes. */
  tour: number;
  /** A pulse through all twelve blocks. */
  flow: number;
  next: number; loop: number; cached: number;
  /** Names of the lectures. */
  map: number;
  /** Everything steps back while a part is held in front of it. */
  back: number;
  /** How strongly each part is lit; parts that are not listed use `rest`. */
  lit?: Partial<Record<PartId, number>>; rest: number;
  /** Shows only this part's lecture name instead of the whole map. */
  only?: PartId;
  /** The front head's net has been taken out, to be shown elsewhere. */
  netOut?: number;
}
export const COMPLETE: MachineState = { words: 1, ask: 0, stack: 1, build: 1, ids: 1, emb: 1, pos: 1, tour: 0, flow: 0, next: 1, loop: 1, cached: 1, map: 0, back: 0, rest: 1 };

/** The whole of GPT-2 small as one object. Lecture 0 flies through it; the lecture about each part opens on it. */
export class Machine {
  readonly group = new THREE.Group();
  readonly names: string[];
  readonly headNet: NetState = { x: AT.attention, y: 0, z: AT.z + 0.25, dx: 1.2, dy: LANE, show: 1, weave: 1 };
  private readonly draw: (s: MachineState, camera: THREE.Camera) => void;

  constructor(parent: THREE.Object3D, data: MachineData) {
    const root = this.group;
    parent.add(root);
    const names = (this.names = data.tokens.map((t) => t.trim()));
    const hue = Object.fromEntries((['x', 'w', 'q', 'k', 'v', 's', 'z', 'p', 'mute', 'ink'] as Hue[]).map((h) => [h, new THREE.Color(theme[h])])) as Record<Hue, THREE.Color>;
    const p = new THREE.Vector3(), q = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Color(), c2 = new THREE.Color();
    const D = data.wte[0].length, W = data.next.length;
    const top = (m: number[][]) => m.flat().map(Math.abs).sort((x, y) => x - y)[Math.floor(m.flat().length * 0.96)];
    const sum = data.wte.map((r, t) => r.map((v, i) => v + data.wpe[t][i])), eMax = top(data.wte), pMax = top(data.wpe), sMax = top(sum);

    // --- Text, ids, embedding table, vectors, positions ------------------------------------------------------
    const plates = new Cells(root, T + 1, { text: true, slot: 560 });
    const idTags = data.ids.map((n) => new Tag(root, [{ text: `${n}`, font: fonts.mono }], 0.95));
    const table = new Cells(root, 1 + T, { plain: true }), picks = new Cells(root, T, { plain: true });
    const cells = new Cells(root, T * D, { plain: true }), places = new Cells(root, T * D, { plain: true });

    // --- The open block ------------------------------------------------------------------------------------------
    const lanes = new Cells(root, T * 3, { plain: true }), branches = new Cells(root, T * 6, { plain: true }), pulses = new Cells(root, T * 2);
    const norms = new Cells(root, T * 2, { shape: washer() }), adds = new Cells(root, T * 2, { shape: plusRing() });
    const chips = new Cells(root, T * 3), funnels = new Cells(root, T, { shape: funnel() });
    const cards = new Cells(root, 12, { shape: staircase(T) }), net = new AttentionNet(root, 1, T);
    const wides = new Cells(root, T, { shape: widen() }), narrows = new Cells(root, T, { shape: narrow() });
    const rack = new Cells(root, 8, { plain: true }), drawers = new Cells(root, (T + 1) * 2, { shape: drawer() });
    const tourTags = TOUR.map((t) => new Tag(root, t.runs, 1.25));

    // --- Eleven small copies ---------------------------------------------------------------------------------------
    const smallCards = new Cells(root, COPIES * 4, { shape: staircase(T) }), smallNet = new AttentionNet(root, COPIES, T);
    const smallWides = new Cells(root, COPIES * T, { shape: widen() }), smallNarrows = new Cells(root, COPIES * T, { shape: narrow() });
    const smallDrawers = new Cells(root, COPIES * 2, { shape: drawer() });

    // --- The next word, and the way back to the text ------------------------------------------------------------------
    const tail = new Cells(root, 2, { plain: true }), lastNorm = new Cells(root, 1, { shape: washer() }), lastFunnel = new Cells(root, 1, { shape: funnel() });
    const bars = new Cells(root, W), rays = new Cells(root, W, { plain: true });
    const words = data.next.map((t) => new Tag(root, t.token.trim(), 1)), odds = data.next.map((t) => new Tag(root, [{ text: `${fmt(t.p * 100, 1)}%`, color: theme.z, font: fonts.mono }], 0.85));
    const wire = new Cells(root, 4, { plain: true });
    const path = [[AT.loop, 0], [AT.loop, 13.8], [-51.4, 13.8], [-51.4, laneY(T)], [AT.words - 2.6, laneY(T)]].map(([x, y]) => new THREE.Vector3(x, y, 0));
    const lengths = path.slice(1).map((v, i) => v.distanceTo(path[i])), whole = lengths.reduce((x, y) => x + y, 0);

    const list = Object.entries(PARTS) as Array<[PartId, (typeof PARTS)[PartId]]>;
    const pins = new Cells(root, list.length, { plain: true });
    const mapTags = list.map(([, m]) => new Tag(root, [{ text: `${m.n}`, color: theme.z }, { text: `  ${m.name}` }], 2.3));

    const shown = (on: number) => smooth((on - 0.55) / 0.45);
    /** The lines come closer together after the open block. */
    const narrowY = (i: number) => laneY(i) * SMALL;

    this.draw = (s, camera) => {
      const built = (x: number) => smooth((s.build * 1.25 - (x - AT.lanes) / (AT.next + 8 - AT.lanes)) * 6);
      const light = (id: PartId) => s.lit?.[id] ?? s.rest;
      /** How far a part has faded: fully lit, not lit, or behind something held in front. */
      const fade = (id: PartId, base = 0) => Math.max(lerp(0.88, base, light(id)), s.back * 1.08);
      const plain = (base = 0) => Math.max(lerp(0.8, base, s.rest), s.back * 1.08);
      const tourX = s.tour > 0 && s.tour < 1 ? tourAt(s.tour) : -999;
      const flowing = s.flow > 0 && s.flow < 1, flowX = flowing ? lerp(AT.lanes, AT.end, s.flow) : -999;
      const near = (x: number, wide = 1) => Math.max(0, 1 - Math.abs(tourX - x) / wide, 1 - Math.abs(flowX - x) / wide);

      // --- The sentence: first from left to right, then one line per token ---------------------------
      for (let i = 0; i <= T; i++) {
        const extra = i === T, landed = smooth(s.loop * 5 - 4), on = extra ? Math.max(smooth(s.ask), landed) : stagger(s.words, i, T);
        if (on < 0.002) { plates.hide(i); continue; }
        const st = smooth(extra ? landed : stagger(s.stack, i, T, 0.4));
        p.set(AT.words + 2.4 + (i - T / 2) * 4.7, 0, 0).lerp(q.set(AT.words, laneY(i), 0), st);
        plates.put(i, p, IDENTITY, 4.4 * on, lerp(1.7, 1.2, st) * on, 0.6 * on, extra ? hue.z : hue.x, fade('tokens'), extra ? 0.95 : 0.5);
        plates.label(i, extra ? (landed > 0 ? data.next[0].token.trim() : '?') : names[i], p, IDENTITY, 0.32, shown(on) * lerp(0.4, 1, light('tokens')) * (1 - s.back * 0.85), 5.6, extra);
      }
      plates.commit();
      idTags.forEach((t, i) => t.place(p.set(AT.ids, laneY(i), 0.3), smooth(stagger(s.ids, i, T)) * lerp(0.35, 1, light('tokens')) * (1 - s.back * 0.85), camera));

      // --- Vectors: one row of the violet table per token, then the position on top ---------------------
      const ghost = built(AT.lanes) * 0.999, joined = smooth(s.pos * 4 - 3), tableH = 10.2;
      if (ghost < 0.002) table.hide(0); else table.put(0, p.set(AT.table, 0, -0.3), IDENTITY, 1.3 * ghost, tableH * ghost, 0.6, hue.w, Math.max(fade('embeddings', 0.25), lerp(0.55, 0, Math.min(1, s.emb * 3))), 0.6);
      for (let t = 0; t < T; t++) {
        const on = smooth(stagger(s.emb, t, T, 0.5) * 2), y = tableH / 2 - 0.2 - (data.ids[t] / 50257) * (tableH - 0.4);
        if (on < 0.002) { table.hide(1 + t); picks.hide(t); } else {
          table.put(1 + t, p.set(AT.table, y, 0.03), IDENTITY, 1.3 * on, 0.13, 0.12, hue.x, fade('embeddings'), 1.1);
          picks.line(t, a.set(AT.table + 0.65, y, 0.03), b.set(AT.vectors - 0.3, laneY(t), 0), 0.06, hue.x, on, fade('embeddings', 0.25));
        }
        for (let i = 0; i < D; i++) {
          const k = t * D + i, x = AT.vectors + i * CELL, here = stagger(s.emb, i + t * 2, D + T * 2, 0.6);
          if (ghost < 0.002) { cells.hide(k); places.hide(k); continue; }
          valueColor(hue.x, data.wte[t][i], eMax, c);
          if (joined > 0) c.lerp(valueColor(hue.x, sum[t][i], sMax, c2), joined);
          cells.put(k, p.set(x, laneY(t), 0), IDENTITY, CELL * 0.88 * ghost, 1.05 * ghost, 0.5 * ghost, c, Math.max(lerp(0.72, 0, here), fade('embeddings')));
          // The position comes from the front, is added, and stays visible as a thin strip below the vector.
          const come = smooth(s.pos * 3);
          if (come < 0.004) { places.hide(k); continue; }
          const strip = joined, z = lerp(lerp(5, 0.45, smooth(s.pos * 1.6 - 0.5)), 0.1, strip);
          places.put(k, p.set(x, laneY(t) - 0.62 * strip, z), IDENTITY, CELL * 0.88 * come, lerp(1.05, 0.16, strip) * come, lerp(0.25, 0.5, strip), valueColor(hue.p, data.wpe[t][i], pMax, c), fade('embeddings'));
        }
      }
      table.commit(); picks.commit(); cells.commit(); places.commit();

      // --- The stream: lines that run through everything. Each part reads from them and adds back -----------------
      const reach = lerp(AT.lanes, AT.end, smooth(s.build * 1.25)), turn = AT.add2 + 0.7, tight = AT.copies - 1.1;
      const piece = (n: number, x0: number, y0: number, x1: number, y1: number, w: number) => {
        if (reach <= x0) lanes.hide(n); else lanes.line(n, a.set(x0, y0, 0), b.set(x1, y1, 0), w, hue.x, clamp01((reach - x0) / (x1 - x0)), plain(0.35), 0.75);
      };
      const PULL = [[AT.norm1 - 1.2, AT.norm1 - 0.4, AT.add1 - 1, AT.add1], [AT.norm2 - 0.9, AT.norm2 - 0.2, AT.add2 - 1, AT.add2]];
      for (let i = 0; i < T; i++) {
        const y = laneY(i);
        piece(i * 3, AT.lanes, y, turn, y, 0.17); piece(i * 3 + 1, turn, y, tight, narrowY(i), 0.15); piece(i * 3 + 2, tight, narrowY(i), AT.end, narrowY(i), 0.12);
        PULL.forEach(([x0, x1, x2, x3], h) => {
          const on = built(x2), n = (i * 2 + h) * 3, dim = plain(0.3);
          if (on < 0.002) { branches.hide(n); branches.hide(n + 1); branches.hide(n + 2); return; }
          branches.line(n, a.set(x0, y, 0), b.set(x1, y, AT.z), 0.1, hue.x, on, dim, 0.7);
          branches.line(n + 1, a.set(x1, y, AT.z), b.set(x2, y, AT.z), 0.1, hue.x, on, dim, 0.7);
          branches.line(n + 2, a.set(x2, y, AT.z), b.set(x3, y, 0), 0.1, h ? hue.w : hue.s, on, dim, 0.8);
        });
      }
      lanes.commit(); branches.commit();

      // --- Parts of the open block ---------------------------------------------------------------------------------
      for (let i = 0; i < T; i++) {
        const y = laneY(i), z = AT.z;
        [AT.norm1, AT.norm2].forEach((x, h) => { const on = built(x); norms.put(i * 2 + h, p.set(x, y, z), IDENTITY, 0.36 * on, 1.05 * on, 1.05 * on, hue.x, plain(0.1), 0.7 + 0.7 * near(x)); });
        [AT.add1, AT.add2].forEach((x, h) => { const on = built(x); adds.put(i * 2 + h, p.set(x, y, 0.1), IDENTITY, 1.2 * on, 1.2 * on, 1 * on, hue.ink, plain(0.1), 0.85 + 0.6 * near(x)); });
        [hue.q, hue.k, hue.v].forEach((h, n) => { const x = AT.qkv + (n - 1) * 0.62, on = built(x); chips.put(i * 3 + n, p.set(x, y, z), IDENTITY, 0.44 * on, 1 * on, 0.7 * on, h, fade('attention'), 0.85 + 0.6 * near(AT.qkv, 1.4)); });
        const f = built(AT.softmax);
        funnels.put(i, p.set(AT.softmax, y, z), IDENTITY, 1.9 * f, 1.3 * f, 1.3 * f, hue.s, fade('softmax'), 0.8 + 0.6 * near(AT.softmax, 1.4));
        const m = built(AT.mlp), glow = 0.85 + 0.6 * near(AT.mlp, 1.8);
        wides.put(i, p.set(AT.mlp - 0.8, y, z), IDENTITY, 1.6 * m, 1.16 * m, 1.16 * m, hue.w, fade('mlp'), glow);
        narrows.put(i, p.set(AT.mlp + 0.8, y, z), IDENTITY, 1.6 * m, 1.16 * m, 1.16 * m, hue.w, fade('mlp'), glow);
      }
      norms.commit(); adds.commit(); chips.commit(); funnels.commit(); wides.commit(); narrows.commit();

      const at = this.headNet, stand = built(AT.attention), both = Math.max(light('attention'), light('heads'));
      for (let h = 0; h < 12; h++) {
        // Twelve heads, one behind the other: a pack of staircase cards.
        const on = stand, off = h * 0.13;
        cards.put(h, p.set(at.x + off, off, AT.z - 0.12 - h * 0.3), IDENTITY, at.dx * T * on, LANE * T * on, 0.14, hue.s, Math.max(lerp(0.86, h ? 0.35 : 0.8, h ? light('heads') : both), s.back * 1.08), (h % 2 ? 0.62 : 0.8) + 0.25 * near(at.x, 3.6));
      }
      cards.commit();
      net.put(0, data.attention[data.layer][data.head], { ...at, show: stand * (1 - (s.netOut ?? 0)), dim: () => fade('attention'), gain: 1 + 0.4 * near(at.x, 3.6) });
      net.commit();

      // --- KV cache: a rack below the attention it belongs to; one blue and one pink drawer per token -----------------------
      const RX = AT.attention, RY = -7.3, RW = (T + 1) * 1.15 + 0.3, RH = 2.9, frame = smooth(s.cached * 4), rackDim = fade('cache', 0.15);
      const bar = (n: number, x: number, y: number, w: number, h: number) => { if (frame < 0.002) rack.hide(n); else rack.put(n, p.set(RX + x, RY + y, AT.z), IDENTITY, w * frame, h * frame, 1.2, hue.mute, rackDim, 0.7); };
      bar(0, 0, RH / 2, RW, 0.12); bar(1, 0, 0, RW, 0.08); bar(2, 0, -RH / 2, RW, 0.12); bar(3, -RW / 2, 0, 0.12, RH); bar(4, RW / 2, 0, 0.12, RH);
      for (let n = 5; n < 8; n++) rack.hide(n);
      for (let i = 0; i <= T; i++) for (let kv = 0; kv < 2; kv++) {
        const on = i < T ? smooth((s.cached * 1.5 - 0.25 - i * 0.08) * 4) : 0, n = i * 2 + kv;
        if (on < 0.002) { drawers.hide(n); continue; }
        drawers.put(n, p.set(RX + (i - T / 2) * 1.15, RY + (kv ? -0.72 : 0.72), AT.z + lerp(3, 0.15, on)), IDENTITY, 1.02 * on, 1.28 * on, 1.1 * on, kv ? hue.v : hue.k, fade('cache'));
      }
      rack.commit(); drawers.commit();

      // --- Eleven small copies ----------------------------------------------------------------------------------------------------
      for (let k = 0; k < COPIES; k++) {
        const x = copyX(k), on = built(x), w = 1.5, h = LANE * SMALL * T, lift = 0.35 * near(x + 0.4, 1.8);
        for (let d = 0; d < 4; d++) smallCards.put(k * 4 + d, p.set(x + d * 0.07, d * 0.07, 0.5 - d * 0.22), IDENTITY, w * on, h * on, 0.1, hue.s, Math.max(lerp(0.86, d ? 0.35 : 0.78, d ? light('heads') : both), s.back * 1.08), (d % 2 ? 0.62 : 0.8) + lift);
        smallNet.put(k, data.attention[k + 1][data.head], { x, y: 0, z: 0.72, dx: w / T, dy: LANE * SMALL, show: on, weave: 0.5, dim: () => fade('attention'), gain: 1 + lift });
        for (let i = 0; i < T; i++) {
          const y = narrowY(i), n = k * T + i, m = x + 1.45;
          smallWides.put(n, p.set(m - 0.23, y, 0.3), IDENTITY, 0.46 * on, 0.74 * on, 0.74 * on, hue.w, fade('mlp'), 0.85 + lift);
          smallNarrows.put(n, p.set(m + 0.23, y, 0.3), IDENTITY, 0.46 * on, 0.74 * on, 0.74 * on, hue.w, fade('mlp'), 0.85 + lift);
        }
        for (let kv = 0; kv < 2; kv++) {
          const c0 = smooth((s.cached * 1.5 - 0.4 - k * 0.05) * 4);
          if (c0 < 0.002) smallDrawers.hide(k * 2 + kv);
          else smallDrawers.put(k * 2 + kv, p.set(x + (kv ? 0.42 : -0.42), -4, 0.4), IDENTITY, 0.78 * c0, 0.9 * c0, 0.8 * c0, kv ? hue.v : hue.k, fade('cache'));
        }
      }
      smallCards.commit(); smallNet.commit(); smallWides.commit(); smallNarrows.commit(); smallDrawers.commit();

      // --- A pulse on every line --------------------------------------------------------------------------------------------------------
      for (let i = 0; i < T; i++) {
        const last = i === T - 1, y = (x: number) => (x < turn ? laneY(i) : lerp(laneY(i), narrowY(i), clamp01((x - turn) / (tight - turn))));
        if (!flowing) pulses.hide(i); else pulses.put(i, p.set(flowX, y(flowX), 0), IDENTITY, 0.8, 0.5, 0.8, last ? hue.z : hue.x, 0, 1.3);
        if (tourX < -900) { pulses.hide(T + i); continue; }
        const [x0, x1, x2, x3] = PULL[tourX < AT.add1 + 0.5 ? 0 : 1], z = AT.z * (clamp01((tourX - x0) / (x1 - x0)) - clamp01((tourX - x2) / (x3 - x2)));
        pulses.put(T + i, p.set(tourX, laneY(i), z), IDENTITY, 0.5, 0.34, 0.5, last ? hue.z : hue.x, 0, 1.35);
      }
      pulses.commit();
      tourTags.forEach((t, i) => t.place(p.set(TOUR[i].x, 7.1, AT.z), smooth(near2(tourX, TOUR[i].x, TOUR[i].wide)), camera));

      // --- The next word: the last vector against the whole table, softmax, shares -----------------------------------------------------------
      const u = built(AT.unembed), f2 = built(AT.softmax2), y0 = narrowY(T - 1);
      if (u < 0.002) { tail.hide(0); tail.hide(1); lastNorm.hide(0); } else {
        tail.line(0, a.set(AT.end, y0, 0), b.set(AT.unembed, y0, 0), 0.14, hue.x, u, fade('next', 0.2), 0.8);
        tail.put(1, p.set(AT.unembed, 0, 0), IDENTITY, 1.3, 9 * u, 0.6, hue.w, fade('next', 0.25), 0.6);
        lastNorm.put(0, p.set(AT.end + 0.9, y0, 0), IDENTITY, 0.3 * u, 0.9 * u, 0.9 * u, hue.x, fade('next', 0.1), 0.8);
      }
      if (f2 < 0.002) lastFunnel.hide(0); else lastFunnel.put(0, p.set(AT.softmax2, 0, 0), IDENTITY, 2.7 * f2, 5.4 * f2, 5.4 * f2, hue.s, Math.min(fade('next'), fade('softmax')), 0.8);
      tail.commit(); lastNorm.commit(); lastFunnel.commit();
      data.next.forEach((t, i) => {
        const g = built(AT.next), on = stagger(s.next, i, W), y = laneY(i), len = Math.max(0.1, t.p * PER_SHARE * lerp(0.12, 1, on));
        if (g < 0.002) { bars.hide(i); rays.hide(i); } else {
          bars.put(i, p.set(AT.next + len / 2, y, 0), IDENTITY, len, 0.95 * g, 0.95 * g, hue.z, Math.max(fade('next'), lerp(0.72, i && s.loop > 0 ? 0.5 * smooth(s.loop * 6) : 0, on)), 0.92);
          rays.line(i, a.set(AT.softmax2 + 1.3, 0, 0), b.set(AT.next - 5.9, y, 0), 0.07, hue.x, Math.max(0.001, on), fade('next', 0.35));
        }
        const bright = lerp(0.35, 1, light('next'));
        words[i].place(p.set(AT.next - 0.5, y, 0.5), on * bright, camera, 'right');
        odds[i].place(p.set(AT.next + len + 0.4, y, 0.5), on * bright, camera, 'left');
      });
      bars.commit(); rays.commit();

      let gone = clamp01(s.loop * 1.2) * whole;
      lengths.forEach((len, i) => { wire.line(i, path[i], path[i + 1], 0.26, hue.z, clamp01(gone / len), Math.max(0.1, lerp(0.7, 0.1, s.rest))); gone = Math.max(0, gone - len); });
      wire.commit();

      // --- Names of the lectures --------------------------------------------------------------------------------------------------------------------
      list.forEach(([id, m], i) => {
        const on = s.only ? (s.only === id ? smooth(s.map) : 0) : stagger(s.map, m.n - 1, list.length), side = Math.sign(m.y);
        pins.line(i, a.set(m.from ?? m.x, m.y - side * 1.2, id === 'next' || id === 'tokens' || id === 'embeddings' ? 0 : AT.z), b.set(m.to[0], m.to[1], a.z), 0.14, hue.x, on, 0.2);
        mapTags[i].place(p.set(m.x, m.y + side * 0.1, a.z), on, camera);
      });
      pins.commit();
    };
  }

  update(s: MachineState, camera: THREE.Camera) { this.draw(s, camera); }
}

/** The pulse waits at each part of the open block, so there is time to name it. */
const tourAt = (t: number) => {
  const n = TOUR.length, k = Math.min(n - 1, Math.floor(t * n)), f = t * n - k, from = k ? TOUR[k - 1].x : AT.norm1 - 2;
  return lerp(from, TOUR[k].x, smooth(f * 2.2));
};
/** A name shows while the pulse is at its part. */
const near2 = (x: number, at: number, wide: number) => clamp01(1.6 - (Math.abs(x - at) / wide) * 1.6);
