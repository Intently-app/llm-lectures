import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { theme } from '../../engine/theme.ts';
import { lerp, smooth, stagger } from '../../engine/timeline.ts';
import { Cells, IDENTITY, valueLift } from '../../objects/Cells.ts';
import { TokenLabels } from '../../objects/Mat.ts';

/** Written by tools/export_gpt2.py from the real model. */
interface Gpt2 { prompt: string; tokens: string[]; layers: number; heads: number; attention: number[][][][]; next: Array<{ token: string; p: number }> }

const CARD = 5.6;            // distance between cards on the wall
const FRONT_Z = 26;          // where a head is held up for a closer look
const PREV = { l: 4, h: 11 }, INDUCTION = { l: 5, h: 5 }, LAYER = 5;
const SLAB = 1.1;
const NEXT_X = 60;

export const heads: Lesson = {
  id: 'heads',
  title: 'Many heads, in the real GPT-2',
  summary: 'How 768 dimensions become 12 heads, what all 144 heads look at, and two worth knowing by name.',
  channels: { slab: 0, split: 0, fan: 0, layer: 0, wall: 0, prev: 0, ind: 0, last: 0, next: 0 },
  firstShot: { x: 0, y: 0, z: 0, r: 40, az: -16, el: 10 },
  steps: [
    {
      id: 'split', title: 'Split 768 dimensions into 12 heads', formula: 'heads.split',
      notes: 'Real GPT-2 small, 14 tokens. Q, K and V are computed at full width and then cut into 12 slices of 64. It is only a reshape and a transpose: no extra parameters, almost the same cost as one big head.',
      moves: [{ ch: 'slab', to: 1, at: 0.2, dur: 1.2 }, { ch: 'split', to: 1, at: 2.2, dur: 1.8 }],
    },
    {
      id: 'each', title: 'Each head has its own pattern', formula: 'heads.each',
      notes: 'Twelve heads of layer 5 (counting from 0), all reading the same sentence. Rows are the tokens that look, columns the tokens looked at. The bright first column is real, not a bug. A common reading is that a head parks its attention on the first token when it has nothing useful to look at.',
      shot: { x: 0, y: 0.2, z: 0, r: 52, az: -14, el: 9 }, shotDur: 2.6,
      moves: [{ ch: 'fan', to: 1, at: 0.2, dur: 2.6 }, { ch: 'layer', to: 1, at: 1.6, dur: 2.4, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'wall', title: '12 layers × 12 heads',
      notes: 'All 12 layers of 12 heads, layer 0 at the bottom. Nobody designed these patterns; training found them.',
      shot: { x: -11, y: 0, z: 0, r: 166, az: -12, el: 5 }, shotDur: 3.4,
      moves: [{ ch: 'wall', to: 1, at: 0.4, dur: 4.2, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'previous', title: 'Layer 4, head 11: look one token back',
      notes: 'An almost perfect diagonal, one step below the main one: every token attends to the one before it, with weight close to 1. This writes "the token before me was X" into each position.',
      shot: { x: -3.4, y: 0, z: FRONT_Z, r: 28.5, az: -18, el: 11 }, shotDur: 2.8,
      moves: [{ ch: 'prev', to: 1, at: 0.4, dur: 2.4 }],
      hold: 2,
    },
    {
      id: 'induction', title: 'Layer 5, head 5: what came next last time?',
      notes: 'An induction head. In the second half of the sentence each token attends to the token that followed its earlier copy. To do that it needs to know which token came before each position, which is what previous-token heads provide. Do not oversell the pair, though: when we switch layer 4 head 11 off, this head only drops from 0.69 to 0.65, because GPT-2 has other heads that do a similar job.',
      shot: { x: -3.6, y: 0, z: FRONT_Z, r: 28.5, az: -10, el: 13 },
      moves: [{ ch: 'prev', to: 0, dur: 1.4 }, { ch: 'ind', to: 1, at: 0.6, dur: 2 }, { ch: 'last', to: 1, at: 3.6, dur: 1 }],
      hold: 2.5,
    },
    {
      id: 'next', title: 'And the model finishes the sentence', formula: 'heads.concat',
      notes: 'The 12 outputs are concatenated and mixed by W_O. After 12 layers GPT-2 gives "tower" about 96%. These are its real top five predictions.',
      shot: { x: NEXT_X - 1, y: 2.4, z: 0, r: 34, az: -14, el: 10 }, shotDur: 3,
      moves: [{ ch: 'next', to: 1, at: 1.8, dur: 2.2, ease: 'linear' }],
      hold: 3,
    },
  ],

  async create({ root, camera }) {
    const data: Gpt2 = await (await fetch(`${import.meta.env.BASE_URL}data/gpt2-repeat.json`)).json();
    const T = data.tokens.length, P = 4.6 / T;
    const names = data.tokens.map((t) => t.trim());
    const mint = new THREE.Color(theme.s), c = new THREE.Color(), p = new THREE.Vector3(), m4 = new THREE.Matrix4();
    const shade = (v: number, out: THREE.Color) => out.copy(mint).multiplyScalar(0.03 + 1.0 * v ** 0.75);

    // One draw call per head: 144 cards of T × T blocks. The cells never change, only the card moves.
    const geo = new THREE.BoxGeometry(1, 1, 1);
    const mat = new THREE.MeshStandardMaterial({ roughness: 0.55 });
    const cards = data.attention.flatMap((layer, l) => layer.map((att, h) => {
      const mesh = new THREE.InstancedMesh(geo, mat, (T * (T + 1)) / 2); // the masked half is not drawn
      let n = 0;
      for (let i = 0; i < T; i++) for (let j = 0; j <= i; j++, n++) {
        const v = att[i][j], d = 0.08 + v * 1.1;
        m4.compose(p.set((j - (T - 1) / 2) * P, ((T - 1) / 2 - i) * P, d / 2), IDENTITY, new THREE.Vector3(P * 0.9, P * 0.9, d));
        mesh.setMatrixAt(n, m4);
        mesh.setColorAt(n, shade(v, c));
      }
      mesh.computeBoundingSphere();
      root.add(mesh);
      return { mesh, l, h };
    }));
    const wallAt = (l: number, h: number, o: THREE.Vector3) => o.set((h - 5.5) * CARD, (l - 5.5) * CARD, 0);
    const gridAt = (h: number, o: THREE.Vector3) => o.set(((h % 6) - 2.5) * CARD, h < 6 ? CARD / 2 : -CARD / 2, 0);

    const slabs = new Cells(root, 12);
    const slabName = new Tag(root, [{ text: 'Q', color: theme.q }, { text: `  ${T} × 768`, color: theme.mute, size: 0.65, weight: 500 }], 1.2);
    const sliceName = new Tag(root, [{ text: `12 × (${T} × 64)`, color: theme.mute, weight: 500 }], 0.9);
    const headNames = Array.from({ length: 12 }, (_, h) => new Tag(root, [{ text: `head ${h}`, color: theme.mute, weight: 500 }], 0.62));
    const layerNames = Array.from({ length: 12 }, (_, l) => new Tag(root, [{ text: `layer ${l}`, color: theme.mute, weight: 500 }], 2));

    const close = new Cells(root, T * T);
    const rows = new TokenLabels(root, names, 0.5), cols = new TokenLabels(root, names, 0.5);
    const lastRow = data.attention[INDUCTION.l][INDUCTION.h][T - 1];
    const best = lastRow.indexOf(Math.max(...lastRow));
    const bestTag = new Tag(root, `${names[T - 1]} → ${names[best]}  ${fmt(lastRow[best])}`, 0.8, true);

    const top = data.next.slice(0, 5);
    const nextBars = new Cells(root, top.length, { text: true, shadow: true });
    const nextNames = top.map((t) => new Tag(root, t.token.trim(), 0.8));

    const q = new THREE.Vector3(), z = new THREE.Color(theme.z), amber = new THREE.Color(theme.q);
    return (ch) => {
      // --- 768 dimensions cut into 12 ----------------------------------------------------------
      for (let h = 0; h < 12; h++) {
        const fan = stagger(ch.fan, h, 12, 0.35), gone = smooth(stagger(ch.layer, h, 12, 0.5) * 2);
        const size = smooth(ch.slab) * (1 - gone);
        q.set((h - 5.5) * (SLAB + 0.5 * smooth(ch.split)), 0, 0).lerp(gridAt(h, p), fan);
        slabs.put(h, q, IDENTITY, (SLAB - 0.03 * (1 - ch.split)) * size, 6.4 * lerp(1, 0.7, fan) * size, 0.7 * size, amber, h % 2 ? 0.12 : 0, 0.8);
      }
      slabs.commit();
      slabName.place(q.set(0, 4.2, 0), smooth(ch.slab) * (1 - smooth(ch.split * 2)), camera);
      sliceName.place(q.set(0, 4.2, 0), smooth(ch.split * 2 - 1) * (1 - smooth(ch.fan * 4)), camera);

      // --- The cards ---------------------------------------------------------------------------
      const wall = smooth(ch.wall * 2.5);
      const held = Math.max(ch.prev, ch.ind);
      mat.color.setScalar(1 - 0.95 * smooth(held)); // the wall steps back while one head is explained
      for (const { mesh, l, h } of cards) {
        const grow = l === LAYER ? stagger(ch.layer, h, 12, 0.5) : stagger(Math.max(0, ch.wall * 1.5 - 0.5), Math.abs(l - LAYER) * 12 + h, 84 + 12, 0.7);
        const taken = (l === PREV.l && h === PREV.h && ch.prev > 0.001) || (l === INDUCTION.l && h === INDUCTION.h && ch.ind > 0.001);
        mesh.visible = grow > 0.002 && !taken;
        if (!mesh.visible) continue;
        wallAt(l, h, mesh.position);
        if (l === LAYER && wall < 1) mesh.position.lerp(gridAt(h, p), 1 - wall);
        mesh.scale.setScalar(grow);
      }
      headNames.forEach((t, h) => { gridAt(h, q); q.y += CARD / 2 - 0.1; t.place(q, smooth(ch.layer * 3 - 2) * (1 - smooth(ch.wall * 5)), camera); });
      layerNames.forEach((t, l) => { wallAt(l, 0, q); q.x -= CARD * 0.65; t.place(q, smooth(ch.wall * 4 - 3) * (1 - smooth(held * 3)), camera, 'right'); });

      // --- One head held up ----------------------------------------------------------------------
      const usePrev = ch.prev > ch.ind, who = usePrev ? PREV : INDUCTION, near = smooth(held);
      const att = data.attention[who.l][who.h];
      const scale = lerp(1, 1.62, near), cell = P * scale;
      wallAt(who.l, who.h, p).lerp(q.set(-0.6, 0.1, FRONT_Z), near);
      const cx = p.x, cy = p.y, cz = p.z;
      const only = usePrev ? 0 : ch.last;
      for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) {
        const n = i * T + j;
        if (held < 0.001 || j > i) { close.hide(n); continue; }
        const v = att[i][j], d = (0.08 + v * 1.1) * scale;
        q.set(cx + (j - (T - 1) / 2) * cell, cy + ((T - 1) / 2 - i) * cell, cz + d / 2);
        close.put(n, q, IDENTITY, cell * 0.92, cell * 0.92, d, shade(v, c), i === T - 1 ? 0 : only * 0.75, 1 + (i === T - 1 && j === best ? only * 0.5 : 0));
      }
      close.commit();
      const labels = smooth(near * 4 - 3), edge = (T / 2) * cell;
      rows.update((i, o) => o.set(cx - edge - 0.25, cy + ((T - 1) / 2 - i) * cell, cz), labels, camera, 'right', (i) => (i === T - 1 ? 1 : 1 - only));
      cols.update((j, o) => o.set(cx + (j - (T - 1) / 2) * cell + 0.12, cy - edge - 0.45, cz), labels, camera, 'right', (j) => (j === best ? 1 : 1 - only), 48);
      bestTag.place(q.set(cx + 0.9, cy + edge * 0.5, cz + 1), only, camera, 'left');

      // --- Real next-token prediction --------------------------------------------------------------
      top.forEach((t, i) => {
        const on = stagger(ch.next, i, top.length), x = NEXT_X + (i - 2) * 3.1, h = Math.max(0.05, t.p * 6.5) * on;
        if (on < 0.002) nextBars.hide(i);
        else {
          nextBars.put(i, q.set(x, h / 2, 0), IDENTITY, 1.6, h, 1.6, z, i ? 0.25 : 0, 0.8);
          nextBars.label(i, `${fmt(t.p * 100, 1)}%`, q.set(x, h + valueLift(camera, 1.6), 0), camera.quaternion, 0, on, 2.1);
        }
        nextNames[i].place(q.set(x, -0.75, 0.8), on, camera);
      });
      nextBars.commit();
    };
  },
};
