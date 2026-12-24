import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { fonts, theme, tokenHues } from '../../engine/theme.ts';
import { lerp, smooth, stagger } from '../../engine/timeline.ts';
import { period, rotate, selfScore, thetas } from '../../math/rope.ts';
import { Cells, IDENTITY, valueColor, valueLift } from '../../objects/Cells.ts';
import { loadData } from '../data.ts';

/** Written by tools/export_series.py from the real model. */
interface EmbeddingData {
  groups: string[]; words: Array<{ w: string; g: string; p: number[] }>;
  nearest: Array<{ token: string; cos: number }>;
  tokens: string[]; ids: number[]; wte: number[][]; wpe: number[][]; positions: number[][];
  order: { a: string[]; b: string[] } & Record<'without' | 'with', { a: number[]; b: number[]; change: number }>;
}

// Each part of the lecture has its own place in the scene.
const CLOUD_X = 80, NEAR_X = 150, ORDER_X = 215, ADD_X = 290, PATH_X = 370, TURN_X = 440, PAIR_X = 505, SPEED_X = 580, KERNEL_X = 660;
const VOCAB = 50257;
const THETA = Math.PI / 8; // the turn per position on the big discs
const HEAD = 64, PAIRS = [0, 4, 8, 12, 16], SPAN = 64;
const ANGLES = thetas(HEAD);
const GRID = 25;
const Q0 = (100 * Math.PI) / 180, K0 = Math.PI;

export const embeddingsLesson: Lesson = {
  id: 'embeddings',
  title: 'Embeddings and position',
  summary: 'A learned vector for every token, why order needs help, GPT-2’s position vectors, and RoPE.',
  channels: { table: 0, rows: 0, cloud: 0, spin: 0, near: 0, order: 0, posOn: 0, show: 0, add: 0, path: 0, pathSpin: 0, turnIn: 0, turn: 0, pair: 0, m: 4, n: 0, speed: 0, run: 0, kernel: 0, band: 0 },
  firstShot: { x: 1.6, y: 0.3, z: 0, r: 46, az: -14, el: 7 },
  steps: [
    {
      id: 'lookup', title: 'Each token gets its own row', formula: 'emb.lookup',
      notes: 'The first layer is a table with one row for each of the 50,257 tokens. The number of a token says which row to take. That is all: no calculation. Each row is 768 learned numbers; we show the first 24. The table alone is 38.6 million parameters, 31% of GPT-2 small.',
      moves: [{ ch: 'table', to: 1, at: 0.2, dur: 1 }, { ch: 'rows', to: 1, at: 1.2, dur: 4.4, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'space', title: 'Similar words end up close together', formula: 'emb.cos',
      notes: 'Sixty words, placed by their real GPT-2 vectors. Nobody told the model about countries or colours. All 768 dimensions cannot be drawn, so this is the best 3D shadow of them; it keeps 28% of the spread. In the full space, compare each word with the other 59: the nearest one is always from its own group.',
      shot: { x: CLOUD_X - 3, y: 0, z: 0, r: 40, az: -14, el: 10 }, shotDur: 2.8,
      moves: [{ ch: 'cloud', to: 1, at: 1.4, dur: 2.4, ease: 'linear' }, { ch: 'spin', to: 1, at: 1.4, dur: 9 }],
      hold: 2,
    },
    {
      id: 'near', title: 'The neighbours of “robot”', formula: 'emb.cos',
      notes: 'We asked the full table: which of the 50,257 rows point in the most similar direction to " robot"? The plural first, then "robotic", then the capitalised form. The tokenizer treats these as unrelated numbers. Training brought them back together.',
      shot: { x: NEAR_X - 1, y: 2.6, z: 0, r: 34, az: -13, el: 9 }, shotDur: 2.6,
      moves: [{ ch: 'near', to: 1, at: 1.6, dur: 2.8, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'order', title: 'Attention cannot see the order', formula: 'emb.order',
      notes: 'Two opposite sentences. We ran GPT-2\'s first attention layer on both, without position information, and looked at the output for "again". The numbers are identical, because attention is a weighted sum, and a sum does not care about order. Deeper models with a causal mask can still work out some order, but only indirectly.',
      shot: { x: ORDER_X - 0.8, y: 0.1, z: 0, r: 35, az: -8, el: 6 }, shotDur: 2.6,
      moves: [{ ch: 'order', to: 1, at: 1.6, dur: 4, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'fixed', title: 'With positions, the two differ', formula: 'emb.add',
      notes: 'Now add GPT-2\'s position vectors before the same layer. The output for "again" changes by 7%. The two orders no longer look the same, and later layers can use that. So where do these vectors come from?',
      moves: [{ ch: 'posOn', to: 1, at: 0.4, dur: 2.4 }],
      hold: 2,
    },
    {
      id: 'add', title: 'GPT-2 adds a vector for each position', formula: 'emb.add',
      notes: 'Above, the seven token rows. Below, seven rows from a second table: one for position 0, one for position 1, and so on. They are simply added, number by number. The sum is what enters the first block, and we call it x from now on.',
      shot: { x: ADD_X - 0.6, y: 0.2, z: 0, r: 41, az: -12, el: 7 }, shotDur: 2.8,
      moves: [{ ch: 'show', to: 1, at: 1.4, dur: 2 }, { ch: 'add', to: 1, at: 4.4, dur: 2.2 }],
      hold: 2,
    },
    {
      id: 'path', title: 'What training found: a spiral', formula: 'emb.path',
      notes: 'These are GPT-2\'s real position vectors, every fourth of the 1,024, squeezed into 3D. The model started from random numbers, and neighbouring positions ended up next to each other on a smooth spiral. Three dimensions hold 90% of the spread. The weakness: the table ends at 1,024, so GPT-2 has no vector for a longer text.',
      shot: { x: PATH_X - 3.4, y: 0.2, z: 0, r: 38, az: -16, el: 14 }, shotDur: 2.8,
      moves: [{ ch: 'path', to: 1, at: 1.4, dur: 5, ease: 'linear' }, { ch: 'pathSpin', to: 1, at: 1.4, dur: 9 }],
      hold: 2,
    },
    {
      id: 'turn', title: 'RoPE: turn the vector instead', formula: 'emb.rotate',
      notes: 'Newer models such as Llama add nothing to the embedding. They take the query and key in each layer, cut them into pairs of numbers, and read each pair as an arrow on a disc. The position turns the arrow: one step per token. Its length stays the same; only its direction changes.',
      shot: { x: TURN_X - 0.4, y: -0.3, z: 0, r: 37, az: -12, el: 7 }, shotDur: 2.8,
      moves: [{ ch: 'turnIn', to: 1, at: 1.4, dur: 1.6, ease: 'linear' }, { ch: 'turn', to: 1, at: 3.4, dur: 3.2 }],
      hold: 2,
    },
    {
      id: 'relative', title: 'Only the distance matters', formula: 'emb.relative',
      notes: 'A query at position 4 and a key at position 0. First we move both six places along: both arrows turn, the angle between them does not, and the score does not move. Then we move only the key, and the score changes. So the score depends on the distance and not on the place. Use the sliders to try it.',
      shot: { x: PAIR_X + 1.6, y: 0, z: 0, r: 31, az: -10, el: 6 }, shotDur: 2.6,
      moves: [
        { ch: 'pair', to: 1, at: 1.4, dur: 1.4 },
        { ch: 'm', to: 10, at: 3.6, dur: 4 }, { ch: 'n', to: 6, at: 3.6, dur: 4 },
        { ch: 'n', to: 9, at: 9, dur: 2.4 },
      ],
      hold: 2,
    },
    {
      id: 'speeds', title: 'Each pair turns at its own speed', formula: 'emb.theta',
      notes: 'Five of the 32 pairs in a head of 64 dimensions, over 64 tokens. The first pair needs about 6 tokens for a full turn, so it tells neighbours apart. The slowest one here needs 628. Together they work like the hands of a clock: fast hands for detail, slow hands for long distances.',
      shot: { x: SPEED_X + 0.6, y: -0.2, z: 0, r: 46, az: -18, el: 9 }, shotDur: 2.8,
      moves: [{ ch: 'speed', to: 1, at: 1.4, dur: 1.2, ease: 'linear' }, { ch: 'run', to: SPAN, at: 2.6, dur: 6, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'kernel', title: 'Distance is built into the score', formula: 'emb.kernel',
      notes: 'Give every token the same query and key, so only position is left. This is the score for each pair of positions. It is highest at distance 0, and every diagonal has one height: same distance, same score. RoPE has no parameters, and it is applied to queries and keys, never to values. Next: what queries and keys are.',
      shot: { x: KERNEL_X - 1.5, y: -1.1, z: 0, r: 58, az: 34, el: 26 }, shotDur: 3,
      moves: [{ ch: 'kernel', to: 1, at: 1.6, dur: 3, ease: 'linear' }, { ch: 'band', to: 1, at: 5.4, dur: 1.2 }],
      hold: 2.5,
    },
  ],
  controls: [
    { ch: 'm', label: 'Position of the query', min: 0, max: 16, step: 1, from: 'relative' },
    { ch: 'n', label: 'Position of the key', min: 0, max: 16, step: 1, from: 'relative' },
  ],

  async create({ root, camera }) {
    const data = await loadData<EmbeddingData>('embeddings');
    const T = data.tokens.length, C = data.wte[0].length;
    const hue = Object.fromEntries((['x', 'w', 'p', 'q', 'k', 's', 'z', 'mute'] as const).map((h) => [h, new THREE.Color(theme[h])])) as Record<'x' | 'w' | 'p' | 'q' | 'k' | 's' | 'z' | 'mute', THREE.Color>;
    const p = new THREE.Vector3(), q = new THREE.Vector3(), a = new THREE.Vector3(), c = new THREE.Color();
    const mono = (text: string, color: string = theme.mute) => [{ text, color, font: fonts.mono, weight: 500 }];
    const shown = (on: number) => smooth((on - 0.55) / 0.45);
    const span = (m: number[][]) => m.flat().map(Math.abs).sort((x, y) => x - y)[Math.floor(m.flat().length * 0.97)]; // a few outliers must not darken the rest
    const eMax = span(data.wte), pMax = span(data.wpe), sum = data.wte.map((r, t) => r.map((v, i) => v + data.wpe[t][i])), sMax = span(sum);

    // --- Table lookup ---------------------------------------------------------------------------------
    const TABLE = { x: -10.6, w: 3, h: 12 }, CELL = 0.74, ROWS_X = -5.4;
    const table = new Cells(root, 1 + T, { plain: true });
    const lookup = new Cells(root, T * C, { plain: true });
    const wires = new Cells(root, T, { plain: true });
    const tableTag = new Tag(root, [{ text: 'W', color: theme.w }, { text: 'E', color: theme.w, size: 0.6, dy: 0.12 }], 1.2);
    const rowNames = data.tokens.map((t, i) => new Tag(root, [{ text: t.trim() }, { text: `  ${data.ids[i]}`, color: theme.mute, size: 0.8, font: fonts.mono, weight: 500 }], 0.8));
    const tableY = (id: number) => TABLE.h * (0.5 - id / VOCAB);
    const rowY = (t: number) => ((T - 1) / 2 - t) * 1.66;

    // --- Word cloud -------------------------------------------------------------------------------------
    const dots = new Cells(root, data.words.length);
    const wordTags = data.words.map((w) => new Tag(root, [{ text: w.w, color: tokenHues[data.groups.indexOf(w.g)] }], 0.78, true));
    // Names that would sit on top of each other are left out: a word is named only if no named word is close.
    const named = data.words.map(() => false);
    data.words.forEach((w, i) => { named[i] = data.words.every((o, j) => j >= i || !named[j] || Math.abs(o.p[1] - w.p[1]) > 0.095 || Math.hypot(o.p[0] - w.p[0], o.p[2] - w.p[2]) > 0.55); });
    const nearBars = new Cells(root, data.nearest.length, { text: true, shadow: true });
    const nearTags = data.nearest.map((t) => new Tag(root, t.token.trim(), 0.7));

    // --- Order --------------------------------------------------------------------------------------------
    const sides = [data.order.a, data.order.b], OUT = data.order.without.a.length;
    const said = new Cells(root, 8, { text: true, slot: 560 });
    const flows = new Cells(root, 8, { plain: true });
    const outs = new Cells(root, 2 * OUT, { text: true });
    const again = new Tag(root, [{ text: 'output for “again”', color: theme.z }], 0.62);
    const changes = [data.order.without.change, data.order.with.change].map((v) => new Tag(root, v ? `they differ by ${fmt(v * 100, 1)}%` : 'identical', 0.9));
    const outMax = Math.max(...data.order.without.a.map(Math.abs), ...data.order.with.a.map(Math.abs), ...data.order.with.b.map(Math.abs));

    // --- Adding positions -----------------------------------------------------------------------------------
    const upper = new Cells(root, T * C, { plain: true }), lower = new Cells(root, T * C, { plain: true });
    const upperNames = data.tokens.map((t) => new Tag(root, t.trim(), 0.6));
    const lowerNames = data.tokens.map((_, t) => new Tag(root, [{ text: `position ${t}`, color: theme.p }], 0.6));
    const plus = new Tag(root, '+', 1.3);

    // --- The learned path --------------------------------------------------------------------------------------
    const N = data.positions.length, thread = new Cells(root, N, { plain: true });
    const stops = [0, 256, 512, 768, 1020].map((v) => ({ i: v / 4, tag: new Tag(root, `${v}`, 0.85, true), dot: v / 4 }));
    const beads = new Cells(root, stops.length);

    // --- Discs --------------------------------------------------------------------------------------------------
    const discGeo = new THREE.CylinderGeometry(1, 1, 0.12, 96).rotateX(Math.PI / 2);
    const discMat = new THREE.MeshStandardMaterial({ color: '#2a2f3a', roughness: 0.8 });
    const disc = () => { const d = new THREE.Mesh(discGeo, discMat); root.add(d); return d; };
    const small = Array.from({ length: 6 }, disc), big = disc();
    const arrows = new Cells(root, 24, { plain: true });
    const heads = new THREE.InstancedMesh(new THREE.ConeGeometry(0.5, 1, 32), new THREE.MeshStandardMaterial({ roughness: 0.5 }), 24);
    heads.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(72), 3);
    heads.frustumCulled = false;
    root.add(heads);
    const m4 = new THREE.Matrix4(), rot = new THREE.Quaternion(), UP = new THREE.Vector3(0, 1, 0);
    /** An arrow on the disc at (x, y), pointing at `angle`. */
    const arrow = (i: number, x: number, y: number, z: number, len: number, angle: number, color: THREE.Color, dim = 0, thick = 0.14) => {
      const [dx, dy] = rotate([1, 0], angle), tip = thick * 3.4;
      if (len < tip * 1.2) { arrows.hide(i); heads.setMatrixAt(i, m4.makeScale(0, 0, 0)); return; }
      arrows.line(i, a.clone().set(x, y, z), q.clone().set(x + dx * (len - tip), y + dy * (len - tip), z), thick, color, 1, dim);
      rot.setFromUnitVectors(UP, a.set(dx, dy, 0));
      heads.setMatrixAt(i, m4.compose(a.set(x + dx * (len - tip / 2), y + dy * (len - tip / 2), z), rot, q.set(thick * 2.6, tip, thick * 2.6)));
      heads.setColorAt(i, c.copy(color).lerp(new THREE.Color(theme.bg), dim * 0.86));
    };
    const turnNames = data.tokens.slice(0, 6).map((t) => new Tag(root, t.trim(), 0.8));
    const turnPos = data.tokens.slice(0, 6).map((_, m) => new Tag(root, [{ text: `position ${m}`, color: theme.p }], 0.6));
    const pairTags = Array.from({ length: 4 }, () => new Tag(root, ' ', 0.95));

    // --- Speeds ---------------------------------------------------------------------------------------------------
    const SEG = 420, LEN = 24, coils = new Cells(root, PAIRS.length * SEG, { plain: true });
    const hands = new Cells(root, PAIRS.length, { plain: true });
    const pairNames = PAIRS.map((i) => new Tag(root, [{ text: `pair ${i}`, color: theme.q }], 0.8));
    const periods = PAIRS.map((i) => new Tag(root, mono(`${fmt(period(ANGLES[i]), period(ANGLES[i]) < 100 ? 1 : 0)} tokens per turn`), 0.66));
    const axis = [0, 16, 32, 48, 64].map((v) => ({ v, tag: new Tag(root, [{ text: v ? `${v}` : 'token 0', color: theme.p }], 0.66) }));

    // --- Kernel -----------------------------------------------------------------------------------------------------
    const field = new Cells(root, GRID * GRID, { plain: true, shadow: true });
    const fieldNames = [new Tag(root, [{ text: 'position of the query m', color: theme.q }], 1), new Tag(root, [{ text: 'position of the key n', color: theme.k }], 1), new Tag(root, 'distance 0', 0.9), new Tag(root, 'distance 8', 0.9)];

    return (ch) => {
      const looking = (x: number) => Math.abs(ch['cam.x'] - x) < 40;

      // --- Table lookup ------------------------------------------------------------------------
      const at0 = looking(0), tb = at0 ? smooth(ch.table) : 0;
      if (tb < 0.002) table.hide(0);
      else table.put(0, p.set(TABLE.x, 0, 0), IDENTITY, TABLE.w, TABLE.h * tb, 0.6, hue.w, 0.45, 0.45);
      tableTag.place(p.set(TABLE.x, -TABLE.h / 2 + 1, 0.6), tb, camera);
      for (let t = 0; t < T; t++) {
        const on = at0 ? stagger(ch.rows, t, T, 0.75) : 0;
        const y0 = tableY(data.ids[t]), y1 = rowY(t), tone = c.set(tokenHues[t % tokenHues.length]).clone();
        if (on < 0.002) { table.hide(1 + t); wires.hide(t); } else {
          table.put(1 + t, p.set(TABLE.x, y0, 0.34), IDENTITY, TABLE.w * smooth(on * 3), 0.13, 0.12, tone, 0, 1.2);
          wires.line(t, p.set(TABLE.x + TABLE.w / 2, y0, 0.34), q.set(ROWS_X - 0.6, y1, 0), 0.07, tone, smooth(on * 2 - 0.3), 0.25);
        }
        for (let i = 0; i < C; i++) {
          const k = t * C + i, s = at0 ? stagger(Math.max(0, on * 1.6 - 0.6), i, C, 0.5) : 0;
          if (s < 0.002) { lookup.hide(k); continue; }
          lookup.put(k, p.set(ROWS_X + i * CELL, y1, 0), IDENTITY, CELL * 0.9 * s, 1.15 * s, 0.4 * s, valueColor(hue.x, data.wte[t][i], eMax, c));
        }
        rowNames[t].place(p.set(ROWS_X + C * CELL + 0.1, y1, 0), shown(on), camera, 'left');
      }
      table.commit(); wires.commit(); lookup.commit();

      // --- Word cloud --------------------------------------------------------------------------
      const atCloud = looking(CLOUD_X), sp = lerp(-0.75, 0, ch.spin);
      data.words.forEach((w, i) => {
        const on = atCloud ? stagger(ch.cloud, i, data.words.length, 0.7) : 0;
        if (on < 0.002) { dots.hide(i); wordTags[i].place(p, 0, camera); return; }
        const [x, y, z] = w.p;
        p.set((x * Math.cos(sp) + z * Math.sin(sp)) * 9.5, y * 8, (z * Math.cos(sp) - x * Math.sin(sp)) * 9.5).multiplyScalar(lerp(0.6, 1, on));
        p.x += CLOUD_X;
        dots.put(i, p, IDENTITY, 0.28 * on, 0.28 * on, 0.28 * on, c.set(tokenHues[data.groups.indexOf(w.g)]));
        wordTags[i].place(q.set(p.x + 0.35, p.y + 0.3, p.z), named[i] ? shown(on) : 0, camera, 'left');
      });
      dots.commit();

      // --- Neighbours of robot --------------------------------------------------------------------
      const atNear = looking(NEAR_X);
      data.nearest.forEach((t, i) => {
        const on = atNear ? stagger(ch.near, i, data.nearest.length) : 0, x = NEAR_X + (i - 3.5) * 2.35, h = t.cos * 7.5 * on;
        if (on < 0.002) nearBars.hide(i);
        else {
          nearBars.put(i, p.set(x, h / 2, 0), IDENTITY, 1.5, Math.max(0.03, h), 1.5, hue.x, 0, 0.35 + 0.5 * t.cos);
          nearBars.label(i, fmt(t.cos), q.set(x, h + valueLift(camera, 1.5) + 0.05, 0), camera.quaternion, 0, on, 1.9);
        }
        nearTags[i].place(q.set(x + 0.5, -0.55, 0.8), on, camera, 'right', 28);
      });
      nearBars.commit();

      // --- Order -----------------------------------------------------------------------------------
      const atOrder = looking(ORDER_X), swapped = ch.posOn > 0.5, flip = Math.abs(Math.cos(Math.PI * ch.posOn));
      sides.forEach((s, side) => {
        const y = side ? -2.3 : 4.4, outY = y - 2.7;
        s.forEach((w, i) => {
          const k = side * 4 + i, on = atOrder ? stagger(ch.order * 2, i, 4) : 0, x = ORDER_X - 3 + i * 4;
          if (on < 0.002) { said.hide(k); flows.hide(k); return; }
          said.put(k, p.set(x, y, 0), IDENTITY, 3.4 * on, 1.2 * on, 0.5 * on, i === 3 ? c.copy(hue.mute) : c.set(tokenHues[[1, 4, 3][side && i < 3 ? 2 - i : i]]), 0, 0.55);
          said.label(k, w.trim(), p, IDENTITY, 0.27, shown(on), 4.4);
          flows.line(k, a.clone().set(x, y - 0.62, 0), q.clone().set(ORDER_X + 3 + (i - 1.5) * 1.2, outY + 0.65, 0), 0.07, hue.s, smooth(ch.order * 2.6 - 1.1), 0.25);
        });
        for (let i = 0; i < OUT; i++) {
          const k = side * OUT + i, on = atOrder ? stagger(Math.max(0, ch.order * 2 - 1), i, OUT, 0.6) : 0;
          if (on < 0.002) { outs.hide(k); continue; }
          const v = (swapped ? data.order.with : data.order.without)[side ? 'b' : 'a'][i];
          outs.put(k, p.set(ORDER_X - 3.4 + i * 1.17, outY, 0), IDENTITY, 1.07 * on, 1.07 * on * flip, 0.35 * on, valueColor(hue.z, v, outMax, c));
          outs.label(k, fmt(v), p, IDENTITY, 0.19, flip < 0.25 ? 0 : shown(on), 1.02, v / outMax > 0.45);
        }
      });
      said.commit(); flows.commit(); outs.commit();
      const told = atOrder ? smooth(ch.order * 5 - 4) : 0;
      again.place(p.set(ORDER_X - 4.4, 1.7, 0), told, camera, 'right');
      changes.forEach((t, i) => t.place(p.set(ORDER_X - 4.4, 0.2, 0), told * (swapped === Boolean(i) ? flip : 0), camera, 'right'));

      // --- Adding positions ---------------------------------------------------------------------------
      const atAdd = looking(ADD_X), join = smooth(ch.add), done = smooth(ch.add * 4 - 3);
      for (let t = 0; t < T; t++) {
        const y = ((T - 1) / 2 - t) * 0.76;
        for (let i = 0; i < C; i++) {
          const k = t * C + i, s = atAdd ? stagger(ch.show, k, T * C, 0.6) : 0, x = ADD_X - 8 + i * 0.86;
          if (s < 0.002) { upper.hide(k); lower.hide(k); continue; }
          valueColor(hue.x, data.wte[t][i], eMax, c);
          if (done > 0) c.lerp(valueColor(hue.x, sum[t][i], sMax, new THREE.Color()), done);
          upper.put(k, p.set(x, lerp(3.4, 0.2, join) + y, 0), IDENTITY, 0.78 * s, 0.69 * s, 0.4 * s, c);
          if (done > 0.995) lower.hide(k);
          else lower.put(k, p.set(x, lerp(-3, 0.2, join) + y, lerp(0, 0.5, join) - 0.6 * done), IDENTITY, 0.78 * s * (1 - 0.4 * done), 0.69 * s * (1 - 0.4 * done), 0.4 * s, valueColor(hue.p, data.wpe[t][i], pMax, c));
        }
        const on = atAdd ? stagger(ch.show, t, T, 0.6) : 0;
        upperNames[t].place(p.set(ADD_X - 8.8, lerp(3.4, 0.2, join) + y, 0), on, camera, 'right');
        lowerNames[t].place(p.set(ADD_X - 8.8, -3 + y, 0), on * (1 - smooth(ch.add * 4)), camera, 'right');
      }
      upper.commit(); lower.commit();
      plus.place(p.set(ADD_X + 2, 0.2, 0.4), atAdd ? smooth(ch.show * 3 - 2) * (1 - smooth(ch.add * 5)) : 0, camera);

      // --- The learned path ------------------------------------------------------------------------------
      const atPath = looking(PATH_X), ps = lerp(-0.6, 0.7, ch.pathSpin), pathCos = Math.cos(ps), pathSin = Math.sin(ps);
      const spot = (i: number, o: THREE.Vector3) => {
        const [x, y, z] = data.positions[Math.min(N - 1, i)];
        return o.set(PATH_X + (x * pathCos + z * pathSin) * 7.5, y * 7, (z * pathCos - x * pathSin) * 7.5);
      };
      for (let i = 0; i < N; i++) {
        const on = atPath && i < N - 1 ? smooth((ch.path * N - i) / 1.5) : 0;
        if (on < 0.01) { thread.hide(i); continue; }
        thread.line(i, spot(i, p.clone()), spot(i + 1, q.clone()), 0.17, c.copy(hue.p), on, 0, lerp(0.25, 1.15, i / N));
      }
      thread.commit();
      stops.forEach((s, k) => {
        const on = atPath ? smooth((ch.path * N - s.i) / 6 + (k === 4 ? 0.5 : 0)) : 0;
        spot(s.i, p);
        if (on < 0.01) beads.hide(k); else beads.put(k, p, IDENTITY, 0.42 * on, 0.42 * on, 0.42 * on, hue.x);
        s.tag.place(q.copy(p).addScaledVector(a.set(p.x - PATH_X, p.y, p.z).normalize(), 1.35), on, camera);
      });
      beads.commit();

      // --- Turning arrows -----------------------------------------------------------------------------------
      const atTurn = looking(TURN_X);
      small.forEach((d, m) => {
        const on = atTurn ? stagger(ch.turnIn, m, 6) : 0, x = TURN_X + (m - 2.5) * 4.1, angle = Q0 - Math.PI / 6;
        d.visible = on > 0.002;
        d.scale.set(1.75 * on, 1.75 * on, on);
        d.position.set(x, 0.6, 0);
        arrow(m, x, 0.6, 0.2, 1.6 * on, angle, hue.q, 0.72, 0.1);
        arrow(6 + m, x, 0.6, 0.32, 1.6 * on, angle + m * THETA * ch.turn, hue.q, 0, 0.14);
        turnNames[m].place(p.set(x, -1.95, 0), on, camera);
        turnPos[m].place(p.set(x, -2.8, 0), on, camera);
      });

      // --- One query, one key --------------------------------------------------------------------------------
      const pairOn = looking(PAIR_X) ? smooth(ch.pair) : 0, qa = Q0 + ch.m * THETA, ka = K0 + ch.n * THETA;
      big.visible = pairOn > 0.002;
      big.scale.set(4.6 * pairOn, 4.6 * pairOn, 2);
      big.position.set(PAIR_X, 0, 0);
      arrow(12, PAIR_X, 0, 0.45, 4.2 * pairOn, qa, hue.q, 0, 0.24);
      arrow(13, PAIR_X, 0, 0.5, 4.2 * pairOn, ka, hue.k, 0, 0.24);
      for (let i = 14; i < 24; i++) { arrows.hide(i); heads.setMatrixAt(i, m4.makeScale(0, 0, 0)); }
      arrows.commit();
      heads.instanceMatrix.needsUpdate = heads.instanceColor!.needsUpdate = true;
      if (pairOn > 0) {
        const m = Math.round(ch.m), n = Math.round(ch.n);
        pairTags[0].set([{ text: 'query at position ', color: theme.q }, { text: `${m}`, color: theme.q, font: fonts.mono }]);
        pairTags[1].set([{ text: 'key at position ', color: theme.k }, { text: `${n}`, color: theme.k, font: fonts.mono }]);
        pairTags[2].set([{ text: 'distance ', color: theme.mute }, { text: `${m - n}`.replace('-', '−'), font: fonts.mono }]);
        pairTags[3].set([{ text: 'score ', color: theme.mute }, { text: fmt(Math.cos(Q0 + m * THETA - (K0 + n * THETA))), color: theme.s, font: fonts.mono }]);
      }
      pairTags.forEach((t, i) => t.place(p.set(PAIR_X + 5.8, 2.6 - i * 1.6 - (i > 1 ? 0.5 : 0), 0), pairOn, camera, 'left'));

      // --- Speeds ----------------------------------------------------------------------------------------------
      const atSpeed = looking(SPEED_X);
      PAIRS.forEach((pair, r) => {
        const on = atSpeed ? stagger(ch.speed, r, PAIRS.length) : 0, y = 4.9 - r * 2.5, R = 0.95, th = ANGLES[pair];
        const tip = (pos: number, o: THREE.Vector3) => o.set(SPEED_X - LEN / 2 + (pos / SPAN) * LEN, y + Math.cos(pos * th) * R, Math.sin(pos * th) * R);
        for (let s = 0; s < SEG; s++) {
          const from = (s / SEG) * SPAN, to = ((s + 1) / SEG) * SPAN, k = r * SEG + s;
          if (on < 0.002 || from >= ch.run) { coils.hide(k); continue; }
          coils.line(k, tip(from, p.clone()), tip(Math.min(to, ch.run) + 0.03, q.clone()), 0.12, hue.q, 1, 0, 0.45 + 0.6 * (0.5 + Math.sin(from * th) / 2));
        }
        if (on < 0.002) hands.hide(r);
        else hands.line(r, p.clone().set(SPEED_X - LEN / 2 + (ch.run / SPAN) * LEN, y, 0), tip(ch.run, q.clone()), 0.2, hue.x, on);
        pairNames[r].place(p.set(SPEED_X - LEN / 2 - 1, y, 0), on, camera, 'right');
        periods[r].place(p.set(SPEED_X + LEN / 2 + 1.7, y, 0), on, camera, 'left');
      });
      coils.commit(); hands.commit();
      axis.forEach(({ v, tag }) => tag.place(p.set(SPEED_X - LEN / 2 + (v / SPAN) * LEN, -6.4, 0), atSpeed ? smooth(ch.run / 3 - v / 3 + 0.5) : 0, camera));

      // --- Kernel ----------------------------------------------------------------------------------------------
      const atKernel = looking(KERNEL_X), W = 0.8;
      for (let m = 0; m < GRID; m++) for (let n = 0; n < GRID; n++) {
        const k = m * GRID + n, on = atKernel ? stagger(ch.kernel, m + n, 2 * GRID, 0.6) : 0;
        if (on < 0.002) { field.hide(k); continue; }
        const v = selfScore(m - n, ANGLES), h = Math.max(0.05, (v - 0.55) * 12) * on, dist = Math.abs(m - n);
        const lit = dist === 0 || dist === 8;
        field.put(k, p.set(KERNEL_X + (n - (GRID - 1) / 2) * W, h / 2 - 3, (m - (GRID - 1) / 2) * W), IDENTITY, W * 0.92, h, W * 0.92, valueColor(hue.s, v - 0.55, 0.45, c, false), lit ? 0 : ch.band * 0.55, lit ? 1 + ch.band * 0.3 : 1);
      }
      field.commit();
      const half = (GRID / 2) * W, labelled = atKernel ? smooth(ch.kernel * 3 - 2) : 0;
      fieldNames[0].place(p.set(KERNEL_X + half + 1, -3.4, 1), labelled, camera, 'left');
      fieldNames[1].place(p.set(KERNEL_X + 7, -3.8, half + 2), labelled, camera, 'right');
      fieldNames[2].place(p.set(KERNEL_X - half - 0.6, 3.4, -half), ch.band * labelled, camera, 'center');
      fieldNames[3].place(p.set(KERNEL_X - half - 0.6, 0.9, 8 * W - half), ch.band * labelled, camera, 'right');
    };
  },
};
