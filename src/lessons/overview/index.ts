import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { fonts, theme } from '../../engine/theme.ts';
import { clamp01, lerp, smooth, stagger } from '../../engine/timeline.ts';
import { Cells, IDENTITY, needsDarkText, valueColor } from '../../objects/Cells.ts';
import { loadData } from '../data.ts';

/** Written by tools/export_series.py: one sentence through the real model. */
interface OverviewData {
  tokens: string[]; ids: number[]; layer: number;
  wte: number[][]; wpe: number[][];
  /** All 12 heads of `layer`: [head][token that looks][token looked at]. */
  attention: number[][][];
  /** The first 40 neurons of that layer's MLP, after GELU, for every token. */
  neurons: number[][];
  next: Array<{ token: string; p: number }>;
}

// The machine lies along x: text on the left, the next word on the right. One line per token.
const T = 6, LANE = 1.5, laneY = (i: number) => ((T - 1) / 2 - i) * LANE;
const TOK_X = -46, ID_X = -41.4, EMB_X = -37.4, CELL = 0.55, LANE_FROM = -28.4, LANE_TO = 21;
const BLOCKS = 12, blockX = (b: number) => -21.4 + b * 3.4;
const WORD_X = 30.6, PER_SHARE = 130;
const HOLD = 16; // how far in front of the machine a part is held for a closer look
const HEAD = 0;

/** The map: where each lecture's name stands and which part its line points to. */
const MAP = [
  { n: 1, name: 'Tokens', x: TOK_X, y: 7.8, to: 4.9 },
  { n: 2, name: 'Embeddings and position', x: -33, y: 10.6, to: 4.9 },
  { n: 3, name: 'Attention', x: blockX(0) - 0.75, y: 7.8, to: 5.4 },
  { n: 4, name: 'Softmax', x: blockX(3) - 0.75, y: 10.6, to: 5.4 },
  { n: 5, name: 'Many heads', x: blockX(6) - 0.75, y: 7.8, to: 5.4 },
  { n: 6, name: 'MLP', x: blockX(9) + 0.75, y: 10.6, to: 5.4 },
  { n: 7, name: 'The next word', x: 32, y: 7.8, to: 4.9 },
  { n: 8, name: 'KV cache', x: blockX(5) + 1.7, y: -9.6, to: -7.3 },
];

export const overview: Lesson = {
  id: 'overview',
  title: 'Inside a language model',
  summary: 'One flight through a whole GPT-2, from text to the next word, and the plan for the series.',
  channels: { words: 0, ask: 0, stack: 0, machine: 0, ids: 0, emb: 0, pos: 0, attn: 0, mlps: 0, card: 0, row: 0, fan: 0, think: 0, flow: 0, next: 0, loop: 0, cached: 0, map: 0 },
  firstShot: { x: TOK_X + 1.6, y: 0, z: 0, r: 48, az: -10, el: 7 },
  steps: [
    {
      id: 'question', title: 'What comes next?',
      notes: 'Welcome. This series explains how a large language model works, from the inside. Everything such a model does comes down to one question: given this text, what is the next word? Chat, code, translation: all of it is this question, asked again and again.',
      moves: [{ ch: 'words', to: 1, at: 0.4, dur: 2.6, ease: 'linear' }, { ch: 'ask', to: 1, at: 3.2, dur: 0.8 }],
      hold: 2,
    },
    {
      id: 'machine', title: 'The machine that answers',
      notes: 'This is the whole of GPT-2 small: 124 million learned numbers. It is from 2019 and small by today\'s standards, but it is open, so we can look at every number. Newer models follow the same plan with a few changed parts, and we will point those out. We fly through it once. The number in the title is the lecture that opens that part.',
      shot: { x: -6.4, y: 1.4, z: 0, r: 122, az: -13, el: 11 }, shotDur: 4,
      moves: [{ ch: 'ask', to: 0, dur: 0.6 }, { ch: 'stack', to: 1, at: 0.3, dur: 1.8 }, { ch: 'machine', to: 1, at: 1.4, dur: 3.2, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'tokens', title: 'Lecture 1: text becomes numbers',
      notes: 'The model cannot read letters. A tokenizer cuts the text into pieces and gives each piece a fixed number. We will see how those pieces are found, and why spelling and arithmetic are hard for these models.',
      shot: { x: -44.4, y: 0, z: 0, r: 30, az: -12, el: 7 }, shotDur: 3,
      moves: [{ ch: 'ids', to: 1, at: 2, dur: 2, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'embeddings', title: 'Lecture 2: numbers become vectors',
      notes: 'Each number picks a row of learned values: a vector, where similar words lie close together. Then the position is mixed in, in cyan, because the next part would not know the order otherwise. We will look at the way GPT-2 does it and at RoPE, which most newer models use.',
      shot: { x: -36.2, y: 0, z: 0, r: 40, az: -16, el: 9 }, shotDur: 2.4,
      moves: [{ ch: 'emb', to: 1, at: 1.6, dur: 2, ease: 'linear' }, { ch: 'pos', to: 1, at: 4, dur: 2 }],
      hold: 2,
    },
    {
      id: 'attention', title: 'Lecture 3: tokens look at each other',
      notes: 'The heart of the model. In attention, each token decides which earlier tokens matter to it and collects information from them. This is a real pattern from layer 4, counting from 0. Read the last row: "old" looks mostly at "climbed". We will build this from queries, keys and values, number by number.',
      shot: { x: blockX(4) - 2.8, y: 0, z: HOLD, r: 30, az: -16, el: 3 }, shotDur: 3,
      moves: [{ ch: 'attn', to: 1, at: 0.8, dur: 1.6, ease: 'linear' }, { ch: 'card', to: 1, at: 1.6, dur: 2 }],
      hold: 2,
    },
    {
      id: 'softmax', title: 'Lecture 4: scores become shares',
      notes: 'Inside attention, and again at the very end of the model, raw scores must turn into shares that add up to one. That is softmax. It gets its own lecture, because temperature, masking and many training problems all come from this one small function.',
      shot: { x: blockX(4) + 2.4, y: 0, z: HOLD, r: 33, az: -13, el: 3 },
      moves: [{ ch: 'row', to: 1, at: 0.8, dur: 2.6 }],
      hold: 2,
    },
    {
      id: 'heads', title: 'Lecture 5: many heads at once',
      notes: 'One pattern is not enough, so every block runs twelve of them side by side. These are the twelve heads of layer 4 on our sentence, and their patterns differ. In that lecture we look at all 144 heads of the model and find two with a job we can name.',
      shot: { x: blockX(4) - 2.6, y: 0.7, z: HOLD, r: 41, az: -14, el: 4 },
      moves: [{ ch: 'row', to: 0, dur: 0.9 }, { ch: 'fan', to: 1, at: 1, dur: 2.6 }],
      hold: 2,
    },
    {
      id: 'mlp', title: 'Lecture 6: each token thinks alone',
      notes: 'After attention comes the MLP. Here no token sees another. Each one is compared with thousands of learned patterns, and only a few light up. These are the first 40 of 3,072, one row per token. Almost half of all parameters are in this part.',
      shot: { x: blockX(4) - 1.6, y: 0, z: HOLD, r: 34, az: -18, el: 5 }, shotDur: 2.4,
      moves: [{ ch: 'card', to: 0, dur: 1.4 }, { ch: 'mlps', to: 1, at: 0.8, dur: 1.4, ease: 'linear' }, { ch: 'think', to: 1, at: 1.6, dur: 2.4 }],
      hold: 2,
    },
    {
      id: 'depth', title: 'The same block, twelve times',
      notes: 'Attention, MLP, attention, MLP: twelve blocks with the same design and different learned numbers. Each one adds a little to the vectors that pass through. This path is called the residual stream, and it is also part of lecture 6.',
      shot: { x: -4.4, y: 0, z: 0, r: 62, az: -24, el: 12 }, shotDur: 2.8,
      moves: [{ ch: 'think', to: 0, dur: 1.2 }, { ch: 'flow', to: 1, at: 1.8, dur: 5, ease: 'linear' }],
      hold: 1.5,
    },
    {
      id: 'next', title: 'Lecture 7: choose the next word',
      notes: 'The last vector is turned into a probability for each of the 50,257 tokens. These are the real top six: ladder, stairs, wooden, building. Notice how close they are. The model does not know the answer, it has a spread of answers, and choosing one is a topic of its own.',
      shot: { x: 29.8, y: 0, z: 0, r: 32, az: -13, el: 7 }, shotDur: 2.6,
      moves: [{ ch: 'next', to: 1, at: 1.6, dur: 2.6, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'loop', title: 'Lecture 8: again, but faster',
      notes: 'The chosen word goes to the end of the text, and the machine starts again. One word, one run. Doing all the work again each time would be very slow. The KV cache, in blue and pink, stores what does not change. It is why a chat model can answer you quickly, and one reason why it needs so much memory.',
      shot: { x: -6.4, y: 1.4, z: 0, r: 122, az: -13, el: 11 }, shotDur: 3,
      moves: [{ ch: 'loop', to: 1, at: 2, dur: 3.4, ease: 'linear' }, { ch: 'cached', to: 1, at: 5.2, dur: 2, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'map', title: 'The plan',
      notes: 'This is our map. Eight parts, eight lectures, in the order a word travels. You need to know what a vector and a matrix product are; everything else we build on the way. We can come back to this picture at any time to see where we are. Let us start with the text.',
      moves: [{ ch: 'map', to: 1, at: 0.3, dur: 4, ease: 'linear' }],
      hold: 4,
    },
  ],

  async create({ root, camera }) {
    const data = await loadData<OverviewData>('overview');
    const hue = Object.fromEntries((['x', 'w', 'q', 'k', 'v', 's', 'z', 'p', 'mute'] as const).map((h) => [h, new THREE.Color(theme[h])])) as Record<'x' | 'w' | 'q' | 'k' | 'v' | 's' | 'z' | 'p' | 'mute', THREE.Color>;
    const p = new THREE.Vector3(), q = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Color();
    const names = data.tokens.map((t) => t.trim()), D = data.wte[0].length, H = data.attention.length, N = data.neurons[0].length;
    const top = (m: number[][]) => m.flat().map(Math.abs).sort((x, y) => x - y)[Math.floor(m.flat().length * 0.96)];
    const eMax = top(data.wte), pMax = top(data.wpe), sum = data.wte.map((r, t) => r.map((v, i) => v + data.wpe[t][i])), sMax = top(sum);

    const plates = new Cells(root, T + 1, { text: true, slot: 560 });
    const idTags = data.ids.map((n) => new Tag(root, [{ text: `${n}`, font: fonts.mono }], 0.95));
    const cells = new Cells(root, T * D, { plain: true }), places = new Cells(root, T * D, { plain: true });
    const lanes = new Cells(root, T, { plain: true }), pulses = new Cells(root, T);
    const slabs = new Cells(root, BLOCKS * 2), stores = new Cells(root, BLOCKS * 2);
    // Twelve heads of T × T; the first one is also the pattern held up on its own.
    const heads = new Cells(root, H * T * T, { text: true });
    const rowNames = names.map((n) => new Tag(root, n, 0.72)), colNames = names.map((n) => new Tag(root, n, 0.72));
    const shares = new Cells(root, T, { text: true }), shareNames = names.map((n) => new Tag(root, n, 0.72));
    const neurons = new Cells(root, T * N, { plain: true }), neuronNames = names.map((n) => new Tag(root, n, 0.8));
    const bars = new Cells(root, data.next.length), rays = new Cells(root, data.next.length, { plain: true });
    const words = data.next.map((t) => new Tag(root, t.token.trim(), 1)), odds = data.next.map((t) => new Tag(root, [{ text: `${fmt(t.p * 100, 1)}%`, color: theme.z, font: fonts.mono }], 0.85));
    const wire = new Cells(root, 4, { plain: true });
    const wirePath = [[40.5, 0], [40.5, 13.6], [-51.4, 13.6], [-51.4, laneY(T)], [TOK_X - 2.6, laneY(T)]].map(([x, y]) => new THREE.Vector3(x, y, 0));
    const wireLen = wirePath.slice(1).map((v, i) => v.distanceTo(wirePath[i])), wireAll = wireLen.reduce((x, y) => x + y, 0);
    const pins = new Cells(root, MAP.length, { plain: true });
    const labels = MAP.map((m) => new Tag(root, [{ text: `${m.n}`, color: theme.z }, { text: `  ${m.name}` }], 2.1));

    const shown = (on: number) => smooth((on - 0.55) / 0.45);

    return (ch) => {
      const focus = smooth(Math.max(ch.card, ch.think)); // the machine steps back while a part is held up
      const built = (x: number) => smooth((ch.machine * 1.25 - (x - LANE_FROM) / (WORD_X + 8 - LANE_FROM)) * 5);

      // --- The sentence -------------------------------------------------------------------------
      for (let i = 0; i <= T; i++) {
        const extra = i === T, landed = smooth(ch.loop * 5 - 4), on = extra ? Math.max(smooth(ch.ask), landed) : stagger(ch.words, i, T);
        if (on < 0.002) { plates.hide(i); continue; }
        // First a sentence from left to right, then one line per token.
        const st = extra ? landed : stagger(ch.stack, i, T, 0.4);
        p.set(TOK_X + 2.4 + (i - T / 2) * 4.7, 0, 0).lerp(q.set(TOK_X, laneY(i), 0), smooth(st));
        plates.put(i, p, IDENTITY, 4.4 * on, lerp(1.7, 1.2, smooth(st)) * on, 0.6 * on, extra ? hue.z : hue.x, 0, extra ? 0.95 : 0.5);
        plates.label(i, extra ? (landed > 0 ? data.next[0].token.trim() : '?') : names[i], p, IDENTITY, 0.32, shown(on), 5.6, extra);
      }
      plates.commit();
      idTags.forEach((t, i) => t.place(p.set(ID_X, laneY(i), 0.3), smooth(stagger(ch.ids, i, T)), camera));

      // --- Vectors --------------------------------------------------------------------------------
      const joined = smooth(ch.pos * 4 - 3);
      for (let t = 0; t < T; t++) for (let i = 0; i < D; i++) {
        const k = t * D + i, x = EMB_X + i * CELL, ghost = built(LANE_FROM) * 0.999, on = stagger(ch.emb, i + t * 2, D + T * 2, 0.6);
        if (ghost < 0.002) { cells.hide(k); places.hide(k); continue; }
        valueColor(hue.x, data.wte[t][i], eMax, c);
        if (joined > 0) c.lerp(valueColor(hue.x, sum[t][i], sMax, new THREE.Color()), joined);
        cells.put(k, p.set(x, laneY(t), 0), IDENTITY, CELL * 0.88 * ghost, 1.15 * ghost, 0.5 * ghost, c, lerp(0.72, 0, on));
        const come = smooth(ch.pos * 3) * (1 - joined);
        if (come < 0.004) places.hide(k);
        else places.put(k, p.set(x, laneY(t), lerp(5, 0.45, smooth(ch.pos * 1.6 - 0.5))), IDENTITY, CELL * 0.88 * come, 1.15 * come, 0.25, valueColor(hue.p, data.wpe[t][i], pMax, c));
      }
      cells.commit(); places.commit();

      // --- Lines through twelve blocks ----------------------------------------------------------------
      for (let i = 0; i < T; i++) {
        const reach = smooth(ch.machine * 1.25) * (LANE_TO - LANE_FROM), last = i === T - 1;
        if (reach < 0.05) lanes.hide(i);
        else lanes.put(i, p.set(LANE_FROM + reach / 2, laneY(i), 0), IDENTITY, reach, 0.2, 0.2, hue.x, lerp(0.35, 0.8, focus), 0.6);
        const moving = ch.flow > 0.001 && ch.flow < 0.999 ? 1 : 0, x = lerp(LANE_FROM, LANE_TO, ch.flow);
        if (!moving) pulses.hide(i); else pulses.put(i, p.set(x, laneY(i), 0), IDENTITY, 0.9, 0.7, 0.9, last ? hue.z : hue.x, 0, 1.3);
      }
      lanes.commit(); pulses.commit();
      for (let l = 0; l < BLOCKS; l++) for (let m = 0; m < 2; m++) {
        const k = l * 2 + m, x = blockX(l) + (m ? 0.75 : -0.75), s = built(x), near = ch.flow > 0.001 && ch.flow < 0.999 ? clamp01(1 - Math.abs(lerp(LANE_FROM, LANE_TO, ch.flow) - x) / 1.6) : 0;
        const lit = stagger(m ? ch.mlps : ch.attn, l, BLOCKS, 0.6);
        if (s < 0.002) { slabs.hide(k); stores.hide(k); continue; }
        slabs.put(k, p.set(x, 0, 0), IDENTITY, 0.7, 10.4 * s, 4.8 * s, m ? hue.w : hue.s, Math.max(lerp(0.62, 0.08, lit), focus * 0.86), 0.62 + 0.8 * near);
        const kept = stagger(ch.cached, l, BLOCKS, 0.6);
        if (kept < 0.002) stores.hide(k); else stores.put(k, p.set(x, -6.6, 0), IDENTITY, 1.3 * kept, 1 * kept, 3.4 * kept, m ? hue.v : hue.k);
      }
      slabs.commit(); stores.commit();

      // --- Attention, held in front of block 4 -------------------------------------------------------------
      const X = blockX(data.layer), out = smooth(ch.card), fan = smooth(ch.fan);
      for (let h = 0; h < H; h++) {
        const grow = h === HEAD ? out : out * stagger(clamp01(ch.fan * 1.25 - 0.25), h, H, 0.5);
        a.set(X - 0.9, 0, lerp(0, HOLD, out));                                        // on its own
        b.set(X - 0.6 + ((h % 4) - 1.5) * 5, (1 - Math.floor(h / 4)) * 4.3, HOLD); // in the group of twelve
        const pitch = lerp(1.32, 0.66, h === HEAD ? fan : 1) * lerp(0.3, 1, out);
        if (h === HEAD) a.lerp(b, fan); else a.copy(b);
        for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) {
          const k = (h * T + i) * T + j, v = data.attention[h][i][j];
          if (grow < 0.002 || j > i) { heads.hide(k); continue; }
          const other = i < T - 1 ? ch.row * 0.75 : 0, d = 0.25 + v * 0.7 * lerp(1, 0.5, fan);
          p.set(a.x + (j - (T - 1) / 2) * pitch, a.y + ((T - 1) / 2 - i) * pitch, a.z + d / 2);
          heads.put(k, p, IDENTITY, pitch * 0.92 * grow, pitch * 0.92 * grow, d, valueColor(hue.s, v, 1, c, false), other, 1);
          heads.label(k, fmt(Math.round(v * 100) / 100), p, IDENTITY, d / 2 + 0.02, h === HEAD ? shown(out) * (1 - smooth(ch.fan * 5)) * (1 - other) : 0, pitch * 0.86, needsDarkText(v, 1));
        }
      }
      heads.commit();
      const alone = shown(out) * (1 - smooth(ch.fan * 5));
      rowNames.forEach((t, i) => t.place(p.set(X - 0.9 - 4.35, laneY(i) * (1.32 / LANE), HOLD), alone * (i < T - 1 ? 1 - ch.row * 0.7 : 1), camera, 'right'));
      colNames.forEach((t, j) => t.place(p.set(X - 0.9 + (j - 2.5) * 1.32 + 0.3, -4.55, HOLD), alone, camera, 'right', 38));

      // --- One row of it as shares -----------------------------------------------------------------------------
      const share = data.attention[HEAD][T - 1];
      share.forEach((v, j) => {
        const on = stagger(ch.row, j, T, 0.4);
        if (on < 0.004) { shares.hide(j); shareNames[j].place(p, 0, camera); return; }
        const h = Math.max(0.08, v * 6), x = X + 6.4 + j * 1.75;
        p.set(X - 0.9 + (j - 2.5) * 1.32, -2.5 * 1.32, HOLD + 0.6).lerp(q.set(x, -3.3 + h / 2, HOLD), on);
        shares.put(j, p, IDENTITY, 1.25, lerp(1.2, h, on), lerp(0.4, 1.25, on), hue.s, 0, 0.45 + 0.55 * v);
        shares.label(j, `${Math.round(v * 100)}%`, q.set(x, -3.3 + h + 0.55, HOLD), camera.quaternion, 0.7, smooth(on * 3 - 2), 1.75);
        shareNames[j].place(p.set(x + 0.4, -4.1, HOLD + 0.7), smooth(on * 3 - 2), camera, 'right', 38);
      });
      shares.commit();

      // --- The MLP, held in front ----------------------------------------------------------------------------------
      const th = smooth(ch.think);
      for (let t = 0; t < T; t++) for (let i = 0; i < N; i++) {
        const k = t * N + i, on = th * stagger(clamp01(ch.think * 1.3), i, N, 0.4);
        if (on < 0.004) { neurons.hide(k); continue; }
        const v = Math.max(0, data.neurons[t][i]), d = 0.18 + v * 2.2 * on;
        p.set(X + 0.9 + ((i - (N - 1) / 2) * 0.44) * lerp(0.3, 1, th), laneY(t) * 0.92, lerp(0, HOLD, th) + d / 2);
        neurons.put(k, p, IDENTITY, 0.38 * on, 1.1 * on, d, valueColor(hue.w, v, 0.9, c, false));
      }
      neurons.commit();
      neuronNames.forEach((t, i) => t.place(p.set(X + 0.9 - (N / 2) * 0.44 - 0.5, laneY(i) * 0.92, HOLD), shown(th), camera, 'right'));

      // --- The next word ----------------------------------------------------------------------------------------------
      data.next.forEach((t, i) => {
        const s = built(WORD_X), on = stagger(ch.next, i, data.next.length), y = laneY(i), len = Math.max(0.1, t.p * PER_SHARE * lerp(0.12, 1, on));
        if (s < 0.002) { bars.hide(i); rays.hide(i); } else {
          bars.put(i, p.set(WORD_X + len / 2, y, 0), IDENTITY, len, 0.95 * s, 0.95 * s, hue.z, lerp(0.72, i && ch.loop > 0 ? 0.5 * smooth(ch.loop * 6) : 0, on), 0.92);
          rays.line(i, a.set(LANE_TO, laneY(T - 1), 0).clone(), b.set(WORD_X - 5.8, y, 0).clone(), 0.08, hue.x, Math.max(0.001, on), 0.35);
        }
        words[i].place(p.set(WORD_X - 0.5, y, 0.5), on, camera, 'right');
        odds[i].place(p.set(WORD_X + len + 0.4, y, 0.5), on, camera, 'left');
      });
      bars.commit(); rays.commit();

      // --- And again ------------------------------------------------------------------------------------------------------
      let gone = clamp01(ch.loop * 1.2) * wireAll;
      wireLen.forEach((len, i) => {
        const g = clamp01(gone / len);
        wire.line(i, wirePath[i].clone(), wirePath[i + 1].clone(), 0.26, hue.z, g, 0.1);
        gone = Math.max(0, gone - len);
      });
      wire.commit();

      // --- The map ----------------------------------------------------------------------------------------------------------
      MAP.forEach((m, i) => {
        const on = stagger(ch.map, i, MAP.length), side = Math.sign(m.y);
        pins.line(i, a.set(m.x, m.y - side * 1.2, 0).clone(), b.set(m.x, m.to, 0).clone(), 0.14, hue.x, on, 0.2);
        labels[i].place(p.set(m.x, m.y + side * 0.1, 0), on, camera);
      });
      pins.commit();
    };
  },
};
