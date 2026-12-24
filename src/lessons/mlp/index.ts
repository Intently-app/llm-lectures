import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { fonts, theme, tokenHues } from '../../engine/theme.ts';
import { clamp01, lerp, smooth, stagger } from '../../engine/timeline.ts';
import { gelu } from '../../math/linalg.ts';
import { Cells, IDENTITY, valueColor, valueLift } from '../../objects/Cells.ts';
import { AttentionNet } from '../../parts/AttentionNet.ts';
import { Icons, type IconKind } from '../../parts/Icons.ts';
import type { MachineData } from '../../parts/Machine.ts';
import { narrow, staircase, widen } from '../../parts/shapes.ts';
import { loadData } from '../data.ts';

/** Written by tools/export_series.py from the real model, for the last token of the sentence ("old"). */
interface MlpData {
  lens: Array<{ top: string; p: number; tower: number }>;
  input: number[]; pre: number[]; output: number[];
  params: Record<'tokens' | 'positions' | 'attention' | 'mlp' | 'norms', number>;
  attnNorm: number[]; mlpNorm: number[]; streamNorm: number[]; active: number;
}

// Each part of the lecture has its own place in the scene.
const LANES_X = 85, MLP_X = 170, GELU_X = 250, LENS_X = 330, PARAM_X = 410;
const LAYERS = 12, STEP = 2.4;
const LANES = ['The', 'small', 'robot', 'climbed', 'the', 'old'];
const CURVE = { sx: 3.1, sy: 2.6, from: -4.6, to: 3.1 };

export const mlpLesson: Lesson = {
  id: 'mlp',
  title: 'The MLP and the residual stream',
  summary: 'One vector that every block adds to, what the MLP does to it, and how the answer forms layer by layer.',
  channels: { beam: 0, blocks: 0, flow: 0, sizes: 0, lanes: 0, mix: 0, think: 0, inp: 0, wide: 0, act: 0, out: 0, curve: 0, hist: 0, probe: -4.4, ball: 0, lens: 0, params: 0 },
  firstShot: { x: -2, y: 0, z: 0, r: 46, az: -16, el: 10 },
  steps: [
    {
      id: 'stream', title: 'One vector runs through the whole model', formula: 'mlp.block',
      notes: 'This is the vector of one token, on its way through 12 blocks. Each block has two parts: attention, the staircase above, and the MLP, the diamond below. Each part reads the vector, computes something, and adds the result back at a ring. Nothing is replaced. This path is called the residual stream.',
      moves: [{ ch: 'beam', to: 1, at: 0.2, dur: 1.4 }, { ch: 'blocks', to: 1, at: 1.2, dur: 2.4, ease: 'linear' }, { ch: 'flow', to: 1, at: 3.8, dur: 5, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'sum', title: 'So the result is a plain sum', formula: 'mlp.sum',
      notes: 'Because parts only add, the final vector is the embedding plus 24 contributions. We checked it on GPT-2: the sum matches to seven digits. The bars show the real length of each contribution for this token. The last layers write the most. This path also gives gradients a direct way back, one reason why deep models can be trained.',
      moves: [{ ch: 'sizes', to: 1, at: 0.4, dur: 2.6, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'lanes', title: 'Attention mixes tokens, the MLP does not', formula: 'mlp.block',
      notes: 'Now several tokens at once, one line each. In attention, information moves between lines: follow one colour down the staircase, always from earlier tokens to later ones. A bigger bead means more weight; these are real weights from one head. In the MLP every token is alone: the same function runs on each line, and no line sees another. So: attention collects, the MLP processes.',
      shot: { x: LANES_X - 1.6, y: 0.4, z: 0, r: 38, az: -18, el: 11 }, shotDur: 2.8,
      moves: [{ ch: 'lanes', to: 1, at: 1.4, dur: 1.4 }, { ch: 'mix', to: 1, at: 3, dur: 2.6, ease: 'linear' }, { ch: 'think', to: 1, at: 6, dur: 2, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'expand', title: 'Inside: 768 numbers become 3,072', formula: 'mlp.full',
      notes: 'Block 5 of GPT-2, for the token "old". Each small square is one real number. The first matrix makes four times as many numbers. Each of the 3,072 is a dot product: how well does this vector match one learned pattern? Bright means a match.',
      shot: { x: MLP_X - 1, y: 0, z: 0, r: 47, az: -16, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'inp', to: 1, at: 1.4, dur: 1.4, ease: 'linear' }, { ch: 'wide', to: 1, at: 3, dur: 2.8, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'gelu', title: 'GELU: a soft gate', formula: 'mlp.gelu',
      notes: 'Without a non-linear step the two matrices would collapse into one. GELU passes large positive numbers almost unchanged and pushes negative ones to about zero. The bars behind it are the real 3,072 values: most of them are negative. GPT-2 uses a close approximation of this curve.',
      shot: { x: GELU_X - 1.6, y: 2.4, z: 0, r: 34, az: -10, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'curve', to: 1, at: 1.4, dur: 1.6 }, { ch: 'hist', to: 1, at: 2.4, dur: 1.8, ease: 'linear' }, { ch: 'ball', to: 1, at: 4.2, dur: 0.6 }, { ch: 'probe', to: 2.8, at: 4.8, dur: 4 }],
      hold: 2,
    },
    {
      id: 'sparse', title: 'Only a few neurons stay on', formula: 'mlp.full',
      notes: 'After GELU, 14% of the neurons are above zero here; over all layers and tokens of this sentence it is 16%. The second matrix then adds up what the active ones want to write. One way to read this: a pattern on the way in, a fact or a nudge on the way out, so the MLP works like a memory.',
      shot: { x: MLP_X + 1, y: 0, z: 0, r: 49, az: -22, el: 14 }, shotDur: 2.8,
      moves: [{ ch: 'act', to: 1, at: 1.8, dur: 2.2 }, { ch: 'out', to: 1, at: 4.4, dur: 1.6, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'lens', title: 'Watch the answer form', formula: 'mlp.lens',
      notes: 'The sentence is "The small robot climbed the old tower. The small robot climbed the old …". After each block we read the stream as if it were the last one. First the model only repeats "old". Then it tries to finish the word: "old fashioned", "oldest". After 8 blocks "tower" appears and stays. This trick is called the logit lens; the early readings are rough.',
      shot: { x: LENS_X - 0.8, y: 1.7, z: 0, r: 47, az: -13, el: 9 }, shotDur: 2.8,
      moves: [{ ch: 'lens', to: 1, at: 1.6, dur: 6, ease: 'linear' }],
      hold: 2.5,
    },
    {
      id: 'params', title: 'Where the parameters live', formula: 'mlp.params',
      notes: 'GPT-2 small has 124 million parameters, and almost half of them, 57 million, sit in the MLPs. That is twice as much as in attention: 8d² against 4d² per block. In larger models of this kind the token table matters less, so the MLP share grows towards two thirds.',
      shot: { x: PARAM_X - 1.8, y: 2.1, z: 0, r: 39, az: -14, el: 10 }, shotDur: 2.8,
      moves: [{ ch: 'params', to: 1, at: 1.6, dur: 2.6, ease: 'linear' }],
      hold: 2.5,
    },
  ],
  controls: [{ ch: 'probe', label: 'Input to GELU', min: -4.4, max: 3, step: 0.05, from: 'gelu' }],

  async create({ root, camera }) {
    const [data, model] = await Promise.all([loadData<MlpData>('mlp'), loadData<MachineData>('overview')]);
    const hue = Object.fromEntries((['x', 'w', 's', 'z', 'mute', 'ink'] as const).map((h) => [h, new THREE.Color(theme[h])])) as Record<'x' | 'w' | 's' | 'z' | 'mute' | 'ink', THREE.Color>;
    const p = new THREE.Vector3(), q = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Color();
    const quiet = (text: string, h: number) => new Tag(root, [{ text, color: theme.mute, weight: 500 }], h);

    // --- The stream --------------------------------------------------------------------------------------
    const beam = new Cells(root, 2), parts = new Cells(root, LAYERS * 2, { text: true }), wires = new Cells(root, LAYERS * 4, { plain: true });
    const START = -(LAYERS * STEP) / 2 - 0.6, END = -START + 0.2;
    const partNames = [new Tag(root, [{ text: 'attention', color: theme.s }], 0.95), new Tag(root, [{ text: 'MLP', color: theme.w }], 0.95)];
    const inName = new Tag(root, 'old', 0.95);
    // Each block: attention above the stream, the MLP below it, and a ring where each result is added. The last two stand beside the names.
    const icons = new Icons(root, [...Array.from({ length: LAYERS * 2 }, (_, k): IconKind => (k % 2 ? 'mlp' : 'attention')), ...Array<IconKind>(LAYERS * 2).fill('add'), 'attention', 'mlp']);
    const longest = Math.max(...data.attnNorm, ...data.mlpNorm);

    // --- Token lanes ---------------------------------------------------------------------------------------
    const L = LANES.length, lanes = new Cells(root, L, { plain: true }), net = new AttentionNet(root, 1, L);
    const pulses = new Cells(root, L), wides = new Cells(root, L, { shape: widen() }), narrows = new Cells(root, L, { shape: narrow() }), card = new Cells(root, 1, { shape: staircase(L) });
    const laneHues = LANES.map((_, i) => new THREE.Color(tokenHues[i % tokenHues.length])), weights = model.attention[model.layer][model.head];
    const laneNames = LANES.map((t, i) => new Tag(root, [{ text: t, color: tokenHues[i % tokenHues.length] }], 0.8));
    const laneParts = [new Tag(root, [{ text: 'attention', color: theme.s }], 0.95), new Tag(root, [{ text: 'MLP', color: theme.w }], 0.95)];
    const laneY = (i: number) => (2.5 - i) * 1.55;

    // --- Inside one MLP --------------------------------------------------------------------------------------
    const small = { rows: 32, cols: 24 }, big = { rows: 48, cols: 64 }, S = 0.24;
    const IN_X = -12.6, OUT_X = 13;
    // 4,608 cells: the group is hidden as a whole, so they cost nothing while the camera is elsewhere.
    const grids = new THREE.Group();
    root.add(grids);
    const input = new Cells(grids, 768, { plain: true }), hidden = new Cells(grids, 3072, { plain: true }), output = new Cells(grids, 768, { plain: true });
    const frame = new Cells(root, 4, { plain: true });
    const top = (v: number[]) => v.map(Math.abs).sort((x, y) => x - y)[Math.floor(v.length * 0.98)];
    const inMax = top(data.input), outMax = top(data.output), post = data.pre.map(gelu), preMax = 2;
    const sizes = [['768', 'x'], ['3,072', 'w'], ['768', 'z']].map(([t, h]) => new Tag(root, [{ text: t, color: theme[h as 'x' | 'w' | 'z'], font: fonts.mono }], 1));
    const active = post.filter((v) => v > 0).length / post.length;
    const activeTag = new Tag(root, [{ text: `${fmt(active * 100, 0)}% above zero`, color: theme.w }], 0.95);

    // --- GELU ------------------------------------------------------------------------------------------------------
    class Gelu extends THREE.Curve<THREE.Vector3> {
      override getPoint(t: number, o = new THREE.Vector3()) { const x = lerp(CURVE.from, CURVE.to, t); return o.set(GELU_X + 2 + x * CURVE.sx, gelu(x) * CURVE.sy, 0); }
    }
    const tube = new THREE.TubeGeometry(new Gelu(), 240, 0.09, 10);
    const curve = new THREE.Mesh(tube, new THREE.MeshBasicMaterial({ color: theme.ink }));
    root.add(curve);
    const BIN = 0.2, first = Math.floor(CURVE.from / BIN), bins = Array.from({ length: Math.ceil((CURVE.to - CURVE.from) / BIN) + 1 }, (_, i) => {
      const from = (first + i) * BIN;
      return { x: from + BIN / 2, n: data.pre.filter((v) => v >= from && v < from + BIN).length };
    });
    const fullest = Math.max(...bins.map((k) => k.n));
    const hist = new Cells(root, bins.length), axes = new Cells(root, 3, { plain: true }), ball = new Cells(root, 1);
    const reading = new Tag(root, ' ', 0.85), axisNames = [quiet('−4', 0.62), quiet('−2', 0.62), quiet('0', 0.62), quiet('2', 0.62)];

    // --- Logit lens --------------------------------------------------------------------------------------------------
    const G = data.lens.length, lens = new Cells(root, G, { text: true, shadow: true });
    const guesses = data.lens.map((l) => new Tag(root, [{ text: l.top.startsWith(' ') ? l.top.trim() : `-${l.top}`, color: l.top === ' tower' ? theme.z : theme.ink }], 0.72));
    const stops = data.lens.map((_, i) => quiet(i ? `${i}` : 'input', 0.62));
    const after = quiet('blocks passed', 0.62);

    // --- Parameters ----------------------------------------------------------------------------------------------------
    const shares = ([['mlp', 'MLP'], ['tokens', 'token table'], ['attention', 'attention'], ['positions', 'positions']] as const).map(([k, name]) => ({ n: data.params[k], tag: new Tag(root, name, 0.85) }));
    const total = Object.values(data.params).reduce((x, y) => x + y, 0);
    const bars = new Cells(root, shares.length, { text: true, shadow: true });
    const percents = shares.map((s) => quiet(`${fmt((s.n / total) * 100, s.n / total < 0.01 ? 1 : 0)}%`, 0.7));

    /** One grid of values as thin tiles, or as bars when `tall` is given. */
    const grid = (cells: Cells, g: typeof small, x0: number, color: THREE.Color, show: number, value: (i: number) => number, max: number, tall?: (i: number) => number) => {
      const n = g.rows * g.cols;
      for (let i = 0; i < n; i++) {
        const col = i % g.cols, row = Math.floor(i / g.cols), s = stagger(show, col, g.cols, 0.6);
        if (s < 0.002) { cells.hide(i); continue; }
        const d = 0.12 + (tall?.(i) ?? 0);
        cells.put(i, p.set(MLP_X + x0 + (col - (g.cols - 1) / 2) * S, ((g.rows - 1) / 2 - row) * S, d / 2), IDENTITY, S * 0.88 * s, S * 0.88 * s, d, valueColor(color, value(i), max, c));
      }
      cells.commit();
    };

    return (ch) => {
      const looking = (x: number) => Math.abs(ch['cam.x'] - x) < 42;

      // --- The stream ----------------------------------------------------------------------------
      const here = looking(0), on = here ? smooth(ch.beam) : 0, head = lerp(START, END, ch.flow);
      if (on < 0.002) { beam.hide(0); beam.hide(1); } else {
        const len = (END - START) * on;
        beam.put(0, p.set(START + len / 2, 0, 0), IDENTITY, len, 0.62, 0.62, hue.x, 0.35, 0.55);
        const lit = ch.flow > 0.001 && ch.flow < 0.999 ? 1 : 0;
        if (lit) beam.put(1, p.set(head, 0, 0), IDENTITY, 0.8, 0.95, 0.95, hue.x, 0, 1.35); else beam.hide(1);
      }
      beam.commit();
      for (let l = 0; l < LAYERS; l++) for (let m = 0; m < 2; m++) {
        const k = l * 2 + m, show = here ? stagger(ch.blocks, k, LAYERS * 2) : 0, sign = m ? -1 : 1;
        const x = -((LAYERS - 1) * STEP) / 2 + l * STEP + (m ? 0.62 : -0.62);
        if (show < 0.002) { parts.hide(k); icons.hide(k); icons.hide(LAYERS * 2 + k); wires.hide(k * 2); wires.hide(k * 2 + 1); continue; }
        const size = stagger(ch.sizes, l, LAYERS, 0.6), norm = (m ? data.mlpNorm : data.attnNorm)[l];
        const near = clamp01(1 - Math.abs(head - x) / 1.1) * (ch.flow > 0.001 && ch.flow < 0.999 ? 1 : 0);
        // The shapes make room for bars: how much each part really adds.
        const h = 0.12 + (norm / longest) * 5.4, grown = h * smooth(size * 2 - 1);
        if (size < 0.5) parts.hide(k); else parts.put(k, p.set(x, sign * (0.75 + grown / 2), 0), IDENTITY, 1.12, grown, 1.12, m ? hue.w : hue.s, 0, 0.75);
        icons.put(k, { x, y: sign * 2.75, size: 1.75 * show * (1 - smooth(size * 2)), gain: 0.8 + 0.6 * near });
        icons.put(LAYERS * 2 + k, { x: x + 0.42, y: 0, z: 0.42, size: 0.95 * show * (1 - smooth(size * 2)), gain: 0.75 + 0.5 * near });
        parts.label(k, fmt(norm, 0), q.set(x, sign * (0.75 + h + 0.5), 0.3), camera.quaternion, 0, smooth(size * 3 - 2), 1.75);
        const gone = show * (1 - smooth(size * 3));
        wires.line(k * 2, a.set(x - 0.42, sign * 0.3, 0).clone(), b.set(x - 0.42, sign * 2.05, 0).clone(), 0.09, hue.x, gone, 0.3 * (1 - near));
        wires.line(k * 2 + 1, a.set(x + 0.42, sign * 2.05, 0).clone(), b.set(x + 0.42, sign * 0.3, 0).clone(), 0.09, m ? hue.w : hue.s, gone, 0.3 * (1 - near));
      }
      [0, 1].forEach((m) => icons.put(LAYERS * 4 + m, { x: START - 1.6, y: m ? -4.1 : 4.1, size: 1.6 * (here ? smooth(ch.sizes * 3 - 1) : 0) }));
      parts.commit(); wires.commit(); icons.commit();
      partNames.forEach((t, m) => t.place(p.set(START - 0.2, m ? -2.6 : 2.6, 0), here ? smooth(ch.blocks * 3) : 0, camera, 'right'));
      inName.place(p.set(START - 0.5, 0, 0), on, camera, 'right');

      // --- Token lanes -----------------------------------------------------------------------------
      const lane = looking(LANES_X) ? smooth(ch.lanes) : 0, W = 25, ATT = -4.4, MLP = 6.4;
      const D = 1.2, HALF = (D * L) / 2;
      if (lane < 0.002) card.hide(0);
      else card.put(0, p.set(LANES_X + ATT, 0, -0.45), IDENTITY, D * L * lane, 1.55 * L * lane, 0.14, hue.s, 0.72, 0.7);
      card.commit();
      // The real weights of one head. Each token keeps its own colour, so you see where it travels.
      if (lane < 0.5) net.hide(0); else net.put(0, weights, { x: LANES_X + ATT, y: 0, z: 0, dx: D, dy: 1.55, show: ch.mix, weave: 1, tokens: laneHues });
      net.commit();
      for (let i = 0; i < L; i++) {
        const y = laneY(i), tone = c.set(tokenHues[i % tokenHues.length]).clone();
        if (lane < 0.002) { lanes.hide(i); wides.hide(i); narrows.hide(i); pulses.hide(i); } else {
          lanes.put(i, p.set(LANES_X - W / 2 + (W * lane) / 2, y, 0), IDENTITY, W * lane, 0.16, 0.16, tone, 0.3, 0.8);
          const run = clamp01((ch.think * 1.5) - 0.2), x = lerp(-W / 2, ATT - HALF - 0.5, smooth(ch.mix * 5));
          const at = ch.think > 0 ? lerp(ATT + HALF + 0.5, W / 2 - 0.6, smooth(run)) : lerp(x, ATT + HALF + 0.5, smooth(ch.mix * 4 - 3));
          pulses.put(i, p.set(LANES_X + at, y, 0), IDENTITY, 0.6, 0.6, 0.6, tone, 0, 1.15);
          const busy = Math.max(0, 1 - Math.abs(at - MLP) / 2.2);
          wides.put(i, p.set(LANES_X + MLP - 0.85, y, 0), IDENTITY, 1.7 * lane, 1.2 * lane, 1.2 * lane, hue.w, 0, 0.75 + 0.55 * busy);
          narrows.put(i, p.set(LANES_X + MLP + 0.85, y, 0), IDENTITY, 1.7 * lane, 1.2 * lane, 1.2 * lane, hue.w, 0, 0.75 + 0.55 * busy);
        }
        laneNames[i].place(p.set(LANES_X - W / 2 - 0.6, y, 0), lane, camera, 'right');
      }
      lanes.commit(); wides.commit(); narrows.commit(); pulses.commit();
      laneParts.forEach((t, m) => t.place(p.set(LANES_X + (m ? MLP : ATT), 5.35, 0), lane, camera));

      // --- Inside one MLP --------------------------------------------------------------------------------
      const inside = looking(MLP_X);
      grids.visible = inside;
      if (inside) {
        grid(input, small, IN_X, hue.x, ch.inp, (i) => data.input[i], inMax);
        grid(hidden, big, 0, hue.w, ch.wide, (i) => lerp(data.pre[i], post[i] * 2 - preMax, ch.act), preMax, (i) => Math.max(0, post[i]) * 1.5 * ch.act);
        grid(output, small, OUT_X, hue.z, ch.out, (i) => data.output[i], outMax);
      }
      for (let s = 0; s < 4; s++) {
        const right = s > 1, up = s & 1 ? 1 : -1, g = inside ? smooth(right ? ch.out * 2 : ch.wide * 2) : 0;
        const x0 = (small.cols / 2) * S, y0 = (small.rows / 2) * S, x1 = (big.cols / 2) * S, y1 = (big.rows / 2) * S;
        if (right) frame.line(s, a.set(MLP_X + x1 + 0.1, up * y1, 0).clone(), b.set(MLP_X + OUT_X - x0 - 0.1, up * y0, 0).clone(), 0.06, hue.mute, g, 0.3);
        else frame.line(s, a.set(MLP_X + IN_X + x0 + 0.1, up * y0, 0).clone(), b.set(MLP_X - x1 - 0.1, up * y1, 0).clone(), 0.06, hue.mute, g, 0.3);
      }
      frame.commit();
      sizes[0].place(p.set(MLP_X + IN_X, -4.8, 0), inside ? smooth(ch.inp * 3) : 0, camera);
      sizes[1].place(p.set(MLP_X, -6.7, 0), inside ? smooth(ch.wide * 3) * (1 - smooth(ch.act * 3)) : 0, camera);
      activeTag.place(p.set(MLP_X, -6.7, 0), inside ? smooth(ch.act * 3 - 2) : 0, camera);
      sizes[2].place(p.set(MLP_X + OUT_X, -4.8, 0), inside ? smooth(ch.out * 3) : 0, camera);

      // --- GELU ----------------------------------------------------------------------------------------------
      const atGelu = looking(GELU_X), gx = (x: number) => GELU_X + 2 + x * CURVE.sx;
      curve.visible = atGelu && ch.curve > 0.001;
      tube.setDrawRange(0, Math.floor(tube.index!.count * smooth(ch.curve) / 60) * 60);
      bins.forEach((k, i) => {
        const g = atGelu ? stagger(ch.hist, i, bins.length, 0.7) : 0, h = (k.n / fullest) * 6 * g;
        if (h < 0.01) { hist.hide(i); return; }
        hist.put(i, p.set(gx(k.x), h / 2, -2.6), IDENTITY, BIN * CURVE.sx * 0.9, h, 0.7, hue.w, k.x < 0 ? 0.62 : 0.1, 0.8);
      });
      hist.commit();
      const ax = atGelu ? smooth(ch.curve * 2) : 0, inX = ch.probe, outY = gelu(inX), bl = atGelu ? smooth(ch.ball) : 0;
      axes.line(0, a.set(gx(CURVE.from), 0, 0).clone(), b.set(gx(CURVE.to), 0, 0).clone(), 0.05, hue.mute, ax, 0.2);
      axes.line(1, a.set(gx(0), -0.6, 0).clone(), b.set(gx(0), 7.6, 0).clone(), 0.05, hue.mute, ax, 0.2);
      axes.line(2, a.set(gx(inX), 0, 0.1).clone(), b.set(gx(inX), outY * CURVE.sy, 0.1).clone(), 0.07, hue.z, bl);
      axes.commit();
      if (bl < 0.01) ball.hide(0); else ball.put(0, p.set(gx(inX), outY * CURVE.sy, 0.1), IDENTITY, 0.5 * bl, 0.5 * bl, 0.5 * bl, hue.z, 0, 1.2);
      ball.commit();
      if (bl > 0) reading.set([{ text: fmt(inX, 1), font: fonts.mono }, { text: ' → ', color: theme.mute }, { text: fmt(outY), color: theme.z, font: fonts.mono }]);
      reading.place(p.set(gx(inX) - 0.5, outY * CURVE.sy + 0.95, 0.4), bl, camera, inX > 0.4 ? 'right' : 'center');
      [-4, -2, 0, 2].forEach((v, i) => axisNames[i].place(p.set(gx(v) - (v ? 0 : 0.4), -0.75, 0), ax, camera));

      // --- Logit lens ---------------------------------------------------------------------------------------------
      const atLens = looking(LENS_X);
      data.lens.forEach((l, i) => {
        const g = atLens ? stagger(ch.lens, i, G, 0.8) : 0, x = LENS_X + (i - (G - 1) / 2) * 2.5, h = Math.max(0.05, l.p * 6.4) * g, tower = l.top === ' tower';
        if (g < 0.002) lens.hide(i);
        else {
          lens.put(i, p.set(x, h / 2, 0), IDENTITY, 1.5, h, 1.5, tower ? hue.z : hue.mute, 0, tower ? 0.9 : 0.75);
          lens.label(i, `${fmt(l.p * 100, 0)}%`, q.set(x, h + valueLift(camera, 1.5) + 0.05, 0), camera.quaternion, 0, g, 1.95);
        }
        guesses[i].place(q.set(x + 0.4, -0.7, 0.9), g, camera, 'right', 32);
        stops[i].place(q.set(x, -3.1, 0.9), g, camera);
      });
      lens.commit();
      after.place(q.set(LENS_X, -4.1, 0.9), atLens ? smooth(ch.lens * 3) : 0, camera);

      // --- Parameters ------------------------------------------------------------------------------------------------
      const atParams = looking(PARAM_X);
      shares.forEach((s, i) => {
        const g = atParams ? stagger(ch.params, i, shares.length) : 0, x = PARAM_X + (i - 1.5) * 4.6, h = Math.max(0.05, (s.n / data.params.mlp) * 6) * g;
        if (g < 0.002) bars.hide(i);
        else {
          bars.put(i, p.set(x, h / 2, 0), IDENTITY, 2.4, h, 2.4, hue.w, i ? 0.3 : 0, 0.95);
          bars.label(i, `${fmt(s.n / 1e6, 1)}M`, q.set(x, h + valueLift(camera, 2.4) + 0.15, 0), camera.quaternion, 0, g, 2.9);
        }
        s.tag.place(q.set(x, -0.9, 1.3), g, camera);
        percents[i].place(q.set(x, -1.9, 1.3), g, camera);
      });
      bars.commit();
    };
  },
};
