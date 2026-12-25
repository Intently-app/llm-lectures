/**
 * Lecture 12: mixture of experts. Claims follow Shazeer et al. (arXiv 1701.06538), the Switch Transformer
 * (arXiv 2101.03961), Mixtral (arXiv 2401.04088) and DeepSeekMoE (arXiv 2401.06066). Real weights:
 * tools/export_granite_moe.py. Each scene stands at its own place.
 */
import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { theme } from '../../engine/theme.ts';
import { clamp01, smooth, stagger, type Step } from '../../engine/timeline.ts';
import { balance, K, N, ROUTER, route, TOKENS } from '../../math/moe.ts';
import { Cells, IDENTITY, valueColor } from '../../objects/Cells.ts';
import { Icons, type IconKind } from '../../parts/Icons.ts';
import { loadData } from '../data.ts';

/** Written by tools/export_granite_moe.py from the real model. */
export interface MoeData {
  layers: number; experts: number; used: number; params: number; expertParams: number; activeParams: number;
  tokens: string[]; shown: number; picks: Array<Array<[number, number]>>; banks: number[]; shared: number[];
  load: Record<'story' | 'code' | 'maths' | 'all', number[]>; sampleTokens: number; repeats: number[]; repeatsByLoad: number[];
  /** The experts that one token of the sentence was sent to, in every block. */
  pathToken: number; path: number[][];
}

/** Mixtral 8x7B, as its paper gives them: experts per block, experts per token, billions of parameters. */
export const MIXTRAL = { experts: 8, used: 2, total: 47, active: 13 };
/** GPT-2 small, from lecture 7: the MLPs' share of the parameters. */
export const MLP_SHARE = 0.46;
/** The two cases of the balance step: every token on one expert, and the three worked tokens. */
export const LOPSIDED = TOKENS.map(() => [8, 0, 0, 0]);
/** Of the shown block: the expert (counted from 0) whose use differs most between the three kinds of text. */
export const CONTRAST = 2;
export const KINDS = ['story', 'code', 'maths'] as const;

const GROW = 0, CUT = 120, ROUTE = 240, RUN = 360, MANY = 480, COUNT = 600, MIXT = 720, BAL = 840, REAL = 960, SENT = 1080, LOAD = 1200, TOPIC = 1320, FINE = 1440, END = 1560;

const view = (x: number, az: number, r = 40) => ({ x, y: 0.3, z: 0, r, az, el: 6 });
const move = (ch: string, to: number, at = 0, dur = 1.2, linear = false) => ({ ch, to, at, dur, ...(linear ? { ease: 'linear' as const } : {}) });
const step = (i: number, id: string, title: string, formula: string, shot: ReturnType<typeof view>, moves: Step['moves'], notes: string): Step =>
  ({ id, title, ...(formula ? { formula } : {}), notes, shot, shotDur: 2.6, drift: i % 2 ? 5 : -5, moves });

export const moeLesson: Lesson = {
  id: 'moe',
  title: 'Mixture of experts',
  summary: 'Many MLPs, a router that picks a few for each token, and why total and active parameters differ.',
  channels: { heavy: 0, cut: 0, ask: 0, top: 0, run: 0, mix: 0, many: 0, count: 0, mixt: 0, mem: 0, bal: 0, real: 0, sent: 0, bank: 0, load: 0, kind: 0, rep: 0, fine: 0, end: 0 },
  firstShot: view(GROW, 0),
  steps: [
    step(1, 'heavy', 'The heavy part', '', view(GROW, -6), [move('heavy', 1, 2, 3), move('heavy', 2, 11, 3)],
      'In GPT-2, the MLPs hold almost half of all the weights. To make a model know more, the obvious move is to make them bigger. But every token passes through every weight, so each extra weight costs time on every single token. Can we have many weights, and use only a few of them at a time?'),
    step(2, 'cut', 'Many experts, one router', '', view(CUT, 6), [move('cut', 1, 2, 3), move('cut', 2, 10, 2)],
      'This is a mixture of experts. In each block, the one MLP is replaced by several, side by side. Each one is called an expert, although it is just an MLP with its own weights. In front of them stands a new small part, the router. For every token it picks which experts will work on it. Attention and everything else stay as they were.'),
    step(1, 'route', 'The router scores the experts', 'moe.route', view(ROUTE, 5), [move('ask', 1, 2, 2), move('ask', 2, 8, 3)],
      'By hand, with four experts. The token arrives as a vector, here 1, minus 1, 2. The router is a single matrix of weights, one row for each expert, chosen by us for this example. Take the dot product of the token with each row. The four scores are 0.5, 2, minus 1 and 1. That is all the router does: it is one small matrix multiplication.'),
    step(2, 'top', 'Keep the best two', 'moe.gate', view(ROUTE, -5), [move('top', 1, 3, 1.5), move('top', 2, 10, 2)],
      'Keep only the two highest scores, here experts two and four. The other two are thrown away. Then softmax over just these two turns them into shares that add up to one: 0.73 for expert two and 0.27 for expert four. This is how Mixtral does it. It keeps the top two, then applies softmax.'),
    step(1, 'run', 'Only two experts run', '', view(RUN, -6), [move('run', 1, 2, 2), move('run', 2, 8, 3)],
      'Now the token goes into expert two and into expert four, and each gives back a vector. In a real model each expert is a whole MLP; ours are tiny matrices. Experts one and three do nothing at all for this token. No multiplication, no time spent. That is where the saving comes from.'),
    step(2, 'mix', 'Mix the answers', 'moe.mix', view(RUN, 5), [move('mix', 1, 3, 3)],
      'Then add the two answers, each multiplied by its share. 0.73 of the first and 0.27 of the second gives 0.46, 0.54 and 1.46. This result goes on into the stream, exactly where the output of the single MLP used to go. From outside, the block looks the same as before.'),
    step(1, 'many', 'Another token, other experts', '', view(MANY, -5), [move('many', 1, 3, 3), move('many', 2, 10, 2), move('many', 3, 15, 2)],
      'The choice is made again for every token, and again in every block. Take two more tokens. The second one gets experts one and four. The third gets three and two. So across a sentence all four experts are used, but each token only ever pays for two of them.'),
    step(2, 'count', 'Total and active', 'moe.count', view(COUNT, 6), [move('count', 1, 2, 2), move('count', 2, 10, 2)],
      'So a model like this has two sizes. The total is every weight it holds, all the experts included. The active number is what one token actually passes through. Take away the experts a token does not use. When you read the size of an open model, look for both numbers.'),
    step(1, 'mixtral', 'Mixtral 8x7B', '', view(MIXT, -5), [move('mixt', 1, 3, 2), move('mixt', 2, 9, 3)],
      'A well known example is Mixtral, from 2024. Every block has eight experts and uses two of them for each token. It holds 47 billion parameters, but a token only uses 13 billion of them. The name, eight by seven B, is not eight separate models: only the MLP part is repeated eight times, the attention is shared.'),
    step(2, 'memory', 'Memory follows the total', '', view(MIXT, 5), [move('mem', 1, 3, 2), move('mem', 2, 10, 2)],
      'This matters when you run a model yourself. Any token may need any expert, so all of them have to be in memory. At two bytes a weight, 47 billion weights are 94 gigabytes, while 13 billion would be 26. So memory follows the total size, and the work per token follows the active size. Cheap to compute, but not cheap to hold.'),
    step(1, 'balance', 'Keeping the experts busy', 'moe.balance', view(BAL, -6), [move('bal', 1, 3, 2), move('bal', 2, 13, 2)],
      'There is a catch in training. If one expert gets a little better early on, the router sends it more tokens, so it learns more, and soon it gets everything while the others learn nothing. So a penalty is added to the loss. It is large when a few experts take all the tokens, here 4, and close to 1 when the tokens are spread, as with our three.'),
    step(2, 'real', 'A real one, measured', '', view(REAL, 6), [move('real', 1, 3, 6, true), move('real', 2, 13, 2)],
      'Now a real model that fits on a laptop: a Granite model from IBM. It has 24 blocks, 32 experts in each, and uses 8 of them for a token. The lit squares are the eight that one word, river, was sent to in each block. In total it holds 1.33 billion parameters, but a token passes through only 429 million. The experts are 91 percent of everything the model holds.'),
    step(1, 'sentence', 'One sentence, one block', '', view(SENT, -5), [move('sent', 1, 3, 9, true)],
      'Here is block 12 reading one sentence. Each row is a token, each column an expert, and eight squares light up in every row. Brighter means a larger share. Some tokens lean on one expert: the first word, She, gives it 80 percent. Most spread their share over the eight.'),
    step(2, 'bank', 'The same word, twice', '', view(SENT, 5), [move('bank', 1, 3, 2), move('bank', 2, 12, 2)],
      'The sentence says bank twice, once by the river and once for money. The token is the same, but attention has mixed in the words before it, so the router sees two different vectors. Still, in this block, seven of the eight experts are the same. In other blocks it is as few as four.'),
    step(1, 'load', 'Who gets used', '', view(LOAD, -6), [move('load', 1, 3, 4, true), move('load', 2, 13, 2)],
      'How busy is each expert? We gave the model three short texts, a story, some code and some maths, 320 tokens together. If the work were even, each expert would see 25 percent of the tokens. In this block it is far from even. The busiest one is used for 51 percent of them, the quietest for less than 1.'),
    step(2, 'topics', 'Experts in what?', '', view(TOPIC, 6), [move('kind', 1, 2, 2), move('kind', 2, 7, 2), move('kind', 3, 12, 2), move('rep', 1, 19, 2)],
      'Split the same count by the kind of text. Look at expert three. It is used for 84 percent of the code tokens and 66 percent of the maths, but only 5 percent of the story. So the kind of text changes who is busy. That does not make it a code expert: in the maths it also reads plain words. Neighbours matter too. 25 percent of tokens get the same best expert as the token before, where load alone would give 9. These are small samples, from one block.'),
    step(1, 'fine', 'Smaller experts, and shared ones', '', view(FINE, -5), [move('fine', 1, 3, 3), move('fine', 2, 10, 3)],
      'Newer designs adjust the recipe. DeepSeekMoE cuts each expert into smaller ones and picks more of them, for about the same work, which allows many more combinations. It also keeps a few shared experts that every token uses, to hold the common knowledge, so that the others do not all have to learn it again.'),
    step(2, 'end', 'What to remember', '', view(END, 0), [move('end', 3, 2, 8, true)],
      'To sum up. A router picks a few experts for every token, and their answers are mixed. The model holds far more weights than one token uses. Memory follows the total, compute follows the active part. That is why many large open models are built this way, and why you should check both numbers before you try to run one.'),
  ],

  async create({ root, camera }) {
    const data = await loadData<MoeData>('moe');
    const hue = Object.fromEntries((['x', 'w', 's', 'z', 'mute', 'ink', 'bad'] as const).map((h) => [h, new THREE.Color(theme[h])])) as Record<'x' | 'w' | 's' | 'z' | 'mute' | 'ink' | 'bad', THREE.Color>;
    const p = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Color();
    const tag = (text: string, color: string = theme.ink, h = 0.9) => new Tag(root, [{ text, color }], h);
    const quiet = (text: string, h = 0.8) => tag(text, theme.mute, h);

    /** Blocks with something printed on them, handed out in order within one frame. */
    const pool = (n: number, slot?: number) => {
      const cells = new Cells(root, n, { text: true, ...(slot ? { slot } : {}) });
      let next = 0;
      return {
        put(text: string, x: number, y: number, w: number, h: number, color: THREE.Color, show: number, dim = 0, dark = false) {
          const i = next++;
          if (show < 0.004) { cells.hide(i); return; }
          cells.put(i, p.set(x, y, 0), IDENTITY, w * show, h * show, 0.6 * show, color, dim, 0.9);
          cells.label(i, text, p, IDENTITY, 0.32, show * (1 - dim * 0.6), Math.min(w * 0.9, h * 1.9), dark);
        },
        done() { for (; next < n; next++) cells.hide(next); next = 0; cells.commit(); },
      };
    };
    const values = pool(1500), words = pool(80, 256);
    const lines = new Cells(root, 80, { plain: true });
    let used = 0;
    const line = (x1: number, y1: number, x2: number, y2: number, color: THREE.Color, grow: number, width = 0.07, dim = 0) => {
      if (used < 80) lines.line(used++, a.set(x1, y1, -0.2), b.set(x2, y2, -0.2), width, color, clamp01(grow), dim);
    };
    const num = (v: number) => (v === 0 ? '0' : Number.isInteger(v) ? String(v).replace('-', '−') : fmt(v));
    /** A number on a block; brighter means larger. */
    const value = (v: number, x: number, y: number, color: THREE.Color, max: number, show: number, w = 1.9, h = 1.3, text = num(v), dim = 0) =>
      values.put(text, x, y, w, h, valueColor(color, v, max, c, false), show, dim, v / max > 0.45);

    /** Icons, handed out in order within one frame, like the blocks. */
    const iconSet = (kind: IconKind, n: number) => {
      const icons = new Icons(root, Array<IconKind>(n).fill(kind));
      let next = 0;
      return {
        put(x: number, y: number, size: number, dim = 0) { icons.put(next++, { x, y, size, dim }); },
        done() { for (; next < n; next++) icons.hide(next); next = 0; icons.commit(); },
      };
    };
    const nets = iconSet('mlp', 60), routers = iconSet('router', 8), adds = iconSet('add', 4);

    const toys = TOKENS.map(route);
    const count = (v: number) => (v >= 1e9 ? `${fmt(v / 1e9)} billion` : `${Math.round(v / 1e6)} million`);

    // --- Fixed labels -----------------------------------------------------------------------------------------------
    const share = [tag(`MLPs ${Math.round(MLP_SHARE * 100)}%`, theme.w), quiet('everything else', 0.9)];
    const gpt = quiet('GPT-2 small: 124 million weights', 0.9);
    const bigger = tag('bigger MLP: every token pays for all of it', theme.ink, 0.95);
    const cutNames = [tag('one MLP', theme.w), tag('router', theme.w), tag('experts', theme.w)];
    const routeNames = [tag('token', theme.x), tag('router weights', theme.w), tag('scores', theme.mute), tag('shares', theme.s)];
    const rowName = (n: number) => Array.from({ length: n }, (_, i) => quiet(`expert ${i + 1}`, 0.85));
    const routeRows = rowName(N), runRows = rowName(N), manyCols = rowName(N);
    const runNames = [tag('token', theme.x), tag('each answer', theme.mute), tag('share', theme.s), tag('mixed', theme.z)];
    const manyNames = toys.map((_, i) => quiet(`token ${i + 1}`, 0.9));
    const countNames = [tag(`held: all ${N} experts`, theme.ink, 1), tag(`used by one token: ${K}`, theme.z, 1)];
    const mixNames = [tag(`total: ${MIXTRAL.total} billion`, theme.w, 1.1), tag(`active: ${MIXTRAL.active} billion`, theme.z, 1.1), quiet('Mixtral 8x7B: 8 experts, 2 per token', 0.95)];
    const memNames = [tag(`in memory: ${MIXTRAL.total * 2} GB`, theme.w, 1), tag(`worked through: ${MIXTRAL.active * 2} GB of weights`, theme.z, 1), quiet('at 2 bytes a weight, weights only', 0.85)];
    const balNames = [tag(`all to one: ${fmt(balance(LOPSIDED), 1)}`, theme.bad, 1), tag(`spread: ${fmt(balance(toys.map((t) => t.scores)), 1)}`, theme.z, 1), quiet('penalty, before its small factor α', 0.85)];
    const realNames = [tag(`${data.layers} blocks, ${data.experts} experts in each, ${data.used} used`, theme.mute, 0.9), tag(`total: ${count(data.params)}`, theme.w, 1.1), tag(`active: ${count(data.activeParams)}`, theme.z, 1.1), quiet('Granite 3.0 1B-A400M, Apache-2.0', 0.8), quiet(`lit: the experts for “${data.tokens[data.pathToken].trim()}”`, 0.85)];
    const sentNames = [quiet(`${data.experts} experts →`, 0.85), quiet(`block ${data.shown + 1} of ${data.layers}: brighter = larger share`, 0.85)];
    const bankNote = tag(`“bank” twice: ${data.shared[data.shown]} of ${data.used} experts in common`, theme.ink, 1);
    const fair = data.used / data.experts;
    const loadNames = [quiet(`share of ${data.sampleTokens} tokens that use each expert, block ${data.shown + 1}`, 0.9), tag(`white line: an even share, ${Math.round(fair * 100)}%`, theme.ink, 0.9)];
    const percent = (v: number) => `${Math.round(v * 100)}%`;
    const kindNames = KINDS.map((k) => tag(`${k}: ${percent(data.load[k][CONTRAST])}`, theme.ink, 1));
    const kindNote = quiet(`block ${data.shown + 1}: share of each text’s tokens that use each expert`, 0.9);
    const contrastName = tag(`expert ${CONTRAST + 1}`, theme.z, 0.9);
    const repNames = [tag(`same best expert as the token before: ${percent(data.repeats[data.shown])}`, theme.z, 1), quiet(`from load alone: ${percent(data.repeatsByLoad[data.shown])}`, 0.9)];
    const fineNames = [tag('before: 4 experts, 2 used', theme.w, 1), tag('8 half-size experts, 4 used', theme.w, 1), tag('+ a shared one, always used', theme.z, 1)];
    const endNames = [tag('a router picks a few experts per token', theme.ink, 1.05), tag('memory follows the total', theme.w, 1.05), tag('compute follows the active part', theme.z, 1.05)];

    return (ch) => {
      used = 0;
      const near = (x: number) => Math.abs(ch['cam.x'] - x) < 55;
      const on = (x: number, v: number) => (near(x) ? smooth(v) : 0);
      const part = (x: number, v: number, from: number) => (near(x) ? clamp01(v - from) : 0);
      const say = (t: Tag, x: number, y: number, show: number, align: 'left' | 'center' | 'right' = 'center') => t.place(p.set(x, y, 0.4), show, camera, align);

      // --- The MLPs' share -------------------------------------------------------------------------------------
      {
        const one = on(GROW, ch.heavy), two = part(GROW, ch.heavy, 1), W = 22, x0 = GROW - 9;
        const w = W * MLP_SHARE * one;
        values.put('', x0 + w / 2, 3.4, w, 1.8, hue.w, one);
        values.put('', x0 + W * MLP_SHARE + (W * (1 - MLP_SHARE)) / 2, 3.4, W * (1 - MLP_SHARE) - 0.1, 1.8, hue.mute, one, 0.5);
        say(share[0], x0 + (W * MLP_SHARE) / 2, 5.2, one); say(share[1], x0 + W * (MLP_SHARE + (1 - MLP_SHARE) / 2), 5.2, one);
        say(gpt, GROW + 2, 1.7, one);
        // The network grows: every token has to go through all of it.
        const size = near(GROW) ? 2.4 + 2.8 * smooth(two * 2 - 0.4) : 0;
        nets.put(GROW + 2, -2.4, size * smooth(two * 3));
        line(GROW - 7, -2.4, GROW + 2 - size * 0.62, -2.4, hue.x, two * 2, 0.16);
        say(bigger, GROW + 2, -6.2, smooth(two * 2 - 0.8));
      }

      // --- One MLP becomes experts and a router ----------------------------------------------------------------
      {
        const one = on(CUT, ch.cut), split = part(CUT, ch.cut, 1);
        const y = (i: number) => 4.2 - i * 2.8;
        for (let i = 0; i < N; i++) {
          const s = smooth(one * 1.6 - i * 0.15), from = { x: CUT + 6, y: 0 };
          nets.put(from.x, from.y + (y(i) - from.y) * s, 2.3 * (near(CUT) ? smooth(ch.cut * 2 - 0.3) : 0));
          line(CUT - 2, 0, CUT + 4.4, y(i), hue.x, split * 2 - i * 0.12, 0.06);
        }
        const big = near(CUT) ? 1 - smooth(ch.cut * 2) : 0;
        nets.put(CUT + 6, 0, 6 * big * (near(CUT) ? 1 : 0));
        say(cutNames[0], CUT + 6, -4.2, big);
        routers.put(CUT - 3.4, 0, 3 * smooth(split * 2));
        line(CUT - 9, 0, CUT - 4.9, 0, hue.x, split * 2, 0.14);
        say(cutNames[1], CUT - 3.4, -2.6, smooth(split * 2)); say(cutNames[2], CUT + 6, -6, smooth(split * 2 - 0.4));
      }

      // --- The router by hand -----------------------------------------------------------------------------------
      {
        const one = on(ROUTE, ch.ask), two = part(ROUTE, ch.ask, 1), top = on(ROUTE, ch.top), sh = part(ROUTE, ch.top, 1);
        const t = toys[0], y = (i: number) => 3.6 - i * 2.5, WX = ROUTE - 2.4, SX = ROUTE + 5.4, GX = ROUTE + 10;
        TOKENS[0].forEach((v, d) => value(v, ROUTE - 10.6 + d * 2, -0.1, hue.x, 2, one));
        say(routeNames[0], ROUTE - 8.6, 1.5, one);
        ROUTER.forEach((row, i) => {
          const kept = t.chosen.includes(i), dim = kept ? 0 : top * 0.75;
          say(routeRows[i], WX - 1.2, y(i), one, 'right');
          row.forEach((v, d) => value(v, WX + d * 1.9, y(i), hue.w, 1, smooth(one * 2 - i * 0.2), 1.75, 1.3, num(v), dim));
          value(t.scores[i], SX, y(i), hue.s, 2, smooth(two * 2 - i * 0.3), 1.9, 1.3, num(t.scores[i]), dim);
          if (kept) value(t.gates[t.chosen.indexOf(i)], GX, y(i), hue.s, 1, smooth(sh * 1.5), 1.9, 1.3, fmt(t.gates[t.chosen.indexOf(i)]));
        });
        say(routeNames[1], WX + 1.9, 5.3, one); say(routeNames[2], SX, 5.3, smooth(two * 2)); say(routeNames[3], GX, 5.3, smooth(sh * 2));
      }

      // --- Two experts run, and their answers are mixed -----------------------------------------------------------
      {
        const one = on(RUN, ch.run), two = part(RUN, ch.run, 1), mix = on(RUN, ch.mix);
        const t = toys[0], y = (i: number) => 4.2 - i * 2.8, EX = RUN - 2.5, AX = RUN + 2.4, GX = RUN + 10.2;
        TOKENS[0].forEach((v, d) => value(v, RUN - 12 + d * 1.8, 0, hue.x, 2, one, 1.7));
        say(runNames[0], RUN - 10.2, 1.6, one);
        for (let i = 0; i < N; i++) {
          const k = t.chosen.indexOf(i);
          nets.put(EX, y(i), 2.2 * (near(RUN) ? smooth(ch.run * 2 - i * 0.1) : 0), k < 0 ? 0.8 : 0);
          say(runRows[i], EX, y(i) - 1.15, one);
          if (k < 0) continue;
          line(RUN - 7.2, 0, EX - 1.6, y(i), hue.x, two * 2, 0.08);
          t.outputs[k].forEach((v, d) => value(v, AX + d * 1.7, y(i), hue.x, 2, smooth(two * 2 - 0.6 - d * 0.1), 1.6, 1.2));
          value(t.gates[k], GX - 2.2, y(i), hue.s, 1, smooth(mix * 3), 1.8, 1.2, `× ${fmt(t.gates[k])}`);
          line(GX - 1.1, y(i), GX + 0.4, y(1) - 1.4, hue.z, mix * 3 - 1, 0.07);
        }
        say(runNames[1], AX + 1.7, 5.9, smooth(two * 2 - 0.6)); say(runNames[2], GX - 2.2, 5.9, smooth(mix * 3));
        adds.put(GX + 1, y(1) - 1.4, 1.4 * smooth(mix * 3 - 1));
        t.out.forEach((v, d) => value(v, GX - 1.2 + d * 1.9, -6, hue.z, 2, smooth(mix * 3 - 2), 1.8, 1.3, fmt(v)));
        say(runNames[3], GX - 2.6, -6, smooth(mix * 3 - 2), 'right');
      }

      // --- Three tokens, three choices ----------------------------------------------------------------------------
      {
        const x = (j: number) => MANY - 3 + j * 4.4, y = (i: number) => 2.2 - i * 3;
        manyCols.forEach((t, j) => { say(t, x(j), 6, on(MANY, ch.many * 2)); nets.put(x(j), 4.4, 2 * (near(MANY) ? smooth(ch.many * 2) : 0)); });
        toys.forEach((t, i) => {
          const s = part(MANY, ch.many, i);
          words.put(`token ${i + 1}`, x(0) - 5, y(i), 3.4, 1.3, hue.x, smooth(s * 2), 0.3);
          say(manyNames[i], x(0) - 5, y(i), 0);
          for (let j = 0; j < N; j++) {
            const k = t.chosen.indexOf(j), show = smooth(s * 2 - j * 0.2);
            if (k < 0) values.put('', x(j), y(i), 3.6, 1.6, hue.mute, show, 0.75);
            else value(t.gates[k], x(j), y(i), hue.s, 0.9, show, 3.6, 1.6, fmt(t.gates[k]));
          }
        });
      }

      // --- Total and active ---------------------------------------------------------------------------------------
      {
        const one = on(COUNT, ch.count), two = part(COUNT, ch.count, 1), x = (i: number) => COUNT - 6 + i * 5;
        for (let i = 0; i < N; i++) nets.put(x(i), 1.2, 3.4 * (near(COUNT) ? smooth(ch.count * 2 - i * 0.15) : 0), toys[0].chosen.includes(i) ? 0 : 0.75 * smooth(two * 2));
        line(x(0) - 2, 4, x(N - 1) + 2, 4, hue.ink, one * 2 - 0.6, 0.12);
        say(countNames[0], COUNT + 1.5, 5.2, smooth(one * 2 - 0.8));
        toys[0].chosen.forEach((i) => line(x(i) - 1.6, -1.6, x(i) + 1.6, -1.6, hue.z, two * 2, 0.2));
        say(countNames[1], COUNT + 1.5, -3.4, smooth(two * 2 - 0.5));
      }

      // --- Mixtral -------------------------------------------------------------------------------------------------
      {
        const one = on(MIXT, ch.mixt), two = part(MIXT, ch.mixt, 1), mem = on(MIXT, ch.mem), mem2 = part(MIXT, ch.mem, 1);
        const x = (i: number) => MIXT - 8 + i * 2.9, W = 22;
        for (let i = 0; i < MIXTRAL.experts; i++) nets.put(x(i), 4.2, 2.5 * (near(MIXT) ? smooth(ch.mixt * 2 - i * 0.1) : 0), i === 2 || i === 5 ? 0 : 0.7 * smooth(two * 2));
        say(mixNames[2], MIXT + 2, 6, one);
        const tw = W * smooth(two * 1.5), aw = W * (MIXTRAL.active / MIXTRAL.total) * smooth(two * 1.5 - 0.4);
        values.put('', MIXT - 9 + tw / 2, 1, tw, 1.4, hue.w, smooth(two * 3));
        values.put('', MIXT - 9 + aw / 2, -2.4, aw, 1.4, hue.z, smooth(two * 3 - 0.8));
        const swap = smooth(mem * 2 - 0.3);
        say(mixNames[0], MIXT - 9, 2.6, smooth(two * 2) * (1 - swap), 'left'); say(mixNames[1], MIXT - 9, -0.8, smooth(two * 2 - 0.8) * (1 - smooth(mem2 * 2)), 'left');
        say(memNames[0], MIXT - 9, 2.6, swap, 'left'); say(memNames[1], MIXT - 9, -0.8, smooth(mem2 * 2), 'left');
        say(memNames[2], MIXT + 2, -5, smooth(mem2 * 2 - 0.5));
      }

      // --- Balance ---------------------------------------------------------------------------------------------------
      {
        const one = on(BAL, ch.bal), two = part(BAL, ch.bal, 1);
        const groups = [[3, 0, 0, 0], Array.from({ length: N }, (_, j) => toys.filter((t) => t.chosen[0] === j).length)];
        groups.forEach((g, k) => {
          const x0 = BAL + (k ? 4 : -8), s = k ? two : one;
          g.forEach((v, j) => {
            const h = 0.15 + v * 1.9 * smooth(s * 2 - j * 0.15);
            values.put('', x0 + j * 2.1, -2 + h / 2, 1.7, h, k ? hue.z : hue.bad, smooth(s * 3));
            nets.put(x0 + j * 2.1, -3.2, 1.6 * smooth(s * 3));
          });
          say(balNames[k], x0 + 3.1, 5.2, smooth(s * 2 - 0.5));
        });
        say(balNames[2], BAL + 1, -5.6, smooth(one * 2 - 1));
      }

      // --- The real model: every block's experts ---------------------------------------------------------------------
      {
        const show = near(REAL) ? ch.real : 0, one = clamp01(show), two = clamp01(show - 1), P = 0.66;
        const x = (j: number) => REAL - 8.5 + j * P, y = (i: number) => 4.4 - i * 0.4;
        for (let i = 0; i < data.layers; i++) {
          const g = stagger(one, i, data.layers, 0.8);
          for (let j = 0; j < data.experts; j++) values.put('', x(j), y(i), 0.56, 0.36, hue.w, g, data.path[i].includes(j) ? 0 : 0.82 * smooth(one * 2 - 0.6));
        }
        const mid = x(15.5);
        say(realNames[0], mid, 5.5, smooth(one * 3));
        say(realNames[4], mid, -5.5, smooth(one * 3 - 1.4));
        say(realNames[1], mid - 5.5, -6.8, smooth(two * 2)); say(realNames[2], mid + 5.5, -6.8, smooth(two * 2 - 0.7));
        say(realNames[3], mid, -8.1, smooth(one * 3 - 1));
      }

      // --- One sentence in one block -------------------------------------------------------------------------------
      {
        const show = near(SENT) ? ch.sent : 0, n = data.tokens.length, H = Math.min(0.78, 11 / n), W = 0.62;
        const x = (j: number) => SENT - 7.5 + j * W, y = (i: number) => 5 - i * H;
        const look = on(SENT, ch.bank), other = part(SENT, ch.bank, 1);
        data.tokens.forEach((w, i) => {
          const bank = data.banks.includes(i), dim = bank ? 0 : look * 0.75, g = stagger(show, i, n, 0.8);
          words.put(w.trim(), x(0) - 2.1, y(i), 3.3, H * 0.9, bank && look > 0.5 ? hue.z : hue.mute, smooth(show * 4), dim);
          const picked = new Map(data.picks[i]);
          for (let j = 0; j < data.experts; j++) {
            const gate = picked.get(j);
            if (gate === undefined) values.put('', x(j), y(i), W * 0.9, H * 0.82, hue.mute, g, 0.82);
            else values.put('', x(j), y(i), W * 0.9, H * 0.82, valueColor(hue.s, gate, 0.35, c, false), g, dim);
          }
        });
        say(sentNames[0], x(0) - 2.1, 6.1, smooth(show * 3)); say(sentNames[1], x(15.5), -6.6, smooth(show * 3 - 1) * (1 - smooth(look)));
        // Under each expert both "bank"s use, a mark.
        if (look > 0) {
          const [first, second] = data.banks.map((i) => new Set(data.picks[i].map((q) => q[0])));
          [...first].filter((j) => second.has(j)).forEach((j) => line(x(j), y(0) + 0.55, x(j), y(0) + 1, hue.ink, other * 2, 0.16));
        }
        say(bankNote, x(15.5), -6.6, smooth(other * 2 - 0.5));
      }

      // --- How often each expert is used ----------------------------------------------------------------------------
      {
        const show = near(LOAD) ? ch.load : 0, one = clamp01(show), two = clamp01(show - 1), P = 0.78;
        const x = (j: number) => LOAD - 13.5 + j * P, top = Math.max(...data.load.all, fair), h = (v: number) => (v / top) * 7.5;
        data.load.all.forEach((v, j) => {
          const g = stagger(one, j, data.experts, 0.7), tall = 0.08 + h(v) * g;
          values.put('', x(j), -2.4 + tall / 2, 0.62, tall, hue.w, smooth(g * 3));
        });
        say(loadNames[0], LOAD + 1.5, -3.6, smooth(one * 3));
        line(x(0) - 0.5, -2.4 + h(fair), x(data.experts - 1) + 0.5, -2.4 + h(fair), hue.ink, two * 1.4, 0.07);
        say(loadNames[1], LOAD + 1.5, -5, smooth(two * 2 - 0.6));
      }

      // --- The same count, for each kind of text ----------------------------------------------------------------------
      {
        const show = near(TOPIC) ? ch.kind : 0, P = 0.7;
        const x = (j: number) => TOPIC - 9 + j * P, base = (k: number) => 2.6 - k * 3.3;
        KINDS.forEach((kind, k) => {
          const s = clamp01(show - k);
          data.load[kind].forEach((v, j) => {
            const g = stagger(s, j, data.experts, 0.7), tall = 0.06 + v * 2.7 * g;
            values.put('', x(j), base(k) + tall / 2, 0.55, tall, j === CONTRAST ? hue.z : hue.w, smooth(g * 3), j === CONTRAST ? 0 : 0.55);
          });
          say(kindNames[k], x(0) - 0.8, base(k) + 0.8, smooth(s * 2), 'right');
        });
        say(contrastName, x(CONTRAST), 5.9, smooth(show * 2 - 0.6));
        say(kindNote, TOPIC + 2, -5.1, smooth(show * 2));
        const rep = on(TOPIC, ch.rep);
        say(repNames[0], TOPIC + 2, -6.3, rep); say(repNames[1], TOPIC + 2, -7.3, smooth(rep * 2 - 0.6));
      }

      // --- Finer and shared experts ----------------------------------------------------------------------------------
      {
        const one = on(FINE, ch.fine), two = part(FINE, ch.fine, 1);
        for (let i = 0; i < 4; i++) nets.put(FINE - 4 + i * 4, 4, 3 * (near(FINE) ? smooth(ch.fine * 3 - i * 0.2) : 0), i === 1 || i === 3 ? 0 : 0.75);
        for (let i = 0; i < 8; i++) nets.put(FINE - 5 + i * 2, -0.6, 1.7 * smooth(two * 3 - i * 0.1), [1, 2, 5, 7].includes(i) ? 0 : 0.75);
        nets.put(FINE + 1, -4.8, 2.6 * smooth(two * 2 - 0.9));
        say(fineNames[0], FINE - 7, 4, smooth(one * 2), 'right'); say(fineNames[1], FINE - 7, -0.6, smooth(two * 2), 'right'); say(fineNames[2], FINE - 1, -4.8, smooth(two * 2 - 1), 'right');
      }

      // --- Summary ----------------------------------------------------------------------------------------------------
      {
        const one = on(END, ch.end), x = (i: number) => END - 4 + i * 4.2;
        routers.put(END - 9.5, 2.6, 3.4 * smooth(one));
        for (let i = 0; i < N; i++) { nets.put(x(i), 2.6, 3 * (near(END) ? smooth(ch.end - i * 0.15) : 0), toys[0].chosen.includes(i) ? 0 : 0.75 * smooth(ch.end - 0.5)); }
        say(endNames[0], END, -0.8, smooth(one)); say(endNames[1], END, -3, part(END, ch.end, 1)); say(endNames[2], END, -5, part(END, ch.end, 2));
      }

      for (; used < 80; used++) lines.hide(used);
      lines.commit(); values.done(); words.done(); nets.done(); routers.done(); adds.done();
    };
  },
};
