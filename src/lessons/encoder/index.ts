/**
 * Lecture 11: the encoder, and how it joins the decoder. Claims follow Vaswani et al. (arXiv 1706.03762), BERT
 * (arXiv 1810.04805) and T5 (arXiv 1910.10683). Real weights: tools/export_marian.py. Each scene stands at its own place.
 */
import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { theme, tokenHues } from '../../engine/theme.ts';
import { clamp01, smooth, stagger, type Step } from '../../engine/timeline.ts';
import { causal, cross, encoderScores, full, K, QUERIES, SOURCE, TARGET, V } from '../../math/encoder.ts';
import { Cells, IDENTITY, valueColor } from '../../objects/Cells.ts';
import { Icons, type IconKind } from '../../parts/Icons.ts';
import { loadData } from '../data.ts';

/** Written by tools/export_marian.py from the real translation model. */
export interface TranslateData {
  source: string[]; input: string[]; output: string[]; layers: number; heads: number; width: number; hidden: number; params: number;
  cross: number[][][][]; encoder: number[][][][]; steps: Array<Array<{ token: string; p: number }>>;
}

/** The layer whose cross-attention lines the two sentences up most clearly (they are counted from 1 on screen). */
export const CROSS_LAYER = 4;
const mean = (heads: number[][][]) => heads[0].map((row, i) => row.map((_, j) => heads.reduce((s, h) => s + h[i][j], 0) / heads.length));
/** Cross-attention of one layer, averaged over its heads: one row per written word. */
export const crossMean = (d: TranslateData) => mean(d.cross[CROSS_LAYER]);
/** Encoder self-attention averaged over every layer and head. */
export const encoderMean = (d: TranslateData) => mean(d.encoder.flat());
/** Of the attention the words give to words (the full stop and the end mark left out), the share that goes to later ones. */
export const laterShare = (m: number[][], words: number) => {
  const sum = (v: number[]) => v.reduce((a, b) => a + b, 0), rows = m.slice(0, words).map((r) => r.slice(0, words));
  return sum(rows.map((r, i) => sum(r.slice(i + 1)) / sum(r))) / words;
};

const MAP = 0, TRANS = 120, NOMASK = 240, ROW = 360, EREAL = 480, MEMORY = 600, TWO = 720, CROSS = 840, REAL = 960, CREAL = 1080, WRITE = 1200, BERT = 1320, MASKING = 1440, FAMILIES = 1560;

const view = (x: number, az: number, r = 40) => ({ x, y: 0.3, z: 0, r, az, el: 6 });
const move = (ch: string, to: number, at = 0, dur = 1.2, linear = false) => ({ ch, to, at, dur, ...(linear ? { ease: 'linear' as const } : {}) });
const step = (i: number, id: string, title: string, formula: string, shot: ReturnType<typeof view>, moves: Step['moves'], notes: string): Step =>
  ({ id, title, ...(formula ? { formula } : {}), notes, shot, shotDur: 2.6, drift: i % 2 ? 5 : -5, moves });

export const encoderLesson: Lesson = {
  id: 'encoder',
  title: 'Encoder and decoder',
  summary: 'The other half of the transformer: an encoder with no mask, cross-attention, and the three families of models.',
  channels: {
    map: 0, mine: 0, link: 0, nums: 0, pair: 0, grids: 0, row: 0, flip: 0, ereal: 0, endmark: 0, wordsOnly: 0, mem: 0, two: 0, ask: 0, share: 0, mix: 0, next: 0,
    lit: 0, real: 0, creal: 0, write: 0, bert: 0, masked: 0, fam: 0, pick: 0,
  },
  firstShot: view(MAP, 0),
  steps: [
    step(1, 'halves', 'One half so far', '', view(MAP, -6), [move('map', 1, 2, 6, true), move('mine', 1, 12, 2)],
      'Everything in this series so far was GPT-2, and GPT-2 is one half of a design. The first transformer, from 2017, had two towers. On the right is the one you know: it writes text, one word at a time. On the left is a second one that only reads. It is called the encoder, and the writing side is called the decoder.'),
    step(2, 'translate', 'Why two? Translation', '', view(TRANS, 6), [move('pair', 1, 3, 3), move('pair', 2, 12, 3)],
      'That first transformer was built to translate. Take the red book. In French it is le livre rouge: the book red. To write livre, the second French word, you need book, the third English word. So the translator must be able to read the whole English sentence first, including words that come later. Lecture one showed how recurrent networks struggled with exactly this.'),
    step(1, 'paper', 'The design of 2017', '', view(MAP, 5), [move('mine', 0, 0, 0.8), move('link', 1, 4, 3), move('nums', 1, 12, 2)],
      'Here is that design. The encoder is a stack of six blocks, and so is the decoder, each with eight attention heads and vectors of 512 numbers. The encoder reads the source sentence and hands its result across. Every block of the decoder looks at that result. The blocks are built from parts you know, and two new ones.'),
    step(2, 'nomask', 'The encoder: no mask', 'enc.self', view(NOMASK, -6), [move('grids', 1, 3, 3), move('grids', 2, 12, 3)],
      'The first new part is attention with no mask. In a decoder, on the left here, each word sees itself and earlier words, the staircase. An encoder is not predicting anything, so nothing has to be hidden. On the right every word looks at every word, a full square. Red can now use book, which comes after it. That is the only change: the queries, keys, values and softmax are the ones from lecture four.'),
    step(1, 'row', 'One row, two ways', 'enc.row', view(ROW, 6), [move('row', 1, 2, 2), move('row', 2, 8, 2), move('flip', 1, 23, 2.5)],
      'Check it on the word red, with vectors of two numbers that we chose, used directly as query, key and value. Its scores against the, red and book are 0, 1 and 1. Without a mask, softmax turns them into 0.20, 0.40 and 0.40: red takes as much from book as from itself. Now put the decoder mask back. Book is hidden, and the shares become 0.33, 0.67 and nothing.'),
    step(2, 'ereal', 'On a real translator', 'enc.self', view(EREAL, -5), [move('ereal', 1, 3, 6, true), move('endmark', 1, 16, 1.5), move('wordsOnly', 1, 22.5, 2)],
      'This is a real model, a small English to French translator close to the 2017 design. The square shows its encoder on one sentence, averaged over all its layers and heads. It is filled on both sides of the diagonal. The bright last column is the end mark, which draws a lot of attention. Count only the seven words, and 38 percent of the attention between them still goes to words that come later, which a decoder could never do.'),
    step(1, 'memory', 'Read once, keep the result', 'enc.memory', view(MEMORY, 6), [move('mem', 1, 3, 2), move('mem', 2, 11, 2)],
      'After its six blocks, the encoder leaves one vector for every source word, each of which has seen the whole sentence. From these vectors the decoder gets keys and values: what each source word offers, and what it passes on. In our toy they are two numbers each, chosen by hand, as are the queries that follow. They are computed once, however long the translation turns out to be.'),
    step(2, 'two', 'The decoder asks twice', 'enc.cross', view(TWO, -6), [move('two', 1, 2, 2), move('two', 2, 9, 2)],
      'Each decoder block now has two attentions. First, the one you know: masked, looking back over the French written so far. Then the second new part, cross-attention. Its queries come from the decoder, but its keys and values come from the encoder. So the question is asked in French, and the answer is looked up in English. Then the MLP, as before.'),
    step(1, 'ask', 'Cross-attention: writing “livre”', 'enc.cross', view(CROSS, 5), [move('ask', 1, 2, 2), move('ask', 2, 9, 4, true), move('share', 1, 19, 2.5)],
      'By hand. The decoder has written le and is about to write the next word. Its query is 0, 2. Take the dot product with the key of each English word: the gets 1, red gets 0, book gets 4. Divide by the square root of two and apply softmax. Book takes 85 percent of the attention, the 10 and red 5.'),
    step(2, 'mix', 'Take the values', 'enc.cross', view(CROSS, -4), [move('mix', 1, 3, 3)],
      'Then mix the values with those shares, exactly as before. The result is 1.7 and 0.1, mostly the value of book. This is what the decoder carries forward, and after the rest of the block it helps choose the word livre.'),
    step(1, 'next', 'The next word asks something else', 'enc.cross', view(CROSS, 4), [move('next', 1, 4, 3)],
      'Now livre is written and the decoder moves on. Its new query is 2, 0. The keys and values have not changed, only the question. This time red gets 85 percent, and the result is 0.1 and 1.7, mostly the value of red. So rouge can come out last, although red came second in English.'),
    step(2, 'real', 'The real model translates', '', view(REAL, -6), [move('real', 1, 3, 4, true)],
      'Back to the real translator. It has six encoder blocks and six decoder blocks, eight heads, vectors of 512 numbers and about 75 million parameters. We give it: the small robot found a red book. It writes: le petit robot a trouvé un livre rouge. Small has moved in front of robot, and red has moved behind book.'),
    step(1, 'creal', 'Where it looks while writing', 'enc.cross', view(CREAL, 6), [move('creal', 1, 3, 8, true), move('pick', 1, 17, 2)],
      'This is its cross-attention in the fifth decoder layer, averaged over the eight heads. Each row is one French word being written, each column an English word. Follow the bright cells. Petit looks at small and robot at robot. Then livre looks at book, and rouge at red: the order swaps, as it must. Not every row is this clean, and other layers are much less readable.'),
    step(2, 'write', 'One word at a time', '', view(WRITE, -5), [move('write', 1, 3, 14, true)],
      'The decoder writes exactly as GPT does. At each step it gives a probability to every word it knows, here we always take the top one, and feed it back in. The bars show how sure it was. It stops when it writes the end mark. The encoder ran only once. Its keys and values are kept and reused at every step, the same idea as the cache in lecture nine.'),
    step(1, 'bert', 'Encoder only: BERT', 'enc.self', view(BERT, 5), [move('bert', 1, 3, 3), move('masked', 1, 12, 2)],
      'You can also keep just one tower. BERT, from 2018, keeps only the encoder. It does not write text. Instead, a word is hidden, and the model must recover it using the words on both sides. In these two lines, the words after the gap, ink or dust, are as much of a clue as the words before it. A decoder would only have the left side.'),
    step(2, 'masking', 'How BERT learned', '', view(MASKING, -6), [move('masked', 2, 3, 14, true)],
      'For training, BERT picks 15 percent of the positions. Of those, 80 percent are replaced by a mask token, 10 percent by a random word, and 10 percent are left as they are, and the model predicts the original word at all of them. The trained model is then used to understand text: to classify it, to answer a question by pointing into a passage, or to find names.'),
    step(1, 'families', 'Three designs', '', view(FAMILIES, 4), [move('fam', 3, 3, 9, true)],
      'So there are three designs from the same parts. Encoder only, like BERT: reads everything, gives back one vector per word, good for understanding. Decoder only, like GPT: reads only backwards, writes text, the design of this series. Encoder and decoder, like the original and T5: reads one text completely, then writes another.'),
    step(2, 'which', 'Which one when?', '', view(FAMILIES, -4), [move('pick', 2, 4, 2), move('pick', 3, 17, 2)],
      'Most chat models today are decoder only. They translate too: the English is simply earlier text, so every French word can look back at all of it. An encoder can do one thing a masked decoder cannot: let each source word see the words after it. The T5 paper compared them at equal size, and found that an encoder-decoder, sharing weights between its halves, did better on its tasks than a plain decoder language model. So the choice is still a real one.'),
    step(1, 'end', 'The whole picture', '', view(MAP, 0), [move('nums', 0, 0, 0.5), move('mine', 0, 0, 0.5), move('link', 0, 0, 0.5), move('link', 1, 3, 3), move('lit', 1, 10, 1.5), move('lit', 2, 14, 1.5), move('lit', 3, 18, 1.5)],
      'Here is the whole picture. An encoder, attention with no mask. A decoder, attention with a mask. And cross-attention as the bridge between them. GPT keeps the right tower without the bridge, BERT the left, and translators like this one keep both. Underneath, it is still the operation we built by hand: ask, compare, share, mix. There is one more piece many models use today: a mixture of experts.'),
  ],

  async create({ root, camera }) {
    const data = await loadData<TranslateData>('translate');
    const hue = Object.fromEntries((['x', 'w', 'q', 'k', 'v', 's', 'z', 'mute', 'ink'] as const).map((h) => [h, new THREE.Color(theme[h])])) as Record<'x' | 'w' | 'q' | 'k' | 'v' | 's' | 'z' | 'mute' | 'ink', THREE.Color>;
    const p = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Color();
    const tag = (text: string, color: string = theme.ink, h = 0.9) => new Tag(root, [{ text, color }], h);
    const quiet = (text: string, h = 0.8) => tag(text, theme.mute, h);
    const word = (i: number) => new THREE.Color(tokenHues[i % tokenHues.length]);

    /** Blocks with something printed on them, handed out in order within one frame. */
    const pool = (n: number, slot?: number) => {
      const cells = new Cells(root, n, { text: true, ...(slot ? { slot } : {}) });
      let next = 0;
      return {
        put(text: string, x: number, y: number, w: number, h: number, color: THREE.Color, show: number, dim = 0, gain = 0.9, dark = false) {
          const i = next++;
          if (show < 0.004) { cells.hide(i); return; }
          cells.put(i, p.set(x, y, 0), IDENTITY, w * show, h * show, 0.6 * show, color, dim, gain);
          cells.label(i, text, p, IDENTITY, 0.32, show * (1 - dim * 0.6), Math.min(w * 0.9, h * 1.9), dark);
        },
        done() { for (; next < n; next++) cells.hide(next); next = 0; cells.commit(); },
      };
    };
    const values = pool(420), words = pool(120, 256);
    const lines = new Cells(root, 80, { plain: true });
    let used = 0;
    const line = (x1: number, y1: number, x2: number, y2: number, color: THREE.Color, grow: number, width = 0.07, dim = 0) => {
      if (used < 80) lines.line(used++, a.set(x1, y1, -0.2), b.set(x2, y2, -0.2), width, color, clamp01(grow), dim);
    };
    const num = (v: number) => (v === 0 ? '0' : Number.isInteger(v) ? String(v) : fmt(v));
    /** A number on a block; brighter means larger. */
    const value = (v: number, x: number, y: number, color: THREE.Color, max: number, show: number, w = 1.9, h = 1.3, text = num(v)) =>
      values.put(text, x, y, w, h, valueColor(color, v, max, c, false), show, 0, 0.9, Math.abs(v) / max > 0.6);

    // --- The two towers ---------------------------------------------------------------------------------------------
    const BLOCKS = 3;
    const kinds: IconKind[] = [...Array.from({ length: BLOCKS }, (): IconKind[] => ['full', 'mlp']).flat(), ...Array.from({ length: BLOCKS }, (): IconKind[] => ['attention', 'cross', 'mlp']).flat()];
    const icons = new Icons(root, kinds);
    const towerNames = [tag('encoder: reads', theme.s, 1.15), tag('decoder: writes', theme.s, 1.15)];
    const mineName = tag('what we built: GPT-2', theme.z, 1.05), more = [quiet('6 blocks, 3 drawn'), quiet('6 blocks, 3 drawn')];
    const paper = quiet('8 heads per attention  ·  512 numbers per vector', 0.95);
    const legend = [tag('no mask', theme.s, 0.85), tag('masked', theme.s, 0.85), tag('cross', theme.s, 0.85), tag('MLP', theme.w, 0.85)];
    const legendIcons = new Icons(root, ['full', 'attention', 'cross', 'mlp']);

    const twoIcons = new Icons(root, ['attention', 'cross', 'mlp', 'full']);

    // --- Family maps ------------------------------------------------------------------------------------------------
    const fam = new Icons(root, ['full', 'mlp', 'attention', 'mlp', 'full', 'mlp', 'attention', 'cross', 'mlp']);
    const famNames = [tag('encoder only', theme.ink, 1.1), tag('decoder only', theme.ink, 1.1), tag('encoder and decoder', theme.ink, 1.1)];
    const famExamples = [quiet('BERT: understand', 0.95), quiet('GPT: write', 0.95), quiet('2017, T5: read, then write', 0.95)];

    // --- Fixed labels -----------------------------------------------------------------------------------------------
    const en = quiet('English', 0.9), fr = quiet('French', 0.9);
    const gridNames = [tag('decoder: staircase', theme.s), tag('encoder: full square', theme.s)];
    const rowNames = [tag('scores for “red”', theme.mute), tag('shares, no mask', theme.s), tag('shares, decoder mask', theme.s)];
    const later = tag(`${fmt(laterShare(encoderMean(data), data.source.length - 2) * 100, 0)}% of the attention between words goes to later ones`, theme.ink, 0.95);
    const endName = tag('end mark', theme.ink, 0.85);
    const memNames = [tag('key', theme.k), tag('value', theme.v), tag('one vector per word, after 6 blocks', theme.mute, 0.8)];
    const twoNames = [tag('1. masked: the French so far', theme.s, 0.95), tag('2. cross: the English', theme.s, 0.95)];
    const qkv = [tag('Q', theme.q), tag('K, V', theme.k), tag('Q, K, V', theme.ink)];
    const askNames = [tag('query (French)', theme.q), tag('keys (English)', theme.k), tag('score', theme.mute), tag('share', theme.s), tag('values', theme.v), tag('result', theme.z)];
    const realNote = quiet('opus-mt-en-fr  ·  6 + 6 blocks  ·  75 million parameters', 0.9);
    const layerNote = quiet(`decoder layer ${CROSS_LAYER + 1} of ${data.layers}, mean of ${data.heads} heads`, 0.85);
    const shares = data.steps.map((s) => quiet(`${Math.round(s[0].p * 100)}%`, 0.85));
    const once = tag('encoder: run once, keys and values reused', theme.k, 0.95);
    const bothSides = quiet('both sides are read', 0.95);
    const recipe = [tag('80%  [MASK]', theme.ink, 1), tag('10%  a random word', theme.ink, 1), tag('10%  left as it is', theme.ink, 1)];
    const picked = tag('15% of positions are picked', theme.z, 1.05);

    return (ch) => {
      used = 0;
      const near = (x: number) => Math.abs(ch['cam.x'] - x) < 55;
      const on = (x: number, v: number) => (near(x) ? smooth(v) : 0);
      const say = (t: Tag, x: number, y: number, show: number, align: 'left' | 'center' | 'right' = 'center') => t.place(p.set(x, y, 0.4), show, camera, align);

      // --- Two towers ------------------------------------------------------------------------------------------
      {
        const atMap = near(MAP), EX = MAP - 6.5, DX = MAP + 7, mine = smooth(ch.mine), by = (i: number) => -3.6 + i * 2.9;
        // At the end each tower is lit in turn: GPT keeps the right one, BERT the left.
        const dimEnc = smooth(ch.lit) * (1 - smooth(ch.lit - 1)), dimDec = smooth(ch.lit - 1) * (1 - smooth(ch.lit - 2)), alone = Math.max(dimEnc, dimDec);
        let k = 0;
        for (let i = 0; i < BLOCKS; i++) {
          const s = atMap ? stagger(ch.map, i, BLOCKS * 2, 0.5) : 0;
          [-1.3, 1.3].forEach((dx) => icons.put(k++, { x: EX + dx, y: by(i), size: 2.1 * s, gain: 0.95 - 0.6 * Math.max(mine, dimEnc) }));
        }
        for (let i = 0; i < BLOCKS; i++) {
          const s = atMap ? stagger(ch.map, BLOCKS + i, BLOCKS * 2, 0.5) : 0;
          [-2.6, 0, 2.6].forEach((dx, j) => icons.put(k++, { x: DX + dx, y: by(i), size: 2.1 * s, gain: 0.95 - Math.max(j === 1 ? 0.65 * Math.max(mine, alone) : 0, 0.6 * dimDec) }));
        }
        const shown = atMap ? smooth(ch.map * 2) : 0;
        say(towerNames[0], EX, 4.8, shown); say(towerNames[1], DX, 4.8, shown);
        say(more[0], EX, -5.6, atMap ? smooth(ch.map * 3 - 2) : 0); say(more[1], DX, -5.6, atMap ? smooth(ch.map * 3 - 2) : 0);
        say(mineName, DX, 6.2, on(MAP, ch.mine));
        // The encoder's result goes across to the cross-attention of every decoder block.
        const link = atMap ? ch.link * (1 - ch.mine) * (1 - alone) : 0;
        line(EX + 2.6, by(2), EX + 4.4, by(2), hue.k, link * 3, 0.12);
        line(EX + 4.4, by(2), EX + 4.4, by(0) - 1.4, hue.k, link * 3 - 0.6, 0.12);
        for (let i = 0; i < BLOCKS; i++) {
          line(EX + 4.4, by(i) - 1.4, DX, by(i) - 1.4, hue.k, link * 2 - 0.8, 0.09);
          line(DX, by(i) - 1.4, DX, by(i) - 0.95, hue.k, link * 5 - 4, 0.09);
        }
        say(paper, MAP, -6.9, on(MAP, ch.nums));
        const lg = atMap ? smooth(ch.nums) : 0;
        legend.forEach((t, i) => {
          legendIcons.put(i, { x: MAP - 13.4, y: 3 - i * 2.1, size: 1.2 * lg });
          say(t, MAP - 12.4, 3 - i * 2.1, lg, 'left');
        });
        icons.commit(); legendIcons.commit();
      }

      // --- Translation -------------------------------------------------------------------------------------------
      {
        const x = (i: number) => TRANS - 6 + i * 6, one = on(TRANS, ch.pair), two = near(TRANS) ? clamp01(ch.pair - 1) : 0;
        SOURCE.forEach((w, i) => words.put(w, x(i), 2.6, 4, 1.7, word(i), one, 0, 0.9, true));
        const order = [0, 2, 1]; // le → the, livre → book, rouge → red
        TARGET.forEach((w, i) => {
          words.put(w, x(i), -2.6, 4, 1.7, word(order[i]), smooth(two * 2 - i * 0.3), 0, 0.9, true);
          line(x(order[i]), 1.6, x(i), -1.6, word(order[i]), two * 2.4 - 0.6 - i * 0.4, 0.14);
        });
        say(en, x(0) - 3.4, 2.6, one, 'right'); say(fr, x(0) - 3.4, -2.6, smooth(two * 3), 'right');
      }

      // --- Staircase and full square ------------------------------------------------------------------------------
      {
        const P = 2.1;
        [causal, full].forEach((m, g) => {
          const x0 = NOMASK + (g ? 4.6 : -7.4), show = near(NOMASK) ? clamp01(ch.grids - g) : 0;
          SOURCE.forEach((w, i) => {
            words.put(w, x0 - 1.9, 2 - i * P, 2.6, 1.1, word(i), smooth(show * 3), 0, 0.85, true);
            words.put(w, x0 + i * P + 0.4, 4.4, 1.9, 1.1, word(i), smooth(show * 3), 0, 0.85, true);
            SOURCE.forEach((_, j) => {
              const s = smooth(show * 2 - (i * 3 + j) / 12);
              if (g || j <= i) value(m[i][j], x0 + j * P + 0.4, 2 - i * P, hue.s, 0.7, s, 1.9, 1.9, fmt(m[i][j]));
            });
          });
          say(gridNames[g], x0 + P, -4.6, smooth(show * 3));
        });
      }

      // --- One row ----------------------------------------------------------------------------------------------------
      {
        const x = (j: number) => ROW - 1 + j * 4.4, one = on(ROW, ch.row), two = near(ROW) ? clamp01(ch.row - 1) : 0, f = near(ROW) ? ch.flip : 0;
        SOURCE.forEach((w, j) => {
          words.put(w, x(j), 4.2, 3, 1.3, word(j), one, 0, 0.9, true);
          value(encoderScores[1][j], x(j), 1.8, hue.s, 1.6, smooth(one * 2 - j * 0.3), 2.6, 1.5);
          // The cell turns, and the masked share is put on half way.
          const turn = Math.max(0.05, Math.abs(Math.cos(Math.PI * f))), m = f > 0.5 ? causal : full, s = smooth(two * 2 - j * 0.3);
          value(m[1][j], x(j), -1.2, hue.s, 0.7, s, 2.6, 1.5 * turn, fmt(m[1][j]));
        });
        say(rowNames[0], x(0) - 3, 1.8, one, 'right');
        say(rowNames[f > 0.5 ? 2 : 1], x(0) - 3, -1.2, smooth(two * 2), 'right');
        say(rowNames[f > 0.5 ? 1 : 2], x(0) - 3, -1.2, 0, 'right');
      }

      // --- The real encoder ----------------------------------------------------------------------------------------------
      {
        const m = encoderMean(data), n = m.length, P = 1.02, x = (j: number) => EREAL - 2 + j * P, y = (i: number) => 4.3 - i * P;
        const show = near(EREAL) ? ch.ereal : 0, top = Math.max(...m.flat());
        data.source.forEach((w, i) => {
          words.put(w, x(0) - 2.4, y(i), 3.1, 0.9, hue.mute, smooth(show * 3), 0, 0.8);
          words.put(w, x(i), y(0) + 1.3, 0.96, 0.8, hue.mute, smooth(show * 3), 0, 0.8);
        });
        // The end mark's column is pointed at; then everything that is not a word steps back, and the figure for the words comes in.
        const mark = near(EREAL) ? smooth(ch.endmark) * (1 - smooth(ch.wordsOnly)) : 0, only = near(EREAL) ? smooth(ch.wordsOnly) : 0, words7 = data.source.length - 2;
        m.forEach((row, i) => row.forEach((v, j) => values.put('', x(j), y(i), 0.94, 0.94, valueColor(hue.s, v, top * 0.6, c, false), smooth(show * 2.4 - (i + j) / (2 * n)), i >= words7 || j >= words7 ? only * 0.8 : 0)));
        line(x(n - 1) + 1.6, y(0) + 1.3, x(n - 1) + 0.7, y(0) + 0.5, hue.ink, mark, 0.12);
        say(endName, x(n - 1) + 1.8, y(0) + 1.5, mark, 'left');
        say(later, EREAL + 2, -5.8, only);
      }

      // --- What the encoder leaves behind -----------------------------------------------------------------------------------
      {
        const x = (i: number) => MEMORY - 4 + i * 6.4, one = on(MEMORY, ch.mem), two = near(MEMORY) ? clamp01(ch.mem - 1) : 0;
        SOURCE.forEach((w, i) => {
          words.put(w, x(i), 4.4, 4, 1.4, word(i), one, 0, 0.9, true);
          line(x(i), 3.5, x(i), 2.3, hue.mute, one * 2 - 0.4);
          [0, 1].forEach((d) => {
            value(K[i][d], x(i) - 1 + d * 2, 1.2, hue.k, 2, smooth(two * 2 - i * 0.2));
            value(V[i][d], x(i) - 1 + d * 2, -1.6, hue.v, 2, smooth(two * 2 - 0.5 - i * 0.2));
          });
        });
        say(memNames[0], x(0) - 3.2, 1.2, smooth(two * 2), 'right'); say(memNames[1], x(0) - 3.2, -1.6, smooth(two * 2), 'right');
        say(memNames[2], x(1), -4, smooth(one * 2 - 1));
      }

      // --- The decoder block's two attentions ----------------------------------------------------------------------------------
      {
        const one = on(TWO, ch.two), two = near(TWO) ? clamp01(ch.two - 1) : 0;
        twoIcons.put(0, { x: TWO - 4, y: 0, size: 3.6 * one });
        twoIcons.put(1, { x: TWO + 3.5, y: 0, size: 3.6 * smooth(two * 2) });
        twoIcons.put(2, { x: TWO + 10, y: 0, size: 3 * smooth(two * 2 - 0.6) });
        twoIcons.put(3, { x: TWO + 3.5, y: 6, size: 2.6 * smooth(two * 2) });
        twoIcons.commit();
        line(TWO - 9, 0, TWO - 6.2, 0, hue.x, one, 0.14);
        line(TWO - 1.9, 0, TWO + 1.4, 0, hue.x, two * 2, 0.14);
        line(TWO + 5.6, 0, TWO + 8.2, 0, hue.x, two * 2 - 0.6, 0.14);
        line(TWO + 3.5, 4.4, TWO + 3.5, 2.1, hue.k, two * 2 - 0.4, 0.14);
        say(twoNames[0], TWO - 5.5, -3, one); say(twoNames[1], TWO + 5, -3, smooth(two * 2));
        say(qkv[2], TWO - 7.6, 0.9, one); say(qkv[0], TWO - 0.2, 0.9, smooth(two * 2)); say(qkv[1], TWO + 4.2, 3.4, smooth(two * 2), 'left');
      }

      // --- Cross-attention by hand --------------------------------------------------------------------------------------------------
      {
        const atCross = near(CROSS), one = atCross ? smooth(ch.ask) : 0, two = atCross ? clamp01(ch.ask - 1) : 0, sh = on(CROSS, ch.share), mix = on(CROSS, ch.mix);
        const turn = atCross ? ch.next : 0, second = turn > 0.5 ? 1 : 0, flat = Math.max(0.05, Math.abs(Math.cos(Math.PI * turn)));
        const r = cross[second], q = QUERIES[second], rowY = (i: number) => 2.4 - i * 2.9, KX = CROSS - 2.2, SX = CROSS + 2.8, AX = CROSS + 6, VX = CROSS + 9.6;
        [0, 1].forEach((d) => value(q[d], CROSS - 11 + d * 2, -0.5, hue.q, 2, one, 1.9, 1.3 * flat));
        say(askNames[0], CROSS - 10, 1.1, one);
        SOURCE.forEach((w, i) => {
          words.put(w, KX - 3.4, rowY(i), 2.6, 1.2, word(i), one, 0, 0.9, true);
          [0, 1].forEach((d) => value(K[i][d], KX + d * 2, rowY(i), hue.k, 2, one));
          const s = smooth(two * 2 - i * 0.4);
          line(CROSS - 8, -0.5, KX - 5, rowY(i), hue.q, one, 0.05, 0.5);
          value(r.scores[i], SX, rowY(i), hue.s, 4, s, 1.7, 1.3 * flat);
          value(r.shares[i], AX, rowY(i), hue.s, 0.9, sh, 1.9, 1.3 * flat, fmt(r.shares[i]));
          [0, 1].forEach((d) => value(V[i][d], VX + d * 2, rowY(i), hue.v, 2, mix, 1.8));
        });
        say(askNames[1], KX + 1, 4.3, one); say(askNames[2], SX, 4.3, smooth(two * 3)); say(askNames[3], AX, 4.3, sh); say(askNames[4], VX + 1, 4.3, mix);
        [0, 1].forEach((d) => value(r.context[d], VX + d * 2, -6.2, hue.z, 2, smooth(mix * 2 - 1), 1.8, 1.3 * flat, fmt(r.context[d], 1)));
        say(askNames[5], VX - 1.4, -6.2, smooth(mix * 2 - 1), 'right');
      }

      // --- The real sentence pair --------------------------------------------------------------------------------------------------
      {
        const src = data.source.slice(0, -1), tgt = data.output.slice(0, -1), show = near(REAL) ? ch.real : 0, P = 3.3;
        const sx = (i: number) => REAL + (i - (src.length - 1) / 2) * P, tx = (i: number) => REAL + (i - (tgt.length - 1) / 2) * P;
        src.forEach((w, i) => words.put(w, sx(i), 2.4, 3.2, 1.5, hue.x, smooth(show * 2 - i / src.length), 0, 0.85, true));
        tgt.forEach((w, i) => words.put(w, tx(i), -2.2, 3.2, 1.5, hue.z, smooth(show * 2.4 - 0.8 - i / tgt.length * 0.6), 0, 0.85, true));
        say(en, sx(0), 4.2, smooth(show * 3)); say(fr, tx(0), -4, smooth(show * 3 - 1.5));
        say(realNote, REAL, -6, smooth(show * 3));
      }

      // --- Real cross-attention --------------------------------------------------------------------------------------------------------
      {
        const m = crossMean(data), P = 1.32, x = (j: number) => CREAL - 2.6 + j * P, y = (i: number) => 4.8 - i * 1.04;
        const show = near(CREAL) ? ch.creal : 0, pick = near(CREAL) ? smooth(ch.pick) : 0;
        data.source.forEach((w, j) => words.put(w, x(j), y(0) + 1.4, 1.26, 0.9, hue.x, smooth(show * 4), 0, 0.8, true));
        data.output.forEach((w, i) => words.put(w, x(0) - 2.8, y(i), 3.4, 0.92, hue.z, smooth(show * 3 - i / data.output.length), 0, 0.8, true));
        m.forEach((row, i) => row.forEach((v, j) => {
          const swap = (data.output[i] === 'livre' && data.source[j] === 'book') || (data.output[i] === 'rouge' && data.source[j] === 'red');
          values.put(swap && pick > 0.5 ? fmt(v) : '', x(j), y(i), 1.22, 0.94, valueColor(hue.s, v, 0.8, c, false), smooth(show * 2.4 - i / m.length - j / 20), swap ? 0 : pick * 0.55, 0.9, v > 0.45);
        }));
        say(layerNote, CREAL + 4, -6, smooth(show * 3));
      }

      // --- One word at a time -------------------------------------------------------------------------------------------------------------
      {
        const show = near(WRITE) ? ch.write : 0, n = data.steps.length, P = 2.7, x = (i: number) => WRITE + (i - (n - 1) / 2) * P;
        data.steps.forEach((s, i) => {
          const g = stagger(show, i, n, 0.85), top = s[0], h = 0.2 + top.p * 6 * g;
          values.put('', x(i), -2.6 + h / 2, 1.6, h, hue.z, smooth(g * 3), 0, 0.85);
          words.put(top.token, x(i), -3.8, 2.5, 1.2, hue.z, smooth(g * 3), 0, 0.8, true);
          say(shares[i], x(i), -2.6 + h + 0.8, smooth(g * 2 - 1));
        });
        say(once, WRITE, -6, smooth(show * 3 - 2));
      }

      // --- BERT ----------------------------------------------------------------------------------------------------------------------------------
      {
        const show = on(BERT, ch.bert), hide = near(BERT) ? smooth(ch.masked) : 0;
        const rows = [['the', 'new', 'book', 'smelled', 'of', 'ink'], ['the', 'old', 'book', 'smelled', 'of', 'dust']];
        rows.forEach((r, k) => {
          const y = 2.6 - k * 5, x = (i: number) => BERT + (i - 2.5) * 4.2;
          r.forEach((w, i) => {
            const gap = i === 2, turned = gap && hide > 0.5;
            words.put(turned ? '[MASK]' : w, x(i), y, 3.6, 1.5 * (gap ? Math.max(0.05, Math.abs(Math.cos(Math.PI * hide))) : 1), turned ? hue.z : hue.x, smooth(show * 2 - i / 8), 0, 0.85, true);
            if (!gap) line(x(i), y - 0.9, x(2), y - 1.7, hue.s, hide * 2 - 1, 0.05, 0.2);
          });
          line(x(2), y - 1.7, x(2), y - 0.85, hue.s, hide * 2 - 1, 0.09);
        });
        say(bothSides, BERT, -5.4, smooth(hide * 2 - 1));
      }

      // --- How BERT learned ---------------------------------------------------------------------------------------------------------------------------
      {
        const show = near(MASKING) ? clamp01(ch.masked - 1) : 0, x = (i: number) => MASKING + (i - 9.5) * 1.3;
        // 3 of 20 positions is 15%.
        const marked = [3, 9, 16];
        for (let i = 0; i < 20; i++) {
          const m = marked.indexOf(i) >= 0 && show > 0.25;
          values.put('', x(i), 3.4, 1.1, 1.5, m ? hue.z : hue.x, smooth(show * 6 - i / 20), m ? 0 : 0.3, 0.9);
        }
        say(picked, MASKING, 5.4, smooth(show * 4 - 1));
        recipe.forEach((t, i) => say(t, MASKING - 5, -0.2 - i * 1.9, smooth(show * 4 - 1.6 - i * 0.6), 'left'));
      }

      // --- Three families -------------------------------------------------------------------------------------------------------------------------------
      {
        const atFam = near(FAMILIES), x = [FAMILIES - 10, FAMILIES - 0.5, FAMILIES + 9.5], pick = atFam ? smooth(ch.pick - 1) : 0, both = atFam ? smooth(ch.pick - 2) : 0;
        const g = (i: number) => (atFam ? stagger(clamp01(ch.fam / 3), i, 3, 0.4) : 0);
        const put = (k: number, i: number, dx: number, y: number) => fam.put(k, { x: x[i] + dx, y, size: 2.4 * g(i), gain: 0.95 - 0.35 * [pick, both, pick * (1 - both)][i] });
        put(0, 0, -1.3, 0); put(1, 0, 1.3, 0);
        put(2, 1, -1.3, 0); put(3, 1, 1.3, 0);
        put(4, 2, -1.3, 1.6); put(5, 2, 1.3, 1.6); put(6, 2, -2.6, -1.6); put(7, 2, 0, -1.6); put(8, 2, 2.6, -1.6);
        fam.commit();
        famNames.forEach((t, i) => say(t, x[i], 4.4, g(i)));
        famExamples.forEach((t, i) => say(t, x[i], -4.4, g(i)));
      }

      for (; used < 80; used++) lines.hide(used);
      lines.commit(); values.done(); words.done();
    };
  },
};
