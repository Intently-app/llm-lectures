/** The scenes added to make the attention lecture clearer. Each stands at its own place, away from the main one. */
import * as THREE from 'three';
import type { Channels, Step } from '../../engine/timeline.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { theme, tokenHues } from '../../engine/theme.ts';
import { smooth } from '../../engine/timeline.ts';
import { AGREE, ASKS, barred, BIG, BOOKS, bookShares, dots, FIRST, follow, lastOutput, recipe, SHUFFLED, SMALL, spreadOf, zeroed } from '../../math/attentionExtra.ts';
import { softmax } from '../../math/linalg.ts';
import { T, tokens, X } from '../../math/toy.ts';
import { Cells, IDENTITY } from '../../objects/Cells.ts';
import { staircase } from '../../parts/shapes.ts';

const LIB = 200, RECIPE = 320, AGREEX = 440, SPREAD = 560, INF = 680, FOLLOW = 800, ORDER = 920;

export const channels = {
  books: 0, ask: 0, match: 0, share: 0, blend: 0, lines: 0, total: 0, agree: 0, hist: 0, wide: 0, fixed: 0, soften: 0, sharpen: 0,
  zero: 0, bar: 0, fvec: 0, fq: 0, fs: 0, fa: 0, fz: 0, sent: 0, shuffled: 0, same: 0, asks: 0, packs: 0,
};

const move = (ch: string, to: number, at = 0, dur = 1.2, linear = false) => ({ ch, to, at, dur, ...(linear ? { ease: 'linear' as const } : {}) });
const step = (i: number, id: string, title: string, formula: string, x: number, moves: Step['moves'], notes: string): Step =>
  ({ id, title, ...(formula ? { formula } : {}), notes, shot: { x, y: 0.3, z: 0, r: 40, az: i % 2 ? -8 : 7, el: 7 }, shotDur: 2.6, drift: i % 2 ? 6 : -6, moves });

export const steps = {
  library: [
    step(1, 'library', 'Think of a library', '', LIB, [move('books', 4, 3, 5, true), move('ask', 1, 9, 1.5), move('match', 4, 15, 6, true)],
      'Before any numbers, a picture. You walk into a library with a question: tell me about robots. Every book has a label on its spine, and pages inside. You do not read every page. You compare your question with each label and see how well it fits. Robots fits very well, machines fairly well, gardening and cooking not at all. Keep these three things in mind: your question, the labels, and the pages.'),
    step(2, 'blend', 'Not one book, a mix', '', LIB, [move('share', 1, 4, 3), move('blend', 1, 15, 2)],
      'A real librarian would hand you one book. Attention does something softer. It turns the match of every book into a share of your attention, and the shares add up to 100 percent: about 68 for robots, 25 for machines, and a few percent each for the rest. Then it takes that much of the pages of every book, and mixes them. Question, label and pages are exactly what we will call query, key and value.'),
  ],
  recipe: step(1, 'recipe', 'One number is a small recipe', 'attn.projOne', RECIPE, [move('lines', 4, 3, 16, true), move('total', 1, 22, 1.5)],
    'Before we do all of them, slow down on one number. The word it has four features in our toy example: how much it is a thing, an action, a word that refers back, and a function word. The first column of the query weights says how much each feature counts. Multiply line by line and add. Refers back gives by far the most: 1.2 times 1.9. So this number of the query comes mostly from the fact that it refers back to something.'),
  agree: step(2, 'agree', 'A dot product measures agreement', 'attn.dot', AGREEX, [move('agree', 3, 3, 18, true)],
    'Why compare with a dot product? Try it with two numbers. The query is 2 and 0. A key that points the same way, 2 and 0, gives 4: they agree. A key at a right angle, 0 and 2, gives zero: they have nothing to do with each other. A key that points the opposite way, minus 2 and 0, gives minus 4: they disagree. One cheap sum, and it tells us how well a question and a label match.'),
  spread: [
    step(1, 'spread', 'More dimensions, wider scores', 'attn.scale', SPREAD, [move('hist', 1, 3, 4, true), move('wide', 1, 13, 4, true), move('fixed', 1, 26, 3)],
      'Now why divide at all? Here are two thousand dot products of random lists of four numbers. Most scores fall close to zero, with a spread of about 2. Now take lists of 64 numbers. Nothing else changed, but the sum has sixteen times as many terms, and the spread grows to about 8, the square root of 64. Divide by that square root, and the spread is back to about 1, whatever the size.'),
    step(2, 'saturate', 'Big scores, winner takes all', 'attn.soft', SPREAD + 40, [move('soften', 1, 4, 2), move('sharpen', 1, 13, 2)],
      'And why does a wide spread matter? Give softmax, the step that turns scores into shares, the scores 1, 2 and 3. It shares them as 9, 24 and 67 percent: the best one wins, but the others still count. Now multiply the same scores by 8. Softmax gives 99.97 percent to one and almost nothing to the rest. A model in that state hardly changes when the losers change, so it learns very slowly. That is the reason to keep scores small.'),
  ],
  inf: step(1, 'inf', 'Why minus infinity, not zero', 'attn.mask', INF, [move('zero', 1, 8, 2), move('bar', 1, 19, 2)],
    'Why hide the future with minus infinity, and not simply with zero? A score of zero is not nothing. It is an ordinary score, and softmax gives it a share. Look at the first word. With zeros in the hidden places it would give 71 percent of its attention to words it must not see. With minus infinity the exponential is exactly zero, and the whole share stays where it is allowed.'),
  follow: [
    step(1, 'follow-ask', 'Follow “it”: ask', 'attn.projOne', FOLLOW, [move('fvec', 1, 3, 1.5), move('fq', 1, 11, 2)],
      'Now let us follow one word all the way, with the numbers in one place. The word is it. First it asks. Its vector goes through the query weights and becomes three numbers: 2.34, 0.46 and minus 0.29. This is its question. The first number is large, and in this toy that first direction means roughly: I am looking for a thing.'),
    step(2, 'follow-compare', 'Follow “it”: compare', 'attn.scale', FOLLOW, [move('fs', 5, 2, 9, true)],
      'Second, it compares. The question meets the key of every word it may see, itself included, and each score is divided by the square root of 3. Robot scores highest, 2.77. Stopped and it itself are near 1.2. The and because are below zero: their keys point away from the question.'),
    step(1, 'follow-share', 'Follow “it”: share', 'attn.soft', FOLLOW, [move('fa', 1, 3, 3)],
      'Third, it shares. Softmax turns the five scores into five shares that add up to one. Robot gets 0.66. Stopped and it get 0.14 each. The and because get 0.03 each. Even the words that scored below zero keep a small share: nothing that is visible is ever fully ignored.'),
    step(2, 'follow-mix', 'Follow “it”: mix', 'attn.mix', FOLLOW, [move('fz', 1, 3, 3)],
      'Fourth, it mixes. Take each word’s value in the share it won, and add them up. The result is 1.34, 0.40 and minus 0.22. That is what the word it adds to its own vector: mostly the value of robot. Ask, compare, share, mix. Every word does these four steps at the same time, and that is all of attention.'),
  ],
  limits: [
    step(1, 'order', 'Attention has no sense of order', '', ORDER, [move('sent', 1, 1, 1.5), move('shuffled', 1, 10, 3), move('same', 1, 20, 2)],
      'Now two things attention cannot do on its own. First, order. Here is our sentence, and here it is with the earlier words shuffled: because stopped the robot it. The last word asks the same question, finds the same keys and values, and gets exactly the same answer. For this last word, nothing we built can tell the two apart. The mask limits which words are seen, but says nothing about their order. That is why lecture three adds position to every vector.'),
    step(2, 'kinds', 'One question at a time', '', ORDER + 40, [move('asks', 2, 2, 6, true), move('packs', 12, 14, 9, true)],
      'Second, each word has only one query here, so it can ask only one question. It may want to know what it refers to, and also what happened to that thing. One mix of values cannot keep two answers apart. So real models run several attentions side by side, each with its own three tables of weights. GPT-2 small runs twelve in every layer. Those are the heads, in lecture six.'),
  ],
};

export function createExtra(root: THREE.Object3D, camera: THREE.Camera): (ch: Channels) => void {
  const p = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Color();
  const hue = Object.fromEntries((['x', 'w', 'q', 'k', 'v', 's', 'z', 'bad', 'mute'] as const).map((h) => [h, new THREE.Color(theme[h])])) as Record<'x' | 'w' | 'q' | 'k' | 'v' | 's' | 'z' | 'bad' | 'mute', THREE.Color>;
  const tag = (text: string, h: number, color: string = theme.ink) => new Tag(root, [{ text, color, weight: 500 }], h);
  const words = (n: number) => new Cells(root, n, { text: true, slot: 420 });
  const block = (cells: Cells, i: number, text: string, x: number, y: number, w: number, color: THREE.Color, on: number, dim = 0, dark = false) => {
    if (on < 0.002) { cells.hide(i); return; }
    cells.put(i, p.set(x, y, 0), IDENTITY, w * on, 1.25 * on, 0.5 * on, color, dim, 0.8);
    cells.label(i, text, p, IDENTITY, 0.27, smooth(on * 2 - 1), 3.1, dark);
  };
  /** A numbered block: brighter means larger, and the number carries the sign. */
  const value = (cells: Cells, i: number, v: number, x: number, y: number, color: THREE.Color, on: number, max = 1, text = fmt(v), w = 2.4) => {
    if (on < 0.002) { cells.hide(i); return; }
    const m = Math.min(1, Math.abs(v) / max);
    cells.put(i, p.set(x, y, 0), IDENTITY, w * on, 1.5 * on, 0.8 * on, c.copy(color).multiplyScalar(0.3 + 0.7 * m), 0, 0.9);
    cells.label(i, text, p, IDENTITY, 0.42, smooth(on * 2 - 1), 2.5, m > 0.55);
  };
  const bar = (cells: Cells, i: number, x: number, y: number, h: number, w: number, color: THREE.Color, on: number) => {
    if (on < 0.002 || h * on < 0.02) cells.hide(i); else cells.put(i, p.set(x, y + (h * on) / 2, 0), IDENTITY, w, h * on, w, color, 0, 0.9);
  };
  const pct = (v: number) => (v > 0 && v < 0.001 ? `${(v * 100).toFixed(2)}%` : v > 0.999 && v < 0.99999 ? `${(v * 100).toFixed(2)}%` : `${Math.round(v * 100)}%`);

  // --- The library -----------------------------------------------------------------------------------------
  const spines = words(4), pages = new Cells(root, 4, {}), libShare = new Cells(root, 4, { plain: true }), mixed = new Cells(root, 4, { plain: true });
  const question = words(1), labelName = tag('labels', 0.85, theme.k), pageName = tag('pages', 0.85, theme.v), askName = tag('your question', 0.85, theme.q), mixName = tag('what you take away', 0.85, theme.z);
  const matches = BOOKS.map((k) => tag(`fit ${k.match}`, 0.85, theme.s)), percents = bookShares.map((v) => tag(pct(v), 0.9, theme.s));
  // --- The recipe --------------------------------------------------------------------------------------------
  const cellsR = new Cells(root, 13, { text: true }), featureNames = recipe.map((r) => tag(r.name, 0.95)), recipeHead = ['feature', 'amount in “it”', 'how much it counts', 'gives'].map((t) => tag(t, 0.75, theme.mute));
  const times = recipe.map(() => tag('×', 1, theme.mute)), equals = recipe.map(() => tag('=', 1, theme.mute)), sumName = tag('add them up:', 0.9, theme.mute);
  // --- Agreement ---------------------------------------------------------------------------------------------
  const arrows = new Cells(root, 18, { plain: true }), agreeTags = AGREE.map((g) => tag(`(${ASKS.join(', ')}) · (${g.k.join(', ').replace('-', '−')}) = ${String(g.score).replace('-', '−')}`, 0.9));
  const agreeNames = ['same way: agree', 'right angle: unrelated', 'opposite: disagree'].map((t, i) => tag(t, 0.95, [theme.z, theme.mute, theme.bad][i]));
  // --- Spread ------------------------------------------------------------------------------------------------
  const BINS = 41, RANGE = 24, samples = [dots(4), dots(64), dots(64).map((v) => v / 8)];
  const hists = samples.map((s) => { const h = Array(BINS).fill(0); for (const v of s) h[Math.max(0, Math.min(BINS - 1, Math.round(((v + RANGE) / (2 * RANGE)) * (BINS - 1))))]++; return h.map((n: number) => n / s.length); });
  const spreadBars = new Cells(root, BINS * 3, { plain: true });
  const spreadTags = [`4 numbers: spread ${fmt(spreadOf(samples[0]), 1)}`, `64 numbers: spread ${fmt(spreadOf(samples[1]), 1)}`, `64 numbers, ÷ 8: spread ${fmt(spreadOf(samples[2]), 1)}`].map((t, i) => tag(t, 0.95, [theme.s, theme.bad, theme.z][i]));
  const zeroTag = tag('score 0', 0.75, theme.mute);
  const soft = new Cells(root, 6, { plain: true }), sets = [SMALL, BIG].map((s) => softmax(s));
  const setNames = [SMALL, BIG].map((s) => tag(`scores ${s.join(', ')}`, 0.95)), setPct = sets.map((s) => s.map((v) => tag(pct(v), 0.8, theme.s)));
  // --- Zero or minus infinity --------------------------------------------------------------------------------
  const rows = [FIRST.map((v, j) => (j ? 0 : v)), FIRST.map((v, j) => (j ? -Infinity : v))], shares = [zeroed, barred];
  const infCells = new Cells(root, T * 2, { text: true }), infBars = new Cells(root, T * 2, { plain: true }), infWords = words(T);
  const infNames = ['hidden with 0', 'hidden with −∞'].map((t, i) => tag(t, 0.95, i ? theme.z : theme.bad));
  const infPct = shares.map((s) => s.map((v) => tag(pct(v), 0.75, theme.s)));
  // --- “it”, end to end --------------------------------------------------------------------------------------
  const vecName = tag('its vector', 0.85, theme.x);
  const fCells = new Cells(root, 3 + T * 2 + 3 + 4, { text: true }), fWords = words(T);
  const fNames = ['ask: its query', 'compare: score ÷ √3', 'share: softmax', 'mix: what it takes away'].map((t, i) => tag(t, 0.85, [theme.q, theme.s, theme.s, theme.z][i]));
  // --- Order ---------------------------------------------------------------------------------------------------
  const first = words(T), second = words(T), outA = new Cells(root, 3, { text: true }), outB = new Cells(root, 3, { text: true });
  const sameName = tag('exactly the same output for “it”', 1.05, theme.bad), outName = tag('output for “it”', 0.8, theme.mute);
  const shuffled = lastOutput(SHUFFLED), straight = lastOutput(tokens.map((_, i) => i));
  const askTags = ['what does “it” refer to?', 'what happened to it?'].map((t) => tag(t, 1, theme.q));
  const packs = new Cells(root, 12, { shape: staircase(T) }), packName = tag('GPT-2 small: 12 heads in every layer', 0.95);
  const one = words(1);

  return (ch) => {
    const near = (x: number) => (Math.abs(ch['cam.x'] - x) < 30 ? 1 : 0);
    const at = (tagx: Tag, x: number, y: number, on: number, anchor: 'center' | 'left' | 'right' = 'center', z = 0.5) => tagx.place(p.set(x, y, z), on, camera, anchor);

    // --- The library ---
    const lib = near(LIB), bx = (i: number) => LIB - 7.5 + i * 5;
    for (let i = 0; i < 4; i++) {
      const on = lib * smooth(ch.books - i), wt = lib * smooth(ch.share);
      block(spines, i, BOOKS[i].label, bx(i), -2.2, 4.4, hue.k, on, 0.15, true);
      if (on < 0.002) pages.hide(i); else pages.put(i, p.set(bx(i), -3.9, -0.4), IDENTITY, 4.2 * on, 1.7 * on, 0.9 * on, hue.v, 0.35, 0.8);
      bar(libShare, i, bx(i), 0, bookShares[i] * 6, 2, hue.s, wt);
      at(percents[i], bx(i), bookShares[i] * 6 * smooth(ch.share) + 0.55, wt);
      at(matches[i], bx(i), -0.9, lib * smooth(ch.match - i) * (1 - smooth(ch.share * 3)));
      bar(mixed, i, LIB + 12, -4 + bookShares.slice(0, i).reduce((s, v) => s + v, 0) * 7, bookShares[i] * 7, 2.6, c.copy(hue.z).multiplyScalar(0.45 + 0.55 * (i % 2 ? 0.4 : 1)), lib * smooth(ch.blend));
    }
    spines.commit(); pages.commit(); libShare.commit(); mixed.commit();
    block(question, 0, 'robots?', LIB, 5.6, 6, hue.q, lib * smooth(ch.ask), 0, true);
    question.commit();
    at(askName, LIB - 4, 5.6, lib * smooth(ch.ask), 'right');
    at(labelName, bx(0) - 3, -2.2, lib * smooth(ch.books), 'right');
    at(pageName, bx(0) - 3, -3.9, lib * smooth(ch.books), 'right');
    at(mixName, LIB + 11.5, 4, lib * smooth(ch.blend));

    // --- The recipe ---
    const rc = near(RECIPE);
    recipe.forEach((r, i) => {
      const y = 3.4 - i * 2, on = rc * smooth(ch.lines - i);
      at(featureNames[i], RECIPE - 10, y, on);
      value(cellsR, i * 3, r.amount, RECIPE - 3.5, y, hue.x, on, 1.2);
      at(times[i], RECIPE - 0.5, y, on);
      value(cellsR, i * 3 + 1, r.weight, RECIPE + 2.5, y, hue.w, on, 1.9);
      at(equals[i], RECIPE + 5.5, y, on);
      value(cellsR, i * 3 + 2, r.part, RECIPE + 8.5, y, hue.q, on, 2.34);
    });
    value(cellsR, 12, recipe.reduce((s, r) => s + r.part, 0), RECIPE + 8.5, -5, hue.q, rc * smooth(ch.total), 2.34);
    at(sumName, RECIPE + 5.5, -5, rc * smooth(ch.total), 'right');
    [-10, -3.5, 2.5, 8.5].forEach((dx, i) => at(recipeHead[i], RECIPE + dx, 4.9, rc * smooth(ch.lines)));
    cellsR.commit();

    // --- Agreement ---
    const ag = near(AGREEX);
    AGREE.forEach((g, i) => {
      const on = ag * smooth(ch.agree - i), x = AGREEX - 11 + i * 11;
      [[ASKS, hue.q, 0.34], [g.k, hue.k, 0.18]].forEach(([v, col, w], k) => {
        const n = (i * 2 + k) * 3, [vx, vy] = v as [number, number], len = Math.hypot(vx, vy), ux = vx / len, uy = vy / len;
        if (on < 0.002) { arrows.hide(n); arrows.hide(n + 1); arrows.hide(n + 2); return; }
        const tip = [x + vx * 2 * on, vy * 2 * on - 0.4 - k * 0.25];
        arrows.line(n, a.set(x, -0.4 - k * 0.25, k * 0.2), b.set(tip[0], tip[1], k * 0.2), w as number, col as THREE.Color, 1);
        [1, -1].forEach((s, h) => arrows.line(n + 1 + h, a.set(tip[0], tip[1], k * 0.2), b.set(tip[0] - 0.8 * ux - s * 0.5 * uy, tip[1] - 0.8 * uy + s * 0.5 * ux, k * 0.2), w as number, col as THREE.Color, 1));
      });
      at(agreeTags[i], x, -3.4, on);
      at(agreeNames[i], x, -4.9, on);
    });
    arrows.commit();

    // --- Spread ---
    const sp = near(SPREAD), bw = 0.5, sx = (i: number) => SPREAD - 4 + (i - (BINS - 1) / 2) * bw;
    [ch.hist, ch.wide, ch.fixed].forEach((on, row) => {
      const y = [2.8, -1, -4.6][row];
      for (let i = 0; i < BINS; i++) bar(spreadBars, row * BINS + i, sx(i), y, hists[row][i] * 7, 0.42, [hue.s, hue.bad, hue.z][row], sp * smooth(on * 1.6 - (i / BINS) * 0.6));
      at(spreadTags[row], SPREAD + 6, y + 1.2, sp * smooth(on), 'left');
    });
    spreadBars.commit();
    at(zeroTag, SPREAD - 4, -5.3, sp * smooth(ch.hist));
    const sat = near(SPREAD + 40);
    sets.forEach((s, k) => {
      const x = SPREAD + 40 + (k ? 7 : -7), on = sat * smooth(k ? ch.sharpen : ch.soften);
      s.forEach((v, i) => { bar(soft, k * 3 + i, x + (i - 1) * 3.4, -3.5, v * 8, 2.2, hue.s, on); at(setPct[k][i], x + (i - 1) * 3.4, -3.5 + v * 8 * smooth(k ? ch.sharpen : ch.soften) + 0.55, on); });
      at(setNames[k], x, -4.6, on);
    });
    soft.commit();

    // --- Zero or minus infinity ---
    const inf = near(INF), ix = (j: number) => INF - 5 + j * 4;
    [ch.zero, ch.bar].forEach((v, k) => {
      const y = k ? -2.6 : 3, on = inf * smooth(v);
      for (let j = 0; j < T; j++) {
        value(infCells, k * T + j, rows[k][j] === -Infinity ? 0 : rows[k][j], ix(j), y, rows[k][j] === -Infinity ? hue.bad : hue.s, on, 1.5, fmt(rows[k][j]));
        bar(infBars, k * T + j, ix(j), y + 0.9, shares[k][j] * 2.2, 1.4, j && !k ? hue.bad : hue.s, on);
        at(infPct[k][j], ix(j), y + 1.35 + shares[k][j] * 2.2 * smooth(v), on);
      }
      at(infNames[k], INF - 7.2, y, on, 'right');
    });
    for (let j = 0; j < T; j++) block(infWords, j, tokens[j], ix(j), -5.2, 3.4, c.set(tokenHues[j]), inf, j ? 0.45 : 0, j === 0 || j === 4);
    infCells.commit(); infBars.commit(); infWords.commit();

    // --- “it”, end to end ---
    const fo = near(FOLLOW), fx = (j: number) => FOLLOW - 6 + j * 3.6;
    follow.q.forEach((v, k) => value(fCells, k, v, fx(k), 4.6, hue.q, fo * smooth(ch.fq), 2.34));
    for (let j = 0; j < T; j++) {
      block(fWords, j, tokens[j], fx(j), 2.3, 3.2, c.set(tokenHues[j]), fo * smooth(ch.fs - j), 0, j === 0 || j === 4);
      value(fCells, 3 + j, follow.scores[j], fx(j), 0.3, hue.s, fo * smooth(ch.fs - j), 2.77);
      value(fCells, 3 + T + j, follow.shares[j], fx(j), -2, hue.s, fo * smooth(ch.fa * T - j), 0.66);
    }
    follow.out.forEach((v, k) => value(fCells, 3 + T * 2 + k, v, fx(k), -4.6, hue.z, fo * smooth(ch.fz), 1.34));
    [4.6, 0.3, -2, -4.6].forEach((y, i) => at(fNames[i], fx(0) - 2.2, y, fo * smooth([ch.fq, ch.fs, ch.fa, ch.fz][i]), 'right'));
    // Its vector, shown until the other words arrive.
    const vec = fo * smooth(ch.fvec) * (1 - smooth(ch.fs * 3));
    X[tokens.length - 1].forEach((v, k) => value(fCells, 3 + T * 2 + 3 + k, v, fx(k), 1.2, hue.x, vec, 1.2));
    at(vecName, fx(0) - 2.2, 1.2, vec, 'right');
    fCells.commit(); fWords.commit();

    // --- Order ---
    const or = near(ORDER), ox = (n: number) => ORDER - 9 + n * 3.8, mv = smooth(ch.shuffled);
    for (let j = 0; j < T; j++) {
      block(first, j, tokens[j], ox(j), 3.6, 3.4, c.set(tokenHues[j]), or * smooth(ch.sent), 0, j === 0 || j === 4);
      // The second sentence starts as a copy of the first and slides into the new order.
      const to = SHUFFLED.indexOf(j), x = ox(j) + (ox(to) - ox(j)) * mv, y = 3.6 - 6 * mv + (j === to ? 0 : Math.sin(Math.PI * mv) * (to > j ? 1 : -1));
      block(second, j, tokens[j], x, y, 3.4, c.set(tokenHues[j]), or * (mv > 0 ? 1 : 0), 0, j === 0 || j === 4);
    }
    straight.forEach((v, k) => value(outA, k, v, ORDER - 3.4 + k * 3, 1.3, hue.z, or * smooth(ch.same), 1.34));
    shuffled.forEach((v, k) => value(outB, k, v, ORDER - 3.4 + k * 3, -4.6, hue.z, or * smooth(ch.same), 1.34));
    at(outName, ORDER - 5.4, 1.3, or * smooth(ch.same), 'right');
    at(sameName, ORDER, -0.6, or * smooth(ch.same * 2 - 1));
    first.commit(); second.commit(); outA.commit(); outB.commit();
    const kd = near(ORDER + 40);
    block(one, 0, 'it', ORDER + 40, 2.6, 4, c.set(tokenHues[4]), kd, 0, true);
    one.commit();
    askTags.forEach((t, i) => at(t, ORDER + 40 + (i ? 8 : -8), 5, kd * smooth(ch.asks - i)));
    for (let h = 0; h < 12; h++) {
      const on = kd * smooth(ch.packs - h);
      if (on < 0.002) packs.hide(h); else packs.put(h, p.set(ORDER + 40 - 11 + (h % 6) * 4.4, -1 - Math.floor(h / 6) * 3.2, 0), IDENTITY, 2.6 * on, 2.6 * on, 0.8 * on, hue.s, 0, 0.8);
    }
    packs.commit();
    at(packName, ORDER + 40, -6.6, kd * smooth(ch.packs - 11));
  };
}
