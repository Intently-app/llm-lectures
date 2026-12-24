import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { theme, tokenHues } from '../../engine/theme.ts';
import { lerp, smooth, stagger } from '../../engine/timeline.ts';
import { softmax as softmaxOf, softmaxJacobian } from '../../math/linalg.ts';
import { attend, tokens } from '../../math/toy.ts';
import { funnel } from '../../parts/shapes.ts';
import { Cells, IDENTITY, valueLift } from '../../objects/Cells.ts';

/** The scores of "it" from the attention lecture, after dividing by √dₖ. */
const row = attend().scaled[tokens.indexOf('it')];
const N = row.length;
const PITCH = 2.55, WIDTH = 1.45;
const RAW = 1.15, EXP = 0.42, PROB = 6.2; // units of height per 1.0 of score, of eˣ, and of probability
const CURVE = { x: 11.6, scale: 2, from: -1.4, to: 3 };
const TOWER_X = 9;
const SCORES_X = -14.5; // the row of scores beside the probabilities
const ROWS = 30, ROW_Z = 0.78, LAND_Z = -3.2;
const landTau = (r: number) => 10 ** (-1 + (2 * r) / (ROWS - 1));
const FLOAT_MAX = (2 - 2 ** -23) * 2 ** 127; // the largest 32-bit float
const OVER_X = -38; // the overflow story has its own place
const JAC = { x: 14.8, pitch: 1.75, scale: 14 };

export const softmaxLesson: Lesson = {
  id: 'softmax',
  title: 'Inside softmax',
  summary: 'From raw scores to probabilities, then temperature, masking, overflow and why gradients vanish.',
  channels: {
    sq: 0, pair: 0, over: 0, mz: 0, jf: 0, jr: 1, in: 0, goal: 0, naive: 0, exp: 0, curve: 0, stack: 0, norm: 0, prob: 0, logits: 0, c: 0, tau: 1, m: 0, land: 0, jac: 0,
    ...Object.fromEntries(row.map((v, i) => [`x${i}`, v])),
  },
  firstShot: { x: 0, y: 0.9, z: 0, r: 27, az: -14, el: 9 },
  steps: [
    {
      id: 'scores', drift: 6, title: 'Five scores in, five probabilities out', formula: 'soft.goal',
      notes: 'These are the scores of the word it, from the attention lecture. A score can be any real number, and here two of them are negative. What we want is different: five numbers that are all positive, that add up to 1, and that keep the same order. The funnel does that. Five scores go in, and one column comes out, cut into five shares.',
      shot: { x: 4.6, y: 1.2, z: 0, r: 38, az: -14, el: 9 },
      moves: [{ ch: 'in', to: 1, at: 0.2, dur: 1.8, ease: 'linear' }, { ch: 'goal', to: 1, at: 2.4, dur: 2.6, ease: 'linear' }],
    },
    {
      id: 'naive', drift: -6, title: 'Why not just divide by the sum?', formula: 'soft.naive',
      notes: 'The obvious idea is to divide each score by the sum of all of them. The shares do add up to 1. But a negative score becomes a negative share, which is not a probability. And if the scores happened to add up to zero, we would be dividing by zero. So we need to make every number positive first.',
      shot: { x: 0, y: 1, z: 0, r: 27, az: -8, el: 6 },
      moves: [{ ch: 'goal', to: 0, dur: 1 }, { ch: 'naive', to: 1, at: 0.8, dur: 1.6 }],
    },
    {
      id: 'square', drift: 6, title: 'Why not square them first?', formula: 'soft.square',
      notes: 'Squaring makes everything positive, so let us try it. Now look at the two negative scores. The first one, minus 0.42, is smaller than minus 0.29, yet it gets the larger share, because squaring throws away the sign. The order is broken. We need a function that is always positive and that always rises.',
      shot: { x: 0, y: 1, z: 0, r: 27, az: -8, el: 6 }, shotDur: 2,
      moves: [{ ch: 'naive', to: 0, at: 0, dur: 0.8 }, { ch: 'sq', to: 1, at: 1.5, dur: 3 }],
    },
    {
      id: 'exp', drift: -6, title: 'The exponential makes everything positive', formula: 'soft.exp',
      notes: 'The exponential does both. Each score is a point on the horizontal axis, and the height of the curve there is its new value. The curve is above zero everywhere, so even the negative scores land above the floor. And it only ever rises, so a larger score always gives a larger value. Order is kept.',
      shot: { x: 5.6, y: 2.9, z: 0, r: 39, az: -8, el: 8 }, shotDur: 2.2,
      moves: [{ ch: 'sq', to: 0, at: 0, dur: 0.8 }, { ch: 'curve', to: 1, at: 2, dur: 3 }, { ch: 'exp', to: 1, at: 7, dur: 10, ease: 'linear' }],
    },
    {
      id: 'ratios', drift: 6, title: 'Gaps become ratios', formula: 'soft.exp',
      notes: 'Here is what the exponential does to differences. Robot scored 2.77 and stopped 1.20, a gap of 1.57. After the exponential, robot is 4.8 times as large as stopped, because e to the power 1.57 is 4.8. Only the gap matters for the ratio. Every step of one in the score multiplies by about 2.7.',
      shot: { x: -1, y: 4.1, z: 0, r: 35, az: -10, el: 8 }, shotDur: 3,
      moves: [{ ch: 'curve', to: 0, at: 0, dur: 0.8 }, { ch: 'pair', to: 1, at: 3, dur: 1.5 }],
    },
    {
      id: 'sum', drift: -6, title: 'Add them up', formula: 'soft.sum',
      notes: 'Now stack the five values on top of each other. The height of this tower is what we will divide by. It is often written Z. Notice that this is the only place where the scores affect one another: each was treated on its own until now, and here they are all added together.',
      shot: { x: 3.2, y: 4.4, z: 0, r: 36, az: -10, el: 8 }, shotDur: 2.2,
      moves: [{ ch: 'pair', to: 0, at: 0, dur: 0.6 }, { ch: 'stack', to: 1, at: 2, dur: 8, ease: 'linear' }],
    },
    {
      id: 'normalise', drift: 6, title: 'Call that total 1', formula: 'soft.full',
      notes: 'Divide every block by the height of the tower. The whole tower shrinks or grows until its height is exactly 1. Each block is scaled by the same factor, so the ratios between them stay as they were. Robot is still 4.8 times as large as stopped.',
      shot: { x: 4.4, y: 2.6, z: 0, r: 29, az: -10, el: 8 }, shotDur: 8,
      moves: [{ ch: 'norm', to: 1, at: 2, dur: 6 }],
    },
    {
      id: 'probabilities', drift: -6, title: 'Probabilities', formula: 'soft.full',
      notes: 'Now set the blocks down again. These are probabilities: each is between 0 and 1, and together they make 1. Robot has 0.66, the number we saw in the attention matrix. The name softmax means a soft version of taking the maximum: the largest gets most, but not everything.',
      shot: { x: 0, y: 1.9, z: 0, r: 27, az: -14, el: 11 },
      moves: [{ ch: 'prob', to: 1, at: 2, dur: 6, ease: 'linear' }],
    },
    {
      id: 'base', drift: 6, title: 'Why the number e?', formula: 'soft.base',
      notes: 'Would 2 to the power of the score work as well? Yes. It is positive and it rises. But it is the same function in disguise: 2 to the power x is e to the power 0.69 x. So changing the base only rescales the scores, and here it flattens the result: robot drops from 0.66 to 0.53. We use e because its derivative is itself.',
      shot: { x: 0, y: 1.9, z: 0, r: 27, az: -14, el: 11 }, shotDur: 2,
      moves: [{ ch: 'tau', to: 1 / Math.LN2, at: 17, dur: 5 }, { ch: 'tau', to: 1, at: 25.5, dur: 1.5 }],
    },
    {
      id: 'shift', drift: -6, title: 'Only differences matter', formula: 'soft.shift',
      notes: 'On the left are the scores going in. Add 3 to every one of them and watch the right side. The scores climb, and the probabilities do not move at all. The reason is that adding a constant multiplies every exponential by the same factor, which cancels in the division. So softmax only sees differences.',
      shot: { x: -7, y: 2.4, z: 0, r: 41, az: -6, el: 11 }, shotDur: 2.2,
      moves: [{ ch: 'logits', to: 1, at: 1, dur: 2 }, { ch: 'c', to: 3, at: 8, dur: 5 }],
    },
    {
      id: 'overflow', drift: 6, title: 'Why real code subtracts the maximum', formula: 'soft.shift',
      notes: 'This matters in practice. A 32 bit number ends near 3 times 10 to the 38. e to the power 88 still fits, but e to the power 89 is already infinity. Infinity divided by infinity is not a number, and the training run is lost. Since only differences matter, code first subtracts the largest score. Then the largest exponent is 0, and nothing can overflow.',
      shot: { x: OVER_X - 4, y: 2.2, z: 0, r: 31, az: -8, el: 8 }, shotDur: 3,
      moves: [{ ch: 'c', to: 0, at: 0, dur: 0.8 }, { ch: 'over', to: 1, at: 3, dur: 1 }, { ch: 'over', to: 2, at: 8, dur: 1 }, { ch: 'over', to: 3, at: 11, dur: 1 }, { ch: 'over', to: 4, at: 14, dur: 1 }, { ch: 'over', to: 5, at: 21, dur: 1 }, { ch: 'over', to: 6, at: 24, dur: 1 }],
    },
    {
      id: 'nudge', drift: -6, title: 'Change one score', formula: 'soft.full',
      notes: 'The five probabilities share one total, so they cannot move alone. Watch the score of the word the climb from minus 0.42 to 3. Its share goes from 0.03 to 0.46. Nothing happened to the score of robot, and still its share falls from 0.66 to 0.37. Attention works the same way: looking more at one word means looking less at the others.',
      shot: { x: -7, y: 2.4, z: 0, r: 41, az: -6, el: 11 }, shotDur: 3,
      moves: [{ ch: 'over', to: 0, at: 0, dur: 0.6 }, { ch: 'x0', to: 3, at: 9, dur: 5 }, { ch: 'x0', to: row[0], at: 21, dur: 2 }],
    },
    {
      id: 'temperature', drift: 6, title: 'A low temperature sharpens', formula: 'soft.temp',
      notes: 'Now divide all the scores by a number, called the temperature, before the softmax. Set it below 1 and the gaps grow. At a quarter, robot takes almost everything. At a tenth it takes all of it, which is simply picking the maximum. That hard choice has a problem: a small change in a score changes nothing, so there is nothing to learn from.',
      shot: { x: 0, y: 2.4, z: 0, r: 30, az: -14, el: 11 }, shotDur: 2.2,
      moves: [{ ch: 'logits', to: 0, at: 0, dur: 0.8 }, { ch: 'tau', to: 0.25, at: 5, dur: 3 }, { ch: 'tau', to: 0.1, at: 12, dur: 3 }],
    },
    {
      id: 'hot', drift: -6, title: 'A high temperature flattens', formula: 'soft.temp',
      notes: 'Set the temperature above 1 and the opposite happens: the gaps shrink. At 5 robot has only 0.28, and even the word the, with a negative score, gets 0.15. The square root of the key size in attention is exactly such a temperature, fixed at one value. Later, when the model chooses its next word, temperature is a setting you can turn.',
      shot: { x: 0, y: 1.9, z: 0, r: 27, az: -14, el: 11 }, shotDur: 2,
      moves: [{ ch: 'tau', to: 1, at: 0, dur: 1.5 }, { ch: 'tau', to: 5, at: 4, dur: 6 }, { ch: 'tau', to: 1, at: 19, dur: 2 }],
    },
    {
      id: 'landscape', drift: 6, title: 'From arg max to uniform', formula: 'soft.temp',
      notes: 'Here is every temperature at once. Each row is the same five scores, from a temperature of 0.1 at the front to 10 at the back. In front one bar takes everything. At the back all five come close to one fifth. Softmax is a smooth path between picking the maximum and treating everyone the same.',
      shot: { x: -1.5, y: 0.2, z: -10.5, r: 50, az: 36, el: 24 }, shotDur: 3,
      moves: [{ ch: 'land', to: 1, at: 1, dur: 6, ease: 'linear' }, { ch: 'tau', to: 0.1, at: 8, dur: 2 }, { ch: 'tau', to: 10, at: 11, dur: 7 }, { ch: 'tau', to: 1, at: 19, dur: 2 }],
    },
    {
      id: 'masking', drift: -6, title: 'Masking means minus infinity', formula: 'soft.mask',
      notes: 'To hide a token, set its score to minus infinity before the softmax. Here the last two are hidden, as if they were in the future. The exponential of minus infinity is exactly zero, so they get no probability and pass back no gradient. The other three share the whole total between them.',
      shot: { x: -7, y: 2.2, z: 0, r: 41, az: -6, el: 11 }, shotDur: 2.4,
      moves: [{ ch: 'land', to: 0, at: 0, dur: 0.9 }, { ch: 'logits', to: 1, at: 1.5, dur: 1.5 }, { ch: 'm', to: 1, at: 6, dur: 3 }],
    },
    {
      id: 'zeroing', drift: 6, title: 'Why not zero them afterwards?', formula: 'soft.zero',
      notes: 'Why not run softmax first and then set the hidden ones to zero? Watch the total. The other three keep the shares they had when all five competed, so they now add up to only 0.83. The result is no longer a distribution. Masking before the softmax lets the remaining words share everything, and the total stays 1.',
      shot: { x: -7, y: 2.4, z: 0, r: 41, az: -6, el: 11 }, shotDur: 2,
      moves: [{ ch: 'm', to: 0, at: 0, dur: 1.5 }, { ch: 'mz', to: 1, at: 6, dur: 3 }],
    },
    {
      id: 'saturation', drift: -6, title: 'The slopes of softmax', formula: 'soft.jac',
      notes: 'To learn, a model needs to know how each probability reacts when a score changes. This grid holds all 25 of those slopes, and it is called the Jacobian. Look at the row for robot. Raise the score of robot and its probability rises, by 0.22 for each unit. Every other entry in that row is negative: what robot gains, the others lose.',
      shot: { x: 7, y: 0.9, z: 0, r: 45, az: -12, el: 27 }, shotDur: 2.6,
      moves: [{ ch: 'mz', to: 0, at: 0, dur: 0.6 }, { ch: 'logits', to: 0, at: 0, dur: 0.8 }, { ch: 'jr', to: 1, at: 0, dur: 0.1 }, { ch: 'jac', to: 1, at: 1.5, dur: 6, ease: 'linear' }, { ch: 'jf', to: 1, at: 10, dur: 1.5 }],
    },
    {
      id: 'rows', drift: 6, title: 'Every row adds up to zero', formula: 'soft.jac',
      notes: 'Go through the rows one by one. In each, the diagonal entry is positive and equals p times one minus p. The others are negative: minus the product of the two probabilities. Every row adds up to zero, because the total must stay 1. And the slopes are largest for the shares that are neither near 0 nor near 1.',
      shot: { x: 7, y: 0.9, z: 0, r: 42, az: -4, el: 30 }, shotDur: 3,
      moves: [{ ch: 'jr', to: 0, at: 0, dur: 1 }, { ch: 'jr', to: 1, at: 6, dur: 1 }, { ch: 'jr', to: 2, at: 10, dur: 1 }, { ch: 'jr', to: 3, at: 14, dur: 1 }, { ch: 'jr', to: 4, at: 18, dur: 1 }],
    },
    {
      id: 'flat', drift: -6, title: 'Large scores kill the gradient', formula: 'soft.jac',
      notes: 'Now make the scores large, here by lowering the temperature to 0.12. One probability goes to 1 and the rest go to 0. Then p times one minus p is 0, and so is every product. The whole grid goes flat. No signal flows back to the queries and keys, so they cannot be corrected. This is why attention divides the scores.',
      shot: { x: 7, y: 0.9, z: 0, r: 45, az: -12, el: 27 }, shotDur: 3,
      moves: [{ ch: 'jf', to: 0, at: 0, dur: 0.8 }, { ch: 'tau', to: 0.12, at: 5, dur: 9 }],
    },
    {
      id: 'alive', drift: 6, title: 'Divide, and it lives again', formula: 'soft.jac',
      notes: 'Divide the scores back down and the grid returns, with its largest slope at 0.22 again. That is the whole job of the square root of the key size in attention: it keeps the scores small enough that softmax still listens. The same worry appears anywhere a softmax is trained, so it is worth recognising.',
      shot: { x: 8.6, y: 0.9, z: 0, r: 43, az: -12, el: 32 }, shotDur: 3,
      moves: [{ ch: 'jr', to: 1, at: 0, dur: 0.1 }, { ch: 'tau', to: 1, at: 4, dur: 6 }, { ch: 'jf', to: 1, at: 11, dur: 1.5 }],
    },
    {
      id: 'twice', title: 'The same funnel, twice', formula: 'soft.full', drift: 6,
      notes: 'You will meet this funnel in two places. Inside every attention head, it turns scores into shares of attention: five scores here, one for each word. And at the very end of the model, it turns one score for each of the 50,257 tokens into the chance that each comes next. The same few operations, at very different sizes.',
      shot: { x: 4.6, y: 1.2, z: 0, r: 38, az: -14, el: 9 }, shotDur: 3,
      moves: [{ ch: 'jac', to: 0, at: 0, dur: 0.8 }, { ch: 'stack', to: 0, at: 0, dur: 0.1 }, { ch: 'norm', to: 0, at: 0, dur: 0.1 }, { ch: 'exp', to: 0, at: 0, dur: 0.1 }, { ch: 'prob', to: 0, at: 0.3, dur: 1.5 }, { ch: 'goal', to: 1, at: 4, dur: 8, ease: 'linear' }],
    },
    {
      id: 'recap', drift: -6, title: 'Softmax in one sentence', formula: 'soft.full',
      notes: 'To sum up. Softmax raises e to each score and divides by the total. The result is positive, adds up to 1, keeps the order, and depends only on the differences between scores. Temperature sharpens or flattens it, and minus infinity removes a choice. Next: many attention heads side by side.',
      shot: { x: 4.6, y: 1.2, z: 0, r: 38, az: -14, el: 9 }, shotDur: 3,
      moves: [{ ch: 'goal', to: 0, at: 0, dur: 1 }, { ch: 'prob', to: 1, at: 0.8, dur: 3, ease: 'linear' }, { ch: 'tau', to: 0.4, at: 12.5, dur: 1.2 }, { ch: 'tau', to: 3, at: 14.6, dur: 1.2 }, { ch: 'tau', to: 1, at: 16, dur: 0.6 }, { ch: 'm', to: 1, at: 16.7, dur: 1.3 }, { ch: 'm', to: 0, at: 20, dur: 1.5 }],
    },
  ],
  controls: [
    { ch: 'tau', label: 'Temperature τ', min: 0.1, max: 10, step: 0.05, from: 'probabilities' },
    { ch: 'c', label: 'Add to every score', min: -3, max: 5, step: 0.1, from: 'shift' },
    ...tokens.map((t, i) => ({ ch: `x${i}`, label: `Score of “${t}”`, min: -3, max: 4, step: 0.05, from: 'scores' })),
  ],

  create({ root, camera }) {
    const hues = tokenHues.map((h) => new THREE.Color(h));
    const bad = new THREE.Color(theme.bad), mute = new THREE.Color(theme.mute), mint = new THREE.Color(theme.s);
    const c = new THREE.Color(), p = new THREE.Vector3(), q = new THREE.Vector3();

    const floor = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.ShadowMaterial({ opacity: 0.45, depthWrite: false }));
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    root.add(floor);

    const bars = new Cells(root, N, { text: true, shadow: true });
    const cone = new Cells(root, 1, { shape: funnel(), shadow: true }), goal = new Cells(root, N, { shadow: true });
    const back = new Cells(root, N, { text: true, shadow: true });
    const land = new Cells(root, N * ROWS, { plain: true, shadow: true });
    const jac = new Cells(root, N * N, { text: true, shadow: true });
    const lines = new Cells(root, 2 + N * 3, { plain: true });
    const names = tokens.map((t, i) => new Tag(root, [{ text: t, color: tokenHues[i] }], 0.72));
    const scoreNames = tokens.map((t, i) => new Tag(root, [{ text: t, color: tokenHues[i] }], 0.72));
    const jacRows = tokens.map((t, i) => new Tag(root, [{ text: 'p ', color: theme.mute, size: 0.85 }, { text: t, color: tokenHues[i] }], 0.62));
    const jacCols = tokens.map((t, i) => new Tag(root, [{ text: 'x ', color: theme.mute, size: 0.85 }, { text: t, color: tokenHues[i] }], 0.62));
    const total = new Tag(root, 'Σ', 0.85);
    const curveName = new Tag(root, [{ text: 'eˣ' }], 1.1), scoreAxis = new Tag(root, [{ text: 'score x', color: theme.mute, weight: 500 }], 0.7);
    const rowName = new Tag(root, [{ text: 'scores in', color: theme.mute, weight: 500 }], 0.7);
    const outName = new Tag(root, [{ text: 'probabilities out', color: theme.mute, weight: 500 }], 0.7);
    const tauNow = new Tag(root, 'τ', 0.95);
    const tauMarks = [0.1, 1, 10].map((t) => ({ t, tag: new Tag(root, [{ text: `τ = ${t}`, color: theme.mute }], 0.95) }));
    const jacName = new Tag(root, 'J', 0.85);
    const ratio = new Tag(root, ' ', 1.05), sumTag = new Tag(root, ' ', 1);
    const e32 = (v: number) => Math.fround(Math.exp(v)); // as a 32-bit float holds it
    const overflow = [
      [{ text: '32-bit limit ≈ ' }, { text: FLOAT_MAX.toExponential(1).replace('e+38', ' × 10³⁸'), color: theme.ink }],
      [{ text: 'e⁸⁸ = ' }, { text: e32(88).toExponential(2).replace('e+38', ' × 10³⁸'), color: theme.s }],
      [{ text: 'e⁸⁹ = ' }, { text: e32(89) === Infinity ? '∞' : `${e32(89)}`, color: theme.bad }],
      [{ text: '∞ ÷ ∞ = ' }, { text: `${e32(89) / e32(89)}`, color: theme.bad }],
      [{ text: 'subtract the largest score first', color: theme.mute, weight: 500 }],
      [{ text: 'then the largest term is e⁰ = ' }, { text: `${e32(0)}`, color: theme.s }],
    ].map((runs) => new Tag(root, runs, 1.15));

    class ExpCurve extends THREE.Curve<THREE.Vector3> {
      override getPoint(t: number, o = new THREE.Vector3()) {
        const x = lerp(CURVE.from, CURVE.to, t);
        return o.set(CURVE.x + x * CURVE.scale, Math.exp(x) * EXP, 0);
      }
    }
    const tube = new THREE.TubeGeometry(new ExpCurve(), 160, 0.055, 10);
    const curve = new THREE.Mesh(tube, new THREE.MeshBasicMaterial({ color: theme.ink }));
    root.add(curve);

    const place = (i: number) => (i - (N - 1) / 2) * PITCH;
    const box = (cells: Cells, i: number, x: number, z: number, y0: number, h: number, color: THREE.Color, w = WIDTH, dim = 0, gain = 1, d = w) =>
      cells.put(i, p.set(x, y0 + h / 2, z), IDENTITY, w, Math.max(Math.abs(h), 0.035), d, color, dim, gain);

    return (ch) => {
      const x = row.map((_, i) => ch[`x${i}`]);
      const sumX = x.reduce((a, b) => a + b, 0);
      const e = x.map(Math.exp), sumE = e.reduce((a, b) => a + b, 0);
      const hidden = (i: number) => (i >= N - 2 ? ch.m : 0);
      // x + ln(1 − m) runs smoothly from the score down to −∞.
      const probs = (tau: number) => softmaxOf(x.map((v, i) => v + tau * Math.log(1 - hidden(i))), tau);
      const pr = probs(ch.tau);
      const lift = valueLift(camera, WIDTH);
      let below = 0;
      const squares = x.map((v) => v * v), sumSq = squares.reduce((a, b) => a + b, 0), sq = smooth(ch.sq);
      // Zeroing after the softmax: the hidden shares drop out and nobody takes them over.
      const zeroed = (i: number) => pr[i] * (i >= N - 2 ? 1 - smooth(ch.mz) : 1);
      const share = x.map((v) => (Math.abs(sumX) < 1e-9 ? 0 : v / sumX)) /* the sliders can make the sum exactly 0 */, naive = smooth(ch.naive);
      // All names stand on one line, low enough for the longest bar that hangs below zero.
      const lowest = Math.min(0, ...x.map((v, i) => lerp(v * RAW, share[i] * PROB, naive) * (1 - stagger(ch.exp, i, N, 0.72))));
      const nameY = lowest < -0.02 ? lowest - 1.3 : -0.6;

      for (let i = 0; i < N; i++) {
        const grow = stagger(ch.in, i, N), ex = stagger(ch.exp, i, N, 0.72), st = stagger(ch.stack, i, N), un = stagger(ch.prob, i, N);
        const unitH = lerp(EXP, PROB / sumE, smooth(ch.norm));
        const own = lerp(lerp(lerp(x[i] * RAW, share[i] * PROB, naive), (squares[i] / (sumSq || 1)) * PROB, sq), e[i] * EXP, ex);
        let h = lerp(own, e[i] * unitH, st), y0 = below * unitH * st, bx = lerp(place(i), TOWER_X, st);
        below += e[i];
        h = lerp(h, zeroed(i) * PROB, un) * grow; y0 = lerp(y0, 0, un); bx = lerp(bx, place(i), un);
        const travel = Math.sin(Math.PI * st) * 1.2 + Math.sin(Math.PI * un) * 1.2; // pass in front, not through
        const wrong = share[i] < 0 ? naive * (1 - ex) : 0;
        box(bars, i, bx, travel, y0, h, c.copy(hues[i]).lerp(bad, wrong * 0.8), WIDTH, i === 1 || i === 2 ? 0 : ch.pair * 0.75);

        const text = un > 0.5 ? fmt(zeroed(i)) : ch.norm > 0.5 ? fmt(e[i] / sumE) : ex > 0.5 ? fmt(e[i]) : sq > 0.5 ? fmt(squares[i] / (sumSq || 1)) : naive > 0.5 ? fmt(share[i]) : fmt(x[i]);
        const stacked = st * (1 - un);
        const still = 1 - Math.sin(Math.PI * stacked); // no text while the bar is flying
        const above = q.set(bx, y0 + (h >= 0 ? h + lift : h - 0.5), travel);
        // In the tower the values stand beside the segments; very thin segments would overlap.
        if (stacked > 0.01) above.lerp(new THREE.Vector3(bx + 2.1, y0 + h / 2, travel), smooth(stacked));
        const thin = stacked > 0.5 && Math.abs(h) < 0.55 ? 0 : 1;
        bars.label(i, text, above, camera.quaternion, 0, grow * thin * still, 1.7);
        // In the tower the names stand on its other side.
        q.set(place(i), nameY, 1).lerp(new THREE.Vector3(bx - 2.4, y0 + h / 2, travel), smooth(stacked));
        names[i].place(q, grow * thin * still, camera);
      }
      bars.commit();
      ratio.set([{ text: `${fmt(e[1])} ÷ ${fmt(e[2])} = ${fmt(e[1] / e[2], 1)}`, color: theme.ink }, { text: `   = e^(${fmt(x[1])} − ${fmt(x[2])})`, color: theme.mute }]);
      ratio.place(q.set(0, e[1] * EXP + 1.6, 0), smooth(ch.pair), camera);
      sumTag.set([{ text: 'total ', color: theme.mute }, { text: fmt(x.reduce((a, _, i) => a + zeroed(i), 0)), color: ch.mz > 0.5 ? theme.bad : theme.s }]);
      sumTag.place(q.set(0, 6.2, 0), smooth(ch.mz), camera);
      overflow.forEach((t, i) => t.place(q.set(OVER_X, 5.2 - i * 1.3 - (i > 3 ? 0.6 : 0), 0), smooth(ch.over - i), camera));

      total.set(ch.norm > 0.5 ? '1.00' : `Σ = ${fmt(sumE)}`);
      total.place(q.set(TOWER_X, sumE * lerp(EXP, PROB / sumE, smooth(ch.norm)) + 0.75, 0), smooth(ch.stack * 4 - 3) * (1 - smooth(ch.prob * 3)), camera);

      // --- The goal: the funnel from the map, and what has to come out of it. ---------------------
      const fn = smooth(ch.goal * 2.5);
      if (fn < 0.002) cone.hide(0); else cone.put(0, p.set(10, 2.4, 0), IDENTITY, 3.4 * fn, 4.6 * fn, 4.6 * fn, mint, 0, 0.85);
      let level = 0;
      for (let i = 0; i < N; i++) {
        const out = stagger(ch.goal * 1.6 - 0.6, i, N), part = pr[i] * 4.8;
        if (out < 0.002) goal.hide(i); else goal.put(i, p.set(lerp(11.4, 14.6, out), lerp(2.4, level + part / 2, out), 0), IDENTITY, 1.5 * out, Math.max(0.03, part - 0.04) * out, 1.5 * out, hues[i]);
        level += part;
      }
      cone.commit(); goal.commit();

      // --- The curve: each score is looked up on the same height scale as the bars. ------------
      const cu = smooth(ch.curve);
      tube.setDrawRange(0, Math.floor((tube.index!.count / 60) * cu) * 60);
      curve.visible = cu > 0.001;
      const ends = [CURVE.x + CURVE.from * CURVE.scale, CURVE.x + CURVE.to * CURVE.scale];
      lines.put(0, p.set((ends[0] + ends[1]) / 2, 0, 0), IDENTITY, (ends[1] - ends[0]) * cu, 0.05, 0.05, mute);
      lines.put(1, p.set(CURVE.x, (4.5 * cu) / 1, 0), IDENTITY, 0.05, 9 * cu, 0.05, mute, 0.4);
      for (let i = 0; i < N; i++) {
        const ex = stagger(ch.exp, i, N, 0.72) * (ch.curve > 0 ? 1 : 0), on = cu * smooth(ex * 6);
        const px = CURVE.x + x[i] * CURVE.scale, top = Math.min(e[i], Math.exp(CURVE.to)) * EXP * smooth(ex);
        const s = 0.34 * on;
        lines.put(2 + i * 3, p.set(px, top, 0), IDENTITY, s, s, s, hues[i], 0, 1.4);
        lines.put(3 + i * 3, p.set(px, top / 2, 0), IDENTITY, 0.05 * on, top, 0.05 * on, hues[i]);
        const reach = Math.sin(Math.PI * Math.min(ex, 0.999)) * on, bx = place(i) + WIDTH / 2; // only while this bar is moving
        lines.put(4 + i * 3, p.set((px + bx) / 2, top, 0), IDENTITY, px - bx, 0.045 * reach, 0.045 * reach, hues[i], 0, 1.2);
      }
      lines.commit();
      curveName.place(q.set(ends[1] - 1.2, 8.9, 0), cu, camera);
      scoreAxis.place(q.set(ends[1] - 1, -0.7, 0), cu, camera);

      // --- The scores beside the probabilities, for shifting and masking. ------------------------
      for (let i = 0; i < N; i++) {
        const on = stagger(ch.logits, i, N), m = hidden(i), v = x[i] + ch.c;
        box(back, i, SCORES_X + place(i), 0, 0, v * RAW * on * (1 - m), hues[i], WIDTH * on);
        back.label(i, m > 0.5 ? '−∞' : fmt(v), q.set(SCORES_X + place(i), (v >= 0 ? v * RAW * (1 - m) + lift : v * RAW * (1 - m) - 0.5) , 0), camera.quaternion, 0, on, 1.7);
        scoreNames[i].place(q.set(SCORES_X + place(i), -1.75, 1), on, camera);
      }
      back.commit();
      rowName.place(q.set(SCORES_X, -3, 1), smooth(ch.logits), camera);
      outName.place(q.set(0, -3, 1), smooth(ch.logits), camera);

      // --- One row of bars for each temperature. ------------------------------------------------
      for (let r = 0; r < ROWS; r++) {
        const tau = landTau(r), on = stagger(ch.land, r, ROWS, 0.7);
        const here = Math.max(0, 1 - Math.abs(Math.log10(ch.tau) - Math.log10(tau)) * (ROWS - 1) / 2 / 1.1);
        const pt = on > 0.002 ? softmaxOf(x, tau) : x;
        for (let i = 0; i < N; i++) {
          const n = r * N + i;
          if (on < 0.002) land.hide(n);
          else box(land, n, place(i), LAND_Z - r * ROW_Z, 0, pt[i] * PROB * on, hues[i], WIDTH, 0.42 * (1 - here), 1 + here * 0.35, ROW_Z * 0.72);
        }
      }
      land.commit();
      for (const { t, tag } of tauMarks) tag.place(q.set(place(N - 1) + 1.6, 0.4, LAND_Z - ((Math.log10(t) + 1) / 2) * (ROWS - 1) * ROW_Z), smooth(ch.land * 3 - 2), camera, 'left');
      const tauOn = smooth(Math.abs(Math.log(ch.tau)) * 30) * smooth(ch.prob * 3 - 2);
      tauNow.set([{ text: 'τ = ', color: theme.mute }, { text: fmt(ch.tau) }]);
      if (ch.land > 0.5) q.set(place(N - 1) + 1.6, -0.6, 3.2); else q.set(place(N - 1) + 0.4, 4.6, 0);
      tauNow.place(q, tauOn, camera, 'left');

      // --- Jacobian -----------------------------------------------------------------------------
      const J = softmaxJacobian(pr);
      const jacOn = smooth(ch.jac * 3 - 2);
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        const n = i * N + j, on = stagger(ch.jac, i + j, 2 * N, 0.6), v = J[i][j];
        if (on < 0.002) { jac.hide(n); continue; }
        const jx = JAC.x + (j - 2) * JAC.pitch, jz = (i - 2) * JAC.pitch;
        const other = ch.jf * (1 - Math.max(0, 1 - Math.abs(i - ch.jr))); // one row is read at a time
        box(jac, n, jx, jz, 0, v * JAC.scale * on * (1 - 0.9 * other), v >= 0 ? mint : mute, 1.3 * on, other * 0.8);
        jac.label(n, // Only the diagonal and the row being read are numbered: the other numbers would hide behind bars.
          Math.abs(v) < 0.005 || other > 0.5 || (i !== j && !(ch.jf > 0.5)) ? '' : fmt(v), q.set(jx, Math.max(0, v * JAC.scale) + valueLift(camera, 1.3) - 0.12, jz), camera.quaternion, 0, on, 1.35);
      }
      jac.commit();
      const big = Math.max(...J.flat().map(Math.abs));
      jacName.set([{ text: 'J', color: theme.s }, { text: `   largest entry ${big < 0.001 ? '< 0.001' : fmt(big, 3)}`, color: theme.mute, size: 0.8, weight: 500 }]);
      jacName.place(q.set(JAC.x, 5.4, 0), jacOn, camera);
      const edge = 2.62 * JAC.pitch;
      jacRows.forEach((t, i) => t.place(q.set(JAC.x - edge, 0, (i - 2) * JAC.pitch), jacOn, camera, 'right'));
      jacCols.forEach((t, j) => t.place(q.set(JAC.x + (j - 2) * JAC.pitch + 0.4, -0.6, edge + 1.3), jacOn, camera, 'right', 40));
    };
  },
};
