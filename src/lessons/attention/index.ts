import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { dotProductRuns, Tag } from '../../engine/text.ts';
import { theme } from '../../engine/theme.ts';
import { lerp, smooth, stagger } from '../../engine/timeline.ts';
import { attend, D, DK, K, KT, Q, S, T, tokens, V, WK, WQ, WV, X } from '../../math/toy.ts';
import { maxAbs } from '../../math/linalg.ts';
import { Cells, IDENTITY } from '../../objects/Cells.ts';
import { Mat, TokenLabels } from '../../objects/Mat.ts';
import { Matmul } from '../../objects/Matmul.ts';
import { Box, flat } from '../../objects/poses.ts';
import { funnel } from '../../parts/shapes.ts';

const IT = tokens.indexOf('it'), ROBOT = tokens.indexOf('robot');
const ROOT = Math.sqrt(DK);
const PROJ = [-9.5, 0, 9.5].map((x) => new Box(T, DK, D, new THREE.Vector3(x, 0, 0)));
const SCORE = new Box(T, T, DK, new THREE.Vector3(0, 0, 0));
const MIX = new Box(T, DK, T, new THREE.Vector3(18, 0, 0));

export const attention: Lesson = {
  id: 'attention',
  title: 'Attention, from the inside',
  summary: 'Q, K and V, one dot product, all the scores, scaling, the causal mask, and the weighted mix.',
  channels: {
    x: 0, split: 0, w: 0, hlProj: 0, beamP: 0, prodP: 0, sumP: 0, sweepQ: 0, sweepK: 0, sweepV: 0,
    setup: 0, hl: 0, beam: 0, prod: 0, sum: 0, sweep: 0,
    div: 1, mask: 0, soft: 0, away: 0, row: 0, toMix: 0, weigh: 0, mix: 0,
  },
  firstShot: { x: -1.6, y: 0.2, z: 0, r: 21, az: -8, el: 6 },
  steps: [
    {
      id: 'tokens', title: 'Each token is a vector', formula: 'attn.x',
      notes: 'Five tokens, each a row of X. Here d = 4 so we can read it; GPT-2 small uses 768. These embeddings are hand-made for teaching. Everything after them is computed live.',
      moves: [{ ch: 'x', to: 1, at: 0.2, dur: 1.8, ease: 'linear' }],
    },
    {
      id: 'project', title: 'Three learned views of the same X', formula: 'attn.proj',
      notes: 'The same X goes into three matrix products. W_Q, W_K and W_V are the only learned parameters here (plus W_O, later). Read each box as: left wall times roof equals front.',
      shot: { x: -1.4, y: 0.2, z: 0, r: 41, az: -25, el: 21 }, shotDur: 2.4,
      moves: [{ ch: 'split', to: 1, at: 0.2, dur: 2.2 }, { ch: 'w', to: 1, at: 1.8, dur: 1.4, ease: 'linear' }],
    },
    {
      id: 'project-one', title: 'One number of Q', formula: 'attn.projOne',
      notes: 'The row for "it" comes in from the left, one column of W_Q comes down from the roof. They meet at four points, one for each embedding dimension. Multiply at each point, then add along the depth.',
      detail: { at: 6.2, runs: dotProductRuns(X[IT], WQ.map((r) => r[0]), theme.x, theme.w, theme.mute) },
      shot: { x: -11, y: 0.7, z: 0, r: 27, az: -25, el: 22 },
      moves: [
        { ch: 'hlProj', to: 1, at: 0.8, dur: 0.8 }, { ch: 'beamP', to: 1, at: 1.6, dur: 1 },
        { ch: 'prodP', to: 1, at: 2.4, dur: 1.6, ease: 'linear' }, { ch: 'sumP', to: 1, at: 5, dur: 1.8 },
      ],
    },
    {
      id: 'project-all', title: 'Q, K and V, all at once', formula: 'attn.proj',
      notes: 'Every other number is the same operation, so the GPU does them all together. Query: what am I looking for? Key: what do I offer? Value: what do I pass on if you pick me?',
      shot: { x: -1.2, y: 0, z: 0, r: 41, az: -23, el: 18 },
      moves: [
        { ch: 'hlProj', to: 0, dur: 0.6 }, { ch: 'sweepQ', to: 1, at: 0.9, dur: 3, ease: 'linear' },
        { ch: 'sweepK', to: 1, at: 1.5, dur: 3, ease: 'linear' }, { ch: 'sweepV', to: 1, at: 2.1, dur: 3, ease: 'linear' },
      ],
    },
    {
      id: 'setup', title: 'Set up queries against keys', formula: 'attn.scores',
      notes: 'Q becomes the left wall. K turns over onto the roof: that turn is the transpose, so each column is now one token\'s key. V waits; it plays no part in the scores.',
      shot: { x: -2.2, y: 1, z: 0, r: 28, az: -32, el: 24 }, shotDur: 2.6,
      moves: [{ ch: 'setup', to: 1, at: 0.1, dur: 2.8 }],
    },
    {
      id: 'dot', title: 'One score is one dot product', formula: 'attn.dot',
      notes: 'The query of "it" meets the key of "robot". The depth is now d_k = 3. The first product dominates: "it" looks for a thing, and "robot" offers one. A large score means the two vectors point the same way.',
      detail: { at: 5.8, runs: dotProductRuns(Q[IT], K[ROBOT], theme.q, theme.k, theme.mute) },
      shot: { x: -1.8, y: 0.5, z: 0.4, r: 26, az: -31, el: 23 },
      moves: [
        { ch: 'hl', to: 1, at: 0.4, dur: 0.8 }, { ch: 'beam', to: 1, at: 1.2, dur: 1 },
        { ch: 'prod', to: 1, at: 2, dur: 1.6, ease: 'linear' }, { ch: 'sum', to: 1, at: 4.6, dur: 1.8 },
      ],
      hold: 2,
    },
    {
      id: 'scores', title: 'Every query against every key', formula: 'attn.scores',
      notes: 'T × T scores. This square is why attention costs grow with the square of the sequence length. It is not symmetric: Q and K come from different weights.',
      shot: { x: -1.6, y: 0.7, z: 0.8, r: 28, az: -25, el: 20 },
      moves: [{ ch: 'hl', to: 0, dur: 0.6 }, { ch: 'sweep', to: 1, at: 0.7, dur: 5, ease: 'linear' }],
    },
    {
      id: 'scale', title: 'Divide by √dₖ', formula: 'attn.scale',
      notes: 'Adding d_k products makes the variance grow with d_k. With 64 dimensions scores would be about 8 times too spread out, and softmax would saturate. The softmax lecture shows what that does to the gradient.',
      shot: { x: -1.9, y: 0.05, z: 3.4, r: 20.5, az: -9, el: 6 }, shotDur: 2.2,
      moves: [{ ch: 'away', to: 1, dur: 1.2 }, { ch: 'div', to: ROOT, at: 1.8, dur: 1.6 }],
    },
    {
      id: 'mask', title: 'Hide the future', formula: 'attn.mask',
      notes: 'A language model predicts the next token, so position i may only look at positions up to i. We write minus infinity before the softmax instead of zeroing after it, so the remaining weights still sum to 1.',
      moves: [{ ch: 'mask', to: 1, at: 0.4, dur: 1.8, ease: 'linear' }],
    },
    {
      id: 'softmax', title: 'Softmax, one row at a time', formula: 'attn.soft',
      notes: 'Each row goes through the funnel from the map and becomes a probability distribution: positive, summing to 1. Rows, not columns: a common bug is the wrong axis. Blocks now stand out by their weight.',
      shot: { x: -1.7, y: 0.05, z: 3.6, r: 20.5, az: -24, el: 13 },
      moves: [{ ch: 'soft', to: 1, at: 0.6, dur: 3, ease: 'linear' }],
    },
    {
      id: 'read', title: '“it” looks at “robot”', formula: 'attn.soft',
      notes: 'Read across the last row: 0.66 of the attention of "it" goes to "robot". Try the mask and divisor sliders here to show how the row reacts.',
      shot: { x: -1.7, y: -0.3, z: 3.6, r: 19, az: -20, el: 10 },
      moves: [{ ch: 'row', to: 1, at: 0.5, dur: 1 }],
    },
    {
      id: 'to-mix', title: 'Now the values', formula: 'attn.mix',
      notes: 'The attention weights become the left wall of a second product, and V is its roof. Same machine, new inputs. The depth is now the tokens themselves.',
      shot: { x: 15.6, y: 1, z: 0, r: 31, az: -32, el: 24 }, shotDur: 2.8,
      moves: [{ ch: 'toMix', to: 1, at: 0.2, dur: 2.8 }],
    },
    {
      id: 'weigh', title: 'A weighted mix of values', formula: 'attn.mix',
      notes: 'For "it", each value row is lit by its attention weight. The output is mostly the value of "robot", plus a little of the others.',
      moves: [{ ch: 'weigh', to: 1, at: 0.3, dur: 1.4 }],
      hold: 2.5,
    },
    {
      id: 'mix', title: 'Each token leaves with context', formula: 'attn.mix',
      notes: 'One output row per token, the same number of rows as we started with. The vector for "it" now carries information about the robot.',
      shot: { x: 16.2, y: 0.8, z: 0.6, r: 29, az: -25, el: 20 },
      moves: [{ ch: 'weigh', to: 0, dur: 0.6 }, { ch: 'row', to: 0, dur: 0.6 }, { ch: 'mix', to: 1, at: 0.7, dur: 4.4, ease: 'linear' }],
    },
    {
      id: 'full', title: 'The whole operation', formula: 'attn.full',
      notes: 'Two matrix products with a softmax between them. The first decides where to look, the second fetches what is there. Next lecture: inside the softmax.',
      shot: { x: 7.6, y: -0.2, z: 0, r: 42, az: -23, el: 19 }, shotDur: 3,
      moves: [{ ch: 'away', to: 0, at: 0.8, dur: 1.6 }],
      hold: 3,
    },
  ],
  controls: [
    { ch: 'div', label: 'Divide scores by', min: 0.25, max: 6, step: 0.05, from: 'scale' },
    { ch: 'mask', label: 'Causal mask', min: 0, max: 1, step: 1, from: 'mask' },
  ],

  create({ root, camera }) {
    const start = flat({ x: 0, y: 0, z: 0 }, T, D);
    const xs = PROJ.map(() => new Mat(root, X, 'x', 'X', `${T}×${D}`));
    const ws = [WQ, WK, WV].map((w, i) => new Mat(root, w, 'w', ['W_Q', 'W_K', 'W_V'][i], `${D}×${DK}`));
    const projections = [WQ, WK, WV].map((w, i) => new Matmul(root, PROJ[i], X, w, { left: 'x', right: 'w', out: (['q', 'k', 'v'] as const)[i] }));
    const q = new Mat(root, Q, 'q', 'Q', `${T}×${DK}`);
    const k = new Mat(root, K, 'k', 'K', `${T}×${DK}`);
    const v = new Mat(root, V, 'v', 'V', `${T}×${DK}`);
    const s = new Mat(root, S, 's', 'Scores', `${T}×${T}`);
    const a = new Mat(root, S, 's', 'A', `${T}×${T}`, 1);
    const z = new Mat(root, attend().Z, 'z', 'Z', `${T}×${DK}`);
    const scoreMul = new Matmul(root, SCORE, Q, KT, { left: 'q', right: 'k', out: 's' });
    const mixMul = new Matmul(root, MIX, attend().A, V, { left: 's', right: 'v', out: 'z' });

    const labels = { x: new TokenLabels(root, tokens), wall: new TokenLabels(root, tokens), roof: new TokenLabels(root, tokens, 0.55), rows: new TokenLabels(root, tokens, 0.55), cols: new TokenLabels(root, tokens, 0.5), out: new TokenLabels(root, tokens, 0.55) };
    const kTag = new Tag(root, [{ text: 'Kᵀ', color: theme.k }, { text: `  ${DK}×${T}`, color: theme.mute, size: 0.62, weight: 500 }], 0.95);
    const aTag = new Tag(root, [{ text: 'A', color: theme.s }, { text: `  ${T}×${T}`, color: theme.mute, size: 0.62, weight: 500 }], 0.95);
    // The funnels of the map: one per row, in front of the staircase.
    const funnels = new Cells(root, T, { shape: funnel() }), mint = new THREE.Color(theme.s);
    const p = new THREE.Vector3();
    const maxS = maxAbs(S);

    return (ch) => {
      const gone = smooth(ch.setup * 2.5); // projection hardware leaves first
      const { masked, A, Z } = attend(ch.div, ch.mask);

      // --- Projections -------------------------------------------------------------------------
      const hp = ch.hlProj;
      xs.forEach((m, i) => m.update({
        from: start, to: PROJ[i].left, move: ch.split,
        show: i === 0 || ch.split > 0.001 ? ch.x * (1 - gone) : 0,
        dim: (r) => (i === 0 && r === IT ? 0 : hp), tag: i === 0 ? 1 : smooth(ch.split * 3 - 1) * (1 - hp),
      }, camera));
      ws.forEach((m, i) => m.update({ from: PROJ[i].top, show: ch.w * (1 - gone), dim: (_, c) => (i === 0 && c === 0 ? 0 : hp), tag: i === 0 ? 1 : 1 - hp }, camera));
      const sweeps = [ch.sweepQ, ch.sweepK, ch.sweepV];
      const states = sweeps.map((sweep, i) => ({ sweep, focus: i === 0 ? { i: IT, j: 0, beams: ch.beamP, products: ch.prodP, sum: ch.sumP } : undefined }));
      projections.forEach((m, i) => m.update(states[i]));
      labels.x.update((i, o) => start.at(i, -0.85, o).lerp(PROJ[0].left.at(i, -1.2, new THREE.Vector3()), smooth(ch.split)), smooth(ch.x * 2) * (1 - gone) * (1 - Math.sin(Math.PI * ch.split)), camera, 'right', (i) => (i === IT ? 1 : 1 - hp));

      // --- Scores ------------------------------------------------------------------------------
      const hl = ch.hl, setup = ch.setup;
      // Q and K step out of the way while the camera looks straight at the scores.
      const here = 1 - smooth(ch.away);
      const stay = (shown: (i: number, j: number) => number) => (i: number, j: number) => shown(i, j) * here;
      const rowDim = (r: number) => (r === IT ? 0 : Math.max(hl, ch.row * 0.8));
      q.update({ from: PROJ[0].front, to: SCORE.left, move: setup, cellShow: stay(projections[0].arrived(states[0])), dim: (r) => (r === IT ? 0 : hl) }, camera);
      const turned = smooth(setup * 4 - 2.4);
      k.update({
        from: PROJ[1].front, to: SCORE.topTransposed, move: setup, cellShow: stay(projections[1].arrived(states[1])),
        dim: (r) => (r === ROBOT ? 0 : hl), tag: 1 - smooth(setup * 4),
      }, camera);
      // After the turn it is K transposed, named beside the roof.
      kTag.place(SCORE.top.at(1, T + 0.4, p), turned * here, camera, 'left');

      const scoreState = { sweep: ch.sweep, focus: { i: IT, j: ROBOT, beams: ch.beam, products: ch.prod, sum: ch.sum } };
      scoreMul.update(scoreState);
      const mflip = (i: number, j: number) => (j > i ? stagger(ch.mask, i + j, 2 * T, 0.5) : 0);
      const sflip = (i: number) => stagger(ch.soft, i, T, 0.6);
      const shownS = masked.map((r, i) => r.map((_, j) => {
        if (sflip(i) > 0.5) return A[i][j];
        return j > i && mflip(i, j) > 0.5 ? -Infinity : S[i][j] / ch.div;
      }));
      s.update({
        from: SCORE.front, values: shownS, cellShow: scoreMul.arrived(scoreState),
        flip: (i, j) => { const f = sflip(i); return f > 0 ? f : mflip(i, j); },
        maxAt: (i) => (sflip(i) > 0.5 ? 1 : maxS), unsigned: (i) => sflip(i) > 0.5,
        bad: (i, j) => (j > i ? mflip(i, j) * (1 - sflip(i)) : 0),
        depth: (i, j) => 0.32 + smooth(sflip(i) * 2 - 1) * A[i][j] * 1.6,
        dim: (i, j) => Math.max(i === IT ? 0 : ch.row * 0.8, j > i ? smooth(sflip(i)) * (1 - A[i][j] * 8) * 0.35 : 0),
        glow: (i, j) => ch.row * (i === IT && j === ROBOT ? 1 : 0), tag: 1 - smooth(ch.soft * 4),
      }, camera);
      aTag.place(SCORE.front.tag(p), smooth(ch.soft * 4 - 1) * (1 - smooth(ch.toMix * 3)), camera);
      const cone = smooth(ch.soft * 6) * (1 - smooth(ch.toMix * 3));
      for (let i = 0; i < T; i++) {
        const size = cone * (1 + 0.3 * Math.sin(Math.PI * sflip(i))); // each one swells while its row goes through
        if (cone < 0.002) funnels.hide(i); else funnels.put(i, SCORE.front.at(i, -3.6, p), IDENTITY, 0.85 * size, 0.7 * size, 0.7 * size, mint, rowDim(i), 0.85);
      }
      funnels.commit();
      const ready = smooth(setup * 3 - 2) * here;
      labels.wall.update((i, o) => SCORE.left.at(i, -1.15, o), ready, camera, 'right', (i) => 1 - rowDim(i));
      labels.roof.update((j, o) => SCORE.top.at(-0.75, j, o), ready, camera, 'left', (j) => (j === ROBOT ? 1 : 1 - hl), 38);
      const near = smooth(ch.away * 2 - 1) * (1 - smooth(ch.toMix * 3));
      labels.rows.update((i, o) => SCORE.front.at(i, -0.75 - 0.35 * smooth(ch.soft), o), near, camera, 'right', (i) => 1 - rowDim(i));
      labels.cols.update((j, o) => SCORE.front.at(T - 0.3, j + 0.15, o), near, camera, 'right', (j) => (j === ROBOT ? 1 : 1 - ch.row), 38);

      // --- Mixing the values -------------------------------------------------------------------
      const w = ch.weigh;
      v.update({
        from: PROJ[2].front, to: MIX.top, move: setup, cellShow: projections[2].arrived(states[2]),
        dim: (r) => w * (1 - A[IT][r]), glow: (r) => w * A[IT][r],
      }, camera);
      a.update({
        from: SCORE.front, to: MIX.left, move: ch.toMix, show: ch.toMix > 0.001 ? 1 : 0, values: A,
        maxAt: () => 1, unsigned: () => true,
        depth: (i, j) => 0.32 + A[i][j] * lerp(1.6, 0.5, smooth(ch.toMix)), dim: (i) => (i === IT ? 0 : Math.max(w, ch.row * 0.8 * (1 - ch.toMix))),
        tag: smooth(ch.toMix * 3 - 2),
      }, camera);
      mixMul.L = A;
      const mixState = { sweep: ch.mix };
      mixMul.update(mixState);
      z.update({ from: MIX.front, values: Z, cellShow: mixMul.arrived(mixState) }, camera);
      labels.out.update((i, o) => MIX.left.at(i, -1.25, o), smooth(ch.toMix * 3 - 2), camera, 'right', (i) => (i === IT ? 1 : 1 - w));
    };
  },
};
