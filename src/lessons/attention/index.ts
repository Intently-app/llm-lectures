import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { dotProductRuns, fmt, Tag } from '../../engine/text.ts';
import { fonts, theme, tokenHues } from '../../engine/theme.ts';
import { lerp, smooth, stagger } from '../../engine/timeline.ts';
import { attend, D, DK, K, KT, Q, S, T, tokens, V, WK, WQ, WV, X } from '../../math/toy.ts';
import { maxAbs } from '../../math/linalg.ts';
import { Cells, IDENTITY } from '../../objects/Cells.ts';
import { Mat, TokenLabels } from '../../objects/Mat.ts';
import { Matmul } from '../../objects/Matmul.ts';
import { Box, flat } from '../../objects/poses.ts';
import { funnel } from '../../parts/shapes.ts';

import { channels as extraChannels, createExtra, steps as extra } from './extra.ts';

const ARCS_X = -90, GEO_X = -45;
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
    arcs: 0, link: 0, who: 4, known: 0, geo: 0, keys: 0, hlK: 0, beamK: 0, prodK: 0, sumK: 0, roles: 0, role: 0,
    x: 0, split: 0, w: 0, hlProj: 0, beamP: 0, prodP: 0, sumP: 0, sweepQ: 0, sweepK: 0, sweepV: 0,
    setup: 0, hl: 0, beam: 0, prod: 0, sum: 0, sweep: 0,
    div: 1, mask: 0, soft: 0, away: 0, row: 0, toMix: 0, weigh: 0, mix: 0,
    ...extraChannels,
  },
  firstShot: { x: ARCS_X - 1, y: 1, z: 0, r: 35, az: 0, el: 6 },
  steps: [
    {
      id: 'goal', drift: 7, title: 'What does “it” mean?',
      notes: 'Read these five words: the, robot, stopped, because, it. What is it? You know at once that it means the robot. To a model, so far, it is only a vector for the word it, the same in every sentence. To understand it, that vector has to take in information from other words. Attention is how a word decides which words to take from, and how much.',
      shot: { x: ARCS_X - 1, y: 1, z: 0, r: 35, az: 0, el: 6 }, shotDur: 10,
      moves: [{ ch: 'arcs', to: 1, at: 0.5, dur: 3, ease: 'linear' }, { ch: 'who', to: 4, at: 0, dur: 0.1 }, { ch: 'link', to: 1, at: 7, dur: 8, ease: 'linear' }],
    },
    ...extra.library,
    {
      id: 'tokens', drift: -7, title: 'Each token is a vector', formula: 'attn.x',
      notes: 'So we start with one vector per token. Each row of X is one token. Here a vector has only 4 numbers, so that we can read every one of them; GPT-2 small uses 768. These embeddings are made by hand for teaching. Everything that happens after them is computed live, so you can check each number.',
      shot: { x: -1.6, y: 0.2, z: 0, r: 21, az: -8, el: 6 }, shotDur: 2.6,
      moves: [{ ch: 'arcs', to: 0, at: 0, dur: 0.6 }, { ch: 'x', to: 1, at: 0.2, dur: 1.8, ease: 'linear' }],
    },
    {
      id: 'project', drift: -7, title: 'Three learned views of the same X', formula: 'attn.proj',
      notes: 'From these vectors the model makes three new ones for every token: a query, a key and a value. Each comes from multiplying X by its own table of learned weights. These three tables, and an output table that we meet later, are almost everything attention learns. Read each box as: left wall times roof gives the front.',
      shot: { x: -1.4, y: 0.2, z: 0, r: 41, az: -25, el: 21 }, shotDur: 2.4,
      moves: [{ ch: 'split', to: 1, at: 0.2, dur: 2.2 }, { ch: 'w', to: 1, at: 1.8, dur: 1.4, ease: 'linear' }],
    },
    extra.recipe,
    {
      id: 'project-one', drift: -3, title: 'One number of Q', formula: 'attn.projOne',
      notes: 'Take one number. The row for it comes in from the left, and one column of the query weights comes down from the roof. They meet at four points, one for each number in the embedding. Multiply at each meeting point, then add the four products along the depth. That sum is one entry of Q.',
      detail: { at: 6.2, runs: dotProductRuns(X[IT], WQ.map((r) => r[0]), theme.x, theme.w, theme.mute) },
      shot: { x: -11, y: 0.7, z: 0, r: 27, az: -25, el: 22 },
      moves: [
        { ch: 'hlProj', to: 1, at: 0.8, dur: 0.8 }, { ch: 'beamP', to: 1, at: 1.6, dur: 1 },
        { ch: 'prodP', to: 1, at: 2.4, dur: 1.6, ease: 'linear' }, { ch: 'sumP', to: 1, at: 5, dur: 1.8 },
      ],
    },
    {
      id: 'project-key', drift: 7, title: 'The same for a key', formula: 'attn.keyOne',
      notes: 'A key is made the same way, with the other table of weights. This time take the row for robot and the first column of the key weights. Four products, one sum, and we get 2.13. It is a large number, and we will see it again: it is the reason the word it ends up finding the robot.',
      detail: { at: 12.5, runs: dotProductRuns(X[ROBOT], WK.map((r) => r[0]), theme.x, theme.w, theme.mute) },
      shot: { x: -0.4, y: 0.9, z: 0, r: 26, az: -28, el: 22 }, shotDur: 2.4,
      moves: [{ ch: 'hlProj', to: 0, at: 0, dur: 0.6 }, { ch: 'hlK', to: 1, at: 0.8, dur: 0.8 }, { ch: 'beamK', to: 1, at: 2.5, dur: 1.5 }, { ch: 'prodK', to: 1, at: 4.5, dur: 4, ease: 'linear' }, { ch: 'sumK', to: 1, at: 11, dur: 3 }],
    },
    {
      id: 'project-all', drift: -7, title: 'Q, K and V, all at once', formula: 'attn.proj',
      notes: 'Every other number is made by the same operation, so the graphics card does them all at once. Three matrices come out. Q holds one query for each token, K one key, and V one value. They have the same number of rows as the sentence has tokens, and here three columns each.',
      shot: { x: -1.2, y: 0, z: 0, r: 41, az: -23, el: 18 },
      moves: [{ ch: 'hlK', to: 0, at: 0, dur: 0.6 }, 
        { ch: 'hlProj', to: 0, dur: 0.6 }, { ch: 'sweepQ', to: 1, at: 0.9, dur: 3, ease: 'linear' },
        { ch: 'sweepK', to: 1, at: 1.5, dur: 3, ease: 'linear' }, { ch: 'sweepV', to: 1, at: 2.1, dur: 3, ease: 'linear' },
      ],
    },
    {
      id: 'roles', drift: -3, title: 'Query, key and value', formula: 'attn.proj',
      notes: 'What are the three for? Think of a search. The query is what a token is looking for: it might be looking for a thing it can refer to. The key is what a token offers to others: robot offers itself as a thing. The value is what a token passes on once it is chosen. These meanings are a picture to think with; the model only learns whatever numbers work.',
      shot: { x: -1.2, y: 0.2, z: 0, r: 38, az: -28, el: 14 }, shotDur: 22,
      moves: [{ ch: 'role', to: 0, at: 0, dur: 0.1 }, { ch: 'roles', to: 1, at: 3, dur: 0.8 }, { ch: 'role', to: 1, at: 11, dur: 1 }, { ch: 'role', to: 2, at: 18, dur: 1 }],
    },
    {
      id: 'setup', drift: -7, title: 'Set up queries against keys', formula: 'attn.scores',
      notes: 'Now we compare every query with every key. Q becomes the left wall. K turns over onto the roof. That turn is the transpose: each column is now the key of one token. V waits to the side. It plays no part in deciding who looks at whom.',
      shot: { x: -2.2, y: 1, z: 0, r: 28, az: -32, el: 24 }, shotDur: 2.6,
      moves: [{ ch: 'roles', to: 0, at: 0, dur: 0.6 }, { ch: 'setup', to: 1, at: 0.1, dur: 2.8 }],
    },
    {
      id: 'dot', drift: 7, title: 'One score is one dot product', formula: 'attn.dot',
      notes: 'Here the query of it meets the key of robot, and the depth is now three. Multiply point by point and add. The first product is by far the largest: it asks strongly in the first direction, and robot answers strongly in the same direction. The total, 4.79, is the score of this pair.',
      detail: { at: 5.8, runs: dotProductRuns(Q[IT], K[ROBOT], theme.q, theme.k, theme.mute) },
      shot: { x: -1.8, y: 0.5, z: 0.4, r: 26, az: -31, el: 23 },
      moves: [
        { ch: 'hl', to: 1, at: 0.4, dur: 0.8 }, { ch: 'beam', to: 1, at: 1.2, dur: 1 },
        { ch: 'prod', to: 1, at: 2, dur: 1.6, ease: 'linear' }, { ch: 'sum', to: 1, at: 4.6, dur: 1.8 },
      ],
    },
    extra.agree,
    {
      id: 'angle', drift: -7, title: 'A score is an angle and two lengths', formula: 'attn.angle',
      notes: 'The query of it and the key of robot are lists of three numbers, so we can draw them as arrows. The amber arrow is the query of it. The blue one is the key of robot. Their dot product is the length of one, times the length of the other, times the cosine of the angle between them. Here the angle is only 23 degrees, so the two nearly agree, and the score is high.',
      shot: { x: GEO_X + 1.5, y: 1.2, z: 0, r: 30, az: -16, el: 18 }, shotDur: 3,
      moves: [{ ch: 'geo', to: 1, at: 2, dur: 2 }, { ch: 'keys', to: 1, at: 6, dur: 3, ease: 'linear' }],
    },
    {
      id: 'angle-all', drift: 7, title: 'Direction is not enough', formula: 'attn.angle',
      notes: 'Add the other keys. The key of it points even closer to its own query, only 9 degrees away, but it is short, so it scores just 2.07. The key of stopped is long but points 63 degrees away. The and because point past a right angle, so their scores are negative. To win, a key needs both: the right direction and some length.',
      shot: { x: GEO_X + 1, y: 1.8, z: 0, r: 34, az: 24, el: 24 }, shotDur: 24,
      moves: [{ ch: 'keys', to: 2, at: 3, dur: 1.5, ease: 'linear' }, { ch: 'keys', to: 3, at: 9, dur: 1.5, ease: 'linear' }, { ch: 'keys', to: 5, at: 15, dur: 3, ease: 'linear' }],
    },
    {
      id: 'scores', drift: -7, title: 'Every query against every key', formula: 'attn.scores',
      notes: 'The GPU computes this for every pair, so we get a square: one row for each query, one column for each key, 25 scores for five tokens. For a thousand tokens it is a million. That is why attention gets expensive for long texts. Notice that the square is not symmetric, because queries and keys come from different weights.',
      shot: { x: -1.6, y: 0.7, z: 0.8, r: 28, az: -25, el: 20 },
      moves: [{ ch: 'geo', to: 0, at: 0, dur: 0.6 }, { ch: 'hl', to: 0, dur: 0.6 }, { ch: 'sweep', to: 1, at: 0.7, dur: 5, ease: 'linear' }],
    },
    ...extra.spread,
    {
      id: 'scale', drift: 7, title: 'Divide by √dₖ', formula: 'attn.scale',
      notes: 'Before going on, divide every score by the square root of the key size. A dot product adds one term per dimension, so with more dimensions the scores spread more widely. With 64 dimensions they would be about 8 times too spread out, and softmax would give almost everything to one token. The next lecture shows why that stops learning.',
      shot: { x: -1.9, y: 0.05, z: 3.4, r: 20.5, az: -9, el: 6 }, shotDur: 2.2,
      moves: [{ ch: 'away', to: 1, dur: 1.2 }, { ch: 'div', to: ROOT, at: 1.8, dur: 1.6 }],
    },
    {
      id: 'mask', drift: -7, title: 'Hide the future', formula: 'attn.mask',
      notes: 'One rule comes from the job itself. The model is trained to predict the next token, so a token may only look at itself and at earlier ones. Otherwise it could simply copy the answer. We write minus infinity into every place above the diagonal, before the softmax, so that the weights that remain still add up to 1.',
      moves: [{ ch: 'mask', to: 1, at: 14, dur: 2.4, ease: 'linear' }],
    },
    extra.inf,
    {
      id: 'softmax', drift: 7, title: 'Softmax, one row at a time', formula: 'attn.soft',
      notes: 'Now softmax, one row at a time, through the funnel from the map. It turns scores into shares: every number lies between 0 and 1, and each row adds up to exactly 1. The minus infinities become zeros. Be careful to do this along the rows. Doing it along the columns is a common mistake, and the code still runs.',
      shot: { x: -1.7, y: 0.05, z: 3.6, r: 20.5, az: -24, el: 13 },
      moves: [{ ch: 'soft', to: 1, at: 0.6, dur: 3, ease: 'linear' }],
    },
    {
      id: 'read', drift: -7, title: '“it” looks at “robot”', formula: 'attn.soft',
      notes: 'Read across the last row. The word it gives 0.66 of its attention to robot, 0.14 to stopped, 0.14 to itself, and almost nothing to the and because. So our question has an answer in numbers: it takes most of its information from the robot. Nobody wrote that rule; here the weights were chosen to show it.',
      shot: { x: -1.7, y: -0.3, z: 3.6, r: 19, az: -20, el: 10 },
      moves: [{ ch: 'row', to: 1, at: 0.5, dur: 1 }],
    },
    {
      id: 'sharp', drift: 7, title: 'Why the divisor matters', formula: 'attn.soft',
      notes: 'Watch the last row while we change the divisor. Divide by less, and the scores are spread further apart: at 1 robot takes 0.88, and at 0.3 it takes everything, so all the other words are lost. Divide by a large number like 6, and the row goes flat, with robot at only 0.32. The square root of 3 keeps it in between.',
      shot: { x: -1.7, y: -0.3, z: 3.6, r: 19, az: -6, el: 7 }, shotDur: 24,
      moves: [{ ch: 'div', to: 1, at: 6, dur: 2 }, { ch: 'div', to: 0.3, at: 11, dur: 2 }, { ch: 'div', to: 6, at: 17, dur: 3 }, { ch: 'div', to: ROOT, at: 24, dur: 2 }],
    },
    {
      id: 'nomask', drift: -7, title: 'Take the mask away', formula: 'attn.mask',
      notes: 'Now remove the mask for a moment. The first row changes completely: the word the could look ahead, and would give 0.41 to stopped. The last row does not change at all, because it is the final word and there is nothing after it to hide. Put the mask back, and each word again sees only what came before.',
      shot: { x: -1.7, y: 0.05, z: 3.6, r: 20.5, az: -22, el: 14 }, shotDur: 22,
      moves: [{ ch: 'row', to: 0, at: 0, dur: 0.6 }, { ch: 'mask', to: 0, at: 4, dur: 3 }, { ch: 'mask', to: 1, at: 17, dur: 3 }],
    },
    {
      id: 'looks', drift: 7, title: 'Every token looks back',
      notes: 'Here are the same weights drawn on the sentence, one word at a time. The can only see itself. Robot splits its attention between the and itself. Stopped looks mostly at robot, which is the thing that stopped. Because looks most at stopped. And it looks at robot. Every row of the square is one of these pictures.',
      shot: { x: ARCS_X - 1, y: 1, z: 0, r: 35, az: 0, el: 6 }, shotDur: 3,
      moves: [{ ch: 'known', to: 1, at: 0, dur: 0.1 }, { ch: 'link', to: 1, at: 0, dur: 0.1 }, { ch: 'who', to: 0, at: 0, dur: 0.1 }, { ch: 'arcs', to: 1, at: 1.5, dur: 1.5 }, { ch: 'who', to: 1, at: 8, dur: 1, ease: 'linear' }, { ch: 'who', to: 2, at: 11.5, dur: 1, ease: 'linear' }, { ch: 'who', to: 3, at: 16, dur: 1, ease: 'linear' }, { ch: 'who', to: 4, at: 18.3, dur: 1, ease: 'linear' }],
    },
    {
      id: 'to-mix', drift: -7, title: 'Now the values', formula: 'attn.mix',
      notes: 'We know where each word looks. Now it has to fetch something. The attention weights become the left wall of a second product, and the values become its roof. It is the same machine as before with new inputs, and the depth is now the five tokens themselves.',
      shot: { x: 15.6, y: 1, z: 0, r: 31, az: -32, el: 24 }, shotDur: 2.8,
      moves: [{ ch: 'arcs', to: 0, at: 0, dur: 0.6 }, { ch: 'toMix', to: 1, at: 0.2, dur: 2.8 }],
    },
    {
      id: 'weigh', drift: 7, title: 'A weighted mix of values', formula: 'attn.mix',
      notes: 'Look at the row for it. Each token\'s value is scaled by the weight it was given: the value of robot counts for 0.66, the others for much less. Then they are added. So the output for it is mostly the value of robot, with a little of stopped and of its own value mixed in.',
      moves: [{ ch: 'weigh', to: 1, at: 0.3, dur: 1.4 }],
    },
    {
      id: 'mix', drift: -7, title: 'Each token leaves with context', formula: 'attn.mix',
      notes: 'The same happens for every row, each with its own weights. We started with one vector per token and we finish with one vector per token. But the vectors are no longer on their own. The one for it now carries information about the robot, and later layers can use that.',
      shot: { x: 16.2, y: 0.8, z: 0.6, r: 29, az: -25, el: 20 },
      moves: [{ ch: 'weigh', to: 0, dur: 0.6 }, { ch: 'row', to: 0, dur: 0.6 }, { ch: 'mix', to: 1, at: 0.7, dur: 4.4, ease: 'linear' }],
    },
    ...extra.follow,
    {
      id: 'full', drift: -7, title: 'The whole operation', formula: 'attn.full',
      notes: 'Here is the whole operation in one view. Two matrix products with a softmax between them. The first product decides where to look. The softmax turns that into shares. The second product fetches what is there. Everything else in attention is bookkeeping around these three moves.',
      shot: { x: 7.6, y: -0.2, z: 0, r: 42, az: -23, el: 19 }, shotDur: 3,
      moves: [{ ch: 'away', to: 0, at: 0.8, dur: 1.6 }],
    },
    ...extra.limits,
    {
      id: 'recap', drift: -7, title: 'Attention in one sentence',
      notes: 'In one sentence: each word asks a question, every earlier word, and the word itself, offers an answer, and the word takes a mix of values in proportion to how well the answers match. A real model does this with many heads side by side, which is lecture six. But first, the next lecture opens up the softmax, the funnel in the middle.',
      shot: { x: ARCS_X - 1, y: 1, z: 0, r: 33, az: -9, el: 9 }, shotDur: 3,
      moves: [{ ch: 'known', to: 1, at: 0, dur: 0.1 }, { ch: 'link', to: 1, at: 0, dur: 0.1 }, { ch: 'who', to: 4, at: 0, dur: 0.1 }, { ch: 'arcs', to: 1, at: 2, dur: 2 }, { ch: 'link', to: 0, at: 8, dur: 2 }, { ch: 'link', to: 1, at: 11, dur: 7, ease: 'linear' }],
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
    const c = new THREE.Color(), p = new THREE.Vector3(), a0 = new THREE.Vector3(), a1 = new THREE.Vector3();
    const maxS = maxAbs(S), A0 = attend().A;

    // --- The sentence, with arcs from one word to the words it looks at ---------------------------
    const GAP = 4.6, SEG = 28, wordX = (j: number) => ARCS_X + (j - (T - 1) / 2) * GAP;
    const words = new Cells(root, T, { text: true, slot: 560 });
    const arcs = new Cells(root, 2 * T * SEG, { plain: true });
    const shares = Array.from({ length: 2 * T }, () => new Tag(root, ' ', 0.8));
    const asks = new Tag(root, [{ text: 'which words should “it” read?', color: theme.mute }], 0.85);
    const arcSpot = (i: number, j: number, t: number, o: THREE.Vector3) => {
      if (i === j) return o.set(wordX(i) + 0.9 * Math.sin(2 * Math.PI * t), -1.9 + 0.8 * (1 - Math.cos(2 * Math.PI * t)), 0); // a loop back to itself
      const h = 1 + 1.3 * Math.abs(i - j);
      return o.set(lerp(wordX(i), wordX(j), t), -1.9 + 4 * h * t * (1 - t), 0);
    };

    // --- The query of “it” and every key as arrows: the three numbers are the three directions -----
    const ORDER = [ROBOT, IT, 2, 0, 3], UNIT = 3;
    const shafts = new Cells(root, 2 + T, { plain: true });
    const cones = new THREE.InstancedMesh(new THREE.ConeGeometry(0.5, 1, 24), new THREE.MeshStandardMaterial({ roughness: 0.5 }), 1 + T);
    cones.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(3 * (1 + T)), 3);
    cones.frustumCulled = false;
    root.add(cones);
    const m4 = new THREE.Matrix4(), turn = new THREE.Quaternion(), UP = new THREE.Vector3(0, 1, 0);
    const length = (v: number[]) => Math.hypot(...v);
    const keyTags = tokens.map((t, j) => {
      const cos = K[j].reduce((sum, v, n) => sum + v * Q[IT][n], 0) / length(K[j]) / length(Q[IT]);
      return new Tag(root, [{ text: t, color: theme.k }, { text: `  ${Math.round((Math.acos(cos) * 180) / Math.PI)}°  `, color: theme.mute, size: 0.8 }, { text: fmt(S[IT][j]), color: theme.s }], 0.8);
    });
    const queryTag = new Tag(root, [{ text: 'query of “it”', color: theme.q }], 0.85);
    const arrow = (n: number, v: number[], on: number, color: THREE.Color, thick: number) => {
      const len = length(v) * UNIT * on, tip = thick * 3.2;
      a1.set(v[0], v[1], v[2]).normalize();
      if (len < tip * 1.2) { shafts.hide(n); cones.setMatrixAt(n, m4.makeScale(0, 0, 0)); return; }
      shafts.line(n, p.set(GEO_X, 0, 0), a0.copy(p).addScaledVector(a1, len - tip), thick, color, 1);
      turn.setFromUnitVectors(UP, a1);
      cones.setMatrixAt(n, m4.compose(a0.set(GEO_X, 0, 0).addScaledVector(a1, len - tip / 2), turn, p.set(thick * 2.6, tip, thick * 2.6)));
      cones.setColorAt(n, color);
    };
    const amber = new THREE.Color(theme.q), blue = new THREE.Color(theme.k), grey = new THREE.Color(theme.mute);

    const scenes = createExtra(root, camera);

    return (ch) => {
      scenes(ch);
      const gone = smooth(ch.setup * 2.5); // projection hardware leaves first
      const { masked, A, Z } = attend(ch.div, ch.mask);

      // --- The sentence and its arcs ------------------------------------------------------------
      const low = Math.min(T - 2, Math.floor(ch.who)), part = smooth(ch.who - low);
      const seen = ch.arcs;
      tokens.forEach((t, j) => {
        if (seen < 0.002) { words.hide(j); return; }
        const size = smooth(seen * T - j), mine = Math.max(0, 1 - Math.abs(j - ch.who));
        words.put(j, p.set(wordX(j), -2.6, 0), IDENTITY, 3.4 * size, 1.3 * size, 0.6 * size, c.set(tokenHues[j]), (1 - mine) * 0.35, 0.55 + 0.35 * mine);
        words.label(j, t, p, IDENTITY, 0.33, smooth(size * 2 - 1), 4.6, (j === 0 || j === IT) && mine > 0.5); // dark on the two pale blocks
      });
      words.commit();
      [low, low + 1].forEach((i, side) => {
        const share = side ? part : 1 - part;
        for (let j = 0; j < T; j++) {
          const n = side * T + j, w = ch.known ? A0[i][j] : j === i ? 0 : 0.09;
          const on = seen > 0.002 && w > 0.005 && (ch.known || j < i) ? smooth(ch.link * T - j) * share : 0;
          for (let k = 0; k < SEG; k++) {
            if (on < 0.02) arcs.hide(n * SEG + k);
            else arcs.line(n * SEG + k, arcSpot(i, j, k / SEG, a0), arcSpot(i, j, (k + 1) / SEG, a1), (0.05 + 0.4 * w) * on, c.set(theme.s), 1, 0, 0.5 + 0.6 * w);
          }
          if (ch.known) shares[n].set([{ text: fmt(A0[i][j]), color: theme.s, font: fonts.mono }]);
          arcSpot(i, j, i === j ? 0.5 : 0.8, p); // near the far end, where the arcs have spread apart
          shares[n].place(p.set(p.x - (i === j ? 0 : 0.75), p.y + (i === j ? 0.55 : 0.4), 0), ch.known && on > 0.9 ? on : 0, camera);
        }
      });
      arcs.commit();
      asks.place(p.set(ARCS_X, 5.4, 0), seen * (1 - ch.known) * smooth(ch.link * 3 - 1), camera);

      // --- The arrows ----------------------------------------------------------------------------
      arrow(0, Q[IT], ch.geo, amber, 0.22);
      ORDER.forEach((j, k) => {
        const on = ch.geo > 0.002 ? smooth(ch.keys - k) : 0;
        arrow(1 + j, K[j], on, j === ROBOT ? blue : c.copy(blue).lerp(grey, 0.35), j === ROBOT ? 0.2 : 0.14);
        const [x, y, z] = K[j], out = UNIT + 0.9 / length(K[j]);
        keyTags[j].place(p.set(GEO_X + x * out, y * out - (j === IT ? 1 : 0), z * out), smooth(on * 2 - 1), camera, x < 0 ? 'right' : 'left');
      });
      queryTag.place(p.set(GEO_X + Q[IT][0] * UNIT + 0.3, Q[IT][1] * UNIT + 0.7, Q[IT][2] * UNIT), ch.geo, camera, 'left');
      shafts.commit();
      cones.instanceMatrix.needsUpdate = cones.instanceColor!.needsUpdate = true;

      // --- Projections -------------------------------------------------------------------------
      const hp = ch.hlProj, hk = ch.hlK, both = Math.max(hp, hk);
      xs.forEach((m, i) => m.update({
        from: start, to: PROJ[i].left, move: ch.split,
        show: i === 0 || ch.split > 0.001 ? ch.x * (1 - gone) * (i === 2 ? 1 - hk : 1) : 0,
        dim: (r) => (i === 0 && r === IT ? hk : i === 1 && r === ROBOT ? hp : both), tag: i === 0 ? 1 : smooth(ch.split * 3 - 1) * (1 - both),
      }, camera));
      ws.forEach((m, i) => m.update({ from: PROJ[i].top, show: ch.w * (1 - gone) * (i === 1 ? 1 : 1 - hk), dim: (_, col) => (i === 0 && col === 0 ? hk : i === 1 && col === 0 ? hp : both), tag: i === 0 ? 1 : i === 1 ? 1 - hp : 1 - both }, camera));
      const sweeps = [ch.sweepQ, ch.sweepK, ch.sweepV];
      const states = sweeps.map((sweep, i) => ({ sweep, focus: i === 0 ? { i: IT, j: 0, beams: ch.beamP * (1 - ch.hlK), products: ch.prodP, sum: ch.sumP } : i === 1 ? { i: ROBOT, j: 0, beams: ch.beamK * ch.hlK, products: ch.prodK, sum: ch.sumK } : undefined }));
      projections.forEach((m, i) => m.update(states[i]));
      labels.x.update((i, o) => start.at(i, -0.85, o).lerp(PROJ[0].left.at(i, -1.2, new THREE.Vector3()), smooth(ch.split)), smooth(ch.x * 2) * (1 - gone) * (1 - Math.sin(Math.PI * ch.split)), camera, 'right', (i) => (i === IT ? 1 : 1 - hp));

      // Query, key and value are named one after another: only that row of that matrix stays lit.
      const other = (n: number) => ch.roles * (1 - Math.max(0, 1 - Math.abs(n - ch.role)));

      // --- Scores ------------------------------------------------------------------------------
      const hl = ch.hl, setup = ch.setup;
      // Q and K step out of the way while the camera looks straight at the scores.
      const here = 1 - smooth(ch.away);
      const stay = (shown: (i: number, j: number) => number) => (i: number, j: number) => shown(i, j) * here;
      const rowDim = (r: number) => (r === IT ? 0 : Math.max(hl, ch.row * 0.8));
      q.update({ from: PROJ[0].front, to: SCORE.left, move: setup, cellShow: (i, j) => stay(projections[0].arrived(states[0]))(i, j) * (1 - hk), tag: 1 - hk, dim: (r) => (r === IT ? other(0) * 0.85 : Math.max(hl, ch.roles * 0.85)) }, camera);
      const turned = smooth(setup * 4 - 2.4);
      k.update({
        from: PROJ[1].front, to: SCORE.topTransposed, move: setup, cellShow: stay(projections[1].arrived(states[1])),
        dim: (r) => (r === ROBOT ? other(1) * 0.85 : Math.max(hl, ch.roles * 0.85)), tag: 1 - smooth(setup * 4),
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
        dim: (r) => Math.max(w * (1 - A[IT][r]), r === ROBOT ? other(2) * 0.85 : ch.roles * 0.85), glow: (r) => w * A[IT][r],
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
