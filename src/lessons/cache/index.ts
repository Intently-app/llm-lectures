import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { drawer } from '../../parts/shapes.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { fonts, theme } from '../../engine/theme.ts';
import { clamp01, lerp, smooth, stagger } from '../../engine/timeline.ts';
import { cacheBytes, GPT2, LLAMA3_8B, naivePasses } from '../../math/cache.ts';
import { attend, K, Q, tokens, V } from '../../math/toy.ts';
import { Cells, IDENTITY, valueLift } from '../../objects/Cells.ts';
import { Mat, TokenLabels } from '../../objects/Mat.ts';
import { flat } from '../../objects/poses.ts';

// Each part of the lecture has its own place in the scene.
const KV_X = 90, GROW_X = 180, MEM_X = 270, SHARE_X = 360, COUNT_X = -100, MASK_X = 460;
const PRE = 5; // tokens of the prompt, in the picture of it going in at once
const WORDS = ['The', 'small', 'robot', 'climbed', 'the', 'old', 'tower', '.', 'The', 'small'];
const N = WORDS.length, WIDE = 2.35, ROW = 1.18;
const LAST = tokens.length - 1;
const GiB = 2 ** 30, MiB = 2 ** 20;
const HEADS = 32, GROUPS = [32, 8, 1];

export const cacheLesson: Lesson = {
  id: 'cache',
  title: 'Why generation is fast: the KV cache',
  summary: 'What is computed twice, why old keys and values can be kept, what that saves, and what it costs.',
  channels: { hl: 0, counted: 0, chart: 0, big: 0, per: 0, mask: 0, mask5: 0, oldq: 0, cross: 0, pre: 0, users: 0, half: 0, win: 0, rows: 0, saved: 0, kv: 0, add: 0, ask: 0, answer: 0, grid: 0, fill: 0, mem: 0, heads: 0, share: 0 },
  firstShot: { x: -1.2, y: 0, z: 0, r: 41, az: -10, el: 8 },
  steps: [
    {
      id: 'naive', title: 'One word at a time, from the start', formula: 'kv.naive', drift: 5,
      notes: 'To write one word, the model reads the whole text. Then it adds that word to the text and reads everything again from the beginning. Each row here is one run of the model. The green token is the new one in that run. The counter on the right adds up how many tokens have gone through the model.',
      shot: { x: -1.2, y: 0, z: 0, r: 41, az: -10, el: 8 }, shotDur: 2,
      moves: [{ ch: 'rows', to: 1, at: 1, dur: 12, ease: 'linear' }],
    },
    {
      id: 'waste', title: 'Most of it is repeated', formula: 'kv.naive', drift: -5,
      notes: 'Look at the red blocks. Every one of them was already worked through in the row above, with exactly the same words before it. We wrote ten tokens and paid 55 token passes. Only ten of those were new. The other 45 did work that had already been done once, or many times.',
      shot: { x: -2.5, y: 0, z: 0, r: 41, az: -4, el: 7 }, shotDur: 12,
      moves: [],
    },
    {
      id: 'square', title: 'The waste grows fast', formula: 'kv.naive', drift: 5,
      notes: 'Here are texts of ten tokens up to a hundred. The blue bar is the number of tokens we actually want to add. The red bar is what reading from the start costs. Make the text twice as long, and the red work becomes about four times as large. At a hundred tokens it is 5,050 passes for 100 tokens.',
      shot: { x: COUNT_X, y: 0.6, z: 0, r: 40, az: -8, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'chart', to: 1, at: 2, dur: 8, ease: 'linear' }],
    },
    {
      id: 'long', title: 'A thousand tokens', formula: 'kv.naive', drift: -5,
      notes: 'Carry on to a thousand tokens, which is a few pages of text, and the total is just over half a million token passes. Each pass goes through every layer of the model. Chatting with a model that worked like this would be painfully slow. So the question is: what can we keep from one run to the next?',
      shot: { x: COUNT_X, y: 0.8, z: 0, r: 41, az: -16, el: 11 }, shotDur: 3,
      moves: [{ ch: 'big', to: 1, at: 4, dur: 1.5 }],
    },
    {
      id: 'mask', title: 'What can a token see?', formula: 'kv.mask', drift: 5,
      notes: 'The answer is in the causal mask. These are the attention weights of the small example, for four tokens. Each row is one token, and it can look only at itself and at the tokens before it. Everything above the diagonal is zero: the future is hidden.',
      shot: { x: MASK_X - 1.5, y: 0, z: 0, r: 30, az: -12, el: 9 }, shotDur: 2.8,
      moves: [{ ch: 'mask', to: 1, at: 2, dur: 4, ease: 'linear' }],
    },
    {
      id: 'mask5', title: 'A new token changes nothing above it', formula: 'kv.mask', drift: -5,
      notes: 'Now add the fifth token, "it". A new row and a new column appear. The new row is the only one with new numbers. The new column is all zeros for the earlier tokens, because they are not allowed to look at it. So the first four rows are exactly what they were, and so is everything computed from them, in every layer.',
      shot: { x: MASK_X - 1.5, y: 0, z: 0, r: 30, az: -12, el: 9 }, shotDur: 2,
      moves: [{ ch: 'mask5', to: 1, at: 5, dur: 2 }, { ch: 'hl', to: 1, at: 17.5, dur: 4 }],
    },
    {
      id: 'keys', title: 'Keys and values of the old tokens', formula: 'kv.same', drift: 5,
      notes: 'Each token makes a key, which says what it has to offer, and a value, which is what it passes on. Here are K and V for the first four tokens. They were computed in earlier runs. Each one depends only on its own token and those before it, so a new token cannot change them.',
      shot: { x: KV_X - 1.2, y: 0.5, z: 0, r: 31, az: -13, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'kv', to: 1, at: 2, dur: 3, ease: 'linear' }, { ch: 'hl', to: 0.5, at: 14.5, dur: 2.5 }, { ch: 'hl', to: 0, at: 17, dur: 2 }],
    },
    {
      id: 'same', title: 'One new row, four old ones', formula: 'kv.same', drift: -5,
      notes: 'Add the fifth token. It gets its own key and its own value, one new row in each. The four rows above are the very same numbers as before. So there is no reason to compute them again: compute them once, and keep them. That store is called the KV cache.',
      shot: { x: KV_X - 1.2, y: 0.5, z: 0, r: 31, az: -13, el: 8 }, shotDur: 2,
      moves: [{ ch: 'add', to: 1, at: 3, dur: 1.8 }],
    },
    {
      id: 'onlykv', title: 'Why only keys and values?', formula: 'kv.step', drift: 5,
      notes: 'The old tokens also had queries, shown here in amber. But a query is a question a token asks about the text before it, and the old questions were already answered. No later token ever reads them. Later tokens read only the keys and the values. So those two are what we keep.',
      shot: { x: KV_X - 1.2, y: -0.3, z: 0, r: 39, az: -11, el: 7 }, shotDur: 2.4,
      moves: [{ ch: 'oldq', to: 1, at: 1.5, dur: 2 }, { ch: 'cross', to: 1, at: 9, dur: 2 }],
    },
    {
      id: 'query', title: 'One new question', formula: 'kv.step', drift: -5,
      notes: 'So for the new token we make one query, from its own vector. It is compared with all five stored keys, the four old ones and its own. Each comparison is a dot product, one number that says how well this key answers the question.',
      shot: { x: KV_X - 1.2, y: -0.3, z: 0, r: 39, az: -11, el: 7 }, shotDur: 2,
      moves: [{ ch: 'oldq', to: 0, at: 0, dur: 0.8 }, { ch: 'cross', to: 0, at: 0, dur: 0.5 }, { ch: 'ask', to: 0.45, at: 3, dur: 4, ease: 'linear' }],
    },
    {
      id: 'weights', title: 'Five weights', formula: 'kv.step', drift: 5,
      notes: 'Softmax turns the five numbers into five weights that add to 1. These are the same numbers as the last row in the attention lecture: 0.66 on "robot". That is the word "it" refers to, in our hand made example. So most of the result will be taken from it.',
      shot: { x: KV_X - 1.2, y: -0.3, z: 0, r: 36, az: -6, el: 8 }, shotDur: 2.4,
      moves: [{ ch: 'ask', to: 1, at: 1, dur: 4, ease: 'linear' }],
    },
    {
      id: 'mix', title: 'Mix the stored values', formula: 'kv.step', drift: -5,
      notes: 'Last, the weights mix the five stored values into one result. Thick lines carry more. That is the whole of attention for the new token: one query, five keys, five values, one output. One row of work, and not five.',
      shot: { x: KV_X - 0.4, y: -0.3, z: 0, r: 42, az: -13, el: 7 }, shotDur: 2.4,
      moves: [{ ch: 'answer', to: 1, at: 2, dur: 4, ease: 'linear' }],
    },
    {
      id: 'saved', title: 'Only the new token runs', formula: 'kv.saved', drift: 5,
      notes: 'Here are the same ten runs again, now with a cache. Watch the red blocks turn blue. Blue tokens are only looked up, not computed. Only the green one goes through the model. The counter falls from 55 token passes to 10, one for every token.',
      shot: { x: -1.2, y: 0, z: 0, r: 41, az: -10, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'saved', to: 1, at: 4, dur: 6, ease: 'linear' }],
    },
    {
      id: 'exact', title: 'Same answer, not an estimate', formula: 'kv.saved', drift: -5,
      notes: 'This is not an approximation. The cache holds exactly what would have been computed again. We checked it in GPT-2: the scores with and without a cache differ by at most about 0.0001, which is the ordinary rounding of floating point arithmetic. Nothing is given up in quality.',
      shot: { x: -0.6, y: 0, z: 0, r: 44, az: -15, el: 10 }, shotDur: 12,
      moves: [],
    },
    {
      id: 'prefill', title: 'The prompt goes in at once', formula: 'kv.saved', drift: 5,
      notes: 'In a real chat you give the model a prompt first. All its tokens are known, so they go through together, in one run, and their keys and values are stored. After that it is one token at a time. That is why the first word of a reply takes longest, and the rest come at a steady pace.',
      shot: { x: -1.2, y: 0, z: 0, r: 41, az: -10, el: 8 }, shotDur: 2,
      moves: [{ ch: 'pre', to: 1, at: 3, dur: 2.5 }],
    },
    {
      id: 'stillgrows', title: 'It still gets slower, gently', formula: 'kv.per', drift: -5,
      notes: 'One thing does grow. The new query is compared with every stored key, so the tenth token compares with ten keys, and the hundredth with a hundred. The attention work for each new token rises in a straight line with the length of the text. Very long chats do answer more slowly.',
      shot: { x: COUNT_X, y: 0.6, z: 0, r: 40, az: -8, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'big', to: 0, at: 0, dur: 0.5 }, { ch: 'per', to: 1, at: 2, dur: 3 }],
    },
    {
      id: 'grow', title: 'The cache grows with every token', formula: 'kv.size', drift: 5,
      notes: 'Now the price. This is the rack from the start of the lecture, in full. There is one shelf for each layer, and on it one blue drawer of keys and one pink drawer of values for each head. Every new token makes every drawer a little longer. Nothing is ever thrown away.',
      shot: { x: GROW_X - 1.5, y: -0.4, z: 0, r: 56, az: -38, el: 16 }, shotDur: 2.8,
      moves: [{ ch: 'grid', to: 1, at: 1.4, dur: 1.5 }, { ch: 'fill', to: 1, at: 4, dur: 12, ease: 'linear' }],
    },
    {
      id: 'count', title: 'Count the numbers', formula: 'kv.size', drift: -5,
      notes: 'For GPT-2 small: keys and values, times 12 layers, times 12 heads, times 64 numbers each. That is 18,432 numbers for every single token. In 16-bit numbers it is 36 KiB per token, and at the full 1,024 tokens it is 36 MiB. Small. But larger models are another matter.',
      shot: { x: GROW_X - 1.5, y: -0.4, z: 0, r: 54, az: -24, el: 20 }, shotDur: 3,
      moves: [{ ch: 'counted', to: 1, at: 7, dur: 1 }],
    },
    {
      id: 'memory', title: 'The price is memory', formula: 'kv.size', drift: 5,
      notes: 'Llama 3 with 8 billion parameters needs 1 GiB for a full context of 8,192 tokens. It has more layers, wider heads and a longer context, and each of those multiplies the size. The blue half of each block is the keys, the pink half the values.',
      shot: { x: MEM_X - 1.8, y: 2.6, z: 0, r: 40, az: -13, el: 9 }, shotDur: 2.8,
      moves: [{ ch: 'counted', to: 0, at: 0, dur: 0.5 }, { ch: 'mem', to: 2, at: 2, dur: 4, ease: 'linear' }],
    },
    {
      id: 'longctx', title: 'Long context, large cache', formula: 'kv.size', drift: -5,
      notes: 'Version 3.1 allows 131,072 tokens. That is 16 times longer, so the cache is 16 times larger: 16 GiB, for one conversation. It is more than the weights of the model themselves, which take 15 GiB in the same 16-bit numbers. Ten such conversations at once would need 160 GiB.',
      shot: { x: MEM_X - 1, y: 3, z: 0, r: 39, az: -7, el: 8 }, shotDur: 3,
      moves: [{ ch: 'mem', to: 4, at: 1, dur: 3, ease: 'linear' }, { ch: 'users', to: 1, at: 14, dur: 1.2 }],
    },
    {
      id: 'halve', title: 'Store smaller numbers', formula: 'kv.size8', drift: 5,
      notes: 'So people shrink it. The simplest way is to store each number in 8 bits and not 16. The cache is then half the size: 8 GiB for the long context. It is no longer exact, because the numbers are rounded, so it takes some care to keep the quality.',
      shot: { x: MEM_X - 1.8, y: 2.6, z: 0, r: 40, az: -13, el: 9 }, shotDur: 2,
      moves: [{ ch: 'users', to: 0, at: 0, dur: 0.6 }, { ch: 'half', to: 1, at: 6, dur: 2.5 }],
    },
    {
      id: 'window', title: 'Or keep only the recent part', formula: 'kv.size', drift: -5,
      notes: 'Another way is to look back only a fixed distance. This is called a sliding window. Older keys and values are dropped, so the cache stops growing. Here GPT-2\'s rack keeps the last 256 tokens, 9 MiB. The cost: the model can no longer attend directly to anything older than the window.',
      shot: { x: GROW_X - 1.5, y: -0.4, z: 0, r: 56, az: -38, el: 16 }, shotDur: 2.8,
      moves: [{ ch: 'half', to: 0, at: 0, dur: 0.5 }, { ch: 'win', to: 1, at: 4, dur: 4 }],
    },
    {
      id: 'heads', title: 'Thirty-two heads that ask', formula: 'kv.size', drift: 5,
      notes: 'A third way changes the model itself. Llama 3 has 32 query heads, in amber. If each had its own key and value head, the drawers below, the cache for 8,192 tokens would need 4 GiB.',
      shot: { x: SHARE_X - 0.6, y: 0.4, z: 0, r: 40, az: -10, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'win', to: 0, at: 0, dur: 0.5 }, { ch: 'heads', to: 1, at: 2, dur: 3, ease: 'linear' }],
    },
    {
      id: 'share', title: 'Groups share their drawers', formula: 'kv.size', drift: -5,
      notes: 'So let four query heads share one key head and one value head. Then 8 are enough, and the cache is 1 GiB, a quarter of the size. Each query head still asks its own question. This is called grouped-query attention, and Llama 3 works this way.',
      shot: { x: SHARE_X - 0.6, y: 0.4, z: 0, r: 40, az: -10, el: 8 }, shotDur: 2,
      moves: [{ ch: 'share', to: 1, at: 3, dur: 3 }],
    },
    {
      id: 'multi', title: 'One for all', formula: 'kv.size', drift: 5,
      notes: 'Go all the way, and all 32 heads share one key head and one value head. This is multi-query attention. The cache is now 128 MiB, one thirty-second of where we started. But the heads all have to search the same keys, and that can cost quality. Grouping is the middle way.',
      shot: { x: SHARE_X - 0.6, y: 0.4, z: 0, r: 40, az: -10, el: 8 }, shotDur: 2,
      moves: [{ ch: 'share', to: 2, at: 3, dur: 3 }, { ch: 'share', to: 1, at: 17, dur: 2.5 }],
    },
    {
      id: 'recap', title: 'What we keep, and why', formula: 'kv.saved', drift: -5,
      notes: 'To sum up. A token never sees the future, so its keys and values never change. Keep them, and each new word costs one pass in place of the whole text. The price is memory, and there are ways to trim it. That was the last piece: you have now seen the whole path from text to the next word. One last lecture looks at newer ways to lower both the memory and the work. Thank you for watching.',
      shot: { x: -1.2, y: 0, z: 0, r: 41, az: -10, el: 8 }, shotDur: 3,
      moves: [{ ch: 'pre', to: 0, at: 0, dur: 0.5 }, { ch: 'saved', to: 0, at: 0, dur: 0.5 }, { ch: 'saved', to: 1, at: 9, dur: 4, ease: 'linear' }],
    },
  ],
  controls: [{ ch: 'fill', label: 'Share of the context in use', min: 0, max: 1, step: 0.01, from: 'grow' }],

  create({ root, camera }) {
    const hue = Object.fromEntries((['x', 'w', 'q', 'k', 'v', 's', 'z', 'bad', 'mute'] as const).map((h) => [h, new THREE.Color(theme[h])])) as Record<'x' | 'w' | 'q' | 'k' | 'v' | 's' | 'z' | 'bad' | 'mute', THREE.Color>;
    const p = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Color();
    const quiet = (text: string, h: number) => new Tag(root, [{ text, color: theme.mute, weight: 500 }], h);
    const size = (bytes: number) => (bytes < GiB ? `${fmt(bytes / MiB, 0)} MiB` : `${fmt(bytes / GiB, 0)} GiB`);

    // --- Runs of the model --------------------------------------------------------------------------------
    const runs = new Cells(root, (N * (N + 1)) / 2, { text: true, slot: 420 });
    const runNames = WORDS.map((_, i) => quiet(i ? `${i + 1}` : 'run 1', 0.7));
    const work = new Tag(root, ' ', 1.5), workName = quiet('token passes', 0.8);

    // --- Work as the text grows ------------------------------------------------------------------------------
    const LENGTHS = Array.from({ length: 10 }, (_, i) => (i + 1) * 10), chart = new Cells(root, LENGTHS.length * 2, { text: true, shadow: true });
    const lengthNames = LENGTHS.map((n) => quiet(`${n}`, 0.7)), lengthAxis = quiet('tokens in the text', 0.75);
    const without = new Tag(root, [{ text: 'token passes without a cache', color: theme.bad }], 0.85), wanted = new Tag(root, [{ text: 'tokens written', color: theme.k }], 0.85);
    const perName = new Tag(root, [{ text: 'stored keys the new token compares with', color: theme.k }], 0.85);
    const thousand = new Tag(root, [{ text: `1,000 tokens   ${naivePasses(1000).toLocaleString('en-US')} passes`, color: theme.ink, font: fonts.mono }], 1.05);

    // --- The mask --------------------------------------------------------------------------------------------
    const maskMat = new Mat(root, attend().A, 's', 'A', `${tokens.length} × ${tokens.length}`, 1);
    const maskRows = new TokenLabels(root, tokens, 0.72);

    // --- Keys and values -------------------------------------------------------------------------------------
    const T = tokens.length, DK = K[0].length, at = (x: number) => flat({ x: KV_X + x, y: 0, z: 0 }, T, DK, 1.25);
    const row = attend().A[LAST], out = attend().Z[LAST];
    const single = (x: number, cols: number) => flat({ x: KV_X + x, y: 0, z: 0 }, 1, cols, 1.25);
    const kMat = new Mat(root, K, 'k', 'K', `${T} × ${DK}`), vMat = new Mat(root, V, 'v', 'V', `${T} × ${DK}`);
    const qMat = new Mat(root, [Q[LAST]], 'q', 'q', `1 × ${DK}`), zMat = new Mat(root, [out], 'z', 'z', `1 × ${DK}`);
    const wMat = new Mat(root, row.map((v) => [v]), 's', 'a', `${T}`, 1);
    const names = new TokenLabels(root, tokens, 0.72);
    const fans = new Cells(root, T * 2, { plain: true });
    const kvCenter = { k: -3.4, w: 1.1, v: 5.4, q: -12.9, z: 11.4 };

    const qOld = new Mat(root, Q.slice(0, LAST), 'q', 'q', `${LAST} × ${DK}`);
    const notKept = new Tag(root, [{ text: 'already answered, not kept', color: theme.bad }], 0.85);

    // --- Growing cache ------------------------------------------------------------------------------------------
    const tenUsers = new Tag(root, [{ text: `× 10 conversations = ${fmt((10 * cacheBytes({ ...LLAMA3_8B, tokens: 131072 })) / GiB, 0)} GiB`, color: theme.ink }], 0.9);
    const bits = new Tag(root, [{ text: 'stored in 8 bits', color: theme.z }], 0.95);
    const L = GPT2.layers, H = GPT2.kvHeads, LEN = 17, store = new Cells(root, L * H * 2, { plain: true });
    // The rack from the overview, seen from its side: one shelf per layer, one pair of drawers per head.
    const rack = new Cells(root, 8, { plain: true }), handles = new Cells(root, L * H * 2, { plain: true });
    const growNames = [new Tag(root, '12 layers', 0.95), new Tag(root, '12 heads', 0.95), new Tag(root, ' ', 1.15)];

    // --- Memory ---------------------------------------------------------------------------------------------------
    const long = { ...LLAMA3_8B, tokens: 131072 }, UP = 0.44;
    const costs = [
      { bytes: cacheBytes(GPT2), name: 'GPT-2 small', more: '1,024 tokens' },
      { bytes: cacheBytes(LLAMA3_8B), name: 'Llama 3 8B', more: '8,192 tokens' },
      { bytes: cacheBytes(long), name: 'Llama 3.1 8B', more: '131,072 tokens' },
      { bytes: LLAMA3_8B.params * 2, name: 'its weights', more: '8 billion' },
    ].map((k) => ({ ...k, tags: [new Tag(root, k.name, 0.82), quiet(k.more, 0.66)] }));
    const memory = new Cells(root, costs.length * 2, { text: true, shadow: true });

    // --- Shared heads -------------------------------------------------------------------------------------------------
    const PITCH = 0.86, asks = new Cells(root, HEADS), kept = new Cells(root, HEADS * 2, { shape: drawer() }), ties = new Cells(root, HEADS, { plain: true });
    const headX = (i: number) => SHARE_X + (i - (HEADS - 1) / 2) * PITCH;
    /** Middle of the group that head i belongs to when g groups share the work. */
    const groupX = (i: number, g: number) => { const n = HEADS / g, first = Math.floor(i / n) * n; return (headX(first) + headX(first + n - 1)) / 2; };
    const shareNames = [new Tag(root, [{ text: '32 query heads', color: theme.q }], 0.9), new Tag(root, ' ', 0.9), new Tag(root, ' ', 1.3)];

    return (ch) => {
      const looking = (x: number) => Math.abs(ch['cam.x'] - x) < 45;

      // --- Runs of the model -----------------------------------------------------------------------
      const here = looking(0);
      let i = 0, passes = 0;
      for (let r = 0; r < N; r++) {
        const pre = smooth(ch.pre), gone = r < PRE - 1 ? 1 - pre : 1, at1 = r === PRE - 1 && pre > 0.5;
        const on = (here ? smooth((ch.rows * N * 1.02 - r) * 1.4) : 0) * gone, keep = stagger(ch.saved, r, N, 0.7);
        if (on > 0.5) passes += at1 ? PRE : lerp(r + 1, 1, keep > 0.5 ? 1 : 0);
        for (let t = 0; t <= r; t++, i++) {
          if (on < 0.002) { runs.hide(i); continue; }
          const fresh = t === r || at1, turn = fresh ? 1 : Math.abs(Math.cos(Math.PI * keep));
          p.set((t - (N - 1) / 2) * WIDE, ((N - 1) / 2 - r) * ROW, 0);
          c.copy(fresh ? hue.z : keep > 0.5 ? hue.k : hue.bad);
          runs.put(i, p, IDENTITY, (WIDE - 0.12) * on, (ROW - 0.14) * on * turn, 0.5 * on, c, fresh ? 0 : keep > 0.5 ? 0.6 : 0.25, fresh ? 0.9 : 0.7);
          runs.label(i, WORDS[t], p, IDENTITY, 0.27, turn < 0.25 ? 0 : smooth(on * 2 - 1) * (fresh ? 1 : keep > 0.5 ? 0.6 : 0.85), 3.1, fresh);
        }
        runNames[r].set([{ text: at1 ? 'prompt' : r ? `${r + 1}` : 'run 1', color: theme.mute, weight: 500 }]);
        runNames[r].place(p.set(-(N * WIDE) / 2 - 0.4, ((N - 1) / 2 - r) * ROW, 0), on, camera, 'right');
      }
      runs.commit();
      if (here) work.set([{ text: `${passes}`, font: fonts.mono, color: ch.saved > 0.5 ? theme.z : theme.ink }]);
      work.place(p.set((N * WIDE) / 2, 4.1, 0), here ? smooth(ch.rows * 5) : 0, camera, 'right');
      workName.place(p.set((N * WIDE) / 2, 2.7, 0), here ? smooth(ch.rows * 5) : 0, camera, 'right');

      // --- Work as the text grows ---------------------------------------------------------------------
      const inCount = looking(COUNT_X) ? 1 : 0, per = smooth(ch.per), TOP = 7.6, worst = naivePasses(100);
      LENGTHS.forEach((n, i) => {
        const on = inCount * stagger(ch.chart, i, LENGTHS.length, 0.6), x = COUNT_X + (i - 4.5) * 2.5;
        const red = Math.max(0.05, (naivePasses(n) / worst) * TOP * (1 - per)), blue = Math.max(0.05, lerp((n / worst) * TOP, (n / 100) * 7, per));
        for (let kind = 0; kind < 2; kind++) {
          const at2 = i * 2 + kind, gone = kind === 0 && per > 0.98;
          if (on < 0.002 || gone) { chart.hide(at2); continue; }
          const h = (kind ? blue : red) * on, cx = x + (kind ? 0.5 : -0.5) * (1 - (kind ? per : 0));
          chart.put(at2, p.set(cx, h / 2, 0), IDENTITY, kind ? lerp(0.8, 1.6, per) : 0.8, h, 1, kind ? hue.k : hue.bad, 0, 0.9);
          const text = kind ? (per > 0.5 || i === LENGTHS.length - 1 ? `${n}` : '') : per > 0.02 ? '' : naivePasses(n).toLocaleString('en-US');
          chart.label(at2, text, a.set(cx + (kind ? 0.45 * (1 - per) : 0), h + valueLift(camera, 1) + 0.05, 0), camera.quaternion, 0, on, 1.6);
        }
        lengthNames[i].place(p.set(x, -0.8, 1), on, camera);
      });
      chart.commit();
      const told2 = inCount * smooth(ch.chart * 3), x0 = COUNT_X - 12.4;
      lengthAxis.place(p.set(COUNT_X, -1.9, 1), told2, camera);
      without.place(p.set(x0, 5.9, 0), told2 * (1 - smooth(per * 2)), camera, 'left');
      wanted.place(p.set(x0, 4.7, 0), told2 * (1 - smooth(per * 2)), camera, 'left');
      perName.place(p.set(x0, 5.9, 0), inCount * smooth(per * 2 - 1), camera, 'left');
      thousand.place(p.set(x0, -3.5, 0), inCount * smooth(ch.big), camera, 'left');

      // --- The mask -----------------------------------------------------------------------------------
      const inMask = looking(MASK_X) ? 1 : 0, grid = flat({ x: MASK_X, y: 0, z: 0 }, tokens.length, tokens.length, 1.3);
      const seenAt = (r: number, k: number) => inMask * (r < LAST && k < LAST ? stagger(ch.mask, r, LAST, 0.6) : smooth(ch.mask5));
      maskMat.update({ from: grid, shape: `${ch.mask5 < 0.5 ? LAST : tokens.length} × ${ch.mask5 < 0.5 ? LAST : tokens.length}`, cellShow: seenAt, unsigned: () => true, dim: (r, k) => (k > r ? 0.75 : 0), glow: (r) => Math.sin(Math.PI * clamp01(r === LAST ? ch.mask5 : ch.hl)) * (r === LAST ? 1 : 0.9) }, camera);
      maskRows.update((r, o) => { grid.at(r, 0, o); o.x -= 1.1; return o; }, inMask * smooth(ch.mask * 3), camera, 'right', (r) => (r < LAST ? 1 : smooth(ch.mask5)));

      // --- Keys and values ----------------------------------------------------------------------------
      const near = looking(KV_X) ? 1 : 0, ask = ch.ask * near, answer = ch.answer * near;
      // First only K and V, close together; then they move apart to make room for the weights.
      const apart = smooth(ask * 3), kx = lerp(-2.6, kvCenter.k, apart), vx = lerp(4.4, kvCenter.v, apart);
      const old = (r: number) => (r < LAST ? 0.3 * smooth(ch.add * 3 - 2) * (1 - apart) : 0);
      const shape = `${ch.add < 0.5 ? LAST : T} × ${DK}`;
      const seen = (r: number) => near * (r < LAST ? stagger(ch.kv, r, LAST, 0.6) : smooth(ch.add));
      kMat.update({ from: at(kx), shape, cellShow: (r) => seen(r), dim: (r) => old(r), glow: (r) => (r === LAST ? Math.sin(Math.PI * clamp01(ch.add)) : ch.add < 0.01 && looking(KV_X) ? Math.sin(Math.PI * clamp01(ch.hl)) : 0) }, camera);
      vMat.update({ from: at(vx), shape, cellShow: (r) => seen(r), dim: (r) => old(r), glow: (r) => (r === LAST ? Math.sin(Math.PI * clamp01(ch.add)) : 0) }, camera);
      names.update((r, o) => { at(kx).at(r, 0, o); o.x -= 1.05; return o; }, near * smooth(ch.kv * 3), camera, 'right', (r) => (r < LAST ? 1 : smooth(ch.add)));
      qMat.update({ from: single(kvCenter.q, DK), cellShow: () => smooth(ask * 4) }, camera);
      const weigh = (r: number) => smooth((ask - 0.45 - r * 0.07) * 6);
      wMat.update({ from: flat({ x: KV_X + kvCenter.w, y: 0, z: 0 }, T, 1, 1.25), cellShow: (r) => weigh(r), unsigned: () => true }, camera);
      zMat.update({ from: single(kvCenter.z, DK), cellShow: (_, k) => smooth((answer - 0.45 - k * 0.12) * 5) }, camera);
      for (let r = 0; r < T; r++) {
        const y = (2 - r) * 1.25, f = smooth((ask - 0.04 - r * 0.05) * 5), g = smooth((answer - r * 0.05) * 3);
        fans.line(r, a.set(KV_X + kvCenter.q + 2, 0, 0).clone(), b.set(KV_X + kvCenter.k - 5.3, y, 0).clone(), 0.05, hue.q, f, 0.35);
        fans.line(T + r, a.set(KV_X + kvCenter.v + 2, y, 0).clone(), b.set(KV_X + kvCenter.z - 2, 0, 0).clone(), 0.03 + 0.16 * row[r], hue.s, g, 0.2);
      }
      fans.commit();
      const asked = near * ch.oldq * (1 - smooth(ch.ask * 8));
      qOld.update({ from: flat({ x: KV_X - 10.4, y: 0.62, z: 0 }, LAST, DK, 1.25), cellShow: () => smooth(asked * 1.5), dim: () => 0.75 * smooth(ch.cross) }, camera);
      notKept.place(p.set(KV_X - 10.4, -3.4, 0), asked * smooth(ch.cross), camera);

      // --- Growing cache --------------------------------------------------------------------------------
      const inGrid = looking(GROW_X) ? 1 : 0, len = Math.max(0.05, ch.fill * LEN);
      for (let l = 0; l < L; l++) for (let h = 0; h < H; h++) for (let kv = 0; kv < 2; kv++) {
        const n = (l * H + h) * 2 + kv, s = inGrid * stagger(ch.grid, l, L, 0.6);
        if (s < 0.002) { store.hide(n); handles.hide(n); continue; }
        const y = (l - (L - 1) / 2) * 0.86, z = ((H - 1) / 2 - h) * 1.15 + (kv ? -0.24 : 0.24);
        const shown = Math.min(len, lerp(LEN, LEN / 4, smooth(ch.win))); // a window drops the oldest end
        store.put(n, p.set(GROW_X - LEN / 2 + len - shown / 2, y, z), IDENTITY, shown, 0.62 * s, 0.4 * s, kv ? hue.v : hue.k, 0, 0.6 + 0.3 * (l % 2));
        handles.put(n, p.set(GROW_X - LEN / 2 + len - shown - 0.08, y, z), IDENTITY, 0.12 * s, 0.1 * s, 0.2 * s, hue.x, 0, 1.1);
      }
      store.commit(); handles.commit();
      const post = inGrid * smooth(ch.grid * 2), RY = (L * 0.86) / 2 + 0.12, RZ = (H * 1.15) / 2 + 0.05;
      for (let e = 0; e < 8; e++) {
        if (post < 0.002) { rack.hide(e); continue; }
        const front = e & 1 ? 1 : -1, side = e & 2 ? 1 : -1; // four posts, then four rails along the shelves
        if (e < 4) rack.put(e, p.set(GROW_X + (side * (LEN + 0.3)) / 2, 0, front * RZ), IDENTITY, 0.16, RY * 2 * post, 0.16, hue.mute, 0.1, 0.8);
        else rack.put(e, p.set(GROW_X, side * RY, front * RZ), IDENTITY, (LEN + 0.3) * post, 0.16, 0.16, hue.mute, 0.1, 0.8);
      }
      rack.commit();
      const used = Math.round(Math.min(ch.fill * GPT2.tokens, lerp(GPT2.tokens, GPT2.tokens / 4, smooth(ch.win))));
      if (inGrid && ch.counted > 0.5) growNames[2].set([{ text: '18,432 numbers × 2 bytes', font: fonts.mono }, { text: `  × ${used.toLocaleString('en-US')} tokens`, color: theme.p, font: fonts.mono }, { text: `  = ${fmt(cacheBytes({ ...GPT2, tokens: used }) / MiB, 0)} MiB`, font: fonts.mono }]);
      else if (inGrid) growNames[2].set([{ text: `${ch.win > 0.5 ? 'last ' : ''}${used.toLocaleString('en-US')} tokens`, color: theme.p, font: fonts.mono }, { text: `   ${fmt(cacheBytes({ ...GPT2, tokens: used }) / MiB, 0)} MiB`, font: fonts.mono }]);
      growNames[0].place(p.set(GROW_X - LEN / 2 - 0.4, 0, -7.4), inGrid * smooth(ch.grid * 2 - 1), camera, 'right');
      growNames[1].place(p.set(GROW_X - LEN / 2 - 0.6, -6.3, 0), inGrid * smooth(ch.grid * 2 - 1), camera, 'right');
      growNames[2].place(p.set(GROW_X + 5, 7.9, 0), inGrid * smooth(ch.grid * 2 - 1), camera);

      // --- Memory -------------------------------------------------------------------------------------------
      const inMem = looking(MEM_X) ? 1 : 0;
      costs.forEach((k, n) => {
        const weights = n === 3, bytes = weights ? k.bytes : k.bytes * lerp(1, 0.5, smooth(ch.half));
        const on = inMem * smooth(ch.mem - n), x = MEM_X + (n - 1.5) * 5.4, h = Math.max(0.06, (bytes / GiB) * UP) * on;
        for (let kv = 0; kv < 2; kv++) {
          if (on < 0.002) { memory.hide(n * 2 + kv); continue; }
          memory.put(n * 2 + kv, p.set(x, weights ? h / 2 : h * (kv ? 0.75 : 0.25), 0), IDENTITY, weights && kv ? 0 : 2.5, weights ? h : h / 2, 2.5, weights ? hue.w : kv ? hue.v : hue.k, 0, 0.9);
          memory.label(n * 2 + kv, kv ? size(weights || ch.half < 0.02 || ch.half > 0.98 ? bytes : k.bytes) : '', a.set(x, h + valueLift(camera, 2.5) + 0.15, 0), camera.quaternion, 0, on, 3.1);
        }
        k.tags[0].place(p.set(x, -0.9, 1.3), on, camera);
        k.tags[1].place(p.set(x, -1.8, 1.3), on, camera);
      });
      memory.commit();
      tenUsers.place(p.set(MEM_X + 2.7, 9.6, 0), inMem * smooth(ch.users), camera);
      bits.place(p.set(MEM_X - 5.4, 6, 0), inMem * smooth(ch.half), camera);

      // --- Shared heads ----------------------------------------------------------------------------------------
      const inShare = looking(SHARE_X) ? 1 : 0, from = Math.min(1, Math.floor(ch.share)), f = smooth(ch.share - from), g0 = GROUPS[from], g1 = GROUPS[from + 1];
      for (let n = 0; n < HEADS; n++) {
        const on = inShare * stagger(ch.heads, n, HEADS, 0.7);
        if (on < 0.002) { asks.hide(n); kept.hide(n * 2); kept.hide(n * 2 + 1); ties.hide(n); continue; }
        const lead = (g: number) => (n % (HEADS / g) === 0 ? 1 : 0), x = lerp(groupX(n, g0), groupX(n, g1), f), s = on * lerp(lead(g0), lead(g1), f);
        asks.put(n, p.set(headX(n), 3.4, 0), IDENTITY, 0.68 * on, 1.3 * on, 0.68 * on, hue.q);
        for (let kv = 0; kv < 2; kv++) kept.put(n * 2 + kv, p.set(x, kv ? -3 : -1.6, 0), IDENTITY, 0.78 * s, 1.3 * s, 0.8 * s, kv ? hue.v : hue.k);
        ties.line(n, a.set(headX(n), 2.65, 0).clone(), b.set(x, -0.85, 0).clone(), 0.06, hue.mute, smooth(on * 2 - 1), 0.25);
      }
      asks.commit(); kept.commit(); ties.commit();
      const whole = Math.round(ch.share), still = 1 - smooth(Math.abs(ch.share - whole) * 5), g = GROUPS[whole];
      if (inShare) {
        shareNames[1].set([{ text: `${g} key and value ${g === 1 ? 'head' : 'heads'}`, color: theme.k }]);
        shareNames[2].set([{ text: size(cacheBytes({ ...LLAMA3_8B, kvHeads: g })), font: fonts.mono }]);
      }
      const told = inShare * smooth(ch.heads * 2 - 1);
      shareNames[0].place(p.set(headX(0) - 0.4, 4.9, 0), told, camera, 'left');
      shareNames[1].place(p.set(headX(0) - 0.4, -4.6, 0), told * still, camera, 'left');
      shareNames[2].place(p.set(headX(HEADS - 1) + 0.4, -5, 0), told * still, camera, 'right');
    };
  },
};
