import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { drawer } from '../../parts/shapes.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { fonts, theme } from '../../engine/theme.ts';
import { clamp01, lerp, smooth, stagger } from '../../engine/timeline.ts';
import { cacheBytes, GPT2, LLAMA3_8B } from '../../math/cache.ts';
import { attend, K, Q, tokens, V } from '../../math/toy.ts';
import { Cells, IDENTITY, valueLift } from '../../objects/Cells.ts';
import { Mat, TokenLabels } from '../../objects/Mat.ts';
import { flat } from '../../objects/poses.ts';

// Each part of the lecture has its own place in the scene.
const KV_X = 90, GROW_X = 180, MEM_X = 270, SHARE_X = 350;
const WORDS = ['The', 'small', 'robot', 'climbed', 'the', 'old', 'tower', '.', 'The', 'small'];
const N = WORDS.length, WIDE = 2.35, ROW = 1.18;
const LAST = tokens.length - 1;
const GiB = 2 ** 30, MiB = 2 ** 20;
const HEADS = 32, GROUPS = [32, 8, 1];

export const cacheLesson: Lesson = {
  id: 'cache',
  title: 'Why generation is fast: the KV cache',
  summary: 'What is computed twice, why old keys and values can be kept, what that saves, and what it costs.',
  channels: { rows: 0, saved: 0, kv: 0, add: 0, ask: 0, answer: 0, grid: 0, fill: 0, mem: 0, heads: 0, share: 0 },
  firstShot: { x: -1.2, y: 0, z: 0, r: 41, az: -10, el: 8 },
  steps: [
    {
      id: 'naive', title: 'One word at a time, from the start', formula: 'kv.naive',
      notes: 'To write a word, the model reads the whole text. Then it adds the word and reads everything again. Each row here is one run of the model; the green token is new, the red ones were already computed in the row above. Ten tokens cost 55 token passes. A thousand cost half a million.',
      moves: [{ ch: 'rows', to: 1, at: 0.4, dur: 6, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'same', title: 'Old keys and values never change', formula: 'kv.same',
      notes: 'The small example from the attention lecture. K and V for the first four tokens. Now add the fifth token, "it". One new row appears, and the four rows above are exactly the same. The causal mask is the reason: a token never sees what comes later, so nothing later can change its vectors.',
      shot: { x: KV_X - 1.2, y: 0.5, z: 0, r: 31, az: -13, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'kv', to: 1, at: 1.4, dur: 2.2, ease: 'linear' }, { ch: 'add', to: 1, at: 5, dur: 1.6 }],
      hold: 2,
    },
    {
      id: 'step', title: 'So keep them, and ask one question', formula: 'kv.step',
      notes: 'This is the KV cache. For the new token we need one query. It is compared with all stored keys, softmax gives five weights, and the weights mix the stored values. One row of work and not five. These are the same numbers as the last row in the attention lecture: 0.66 on "robot".',
      shot: { x: KV_X - 1.2, y: -0.3, z: 0, r: 39, az: -11, el: 7 },
      moves: [{ ch: 'ask', to: 1, at: 0.8, dur: 3.4, ease: 'linear' }, { ch: 'answer', to: 1, at: 4.6, dur: 2.2, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'saved', title: 'Only the new token runs', formula: 'kv.saved',
      notes: 'The same ten runs, now with a cache. The blue tokens are only looked up. 55 token passes become 10. The result is the same: in GPT-2 the scores with and without a cache differ by at most about 0.0001, which is rounding. The new token still looks at every stored key, so very long texts do get slower. The prompt is read in one go, which is why the first word takes longest.',
      shot: { x: -1.2, y: 0, z: 0, r: 41, az: -10, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'saved', to: 1, at: 2.2, dur: 3, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'grow', title: 'The cache grows with every token', formula: 'kv.size',
      notes: 'This is the rack from the start, in full. On the map a drawer was one token; now we look at all layers and heads at once, so a drawer belongs to one head and gets longer with every token. There is one shelf for each layer, and on it one blue drawer of keys and one pink drawer of values for each head. For GPT-2 small that is 12 layers, 12 heads and 64 numbers each, so every token adds 18,432 numbers. At the full 1,024 tokens it is 36 MiB in 16-bit numbers. Small. But look at larger models.',
      shot: { x: GROW_X - 1.5, y: -0.4, z: 0, r: 56, az: -38, el: 16 }, shotDur: 2.8,
      moves: [{ ch: 'grid', to: 1, at: 1.4, dur: 1.2 }, { ch: 'fill', to: 1, at: 2.8, dur: 5, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'memory', title: 'The price is memory', formula: 'kv.size',
      notes: 'Llama 3 with 8 billion parameters needs 1 GiB for a full context of 8,192 tokens. Version 3.1 allows 131,072 tokens: 16 GiB, for one conversation. That is more than the weights of the model themselves, 15 GiB. When you serve many users, this memory is often the real limit.',
      shot: { x: MEM_X - 1.8, y: 2.6, z: 0, r: 40, az: -13, el: 9 }, shotDur: 2.8,
      moves: [{ ch: 'mem', to: 1, at: 1.6, dur: 3.2, ease: 'linear' }],
      hold: 2.5,
    },
    {
      id: 'share', title: 'Let heads share keys and values', formula: 'kv.size',
      notes: 'Llama 3 has 32 query heads, in amber. With a key and value head for each, its cache would need 4 GiB. Groups of four share one, so 8 are enough: 1 GiB. This is grouped-query attention. All heads sharing one is multi-query attention: smaller still, but it can cost quality. That was the last piece: you have now seen the whole path from text to the next word.',
      shot: { x: SHARE_X - 0.6, y: 0.4, z: 0, r: 40, az: -10, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'heads', to: 1, at: 1.4, dur: 2, ease: 'linear' }, { ch: 'share', to: 1, at: 4.6, dur: 2 }, { ch: 'share', to: 2, at: 9, dur: 2 }, { ch: 'share', to: 1, at: 13, dur: 1.6 }],
      hold: 3,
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

    // --- Growing cache ------------------------------------------------------------------------------------------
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
        const on = here ? smooth((ch.rows * N * 1.02 - r) * 1.4) : 0, keep = stagger(ch.saved, r, N, 0.7);
        if (on > 0.5) passes += lerp(r + 1, 1, keep > 0.5 ? 1 : 0);
        for (let t = 0; t <= r; t++, i++) {
          if (on < 0.002) { runs.hide(i); continue; }
          const fresh = t === r, turn = fresh ? 1 : Math.abs(Math.cos(Math.PI * keep));
          p.set((t - (N - 1) / 2) * WIDE, ((N - 1) / 2 - r) * ROW, 0);
          c.copy(fresh ? hue.z : keep > 0.5 ? hue.k : hue.bad);
          runs.put(i, p, IDENTITY, (WIDE - 0.12) * on, (ROW - 0.14) * on * turn, 0.5 * on, c, fresh ? 0 : keep > 0.5 ? 0.6 : 0.25, fresh ? 0.9 : 0.7);
          runs.label(i, WORDS[t], p, IDENTITY, 0.27, turn < 0.25 ? 0 : smooth(on * 2 - 1) * (fresh ? 1 : keep > 0.5 ? 0.6 : 0.85), 3.1, fresh);
        }
        runNames[r].place(p.set(-(N * WIDE) / 2 - 0.4, ((N - 1) / 2 - r) * ROW, 0), on, camera, 'right');
      }
      runs.commit();
      if (here) work.set([{ text: `${passes}`, font: fonts.mono, color: ch.saved > 0.5 ? theme.z : theme.ink }]);
      work.place(p.set((N * WIDE) / 2, 4.1, 0), here ? smooth(ch.rows * 5) : 0, camera, 'right');
      workName.place(p.set((N * WIDE) / 2, 2.7, 0), here ? smooth(ch.rows * 5) : 0, camera, 'right');

      // --- Keys and values ----------------------------------------------------------------------------
      const near = looking(KV_X) ? 1 : 0, ask = ch.ask * near, answer = ch.answer * near;
      // First only K and V, close together; then they move apart to make room for the weights.
      const apart = smooth(ask * 3), kx = lerp(-2.6, kvCenter.k, apart), vx = lerp(4.4, kvCenter.v, apart);
      const old = (r: number) => (r < LAST ? 0.3 * smooth(ch.add * 3 - 2) * (1 - apart) : 0);
      const shape = `${ch.add < 0.5 ? LAST : T} × ${DK}`;
      const seen = (r: number) => near * (r < LAST ? stagger(ch.kv, r, LAST, 0.6) : smooth(ch.add));
      kMat.update({ from: at(kx), shape, cellShow: (r) => seen(r), dim: (r) => old(r), glow: (r) => (r === LAST ? Math.sin(Math.PI * clamp01(ch.add)) : 0) }, camera);
      vMat.update({ from: at(vx), shape, cellShow: (r) => seen(r), dim: (r) => old(r), glow: (r) => (r === LAST ? Math.sin(Math.PI * clamp01(ch.add)) : 0) }, camera);
      names.update((r, o) => { at(kx).at(r, 0, o); o.x -= 1.05; return o; }, near * smooth(ch.kv * 3), camera, 'right', (r) => (r < LAST ? 1 : smooth(ch.add)));
      qMat.update({ from: single(kvCenter.q, DK), cellShow: () => smooth(ask * 4) }, camera);
      const weigh = (r: number) => smooth((ask - 0.45 - r * 0.07) * 6);
      wMat.update({ from: flat({ x: KV_X + kvCenter.w, y: 0, z: 0 }, T, 1, 1.25), cellShow: (r) => weigh(r), unsigned: () => true }, camera);
      zMat.update({ from: single(kvCenter.z, DK), cellShow: (_, k) => smooth((answer - 0.45 - k * 0.12) * 5) }, camera);
      for (let r = 0; r < T; r++) {
        const y = (2 - r) * 1.25, f = smooth((ask - 0.2 - r * 0.07) * 5), g = smooth((answer - r * 0.05) * 3);
        fans.line(r, a.set(KV_X + kvCenter.q + 2, 0, 0).clone(), b.set(KV_X + kvCenter.k - 5.3, y, 0).clone(), 0.05, hue.q, f, 0.35);
        fans.line(T + r, a.set(KV_X + kvCenter.v + 2, y, 0).clone(), b.set(KV_X + kvCenter.z - 2, 0, 0).clone(), 0.03 + 0.16 * row[r], hue.s, g, 0.2);
      }
      fans.commit();

      // --- Growing cache --------------------------------------------------------------------------------
      const inGrid = looking(GROW_X) ? 1 : 0, len = Math.max(0.05, ch.fill * LEN);
      for (let l = 0; l < L; l++) for (let h = 0; h < H; h++) for (let kv = 0; kv < 2; kv++) {
        const n = (l * H + h) * 2 + kv, s = inGrid * stagger(ch.grid, l, L, 0.6);
        if (s < 0.002) { store.hide(n); handles.hide(n); continue; }
        const y = (l - (L - 1) / 2) * 0.86, z = ((H - 1) / 2 - h) * 1.15 + (kv ? -0.24 : 0.24);
        store.put(n, p.set(GROW_X - LEN / 2 + len / 2, y, z), IDENTITY, len, 0.62 * s, 0.4 * s, kv ? hue.v : hue.k, 0, 0.6 + 0.3 * (l % 2));
        handles.put(n, p.set(GROW_X - LEN / 2 - 0.08, y, z), IDENTITY, 0.12 * s, 0.1 * s, 0.2 * s, hue.x, 0, 1.1);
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
      const used = Math.round(ch.fill * GPT2.tokens);
      if (inGrid) growNames[2].set([{ text: `${used.toLocaleString('en-US')} tokens`, color: theme.p, font: fonts.mono }, { text: `   ${fmt(cacheBytes({ ...GPT2, tokens: used }) / MiB, 0)} MiB`, font: fonts.mono }]);
      growNames[0].place(p.set(GROW_X - LEN / 2 - 0.4, 0, -7.4), inGrid * smooth(ch.grid * 2 - 1), camera, 'right');
      growNames[1].place(p.set(GROW_X - LEN / 2 - 0.6, -6.3, 0), inGrid * smooth(ch.grid * 2 - 1), camera, 'right');
      growNames[2].place(p.set(GROW_X + 5, 7.9, 0), inGrid * smooth(ch.grid * 2 - 1), camera);

      // --- Memory -------------------------------------------------------------------------------------------
      const inMem = looking(MEM_X) ? 1 : 0;
      costs.forEach((k, n) => {
        const on = inMem * stagger(ch.mem, n, costs.length), x = MEM_X + (n - 1.5) * 5.4, h = Math.max(0.06, (k.bytes / GiB) * UP) * on, weights = n === 3;
        for (let kv = 0; kv < 2; kv++) {
          if (on < 0.002) { memory.hide(n * 2 + kv); continue; }
          memory.put(n * 2 + kv, p.set(x, weights ? h / 2 : h * (kv ? 0.75 : 0.25), 0), IDENTITY, weights && kv ? 0 : 2.5, weights ? h : h / 2, 2.5, weights ? hue.w : kv ? hue.v : hue.k, 0, 0.9);
          memory.label(n * 2 + kv, kv ? size(k.bytes) : '', a.set(x, h + valueLift(camera, 2.5) + 0.15, 0), camera.quaternion, 0, on, 3.1);
        }
        k.tags[0].place(p.set(x, -0.9, 1.3), on, camera);
        k.tags[1].place(p.set(x, -1.8, 1.3), on, camera);
      });
      memory.commit();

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
