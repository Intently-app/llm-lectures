/**
 * Lecture 10: three ways to make attention cheaper. Claims follow GQA (arXiv 2305.13245), DeepSeek-V2 for MLA
 * (arXiv 2405.04434) and DeepSeek-V3.2 for DSA (arXiv 2512.02556). Each scene stands at its own place.
 */
import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { theme, tokenHues } from '../../engine/theme.ts';
import { smooth, type Step } from '../../engine/timeline.ts';
import { folded, full, H, indexScores, keys, latent, LONG, MLA_IN_HEADS, perToken, QUERY, scoresFor, scoreViaKey, scoreViaLatent, SELECTED, sparse, TOY_FULL, TOY_LATENT, UP_K } from '../../math/efficient.ts';
import { tokens } from '../../math/toy.ts';
import { Cells, IDENTITY } from '../../objects/Cells.ts';
import { comb, drawer, pellet, staircase } from '../../parts/shapes.ts';
import { LLAMA3_8B } from '../../math/cache.ts';

const BILLS = 0, MEM = 120, IDEAS = 240, GQA = 360, TRADE = 480, NOTES = 600, SQUEEZE = 720, REBUILD = 840, FOLD = 960, POS = 1080, COUNT = 1200, SKIM = 1320, INDEX = 1440, PICK = 1560, SCALE = 1680, TABLE = 1800;

const view = (x: number, az: number) => ({ x, y: 0.3, z: 0, r: 40, az, el: 7 });
const move = (ch: string, to: number, at = 0, dur = 1.2, linear = false) => ({ ch, to, at, dur, ...(linear ? { ease: 'linear' as const } : {}) });
const step = (i: number, id: string, title: string, formula: string, x: number, moves: Step['moves'], notes: string): Step =>
  ({ id, title, ...(formula ? { formula } : {}), notes, shot: view(x, i % 2 ? -8 : 7), shotDur: 2.6, drift: i % 2 ? 6 : -6, moves });
const gib = (bytes: number) => (bytes >= 2 ** 30 ? `${bytes / 2 ** 30} GiB` : `${Math.round(bytes / 2 ** 20)} MiB`);
const cacheOf = (heads: number) => gib(perToken(heads, LLAMA3_8B.headDim) * LLAMA3_8B.layers * LLAMA3_8B.tokens * 2);
const count = (n: number) => Math.round(n).toLocaleString('en-US');

export const cheaperLesson: Lesson = {
  id: 'frontier',
  title: 'Cheaper attention',
  summary: 'GQA shares keys and values, MLA caches a small latent, DSA reads only the tokens that matter.',
  channels: {
    grow: 0, bill: 0, mem: 0, ideas: 0, heads: 0, groups: 0, nums: 0, curve: 0, book: 0, note: 0, down: 0, up: 0, fold: 0, whole: 0, pos: 0, sizes: 0,
    skim: 0, score: 0, pick: 0, out: 0, long: 0, rows: 0,
  },
  firstShot: view(BILLS, 0),
  steps: [
    step(1, 'bills', 'Two bills to pay', 'far.bills', BILLS, [move('grow', 6, 2, 10, true)],
      'Attention has been the hero of this series. It is also the expensive part. There are two bills. One is work: every token is compared with every earlier token, so the scores grow with the square of the length. The other is memory: the keys and values of every token are kept, so the cache grows with the length. Today, three ideas that lower these bills.'),
    step(2, 'work', 'The work bill', 'far.bills', BILLS, [move('bill', 1, 3, 3)],
      'Put numbers on the work. A text of 1,024 tokens needs about half a million scores, in every head of every layer. A text of 128 thousand tokens needs more than eight billion. The text grew 128 times, and the work grew about sixteen thousand times. Long documents and long chats live here.'),
    step(1, 'memory', 'The memory bill', 'far.cache', MEM, [move('mem', 3, 3, 9, true)],
      'Now the memory, from the last lecture. A token leaves one key and one value behind, for every layer and every key head. In Llama 3 8B, with a head of its own keys and values for all 32 query heads, 8,192 tokens would need 4 gigabytes. That is for one conversation.'),
    step(2, 'ideas', 'Three ideas', '', IDEAS, [move('ideas', 3, 3, 12, true)],
      'Here are the three ideas. Share: let several heads use the same keys and values. That is grouped-query attention, GQA. Compress: keep a short summary of each token and rebuild keys and values from it. That is multi-head latent attention, MLA. Skip: do not look at every earlier token, only at the few that matter. That is DeepSeek sparse attention, DSA. The first two save memory. The third saves work.'),
    step(1, 'gqa', 'Share: grouped-query attention', 'far.cache', GQA, [move('heads', 8, 2, 4, true), move('groups', 1, 11, 2.5), move('groups', 2, 21, 2.5)],
      'Start with eight heads. Each amber head asks its own question, and in ordinary multi-head attention each has its own drawers of keys and values. Now let four heads share one pair of drawers. Eight questions, but only two sets of answers to store. Take it all the way, one set for all, and you have multi-query attention, MQA. Grouped-query is the middle ground.'),
    step(2, 'gqanum', 'What sharing saves', 'far.cache', GQA + 40, [move('nums', 3, 3, 9, true)],
      'In numbers, for one token in one layer of Llama 3 8B, with heads of 128 numbers. One key and value per query head, for all 32: 8,192 numbers. Shared by groups of four, 8 pairs: 2,048 numbers. One pair for all: 256. For 8,192 tokens that is 4 gigabytes, 1 gigabyte, and 128 megabytes. The questions are still 32 in every case.'),
    step(1, 'gqatrade', 'What sharing costs', '', TRADE, [move('curve', 1, 3, 4)],
      'What do you give up? With one shared set, all heads must look for their answers among the same keys, and quality can drop. The GQA paper found that with groups, a model reaches quality close to full multi-head attention at nearly the speed of multi-query. Many open models use it.'),
    step(2, 'book', 'Compress: keep short notes', '', NOTES, [move('book', 1, 2, 2), move('note', 1, 11, 2)],
      'The second idea goes further. Think of a student who cannot keep every textbook on the desk. They write one short card for each chapter, and when a question comes, they rebuild what they need from the card. Multi-head latent attention, introduced with DeepSeek-V2, does this to every token: it keeps a short vector, called a latent, and not all the keys and values.'),
    step(1, 'squeeze', 'Squeeze each token into a latent', 'far.down', SQUEEZE, [move('down', 1, 3, 4)],
      'In a toy of our own: the token is a vector of four numbers. A learned matrix squeezes it into a latent of just two numbers, 1.3 and 1.1. This latent is what goes into the cache. In a real model the latent is several times longer than one head, but far shorter than all the keys and values it replaces.'),
    step(2, 'rebuild', 'Each head rebuilds its own key', 'far.up', REBUILD, [move('up', 4, 3, 10, true)],
      'When a head needs its key, it multiplies the latent by its own small matrix. Four heads, four matrices, four different keys, all from the same two numbers. Values are rebuilt the same way with other matrices. So the heads do not share one key, as in multi-query. They share the raw material, and each makes its own.'),
    step(1, 'fold', 'The keys are never built', 'far.fold', FOLD, [move('fold', 1, 4, 2), move('fold', 2, 14, 2)],
      'Here is the neat part. Take the second head and the query 1, 2. Build its key, then take the dot product: 1. Or first fold the head’s matrix into the query, which gives minus 0.5 and 1.5, and take the dot product with the latent directly: also 1. It is the same sum in a different order. So during generation the model never has to rebuild the keys at all.'),
    step(2, 'position', 'Position is kept apart', 'far.fold', POS, [move('whole', 1, 2, 2), move('pos', 1, 18, 2), move('pos', 2, 29, 2)],
      'One catch. Lecture three showed that RoPE turns each key by an angle that depends on its position. That turn sits between the query and the matrix, so the matrix can no longer be folded into the query once for all positions. So MLA splits each key in two: a part that comes from the latent and carries content, and a small separate part that is rotated and carries position. Only this small part is cached next to the latent.'),
    step(1, 'count', 'What compression saves', '', COUNT, [move('sizes', 1, 3, 3), move('sizes', 2, 14, 2)],
      'Count the cache per token. In our toy, four heads need 16 numbers, and MLA keeps 4: the latent and two for position. In the DeepSeek-V2 paper, the latent and the position part together are four and a half times one head, for each layer. That is as much as grouped-query attention with only two and a quarter groups, and the paper reports better quality than full multi-head attention.'),
    step(2, 'skim', 'Skip: read only what matters', '', SKIM, [move('skim', 1, 1, 6)],
      'The third idea is about work. When you look something up in a long report, you do not read every page with full care. You skim the index, mark a few pages, and read only those closely. DeepSeek sparse attention, in DeepSeek-V3.2, works like this: a small, cheap scorer skims every earlier token, and the real attention reads only the best ones.'),
    step(1, 'indexer', 'The indexer skims', 'far.index', INDEX, [move('score', 5, 3, 9, true)],
      'The scorer is called the lightning indexer. It has its own queries and keys; in our toy just two numbers each, numbers we chose by hand. For every earlier token it takes a dot product, drops it to zero if it is negative, and adds up over its heads; our toy has one. Robot scores 2.2, stopped 1.3, it 0.8, and the two function words almost nothing.'),
    step(2, 'topk', 'Attend to the best ones only', 'far.top', PICK, [move('pick', 1, 3, 2), move('out', 1, 9, 2)],
      'Keep the best two: robot and stopped. Full attention runs on those alone, so robot now takes 0.83 and stopped 0.17. Compare the output with full attention: it moves, the second number from 0.40 to 0.60. The word it itself had 0.14 and was left out. That is the trade: anything the indexer misses is gone, however much attention would have given it.'),
    step(1, 'atscale', 'At full length', 'far.work', SCALE, [move('long', 1, 3, 4)],
      'With two of five tokens, little is saved. At full length it is different. DeepSeek trained the indexer on texts of 128 thousand tokens and kept 2,048 of them. The newest token then needs 2,048 full scores and not 131,072, which is 64 times fewer. The indexer still looks at everything, but with fewer heads and low-precision numbers, so far less computation. Note that this saves work, not memory: every token’s cache is still kept.'),
    step(2, 'table', 'Side by side', '', TABLE, [move('rows', 5, 3, 16, true)],
      'Side by side. Multi-head attention keeps everything and reads everything. Multi-query keeps one set, and may lose quality. Grouped-query keeps a few sets, a good middle. Latent attention keeps a short latent and rebuilds. Sparse attention keeps the cache but reads only a few tokens. They answer different bills, so they can be combined: DeepSeek’s sparse attention runs on top of its latent attention.'),
    step(1, 'end', 'Which bill are you paying?', '', IDEAS, [move('ideas', 0, 0, 0.1), move('ideas', 3, 1, 5, true)],
      'So when you read about a new kind of attention, ask two questions. Which bill does it lower, memory or work? And what does it give up for that? Share, compress, skip: most methods are a version of one of these three. And underneath all of them is still the same operation we built by hand: ask, compare, share, mix. One last lecture shows the half of the transformer this series has not opened: the encoder.'),
  ],

  create({ root, camera }) {
    const p = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Color();
    const hue = Object.fromEntries((['x', 'w', 'q', 'k', 'v', 's', 'z', 'bad', 'mute'] as const).map((h) => [h, new THREE.Color(theme[h])])) as Record<'x' | 'w' | 'q' | 'k' | 'v' | 's' | 'z' | 'bad' | 'mute', THREE.Color>;
    const tag = (text: string, h: number, color: string = theme.ink) => new Tag(root, [{ text, color, weight: 500 }], h);
    const at = (t: Tag, x: number, y: number, on: number, anchor: 'center' | 'left' | 'right' = 'center', z = 0.5) => t.place(p.set(x, y, z), on, camera, anchor);
    const words = (n: number) => new Cells(root, n, { text: true, slot: 420 });
    const block = (cells: Cells, i: number, text: string, x: number, y: number, w: number, color: THREE.Color, on: number, dim = 0, dark = false) => {
      if (on < 0.002) { cells.hide(i); return; }
      cells.put(i, p.set(x, y, 0), IDENTITY, w * on, 1.25 * on, 0.5 * on, color, dim, 0.8);
      cells.label(i, text, p, IDENTITY, 0.27, smooth(on * 2 - 1), 3.1, dark);
    };
    const value = (cells: Cells, i: number, v: number, x: number, y: number, color: THREE.Color, on: number, max = 1, w = 2.4, h = 1.5, size = 2.5) => {
      if (on < 0.002) { cells.hide(i); return; }
      const m = Math.min(1, Math.abs(v) / max);
      cells.put(i, p.set(x, y, 0), IDENTITY, w * on, h * on, 0.8 * on, c.copy(color).multiplyScalar(0.3 + 0.7 * m), 0, 0.9);
      cells.label(i, fmt(v), p, IDENTITY, 0.42, smooth(on * 2 - 1), size, m > 0.55);
    };
    const solid = (cells: Cells, i: number, x: number, y: number, s: number, color: THREE.Color, on: number, dim = 0, sx = s, sz = s) => {
      if (on < 0.002) cells.hide(i); else cells.put(i, p.set(x, y, 0), IDENTITY, sx * on, s * on, sz * on, color, dim, 0.85);
    };
    const line = (cells: Cells, i: number, x0: number, y0: number, x1: number, y1: number, on: number, color = hue.mute) => {
      if (on < 0.002) cells.hide(i); else cells.line(i, a.set(x0, y0, -0.4), b.set(x0 + (x1 - x0) * on, y0 + (y1 - y0) * on, -0.4), 0.08, color, 1, 0.2);
    };

    // --- Bills ---
    const growBars = new Cells(root, 12, { plain: true }), sizes = [1, 2, 3, 4, 5, 6];
    const lenTags = sizes.map((s) => tag(`${s}×`, 0.75, theme.mute)), scoreName = tag('scores to compute: length²', 0.95, theme.s), cacheName = tag('cache to keep: length', 0.95, theme.k);
    const billTags = [1024, LONG].map((L) => tag(`${count(L)} tokens: ${count(scoresFor(L))} scores per head`, 0.95));
    const memStairs = new Cells(root, 6, { shape: drawer() }), memTags = ['1 token: 1 key + 1 value per layer and head', `${count(LLAMA3_8B.tokens)} tokens, 32 key heads`, `= ${cacheOf(32)}`].map((t, i) => tag(t, 1, i === 2 ? theme.bad : theme.ink));
    // --- The three ideas ---
    const ideaIcons = [new Cells(root, 6, { shape: drawer() }), new Cells(root, 1, { shape: pellet() }), new Cells(root, 1, { shape: comb() })];
    const ideaTags = [['share', 'GQA', 'saves memory'], ['compress', 'MLA', 'saves memory'], ['skip', 'DSA', 'saves work']].map((t) => [tag(t[0], 1.4), tag(t[1], 1.1, theme.z), tag(t[2], 0.85, theme.mute)]);
    // --- Grouped query ---
    const gHeads = new Cells(root, 8, { shape: staircase(5) }), gDrawers = new Cells(root, 16, { shape: drawer() }), gWires = new Cells(root, 8, { plain: true });
    const gNames = ['multi-head: 8 sets', 'grouped-query: 2 sets', 'multi-query: 1 set'].map((t) => tag(t, 1.1));
    const numTags = [32, 8, 1].map((n) => tag(`${n} key–value ${n > 1 ? 'pairs' : 'pair'}: ${count(perToken(n, LLAMA3_8B.headDim))} numbers per token and layer · ${cacheOf(n)}`, 1, n === 32 ? theme.bad : theme.ink));
    const numBars = new Cells(root, 3, { plain: true });
    const tradeBars = new Cells(root, 6, { plain: true }), tradeNames = ['multi-head', 'grouped-query', 'multi-query'].map((t) => tag(t, 0.95));
    const tradeKeys = [tag('quality', 1, theme.z), tag('speed', 1, theme.s), tag('a sketch of the reported ranking, not measured values', 0.75, theme.mute)];
    // --- Notes ---
    const pages = new Cells(root, 8, {}), card = new Cells(root, 1, { shape: pellet() }), bookName = tag('every key and value', 1), cardName = tag('one short latent', 1, theme.z);
    // --- MLA ---
    const hCells = new Cells(root, 4, { text: true }), dCells = new Cells(root, 8, { text: true }), cCells = new Cells(root, 2, { text: true });
    const downNames = [tag('token vector h (4)', 0.9), tag('learned matrix 4 → 2', 0.9, theme.w), tag('latent c (2)', 0.9, theme.z)];
    const lat = new Cells(root, 2, { text: true }), kCells = new Cells(root, 8, { text: true }), ups = new Cells(root, 16, { text: true }), upWires = new Cells(root, 4, { plain: true });
    const headNames = UP_K.map((_, i) => tag(`head ${i + 1}: its key`, 0.85, theme.k)), latName = tag('one latent', 0.9, theme.z);
    const foldCells = new Cells(root, 12, { text: true });
    const foldNames = [tag('build the key, then compare', 1, theme.k), tag('or fold the matrix into the query', 1, theme.q), tag(`query · key = ${fmt(scoreViaKey)}`, 1), tag(`folded query · latent = ${fmt(scoreViaLatent)}`, 1)];
    const posCells = new Cells(root, 5, { shape: drawer() }), wholeName = tag('one key, turned by its position', 1, theme.k), posNames = [tag('content part: comes from the latent', 1, theme.z), tag('position part: rotated by RoPE', 1, theme.p), tag('cached per token: latent + small position key', 1.05)];
    const sizeCells = new Cells(root, TOY_FULL + TOY_LATENT, { plain: true });
    const sizeNames = [tag(`4 heads: ${TOY_FULL} numbers`, 1), tag(`MLA: ${TOY_LATENT} numbers`, 1, theme.z), tag(`paper, per layer: ${MLA_IN_HEADS} × one head  =  grouped-query with ${MLA_IN_HEADS / 2} groups`, 0.95, theme.mute)];
    // --- DSA ---
    const report = new Cells(root, 24, {}), marker = new Cells(root, 1, { shape: comb() }), skimName = tag('skim all, read a few', 1.05);
    const inWords = words(5), idx = new Cells(root, 5, { text: true }), comber = new Cells(root, 1, { shape: comb() }), idxName = tag('indexer score', 0.95, theme.s);
    const pWords = words(5), shareA = new Cells(root, 5, { text: true }), shareB = new Cells(root, 5, { text: true }), outA = new Cells(root, 3, { text: true }), outB = new Cells(root, 3, { text: true });
    const two = sparse(2), pNames = [tag('full attention', 0.95, theme.mute), tag('best 2 only', 0.95, theme.z), tag('output, full', 0.9, theme.mute), tag('output, sparse', 0.9, theme.z)];
    const longBars = new Cells(root, 2, { plain: true }), longNames = [tag(`full: ${count(LONG)} scores for the newest token`, 1, theme.bad), tag(`sparse: ${count(SELECTED)}`, 1, theme.z), tag(`${LONG / SELECTED}× fewer`, 1.5, theme.z)];
    // --- The table ---
    const ROWS = [['', 'cache', 'work', 'gives up'], ['multi-head', 'all heads', 'all tokens', 'nothing'], ['multi-query', 'one pair', 'all tokens', 'some quality'], ['grouped-query', 'a few pairs', 'all tokens', 'a little'], ['latent (MLA)', 'a short latent', 'all tokens', 'extra matrices'], ['sparse (DSA)', 'unchanged', 'top k tokens', 'what it misses']];
    const table = ROWS.map((r, i) => r.map((t, j) => tag(t || ' ', 1, i === 0 ? theme.mute : j === 3 ? theme.bad : j === 0 ? theme.ink : theme.z)));

    return (ch) => {
      const near = (x: number) => (Math.abs(ch['cam.x'] - x) < 30 ? 1 : 0);
      // --- Bills ---
      const bl = near(BILLS);
      sizes.forEach((s, i) => {
        const on = bl * smooth(ch.grow - i), x = BILLS - 12 + i * 4.6, h1 = s * s * 0.24, h2 = s * 0.55;
        solid(growBars, i * 2, x - 0.8, -4.4 + h1 / 2, h1, hue.s, on, 0, 1.4, 1.4);
        solid(growBars, i * 2 + 1, x + 0.8, -4.4 + h2 / 2, h2, hue.k, on, 0, 1.4, 1.4);
        at(lenTags[i], x, -5.1, on);
      });
      growBars.commit();
      at(scoreName, BILLS - 9, 5.4, bl * smooth(ch.grow) * (1 - smooth(ch.bill)));
      at(cacheName, BILLS - 9, 4, bl * smooth(ch.grow) * (1 - smooth(ch.bill)));
      billTags.forEach((t, i) => at(t, BILLS - 5, 5.6 - i * 1.8, bl * smooth(ch.bill * 2 - i)));
      const mm = near(MEM);
      [1, 2.2, 3.4].forEach((s, i) => [hue.k, hue.v].forEach((col, h) => solid(memStairs, i * 2 + h, MEM - 9 + i * 9, -0.6 + (h ? -0.55 : 0.55) * s, s, col, mm * smooth(ch.mem - i))));
      memStairs.commit();
      [[MEM - 4, -5], [MEM + 4, 4.4], [MEM + 9, -5]].forEach(([x, y], i) => at(memTags[i], x, y, mm * smooth(ch.mem - i)));

      // --- Three ideas ---
      const id = near(IDEAS), ix = (i: number) => IDEAS + (i - 1) * 12;
      for (let k = 0; k < 6; k++) solid(ideaIcons[0], k, ix(0) + (k % 3 - 1) * 2, 1.4 - Math.floor(k / 3) * 2, 1.7, k < 3 ? hue.k : hue.v, id * smooth(ch.ideas));
      solid(ideaIcons[1], 0, ix(1), 0.4, 4, hue.w, id * smooth(ch.ideas - 1));
      solid(ideaIcons[2], 0, ix(2), 0.4, 4.2, hue.s, id * smooth(ch.ideas - 2), 0, 4.2, 1);
      ideaTags.forEach((t, i) => t.forEach((g, j) => at(g, ix(i), [4.6, -3.4, -4.9][j], id * smooth(ch.ideas - i))));
      ideaIcons.forEach((m) => m.commit());

      // --- Grouped query ---
      const g = near(GQA), hx = (h: number) => GQA - 12.6 + h * 3.6, step1 = smooth(ch.groups), step2 = smooth(ch.groups - 1);
      for (let h = 0; h < 8; h++) {
        const on = g * smooth(ch.heads - h);
        solid(gHeads, h, hx(h), 2.6, 2.4, hue.q, on, 0, 2.4, 0.8);
        // Each head's drawers slide to the group's shared pair.
        const own = hx(h), four = GQA - 6.3 + Math.floor(h / 4) * 12.6 - 0, x = own + (four - own) * step1, x1 = x + (GQA - x) * step2;
        const lone = (h % 4 === 0 ? 1 : 1 - step1) * (h === 0 || h === 4 ? (h === 4 ? 1 - step2 : 1) : 1 - step2);
        solid(gDrawers, h * 2, x1, -2.6, 2, hue.k, on * lone);
        solid(gDrawers, h * 2 + 1, x1, -4.7, 2, hue.v, on * lone);
        line(gWires, h, own, 1.2, x1, -1.5, on);
      }
      gHeads.commit(); gDrawers.commit(); gWires.commit();
      gNames.forEach((t, i) => at(t, GQA, 5.6, g * smooth(ch.heads - 4) * [1 - step1, step1 * (1 - step2), step2][i]));
      const nm = near(GQA + 40);
      [32, 8, 1].forEach((n, i) => {
        const on = nm * smooth(ch.nums - i), y = 3 - i * 3.6, w = (n / 32) * 24;
        solid(numBars, i, GQA + 40 - 12 + w / 2, y - 1.2, 1, i ? hue.z : hue.bad, on, 0, Math.max(0.4, w), 1);
        at(numTags[i], GQA + 40 - 12, y, on, 'left');
      });
      numBars.commit();
      const tr = near(TRADE);
      // Heights only order the three as the paper describes them; the tag says so.
      [[1, 0.35], [0.98, 0.9], [0.9, 1]].forEach(([q, s], i) => {
        const on = tr * smooth(ch.curve * 3 - i), x = TRADE + (i - 1) * 9;
        solid(tradeBars, i * 2, x - 1.2, -3 + q * 3.5, q * 7, hue.z, on, 0, 1.8, 1.8);
        solid(tradeBars, i * 2 + 1, x + 1.2, -3 + s * 3.5, s * 7, hue.s, on, 0, 1.8, 1.8);
        at(tradeNames[i], x, -4, on);
      });
      tradeBars.commit();
      at(tradeKeys[0], TRADE - 13, 5.4, tr * smooth(ch.curve), 'left'); at(tradeKeys[1], TRADE - 8.5, 5.4, tr * smooth(ch.curve), 'left');
      at(tradeKeys[2], TRADE, -5.6, tr * smooth(ch.curve));

      // --- Notes ---
      const nt = near(NOTES), made = smooth(ch.note);
      for (let i = 0; i < 8; i++) solid(pages, i, NOTES - 11 + (i % 4) * 2.6, 2 - Math.floor(i / 4) * 3.4, 3, i < 4 ? hue.k : hue.v, nt * smooth(ch.book * 1.6 - i * 0.08), made * 0.55, 2.2, 0.4);
      pages.commit();
      solid(card, 0, NOTES + 8, 0.3, 3.4, hue.w, nt * made); card.commit();
      at(bookName, NOTES - 7, -4.6, nt * smooth(ch.book)); at(cardName, NOTES + 8, -4.6, nt * made);

      // --- Down ---
      const sq = near(SQUEEZE), dn = smooth(ch.down * 2 - 1);
      H[0].forEach((v, i) => value(hCells, i, v, SQUEEZE - 11, 3 - i * 2, hue.x, sq * smooth(ch.down * 4), 2));
      [[0.8, 0.1], [0.2, 0.6], [-0.4, 0.2], [0.1, 0.4]].forEach((r, i) => r.forEach((v, j) => value(dCells, i * 2 + j, v, SQUEEZE - 2 + j * 2.7, 3 - i * 2, hue.w, sq * smooth(ch.down * 4 - 0.5), 1)));
      latent.forEach((v, j) => value(cCells, j, v, SQUEEZE + 8 + j * 2.7, 0, hue.z, sq * dn, 1.3));
      at(downNames[0], SQUEEZE - 11, 5.2, sq * smooth(ch.down * 4)); at(downNames[1], SQUEEZE - 0.6, 5.2, sq * smooth(ch.down * 4 - 0.5)); at(downNames[2], SQUEEZE + 9.4, 2, sq * dn);
      hCells.commit(); dCells.commit(); cCells.commit();

      // --- Up ---
      const rb = near(REBUILD);
      latent.forEach((v, j) => value(lat, j, v, REBUILD - 11 + j * 2.7, 0, hue.z, rb, 1.3));
      at(latName, REBUILD - 9.6, 2, rb);
      keys.forEach((k, i) => {
        const y = 4.2 - i * 2.8, on = rb * smooth(ch.up - i);
        UP_K[i].forEach((row, r) => row.forEach((v, j) => value(ups, i * 4 + r * 2 + j, v, REBUILD - 1.5 + j * 1.75, y + 0.6 - r * 1.2, hue.w, on, 1, 1.6, 1.1, 1.9)));
        line(upWires, i, REBUILD - 6.6, 0, REBUILD - 2.5, y, on);
        k.forEach((v, j) => value(kCells, i * 2 + j, v, REBUILD + 4 + j * 2.7, y, hue.k, on, 1.75));
        at(headNames[i], REBUILD + 9, y, on, 'left');
      });
      lat.commit(); ups.commit(); upWires.commit(); kCells.commit();

      // --- Fold ---
      const fd = near(FOLD), one = smooth(ch.fold), other = smooth(ch.fold - 1);
      keys[1].forEach((v, j) => value(foldCells, j, v, FOLD - 4 + j * 2.7, 2.2, hue.k, fd * one, 1.75));
      latent.forEach((v, j) => value(foldCells, 2 + j, v, FOLD - 4 + j * 2.7, -3.4, hue.z, fd * other, 1.3));
      folded.forEach((v, j) => value(foldCells, 4 + j, v, FOLD - 11 + j * 2.7, -3.4, hue.q, fd * other, 1.5));
      QUERY.forEach((v, j) => value(foldCells, 6 + j, v, FOLD - 11 + j * 2.7, 2.2, hue.q, fd * one, 2));
      for (let i = 8; i < 12; i++) foldCells.hide(i);
      foldCells.commit();
      at(foldNames[0], FOLD - 6, 4.4, fd * one); at(foldNames[1], FOLD - 6, -1.2, fd * other); 
      at(foldNames[2], FOLD + 3, 2.2, fd * one, 'left'); at(foldNames[3], FOLD + 3, -3.4, fd * other, 'left');

      // --- Position ---
      const ps = near(POS), split = smooth(ch.pos), kept = smooth(ch.pos - 1);
      solid(posCells, 0, POS - 8, 0.6, 3.6, hue.z, ps * split, 0, 6); solid(posCells, 1, POS + 0.5, 0.6, 3.6, c.set(theme.p), ps * split, 0, 2.2);
      solid(posCells, 2, POS + 9, 0.6, 2.2, hue.z, ps * kept); solid(posCells, 3, POS + 11.6, 0.6, 2.2, c.set(theme.p), ps * kept, 0, 1);
      // First the key in one piece, the thing RoPE turns.
      const uncut = ps * smooth(ch.whole) * (1 - smooth(ch.pos * 2));
      solid(posCells, 4, POS - 1, 0.6, 3.6, hue.k, uncut, 0, 9);
      at(wholeName, POS - 1, 4, uncut);
      posCells.commit();
      at(posNames[0], POS - 8, 4, ps * split); at(posNames[1], POS + 2, -2.6, ps * split); at(posNames[2], POS + 1, -5.4, ps * kept);

      // --- Sizes ---
      const sz = near(COUNT), a1 = smooth(ch.sizes), a2 = smooth(ch.sizes - 1);
      for (let i = 0; i < TOY_FULL; i++) solid(sizeCells, i, COUNT - 11 + (i % 8) * 1.7, 3.2 - Math.floor(i / 8) * 1.7, 1.4, i % 4 < 2 ? hue.k : hue.v, sz * smooth(ch.sizes * 2 - i / TOY_FULL));
      for (let i = 0; i < TOY_LATENT; i++) solid(sizeCells, TOY_FULL + i, COUNT + 5.4 + i * 1.7, 2.4, 1.4, i < latent.length ? hue.z : c.set(theme.p), sz * a1);
      sizeCells.commit();
      at(sizeNames[0], COUNT - 5, -0.6, sz * a1); at(sizeNames[1], COUNT + 7.7, -0.6, sz * a1); at(sizeNames[2], COUNT, -4.4, sz * a2);

      // --- DSA ---
      const sk = near(SKIM), read = smooth(ch.skim * 2 - 1);
      for (let i = 0; i < 24; i++) {
        const hit = i === 3 || i === 10 || i === 19;
        solid(report, i, SKIM - 10.5 + (i % 8) * 3, 3 - Math.floor(i / 8) * 3.2 + (hit ? read * 0.7 : 0), 2.6, hit && read > 0.5 ? hue.s : hue.x, sk * smooth(ch.skim * 3 - i / 16), hit ? 0 : read * 0.6, 2, 0.3);
      }
      report.commit();
      solid(marker, 0, SKIM - 11 + smooth(ch.skim) * 22, 5.4, 2, hue.s, sk * smooth(ch.skim * 4), 0, 2, 1); marker.commit();
      at(skimName, SKIM, -5.6, sk * read);
      const ind = near(INDEX), wx = (j: number) => INDEX - 7 + j * 4.2;
      for (let j = 0; j < 5; j++) {
        block(inWords, j, tokens[j], wx(j), -3.6, 3.6, c.set(tokenHues[j]), ind, 0, j === 0 || j === 4);
        value(idx, j, indexScores[j], wx(j), -1.2, hue.s, ind * smooth(ch.score - j), 2.2);
      }
      inWords.commit(); idx.commit();
      solid(comber, 0, wx(Math.min(4, Math.max(0, ch.score - 0.5))), 1.8, 2.6, hue.s, ind, 0, 2.6, 1); comber.commit();
      at(idxName, wx(0) - 2.6, -1.2, ind * smooth(ch.score), 'right');
      const pk = near(PICK), px = (j: number) => PICK - 6 + j * 4, chose = smooth(ch.pick), shown = smooth(ch.out);
      for (let j = 0; j < 5; j++) {
        const kept2 = two.chosen.includes(j);
        block(pWords, j, tokens[j], px(j), 4.6, 3.4, c.set(tokenHues[j]), pk, kept2 ? 0 : chose * 0.75, j === 0 || j === 4);
        value(shareA, j, full.shares[j], px(j), 2.4, hue.s, pk, 0.66);
        value(shareB, j, two.shares[j], px(j), 0.2, hue.z, pk * chose, 0.83);
      }
      full.out.forEach((v, k) => value(outA, k, v, px(k), -2.6, hue.s, pk * shown, 1.5));
      two.out.forEach((v, k) => value(outB, k, v, px(k), -4.8, hue.z, pk * shown, 1.5));
      [2.4, 0.2, -2.6, -4.8].forEach((y, i) => at(pNames[i], px(0) - 2.2, y, pk * [1, chose, shown, shown][i], 'right'));
      pWords.commit(); shareA.commit(); shareB.commit(); outA.commit(); outB.commit();
      const lg = near(SCALE);
      solid(longBars, 0, SCALE - 1, 1.6, 1.6, hue.bad, lg * smooth(ch.long * 3), 0, 24, 1);
      solid(longBars, 1, SCALE - 13 + 12 * (SELECTED / LONG) * 2, -2.6, 1.6, hue.z, lg * smooth(ch.long * 2 - 0.7), 0, 24 * (SELECTED / LONG), 1);
      longBars.commit();
      at(longNames[0], SCALE - 13, 3.6, lg * smooth(ch.long * 3), 'left'); at(longNames[1], SCALE - 13, -0.6, lg * smooth(ch.long * 2 - 0.7), 'left'); at(longNames[2], SCALE + 4, -2.6, lg * smooth(ch.long * 3 - 2), 'left');

      // --- Table ---
      const tb = near(TABLE);
      table.forEach((row, i) => row.forEach((t, j) => at(t, TABLE + [-13, -4.5, 3, 10][j], 5 - i * 2, tb * (i ? smooth(ch.rows - (i - 1)) : smooth(ch.rows * 3)), 'left')));
    };
  },
};
