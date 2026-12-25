import { carried, held, lookBack, lstm, NEWS, recurrent, STORY } from '../src/math/recurrent.ts';
import { following, layersFor, reach } from '../src/math/ngram.ts';
import { readFileSync } from 'node:fs';
import { Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { Timeline } from '../src/engine/timeline.ts';
import { formulas } from '../src/lessons/formulas.ts';
import { gelu, softmax } from '../src/math/linalg.ts';
import { choose } from '../src/math/sampling.ts';
import { lessons } from '../src/lessons/index.ts';
import { corpus, merge, train } from '../src/math/bpe.ts';
import { attend, K, Q, S } from '../src/math/toy.ts';
import { softmaxJacobian } from '../src/math/linalg.ts';
import { kinds } from '../src/math/heads.ts';
import { period, thetas } from '../src/math/rope.ts';
import { PARTS } from '../src/parts/Machine.ts';
import { drawer, funnel, net, disc, lattice, bridge, plusRing, staircase, washer, barrel, valve } from '../src/parts/shapes.ts';

describe.each(lessons)('lesson $id', (entry) => {
  it('is wired up correctly', async () => {
    const l = await entry.load();
    expect(l.id).toBe(entry.id);
    expect(l.title).toBe(entry.title);
    const ids = l.steps.map((s) => s.id);
    expect(new Set(ids).size).toBe(ids.length);
    new Timeline(l.steps, l.channels, l.firstShot); // throws on unknown channels
    for (const s of l.steps) {
      if (s.formula) expect(formulas, s.id).toHaveProperty([s.formula]);
      expect(s.notes.length, `${s.id} has notes`).toBeGreaterThan(20);
    }
    for (const c of l.controls ?? []) {
      expect(l.channels).toHaveProperty(c.ch);
      if (c.from) expect(ids).toContain(c.from);
    }
  });
});

describe('token data', () => {
  const d = JSON.parse(readFileSync('public/data/tokens.json', 'utf8'));
  it('rebuilds the word from the merges, lowest rank first where it can', () => {
    let parts: string[] = [...d.word.word];
    for (const s of d.word.steps) {
      expect([parts[s.at], parts[s.at + 1]]).toEqual([s.a, s.b]);
      parts = [...parts.slice(0, s.at), s.a + s.b, ...parts.slice(s.at + 2)];
    }
    expect(parts).toEqual(d.word.tokens);
    expect(d.word.steps.map((s: { rank: number }) => s.rank)).toEqual([1, 6, 10, 13, 29, 40, 86, 273, 1379, 3209, 10986]);
  });
  it('supports what the narration says', () => {
    expect(d.vocab).toBe(256 + d.merges + 1);
    const id = Object.fromEntries(d.sentence.map((t: { text: string; id: number }) => [t.text, t.id]));
    expect(id).toMatchObject({ ' the': 262, ' climbed': 19952 });
    expect(d.sentence).toHaveLength(7);
    expect(d.examples.slice(0, 3).map((e: { ids: number[] }) => e.ids.length)).toEqual([2, 1, 2]);
    expect(d.languages.map((l: { tokens: number }) => l.tokens)).toEqual([6, 12, 35]);
  });
});

describe('embedding data', () => {
  const d = JSON.parse(readFileSync('public/data/embeddings.json', 'utf8'));
  const total = (v: number[]) => v.reduce((a, b) => a + b, 0);
  it('supports what the narration says', () => {
    expect(d.words).toHaveLength(60);
    expect(d.sameGroup).toBe(1);
    expect(d.typicalCos).toBeCloseTo(0.27, 2);
    expect(total(d.wordVariance)).toBeCloseTo(0.28, 2);
    expect(total(d.positionVariance)).toBeCloseTo(0.9, 2);
    expect(d.nearest.slice(0, 3).map((t: { token: string }) => t.token)).toEqual([' robots', ' robotic', ' Robot']);
    expect(d.order.without.change).toBe(0);
    expect(d.order.without.a).toEqual(d.order.without.b);
    expect(d.order.with.change).toBeCloseTo(0.075, 2);
    expect(d.ids).toEqual([464, 1402, 9379, 19952, 262, 1468, 10580]);
    expect(d.nearest[3].token).toBe(' robotics');
    expect(d.nearest[0].cos).toBeCloseTo(0.81, 2);
    expect(50257 * 768 / 1e6).toBeCloseTo(38.6, 1);
    expect(Math.round((100 * 50257 * 768) / 124439808)).toBe(31); // share of GPT-2 small
    expect([0, 16].map((i) => Math.round(period(thetas(64)[i])))).toEqual([6, 628]);
  });
});

describe('MLP data', () => {
  const d = JSON.parse(readFileSync('public/data/mlp.json', 'utf8'));
  it('supports what the narration says', () => {
    expect([d.input.length, d.pre.length, d.output.length]).toEqual([768, 3072, 768]);
    expect(d.sumError).toBeLessThan(1e-7);
    expect(d.pre.filter((v: number) => gelu(v) > 0).length / 3072).toBeCloseTo(0.14, 2);
    expect(d.active).toBeCloseTo(0.16, 2);
    expect(d.lens.map((l: { top: string }) => l.top)).toEqual([...Array(3).fill(' old'), ' fashioned', 'est', 'est', ' fashioned', ' fashioned', ...Array(5).fill(' tower')]);
    const total = Object.values<number>(d.params).reduce((a, b) => a + b, 0);
    expect(total).toBe(124439808);
    expect(d.params.mlp / total).toBeCloseTo(0.46, 2);
    expect(d.params.tokens / total).toBeCloseTo(0.31, 2);
    expect(d.params.mlp / d.params.attention).toBeCloseTo(2, 2);
    const spread = (v: number[]) => { const m = v.reduce((a, b) => a + b, 0) / v.length; return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length); };
    expect(spread(d.beforeNorm)).toBeCloseTo(3.17, 2);
    expect(spread(d.input)).toBeCloseTo(0.23, 2);
    expect(Math.max(...d.beforeNorm)).toBeGreaterThan(40);
    expect([0, 1, 6, 12].map((i) => Math.round(d.streamNorm[i]))).toEqual([5, 54, 90, 499]);
    d.streamNorm.slice(1).forEach((v: number, i: number) => expect(v).toBeGreaterThan(d.streamNorm[i])); // "in practice it gets longer"
    expect(d.attnNorm[11]).toBeGreaterThan(4 * Math.max(...d.attnNorm.slice(0, 11))); // "several times larger"
    expect([1, 0.1].map((t) => d.pre.filter((v: number) => gelu(v) > t).length)).toEqual([15, 279]);
    expect(d.pre.filter((v: number) => v < 0).length / 3072).toBeGreaterThan(5 / 6);
    expect(Math.max(...d.lens.slice(0, 8).map((l: { tower: number }) => l.tower))).toBeLessThan(0.005);
    expect(d.lens[8].tower).toBeCloseTo(0.76, 2);
    expect(Math.min(...d.lens.slice(8).map((l: { tower: number }) => l.tower))).toBeGreaterThan(0.7);
    expect([d.params.attention, d.params.mlp].map((n) => Math.round(n / 12 / 1e5) / 10)).toEqual([2.4, 4.7]);
  });
});

describe('sampling data', () => {
  const d = JSON.parse(readFileSync('public/data/sampling.json', 'utf8'));
  const raw = readFileSync('public/data/sampling-scores.bin');
  const scores = Array.from({ length: raw.length / 2 }, (_, i) => -raw.readUInt16LE(i * 2) / 1000);
  const rest = (tau: number) => 1 - choose(scores, { tau }).probs.slice(0, 12).reduce((a, b) => a + b, 0);
  it('has every score, and gives back the model probabilities', () => {
    expect(scores).toHaveLength(d.vocab);
    const { probs } = choose(scores);
    d.top.forEach((t: { p: number }, i: number) => expect(probs[i]).toBeCloseTo(t.p, 4));
  });
  it('supports what the narration says', () => {
    expect(rest(1)).toBeCloseTo(0.45, 2);
    expect(rest(1.5)).toBeCloseTo(0.88, 2);
    expect(choose(scores, { tau: 0.5 }).probs[0]).toBeCloseTo(0.5, 2);
    expect(choose(scores, { p: 0.5 }).kept).toBe(8);
    expect(d.nucleus).toMatchObject({ '0.5': 8, '0.9': 1476, '0.99': 8541 });
    expect(d.greedy.split('"What are you doing here?"')).toHaveLength(3);
    const two = (v: number) => Math.round(v * 100) / 100, sum = (v: ArrayLike<number>, n: number) => Array.from(v).slice(0, n).reduce((a, b) => a + b, 0);
    const base = choose(scores).probs, sure: number[] = d.sure.p;
    expect([0, 1, 2].map((i) => two(base[i]))).toEqual([0.18, 0.16, 0.08]);
    expect(d.top.slice(0, 12).every((t: { logit: number }) => t.logit < 0 && t.logit > -82)).toBe(true); // "near minus 80"
    expect(rest(0.5)).toBeLessThan(0.01);
    expect([0, 1].map((i) => two(choose(scores, { tau: 0.2 }).probs[i]))).toEqual([0.68, 0.31]);
    expect(two(choose(scores, { tau: 1.5 }).probs[0])).toBe(0.03);
    expect(two(sum(base, 5))).toBe(0.47);
    expect(two(sure[0])).toBe(0.96);
    expect(sure[0]).toBeGreaterThan(0.9); // P = 0.9 keeps one word
    expect(Math.max(...sure.slice(1, 5))).toBeLessThan(0.01); // "almost no chance"
    expect(choose(scores, { p: 0.9 }).kept).toBe(1476);
    expect(choose(scores, { tau: 0.8, k: 10, p: 0.9 }).kept).toBeLessThanOrEqual(10);
    expect(d.sure.names[0]).toBe(' tower');
    const starts = [0, 1, 3].map((i) => d.sampled[i].trim().split(' ')[0]);
    expect(new Set(starts).size).toBeGreaterThan(1);
  });
});

describe('overview data', () => {
  const d = JSON.parse(readFileSync('public/data/overview.json', 'utf8'));
  const heads: number[][][] = d.attention[d.layer];
  it('supports what the narration says', () => {
    expect(d.tokens.join('')).toBe('The small robot climbed the old');
    expect(d.layer).toBe(0); // the block that is drawn open is the first one
    expect(d.attention.map((l: unknown[]) => l.length)).toEqual(Array(12).fill(12));
    const row = heads[d.head][5];
    expect(d.tokens[row.indexOf(Math.max(...row))]).toBe(' the');
    expect(Math.round(Math.max(...row) * 100)).toBe(41);
    // "Four of them mostly look at the token itself"; the first token has no choice, so it does not count.
    const self = heads.map((h) => h.slice(1).reduce((sum, r, i) => sum + r[i + 1], 0) / 5);
    expect(self.filter((v) => v > 0.5)).toHaveLength(4);
    expect(self.filter((v) => v > 0.3)).toHaveLength(4); // and it is not a close call
    expect(d.next.slice(0, 4).map((t: { token: string }) => t.token)).toEqual([' ladder', ' stairs', ' wooden', ' building']);
    expect(d.neurons.map((r: number[]) => r.length)).toEqual(Array(6).fill(40));
    expect(d.neurons.flat().filter((v: number) => v > 0).length / 240).toBeLessThan(0.15);
  });
  it('turns the real scores into the row that is shown', () => {
    softmax(d.scores).forEach((v, i) => expect(v).toBeCloseTo(heads[d.head][5][i], 2));
  });
  it('supports what lecture 0 says about "bank"', () => {
    expect(d.bank[0]).toBe(1);
    expect(d.bank[2]).toBeLessThan(0.9); // "after a few blocks the two are different"
  });
  it('covers every lecture that exists', () => {
    const planned = Object.values(PARTS).map((p) => p.n).sort((a, b) => a - b);
    expect(lessons.map((l) => l.n)).toEqual(lessons.map((_, i) => i));
    expect(planned).toEqual(planned.map((_, i) => i + 2)); // 0 is the overview, 1 is what came before the model
    expect(lessons.length).toBeGreaterThan(planned.length); // every part on the map has its lecture
  });
  it('is the opening of every lecture about a part of the model', async () => {
    for (const l of lessons.slice(2)) expect((await l.load()).steps[0].id).toBe('here');
  });
});

describe('shapes', () => {
  it.each(Object.entries({ funnel, net: () => net(2.75), disc, lattice, bridge, plusRing, washer, drawer, barrel, valve, staircase: () => staircase(6) }))('%s fills one unit, so scenes can size it', (_, make) => {
    const g = make();
    g.computeBoundingBox();
    const size = g.boundingBox!.getSize(new Vector3());
    expect(size.x).toBeCloseTo(1, 1); expect(size.y).toBeCloseTo(1, 1); expect(size.z).toBeLessThanOrEqual(1.01);
    expect(Array.from(g.attributes.normal.array).every(Number.isFinite)).toBe(true);
  });
});

describe('GPT-2 data', () => {
  const d = JSON.parse(readFileSync('public/data/gpt2-repeat.json', 'utf8'));
  const T = d.tokens.length;
  it('has causal rows that sum to 1', () => {
    for (const layer of d.attention) for (const head of layer) head.forEach((r: number[], i: number) => {
      expect(Math.abs(r.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(0.002); // rounded to 4 decimals
      expect(Math.max(0, ...r.slice(i + 1))).toBe(0);
    });
  });
  it('supports what the narration says', () => {
    const prev = d.attention[4][11], ind = d.attention[5][5];
    for (let t = 1; t < T; t++) expect(prev[t][t - 1]).toBeGreaterThan(0.95);
    expect(d.tokens[ind[T - 1].indexOf(Math.max(...ind[T - 1]))]).toBe(' tower');
    // Quoted in full in the sampling lecture: with only the second half of this text, ' tower' is not even in the top six.
    expect(d.tokens.join('')).toBe('The small robot climbed the old tower. The small robot climbed the old');
    expect(d.next[0]).toMatchObject({ token: ' tower' });
    expect(d.next[0].p).toBeCloseTo(0.961, 2);
  });
});

describe('what lecture 6 says', () => {
  const read = (id: string) => JSON.parse(readFileSync(`public/data/gpt2-${id}.json`, 'utf8'));
  const two = read('names'), one = read('repeat');
  const k = kinds(one.attention, one.tokens), at = (l: number, h: number) => l * 12 + h;
  const pct = (p: number) => Math.round(p * 100);
  it('cost of the heads', () => {
    const block = 768 * 2304 + 2304 + 768 * 768 + 768; // c_attn (Q, K, V) and c_proj, with their biases
    expect(block).toBe(2_362_368);
    expect(Math.round((block * 12) / 1e6)).toBe(28);
    expect((block * 12) / 124_439_808).toBeLessThan(0.25);
  });
  it('parked, previous-token and induction heads', () => {
    expect(k.first.filter((v) => v > 0.5)).toHaveLength(104);
    expect(k.previous.filter((v) => v > 0.5)).toHaveLength(2);
    expect(k.previous[at(4, 11)]).toBeGreaterThan(0.995);
    expect(k.previous[at(2, 2)]).toBeCloseTo(0.57, 2);
    expect(k.induction[at(5, 5)]).toBeCloseTo(0.69, 2);
    expect(one.attention[5][5][13][6]).toBeCloseTo(0.91, 2); // "old" looks at "tower"
    expect(k.self[at(0, 3)]).toBeGreaterThan(0.8);
    expect(pct(one.next[0].p)).toBe(96);
  });
  it('switching the previous-token head off', () => {
    expect(one.without.L4H11.induction.map(pct)).toEqual([69, 65]);
    expect(pct(one.without.L4H11.next)).toBe(95);
  });
  it('the sentence about Mary', () => {
    const mary = two.tokens.indexOf(' Mary'), john = two.next.find((t: { token: string }) => t.token === ' John');
    const last = (l: number, h: number) => two.attention[l][h][13][mary];
    const all = two.attention.flatMap((layer: number[][][]) => layer.map((a) => a[13][mary]));
    expect(last(10, 7)).toBe(Math.max(...all));
    expect([last(10, 7), last(9, 9)].map(pct)).toEqual([58, 36]);
    expect([two.next[0].p, john.p, two.without.L9H9, two.without.L10H7].map(pct)).toEqual([45, 6, 41, 68]);
  });
});

describe('what lecture 2 says', () => {
  const d = JSON.parse(readFileSync('public/data/tokens.json', 'utf8'));
  type Row = { text: string; tokens: string[]; ids: number[]; bytes: number[] };
  const row = (set: string, text: string): Row => d.sets[set].find((r: Row) => r.text === text);
  it('counts and the vocabulary', () => {
    expect(d.paragraph).toMatchObject({ bytes: 281, words: 54, tokens: 61 });
    expect(d.paragraph.text).toHaveLength(281); // one byte per character, so the bar can be called characters
    expect(d.paragraph.text.match(/[.,]/g)).toHaveLength(7); // the pieces that are not words
    expect(Math.round((1024 * d.paragraph.words) / d.paragraph.tokens / 100) * 100).toBe(900); // "about 900 words"
    expect(d.vocab).toBe(256 + d.merges + 1);
    expect(d.end).toMatchObject({ id: 50256 });
    expect(d.sentence.map((t: { id: number }) => t.id).slice(0, 4)).toEqual([464, 1402, 9379, 19952]);
    expect(d.word.ids).toEqual([11241, 1634]);
    expect(d.word.steps.map((t: { rank: number }) => t.rank)).toEqual(expect.arrayContaining([1, 6, 10, 1379, 10986]));
  });
  it('bytes, spelling and numbers', () => {
    expect(['a', 'é', 'ह', '🤖'].map((t) => row('bytes', t).bytes.length)).toEqual([1, 2, 3, 4]);
    expect(row('bytes', '🤖').tokens).toHaveLength(3);
    expect(row('shapes', 'robot').tokens).toEqual(['ro', 'bot']);
    expect(row('shapes', ' ROBOT').tokens).toHaveLength(2);
    expect(row('numbers', ' 2026').tokens).toEqual([' 20', '26']);
    expect(row('numbers', ' 1000000').tokens).toEqual([' 100', '0000']);
    expect(row('letters', ' strawberry').tokens).toHaveLength(1);
    expect(row('letters', 'strawberry').tokens).toEqual(['st', 'raw', 'berry']);
    expect(row('letters', ' SolidGoldMagikarp').tokens).toHaveLength(1);
  });
  it('the seven learned rules', () => {
    const r = train(corpus, 7);
    expect(r.slice(0, 7).map((x) => x.pairs[0].a + '+' + x.pairs[0].b)).toEqual(['e+s', 'es+t', 'l+o', 'lo+w', 'n+e', 'ne+w', 'new+est']);
    const use = (word: string) => r.slice(0, 7).reduce((w, x) => merge(w, x.pairs[0].a, x.pairs[0].b), [...word]);
    expect(use('lowest')).toEqual(['low', 'est']);
    expect(use('newer')).toEqual(['new', 'e', 'r']);
  });
});

describe('what lecture 4 says', () => {
  const two = (v: number) => Math.round(v * 100) / 100;
  const len = (v: number[]) => Math.hypot(...v);
  const degrees = (j: number) => Math.round((Math.acos(S[4][j] / len(Q[4]) / len(K[j])) * 180) / Math.PI);
  it('scores, angles and lengths of “it”', () => {
    expect(two(K[1][0])).toBe(2.13);
    expect([two(S[4][1]), two(S[4][4])]).toEqual([4.79, 2.07]);
    expect([degrees(1), degrees(4), degrees(2)]).toEqual([23, 9, 63]);
    expect(Math.min(degrees(0), degrees(3))).toBeGreaterThan(90);
    expect(len(K[2])).toBeGreaterThan(len(K[4]) * 2);
  });
  it('the rows it reads out', () => {
    expect(attend().A[4].map(two)).toEqual([0.03, 0.66, 0.14, 0.03, 0.14]);
    expect([1, 0.3, 6].map((d) => two(attend(d).A[4][1]))).toEqual([0.88, 1, 0.32]);
    expect(two(attend(Math.sqrt(3), 0).A[0][2])).toBe(0.41);
    expect(attend(Math.sqrt(3), 0).A[4]).toEqual(attend().A[4]);
    const A = attend().A, most = (i: number) => A[i].indexOf(Math.max(...A[i]));
    expect([most(2), most(3), most(4)]).toEqual([1, 2, 1]);
  });
});

describe('what lecture 5 says', () => {
  const two = (v: number) => Math.round(v * 100) / 100;
  const x = attend().scaled[4];
  const at = (i: number, v: number) => softmax(x.map((w, j) => (j === i ? v : w)));
  it('squares, ratios and temperature', () => {
    expect(x.map(two)).toEqual([-0.42, 2.77, 1.2, -0.29, 1.19]);
    expect(x[0]).toBeLessThan(x[3]);
    expect(x[0] ** 2).toBeGreaterThan(x[3] ** 2);
    expect(Math.round(10 * Math.exp(x[1] - x[2])) / 10).toBe(4.8);
    expect(two(softmax(x, 1 / Math.LN2)[1])).toBe(0.53);
    expect(softmax(x, 0.25)[1]).toBeGreaterThan(0.99);
    expect([two(softmax(x, 5)[1]), two(softmax(x, 5)[0])]).toEqual([0.28, 0.15]);
  });
  it('overflow, one score raised, zeroing and slopes', () => {
    expect([Number.isFinite(Math.fround(Math.exp(88))), Math.fround(Math.exp(89))]).toEqual([true, Infinity]);
    expect([two(at(0, 3)[0]), two(at(0, 3)[1])]).toEqual([0.46, 0.37]);
    const p = softmax(x);
    expect(two(p[0] + p[1] + p[2])).toBe(0.83);
    const J = softmaxJacobian(p);
    expect(two(J[1][1])).toBe(0.22);
    J.forEach((r) => expect(r.reduce((a, b) => a + b, 0)).toBeCloseTo(0));
    expect(two(Math.max(...J.flat().map(Math.abs)))).toBe(0.22);
  });
});

describe('before the transformer', () => {
  const d = JSON.parse(readFileSync('public/data/history.json', 'utf8'));
  it('counts what the narration reads out', () => {
    expect(following(['the'])).toEqual([['old', 4], ['robot', 2], ['green', 1], ['man', 1]]);
    expect(following(['the', 'old'])).toEqual([['tower', 3], ['man', 1]]);
    expect(following(['the', 'blue'])).toEqual([]);
    expect(Math.round(50257 ** 2 / 1e8) / 10).toBe(2.5);
    expect(50257 ** 3).toBeGreaterThan(100e12);
    expect([1, 2, 3, 4].map((l) => reach(l))).toEqual([3, 5, 7, 9]);
    expect(layersFor(1000)).toBe(500);
  });
  it('has trained models that did what is said', () => {
    const at = (m: string, gap: number): number[] => d.accuracy[m][d.gaps.indexOf(gap)];
    const learned = (v: number[]) => v.filter((x) => x > 0.99).length;
    expect([learned(at('rnn', 5)), learned(at('rnn', 10)), learned(at('rnn', 20))]).toEqual([3, 2, 0]);
    expect([learned(at('lstm', 20)), learned(at('lstm', 30)), learned(at('lstm', 50))]).toEqual([3, 0, 0]);
    d.gaps.forEach((g: number) => expect(learned(at('attention', g))).toBe(3));
    expect(d.keys).toBe(8);
    expect(d.gradient.rnn[20]).toBeLessThan(1e-6);
    expect(d.gradient.lstm[20]).toBeGreaterThan(0.005);
    expect(d.gradient.lstm[20] / d.gradient.rnn[20]).toBeGreaterThan(5000);
  });
});

describe('the worked examples of lecture 1', () => {
  const two = (v: number) => Math.round(v * 100) / 100;
  const h = recurrent(STORY.map((w) => w.x));
  it('fades as it is read out', () => {
    expect(h.map(two)).toEqual([0.76, 0.43, 0.25, 0.15, 0.09, 0.05, 0.03]);
    expect(carried(h)[6]).toBeGreaterThan(0.025);
    expect(carried(h)[6]).toBeLessThan(0.04); // "about three percent"
    expect(carried(recurrent([1, ...Array(20).fill(0)]))[20]).toBeCloseTo(3e-5, 5);
  });
  it('fades even with a weight of one', () => {
    expect(two(recurrent([1, ...Array(20).fill(0)], 1)[20])).toBe(0.26);
  });
  it('is kept and replaced by the gates', () => {
    expect(held(7, h[0]).map(two)).toEqual([0.76, 0.75, 0.75, 0.74, 0.73, 0.72, 0.72]);
    const one = lstm(h[0], -0.8, NEWS);
    expect([one.kept, one.written, one.cell, one.out].map(two)).toEqual([0.08, -0.72, -0.64, -0.51]);
    expect(two(Math.tanh(one.cell))).toBe(-0.57);
  });
  it('looks back with the shares that are said', () => {
    const l = lookBack();
    expect(l.scores.map(two)).toEqual([0.22, 4.04, 1, 1.78]);
    expect(l.weights.map((w) => Math.round(w * 100))).toEqual([2, 85, 4, 9]);
    expect(l.mix.map(two)).toEqual([0.33, 1.79]);
  });
});

describe('what lecture 12 says about the real model', () => {
  const d = JSON.parse(readFileSync('public/data/moe.json', 'utf8'));
  const block = d.shown as number;

  it('has 24 blocks of 32 experts with 8 used, 1.33 billion weights and 429 million for one token', () => {
    expect([d.layers, d.experts, d.used, block + 1]).toEqual([24, 32, 8, 12]);
    expect((d.params / 1e9).toFixed(2)).toBe('1.33');
    expect(Math.round(d.activeParams / 1e6)).toBe(429);
    expect(Math.round((d.expertParams / d.params) * 100)).toBe(91);
  });

  it('sends every token of the sentence to 8 experts whose shares add up to one', () => {
    expect(d.picks.length).toBe(d.tokens.length);
    for (const row of d.picks) {
      expect(new Set(row.map((q: number[]) => q[0])).size).toBe(8);
      expect(row.reduce((s: number, q: number[]) => s + q[1], 0)).toBeCloseTo(1, 2);
    }
    expect(d.tokens[0]).toBe('She');
    expect(Math.round(d.picks[0][0][1] * 100)).toBe(80);
    expect(d.path.length).toBe(24);
    expect(d.tokens[d.pathToken].trim()).toBe('river');
  });

  it('gives the two banks 7 experts in common, and as few as 4 in another block', () => {
    expect(d.banks.map((i: number) => d.tokens[i].trim())).toEqual(['bank', 'bank']);
    expect(d.shared[block]).toBe(7);
    expect(Math.min(...d.shared)).toBe(4);
  });

  it('is uneven: from under 1% to 51% of 320 tokens, where even would be 25%', () => {
    expect(d.sampleTokens).toBe(320);
    expect(Math.round(Math.max(...d.load.all) * 100)).toBe(51);
    expect(Math.min(...d.load.all)).toBeLessThan(0.01);
  });

  it('uses expert 3 for 84% of code, 66% of maths and 5% of the story', () => {
    expect(['code', 'maths', 'story'].map((k) => Math.round(d.load[k][2] * 100))).toEqual([84, 66, 5]);
  });

  it('picks out the expert that differs most between the texts, which in maths also reads plain words', () => {
    const spread = d.load.all.map((_: number, e: number) => {
      const v = ['story', 'code', 'maths'].map((k) => d.load[k][e]);
      return Math.max(...v) - Math.min(...v);
    });
    expect(spread.indexOf(Math.max(...spread))).toBe(2);
    expect(d.mathsTokens).toEqual(expect.arrayContaining([' sum', ' of', ' the']));
  });

  it('has only the first token put more than a quarter on one expert', () => {
    const top = d.picks.map((row: number[][]) => Math.max(...row.map((q) => q[1])));
    expect(top[0]).toBeGreaterThan(0.25);
    expect(Math.max(...top.slice(1))).toBeLessThanOrEqual(0.25);
  });
});
