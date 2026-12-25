import { readFileSync } from 'node:fs';
import * as enc from '../src/math/encoder.ts';
import { crossMean, encoderMean, laterShare, type TranslateData } from '../src/lessons/encoder/index.ts';
import * as toy from '../src/math/mlpToy.ts';
import * as cheap from '../src/math/efficient.ts';
import * as extra from '../src/math/attentionExtra.ts';
import { corpus, merge, train } from '../src/math/bpe.ts';
import { period, rotate, selfScore, thetas } from '../src/math/rope.ts';
import { cacheBytes, naivePasses, LLAMA3_8B, GPT2 } from '../src/math/cache.ts';
import { choose, draw } from '../src/math/sampling.ts';
import { describe, expect, it } from 'vitest';
import { softmax, softmaxJacobian } from '../src/math/linalg.ts';
import { balance, route, TOKENS } from '../src/math/moe.ts';
import { attend, tokens, V } from '../src/math/toy.ts';

const sum = (x: number[]) => x.reduce((a, b) => a + b, 0);
const x = [-0.42, 2.77, 1.2, -0.29, 1.19];

describe('softmax', () => {
  it('sums to 1 and keeps the order', () => {
    const p = softmax(x);
    expect(sum(p)).toBeCloseTo(1, 12);
    expect(p.indexOf(Math.max(...p))).toBe(1);
  });
  it('ignores a constant added to every score', () => {
    softmax(x.map((v) => v + 3)).forEach((p, i) => expect(p).toBeCloseTo(softmax(x)[i], 12));
  });
  it('goes to arg max when cold and to uniform when hot', () => {
    expect(softmax(x, 0.05)[1]).toBeGreaterThan(0.999);
    softmax(x, 1e4).forEach((p) => expect(p).toBeCloseTo(0.2, 3));
  });
  it('gives masked scores exactly 0 and survives huge scores', () => {
    expect(softmax([1, -Infinity, 2])[1]).toBe(0);
    expect(softmax([1000, 999]).every(Number.isFinite)).toBe(true);
  });
  it('has the Jacobian we draw (checked against finite differences)', () => {
    const J = softmaxJacobian(softmax(x)), h = 1e-6;
    for (let j = 0; j < x.length; j++) {
      const up = softmax(x.map((v, k) => (k === j ? v + h : v))), down = softmax(x.map((v, k) => (k === j ? v - h : v)));
      for (let i = 0; i < x.length; i++) expect(J[i][j]).toBeCloseTo((up[i] - down[i]) / (2 * h), 7);
    }
  });
});

describe('the worked attention example', () => {
  const { A, Z } = attend();
  it('is causal and every row sums to 1', () => {
    A.forEach((r, i) => { expect(sum(r)).toBeCloseTo(1, 12); r.forEach((v, j) => { if (j > i) expect(v).toBe(0); }); });
  });
  it('makes "it" look at "robot" with the 0.66 the notes quote', () => {
    expect(A[tokens.indexOf('it')][tokens.indexOf('robot')]).toBeCloseTo(0.66, 2);
  });
  it('mixes values by those weights', () => {
    expect(Z[4][0]).toBeCloseTo(sum(A[4].map((a, j) => a * V[j][0])), 12);
  });
});

describe('byte-pair encoding', () => {
  const rounds = train(corpus, 4);
  it('merges the most common pair each round', () => {
    expect(rounds.slice(0, 4).map((r) => [r.pairs[0].a + r.pairs[0].b, r.pairs[0].count])).toEqual([['es', 9], ['est', 9], ['lo', 7], ['low', 7]]);
    expect(rounds[4].words).toEqual([['low'], ['low', 'e', 'r'], ['n', 'e', 'w', 'est'], ['w', 'i', 'd', 'est']]);
  });
  it('merges left to right without overlaps', () => expect(merge(['a', 'a', 'a'], 'a', 'a')).toEqual(['aa', 'a']));
});

describe('RoPE', () => {
  const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1];
  it('gives scores that depend only on the distance', () => {
    const q: [number, number] = [0.8, -1.3], k: [number, number] = [1.1, 0.4], th = 0.37;
    const score = (m: number, n: number) => dot(rotate(q, m * th), rotate(k, n * th));
    expect(score(4, 0)).toBeCloseTo(score(10, 6), 12);
    expect(score(4, 0)).not.toBeCloseTo(score(10, 9), 2);
    expect(Math.hypot(...rotate(q, 2.1))).toBeCloseTo(Math.hypot(...q), 12);
  });
  it('turns at the speeds quoted in the notes', () => {
    const t = thetas(64);
    expect(t).toHaveLength(32);
    expect(period(t[0])).toBeCloseTo(6.28, 2);
    expect(period(t[16])).toBeCloseTo(628.3, 1);
  });
  it('scores equal vectors highest at distance 0', () => {
    const t = thetas(64);
    expect(selfScore(0, t)).toBe(1);
    for (let d = 1; d < 25; d++) expect(selfScore(d, t)).toBeLessThan(0.97);
  });
});

describe('sampling', () => {
  const s = [2, 1, 0, -1];
  it('keeps the smallest group that reaches p, and always one token', () => {
    expect(choose(s, { p: 0.6 }).kept).toBe(1);
    expect(choose(s, { p: 0.65 }).kept).toBe(2);
    expect(choose(s, { p: 0 }).kept).toBe(1);
    expect(choose(s, { p: 1 }).kept).toBe(4);
  });
  it('scales what is left back to 1, and top-p counts within top-k', () => {
    const r = choose(s, { k: 2, p: 0.7 });
    expect(r.kept).toBe(1);
    expect(choose(s, { k: 3 }).probs.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });
  it('draws by laying the probabilities end to end', () => {
    expect([0, 0.49, 0.5, 0.79, 0.8, 0.999].map((u) => draw([0.5, 0.3, 0.2], u))).toEqual([0, 0, 1, 1, 2, 2]);
  });
});

describe('KV cache', () => {
  const GiB = 2 ** 30;
  it('matches the sizes quoted in the notes', () => {
    expect(naivePasses(12)).toBe(78);
    expect(cacheBytes(GPT2) / 2 ** 20).toBe(36);
    expect(cacheBytes(LLAMA3_8B) / GiB).toBe(1);
    expect(cacheBytes({ ...LLAMA3_8B, tokens: 131072 }) / GiB).toBe(16);
    expect(cacheBytes({ ...LLAMA3_8B, kvHeads: 32 }) / GiB).toBe(4);
    expect(cacheBytes({ ...LLAMA3_8B, kvHeads: 1 }) / GiB).toBe(0.125);
    expect((LLAMA3_8B.params * 2) / GiB).toBeCloseTo(15, 0);
    // Said in lecture 9.
    expect([naivePasses(10), naivePasses(10) - 10, naivePasses(100), naivePasses(1000)]).toEqual([55, 45, 5050, 500500]);
    expect(naivePasses(100) / naivePasses(50)).toBeCloseTo(4, 0);
    expect([cacheBytes({ ...GPT2, tokens: 1 }) / 2, cacheBytes({ ...GPT2, tokens: 1 }) / 1024]).toEqual([18432, 36]);
    expect(cacheBytes({ ...GPT2, tokens: 256 }) / 2 ** 20).toBe(9);
    expect((10 * cacheBytes({ ...LLAMA3_8B, tokens: 131072 })) / GiB).toBe(160);
    expect(cacheBytes({ ...LLAMA3_8B, tokens: 131072 }, 1) / GiB).toBe(8);
    expect(cacheBytes({ ...LLAMA3_8B, kvHeads: 1 }) / 2 ** 20).toBe(128);
  });
  it('counts the parameters of Llama 3 8B from its published sizes', () => {
    const d = 4096, layer = 2 * d * d + 2 * d * 1024 + 3 * d * 14336 + 2 * d;
    expect(2 * 128256 * d + 32 * layer + d).toBe(LLAMA3_8B.params);
  });
});

describe('the extra examples of the attention lecture', () => {
  const pct = (v: number[]) => v.map((x) => Math.round(x * 100));
  it('shares the library books as said', () => expect(pct(extra.bookShares)).toEqual([68, 3, 25, 3]));
  it('makes one query number', () => expect(extra.recipe.reduce((s, r) => s + r.part, 0)).toBeCloseTo(2.34, 2));
  it('scores agreement', () => expect(extra.AGREE.map((g) => g.score)).toEqual([4, 0, -4]));
  it('spreads with the dimension as the square root', () => {
    expect(extra.spreadOf(extra.dots(4))).toBeCloseTo(2, 0);
    expect(Math.abs(extra.spreadOf(extra.dots(64)) - 8)).toBeLessThan(0.4);
  });
  it('lets a zero keep a share and minus infinity none', () => {
    expect(Math.round((1 - extra.zeroed[0]) * 100)).toBe(71);
    expect(extra.barred.slice(1)).toEqual([0, 0, 0, 0]);
  });
  it('follows "it" with the numbers said', () => {
    expect(extra.follow.q.map((v) => +v.toFixed(2))).toEqual([2.34, 0.46, -0.29]);
    expect(extra.follow.scores.map((v) => +v.toFixed(2))).toEqual([-0.42, 2.77, 1.2, -0.29, 1.19]);
    expect(extra.follow.shares.map((v) => +v.toFixed(2))).toEqual([0.03, 0.66, 0.14, 0.03, 0.14]);
    expect(extra.follow.out.map((v) => +v.toFixed(2))).toEqual([1.34, 0.4, -0.22]);
  });
  it('gives the last word the same output whatever the order before it', () => {
    extra.lastOutput(extra.SHUFFLED).forEach((v, i) => expect(v).toBeCloseTo(extra.follow.out[i], 9));
  });
});

describe('the examples of the cheaper-attention lecture', () => {
  const two = (v: number[]) => v.map((x) => +x.toFixed(2));
  it('counts the work and the cache as said', () => {
    expect(Math.round(cheap.scoresFor(1000) / 1e5)).toBe(5);
    expect(cheap.scoresFor(cheap.LONG)).toBeGreaterThan(8e9);
    expect(Math.round(cheap.scoresFor(cheap.LONG) / cheap.scoresFor(1024) / 1000)).toBe(16);
    expect([32, 8, 1].map((n) => cheap.perToken(n, 128))).toEqual([8192, 2048, 256]);
    expect([cheap.TOY_FULL, cheap.TOY_LATENT, cheap.LONG / cheap.SELECTED]).toEqual([16, 4, 64]);
  });
  it('gets the same score from the latent as from the key', () => {
    expect(two(cheap.latent)).toEqual([1.3, 1.1]);
    expect(two(cheap.folded)).toEqual([-0.5, 1.5]);
    expect(cheap.scoreViaKey).toBeCloseTo(cheap.scoreViaLatent, 9);
    expect(cheap.scoreViaKey).toBeCloseTo(1, 9);
  });
  it('picks the tokens that are named', () => {
    expect(two(cheap.indexScores)).toEqual([0.15, 2.2, 1.3, 0.2, 0.8]);
    const s = cheap.sparse(2);
    expect(s.chosen).toEqual([1, 2]);
    expect(two(s.shares)).toEqual([0, 0.83, 0.17, 0, 0]);
    expect(+cheap.full.shares[4].toFixed(2)).toBe(0.14);
  });
});

describe('the small MLP of lecture 7', () => {
  it('reads, gates and writes what the narration says', () => {
    expect(toy.pre).toEqual([2, -3, 1.5, -2.5, -2, -4]);
    expect(toy.act[0]).toBeCloseTo(1.95, 2);
    expect(toy.act.filter((a) => a > 0.5)).toHaveLength(2);
    expect(toy.WRITE[0].map((w) => Math.round(w * toy.act[0] * 100) / 100)).toEqual([0.98, 1.95, 0]);
    toy.out.forEach((y, j) => expect(Math.abs(y - toy.act[0] * toy.WRITE[0][j] - toy.act[2] * toy.WRITE[2][j])).toBeLessThan(0.1));
  });
});

describe('the encoder lecture', () => {
  const d = JSON.parse(readFileSync('public/data/translate.json', 'utf8')) as TranslateData;
  const two = (v: number[]) => v.map((x) => Math.round(x * 100) / 100);
  it('has the toy numbers the narration says', () => {
    expect(enc.encoderScores[1]).toEqual([0, 1, 1]);
    expect(two(enc.full[1])).toEqual([0.2, 0.4, 0.4]);
    expect(two(enc.causal[1])).toEqual([0.33, 0.67, 0]);
    expect(enc.cross[0].scores).toEqual([1, 0, 4]);
    expect(two(enc.cross[0].shares)).toEqual([0.1, 0.05, 0.85]);
    expect(two(enc.cross[0].context)).toEqual([1.7, 0.1]);
    expect(two(enc.cross[1].context)).toEqual([0.1, 1.7]);
  });
  it('has the real numbers the narration says', () => {
    expect(d.output.join(' ')).toBe('Le petit robot a trouvé un livre rouge . </s>');
    expect([d.layers, d.heads, d.width, Math.round(d.params / 1e6)]).toEqual([6, 8, 512, 75]);
    const m = crossMean(d), looks = (w: string) => d.source[m[d.output.indexOf(w)].indexOf(Math.max(...m[d.output.indexOf(w)]))];
    expect(['petit', 'robot', 'livre', 'rouge'].map(looks)).toEqual(['small', 'robot', 'book', 'red']);
    expect(Math.round(laterShare(encoderMean(d), 7) * 100)).toBe(38);
    expect(d.source.slice(7)).toEqual(['.', '</s>']);
    for (const s of d.steps) expect(s[0].p).toBeGreaterThan(s[1].p);
  });
});

describe('the mixture of experts example', () => {
  const two = (v: number) => Math.round(v * 100) / 100, t = TOKENS.map(route);
  it('routes each token to the two experts the notes name', () => {
    expect(t[0].scores).toEqual([0.5, 2, -1, 1]);
    expect(t.map((r) => r.chosen)).toEqual([[1, 3], [0, 3], [2, 1]]);
    expect(t[0].gates.map(two)).toEqual([0.73, 0.27]);
    expect(t[0].outputs).toEqual([[1, 0, 2], [-1, 2, 0]]);
    expect(t[0].out.map(two)).toEqual([0.46, 0.54, 1.46]);
  });
  it('gives the penalties the notes name', () => {
    expect(balance([[8, 0, 0, 0], [8, 0, 0, 0]])).toBeCloseTo(4, 1);
    expect(balance(t.map((r) => r.scores))).toBeCloseTo(1.09, 2);
  });
});
