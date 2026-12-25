/** The extra worked examples of the attention lecture. Small numbers are chosen by hand; the rest is computed. */
import { softmax } from './linalg.ts';
import { attend, K, Q, S, T, tokens, V, X, WQ } from './toy.ts';

const IT = tokens.indexOf('it');

/** The library picture: how well each book's label matches "robots?". */
export const BOOKS = [{ label: 'Robots', match: 3 }, { label: 'Gardening', match: 0 }, { label: 'Machines', match: 2 }, { label: 'Cooking', match: 0 }];
export const bookShares = softmax(BOOKS.map((b) => b.match));

/** One number of the query of "it", as a recipe: how much of each feature, times how much it counts. */
export const FEATURES = ['thing', 'action', 'refers back', 'function word'];
export const recipe = FEATURES.map((name, n) => ({ name, amount: X[IT][n], weight: WQ[n][0], part: X[IT][n] * WQ[n][0] }));

/** Three keys for one query: same direction, a right angle, the opposite direction. */
export const ASKS: [number, number] = [2, 0];
export const AGREE = ([[2, 0], [0, 2], [-2, 0]] as [number, number][]).map((k) => ({ k, score: ASKS[0] * k[0] + ASKS[1] * k[1] }));

/** Dot products of random vectors with mean 0 and variance 1, from a fixed seed. */
export function dots(d: number, n = 2000, seed = 7): number[] {
  let a = seed;
  const rnd = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const normal = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  return Array.from({ length: n }, () => { let s = 0; for (let i = 0; i < d; i++) s += normal() * normal(); return s; });
}
export const spreadOf = (v: number[]) => { const m = v.reduce((a, b) => a + b, 0) / v.length; return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length); };

export const SMALL = [1, 2, 3], BIG = SMALL.map((v) => v * 8);

/** The first row of the scores, hidden with 0 and hidden with −∞. */
export const FIRST = attend().scaled[0];
export const zeroed = softmax(FIRST.map((v, j) => (j > 0 ? 0 : v)));
export const barred = attend().A[0];

/** The attention output of the last word when the words before it are put in another order. */
export const SHUFFLED = [3, 2, 0, 1, 4];
export function lastOutput(order: number[]): number[] {
  const last = order[T - 1], w = softmax(order.map((j) => S[last][j] / Math.sqrt(K[0].length)));
  return V[0].map((_, k) => order.reduce((s, j, n) => s + w[n] * V[j][k], 0));
}

/** "it", end to end. */
export const follow = { q: Q[IT], scores: attend().scaled[IT], shares: attend().A[IT], out: attend().Z[IT] };
