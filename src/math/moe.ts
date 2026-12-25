/**
 * The worked example of lecture 12: three tokens, four experts, two used per token. The router's and the experts'
 * weights are chosen by hand. Gating as in Mixtral (arXiv 2401.04088): softmax over the two highest scores.
 */
import { softmax } from './linalg.ts';

export const TOKENS = [[1, -1, 2], [2, 1, -1], [-2, -1, 1]];
export const N = 4, K = 2;
/** One row per expert: what the router matches the token against. */
export const ROUTER = [[0.5, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 1, 1]];
/** In a real model every expert is a whole MLP; here one small matrix each (rows: from x, columns: to the result). */
export const EXPERTS = [
  [[1, 0, 0], [0, 0, 1], [0, 1, 0]],
  [[1, 0, 0], [0, 0, 0], [0, 0, 1]],
  [[0, 1, 0], [1, 0, 0], [0, 0, -1]],
  [[-1, 0, 0], [0, -2, 0], [0, 0, 0]],
];

const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0);
export const run = (x: number[], e: number) => [0, 1, 2].map((j) => dot(x, EXPERTS[e].map((row) => row[j])));

export function route(x: number[]) {
  const scores = ROUTER.map((w) => dot(x, w));
  /** The two best, best first. */
  const chosen = scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]).slice(0, K).map(([, i]) => i);
  const gates = softmax(chosen.map((i) => scores[i]));
  const outputs = chosen.map((i) => run(x, i));
  const out = [0, 1, 2].map((j) => gates.reduce((s, g, k) => s + g * outputs[k][j], 0));
  return { scores, chosen, gates, outputs, out };
}

/**
 * The load-balancing penalty of the Switch Transformer (arXiv 2101.03961, eq. 4), without its small factor α:
 * N · Σ fᵢ Pᵢ, where fᵢ is the share of tokens whose best expert is i and Pᵢ the mean router probability of i.
 * It is 1 when both are spread evenly.
 */
export function balance(scores: number[][]) {
  const p = scores.map((s) => softmax(s)), n = scores[0].length;
  return n * Array.from({ length: n }, (_, i) => {
    const f = scores.filter((s) => s.indexOf(Math.max(...s)) === i).length / scores.length;
    return f * p.reduce((sum, row) => sum + row[i], 0) / p.length;
  }).reduce((a, b) => a + b, 0);
}
