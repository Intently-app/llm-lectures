/**
 * Small worked examples of the three ways to make attention cheaper in lecture 10. Vectors and weights are chosen by
 * hand; everything computed from them is computed here.
 * Sources: GQA arXiv 2305.13245; MLA DeepSeek-V2 arXiv 2405.04434; DSA DeepSeek-V3.2 arXiv 2512.02556.
 */
import { matmul, softmax, transpose, type Matrix } from './linalg.ts';
import { attend, tokens, V } from './toy.ts';

/** Scores one head computes over a text of L tokens, each token looking at itself and the earlier ones. */
export const scoresFor = (L: number) => (L * (L + 1)) / 2;

/** Numbers cached per token and per layer: one key and one value of `headDim` numbers for every key-value head. */
export const perToken = (kvHeads: number, headDim: number) => 2 * kvHeads * headDim;

// --- MLA: cache a short latent, rebuild keys and values from it -------------------------------------------------
export const H: Matrix = [[1, 0.5, -0.5, 2]]; // one token's vector
export const DOWN: Matrix = [[0.8, 0.1], [0.2, 0.6], [-0.4, 0.2], [0.1, 0.4]]; // 4 numbers → 2
export const latent = matmul(H, DOWN)[0];
/** One small table per head, from the latent to that head's key. */
export const UP_K: Matrix[] = [[[1, 0], [0, 1]], [[0.5, -0.5], [0.5, 0.5]], [[0, 1], [1, 0]], [[1, 0.5], [-0.5, 1]]];
export const keys = UP_K.map((w) => matmul([latent], w)[0]);
export const QUERY = [1, 2];
/** The score two ways: build the key first, or fold the key table into the query and use the latent directly. */
export const scoreViaKey = QUERY.reduce((s, q, i) => s + q * keys[1][i], 0);
export const folded = transpose(matmul(UP_K[1], transpose([QUERY])))[0];
export const scoreViaLatent = folded.reduce((s, v, i) => s + v * latent[i], 0);
/** The toy counts per token: 4 heads with a key and a value of 2 numbers, against a latent of 2 and a position key of 2 (RoPE turns pairs). */
export const TOY_FULL = perToken(4, 2), TOY_LATENT = latent.length + 2;
/** DeepSeek-V2, table 1: (d_c + d_h^R) with d_c = 4·d_h and d_h^R = d_h/2, in units of the head size. */
export const MLA_IN_HEADS = 4 + 0.5;

// --- DSA: a cheap scorer chooses a few earlier tokens, attention reads only those --------------------------------
export const INDEX_Q = [1, 0.5];
export const INDEX_K: Matrix = [[0.1, 0.1], [2, 0.4], [1, 0.6], [0.1, 0.2], [0.6, 0.4]]; // one per token of the toy
const relu = (x: number) => Math.max(0, x);
/** I = Σ_j w_j ReLU(q_j · k_j), here with one indexer head of weight 1. */
export const indexScores = INDEX_K.map((k) => relu(INDEX_Q[0] * k[0] + INDEX_Q[1] * k[1]));
export const topK = (scores: number[], k: number) => scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]).slice(0, k).map(([, i]) => i).sort((a, b) => a - b);

const IT = tokens.indexOf('it');
export const full = { shares: attend().A[IT], out: attend().Z[IT] };
/** Attention over the chosen tokens only. */
export function sparse(k: number) {
  const chosen = topK(indexScores, k);
  const inside = softmax(chosen.map((i) => attend().scaled[IT][i]));
  const shares = tokens.map((_, i) => (chosen.includes(i) ? inside[chosen.indexOf(i)] : 0));
  return { chosen, shares, out: V[0].map((_, n) => shares.reduce((s, a, i) => s + a * V[i][n], 0)) };
}
/** The sizes of the DeepSeek-V3.2 report: training sequences of 128K tokens, 2,048 of them selected. */
export const LONG = 128 * 1024, SELECTED = 2048;
