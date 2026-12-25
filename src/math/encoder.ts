/** The worked examples of lecture 11: "the red book" becomes "le livre rouge". Vectors are chosen by hand, small enough to check. */
import { softmax } from './linalg.ts';

export const SOURCE = ['the', 'red', 'book'];
export const TARGET = ['le', 'livre', 'rouge'];

// --- Encoder: self-attention with no mask. Q, K and V are the vectors themselves, to keep the arithmetic short. ---
export const X = [[1, 0], [0, 1], [1, 1]];
const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1];
const row = (scores: number[]) => softmax(scores.map((s) => s / Math.SQRT2));
export const encoderScores = X.map((q) => X.map((k) => dot(q, k)));
export const full = encoderScores.map(row);
/** The same scores behind a decoder's causal mask. */
export const causal = encoderScores.map((r, i) => row(r.map((s, j) => (j > i ? -Infinity : s))));

// --- Cross-attention: the query comes from the decoder, keys and values from the encoder's output. ---
export const K = [[0.5, 0.5], [2, 0], [0, 2]];
export const V = [[0, 0], [0, 2], [2, 0]];
/** The query while the decoder is about to write "livre", then "rouge". */
export const QUERIES = [[0, 2], [2, 0]];
export const cross = QUERIES.map((q) => {
  const scores = K.map((k) => dot(q, k)), shares = row(scores);
  return { scores, shares, context: [0, 1].map((d) => shares.reduce((s, w, i) => s + w * V[i][d], 0)) };
});
