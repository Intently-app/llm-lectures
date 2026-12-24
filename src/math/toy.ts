import { matmul, softmax, transpose, type Matrix } from './linalg.ts';

/**
 * The small worked example used across the lectures. The embeddings and weights are chosen by hand so
 * the numbers stay readable and "it" ends up looking at "robot"; everything after them is computed.
 */
export const tokens = ['the', 'robot', 'stopped', 'because', 'it'];

// Rough meaning of the 4 embedding dimensions: thing, action, refers back, function word.
export const X: Matrix = [
  [0.1, 0.0, 0.2, 1.0],
  [1.2, 0.1, 0.0, 0.1],
  [0.2, 1.1, 0.1, 0.0],
  [0.0, 0.3, 0.4, 0.9],
  [0.3, 0.0, 1.2, 0.2],
];
export const WQ: Matrix = [
  [0.4, -0.2, 1.1],
  [1.6, 0.3, -0.4],
  [1.9, 0.2, -0.6],
  [-0.3, 1.4, 0.5],
];
export const WK: Matrix = [
  [1.8, -0.3, 0.2],
  [0.1, 1.7, -0.2],
  [0.3, 0.2, -0.5],
  [-0.4, 0.1, 1.5],
];
export const WV: Matrix = [
  [1.5, 0.2, -0.6],
  [-0.3, 1.4, 0.5],
  [0.4, -0.7, 0.9],
  [0.2, 0.3, 0.1],
];

export const T = tokens.length, D = X[0].length, DK = WQ[0].length;
export const Q = matmul(X, WQ), K = matmul(X, WK), V = matmul(X, WV);
export const KT = transpose(K);
export const S = matmul(Q, KT);

/** Attention weights for a given divisor and mask setting. `mask` 0 lets tokens see the future. */
export function attend(divisor = Math.sqrt(DK), mask = 1) {
  const scaled = S.map((r) => r.map((v) => v / divisor));
  // A half-on mask (while animating) removes that share of the weight: x + ln(1 − mask).
  const masked = scaled.map((r, i) => r.map((v, j) => (j > i ? v + Math.log(1 - mask) : v)));
  const A = masked.map((r) => softmax(r));
  return { scaled, masked, A, Z: matmul(A, V) };
}
